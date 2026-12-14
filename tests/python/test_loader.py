"""Tests for the two model.bin readers: the C++ loader (src/model/weights.cpp) and
tools/llmbin.py (DESIGN.md D6, D7).

The C++ loader is driven through build/dump_weights (tests/dump_weights.cpp), which
prints, for every tensor reached through the typed ModelWeights struct, a
position-weighted checksum and its first values. We recompute both with numpy
straight from the file and require exact equality.

Build first: cmake -S . -B build && cmake --build build  (or set LLM_BUILD_DIR).
"""

from __future__ import annotations

import os
import re
import struct
import subprocess
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

import llmbin
from helpers import LLAMA3_SCALING, REAL_MODELS, corrupt, field_pos, make_checkpoint

import convert

REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- helpers

def dump_weights_exe() -> Path:
    build = Path(os.environ.get("LLM_BUILD_DIR", REPO / "build"))
    for name in ("dump_weights.exe", "dump_weights"):
        if (build / name).is_file():
            return build / name
    pytest.skip(f"dump_weights not built in {build}; run cmake --build build first")


def run_cpp(path: Path) -> subprocess.CompletedProcess:
    return subprocess.run([str(dump_weights_exe()), str(path)], capture_output=True, text=True)


def numpy_checksum(arr: np.ndarray) -> int:
    """sum over i of u32_bits[i] * (i + 1) mod 2^64, same as tests/dump_weights.cpp."""
    flat = np.asarray(arr).reshape(-1).view("<u4")
    total = 0
    chunk = 1 << 23
    for s in range(0, flat.size, chunk):
        bits = flat[s:s + chunk].astype(np.uint64)
        idx = np.arange(s + 1, s + 1 + bits.size, dtype=np.uint64)
        total += int((bits * idx).sum(dtype=np.uint64))  # uint64 arithmetic wraps mod 2^64
    return total % (1 << 64)


def parse_dump(stdout: str):
    config, tensors, aligned = {}, {}, None
    for line in stdout.splitlines():
        kind, *rest = line.split()
        if kind == "config":
            config[rest[0]] = rest[1]
        elif kind == "tensor":
            name, numel, checksum, *tail = rest
            alias = bool(tail) and tail[-1] == "alias"
            values = tail[:-1] if alias else tail
            tensors[name] = (int(numel), int(checksum), [np.float32(float(v)) for v in values], alias)
        elif kind == "aligned":
            aligned = rest[0] == "1"
    return config, tensors, aligned


def check_cpp_matches_file(path: Path):
    """Load path with the C++ loader and check everything it reports against numpy."""
    m = llmbin.read(path)
    r = run_cpp(path)
    assert r.returncode == 0, r.stderr
    config, tensors, aligned = parse_dump(r.stdout)
    assert aligned, "C++ data buffer is not 4096-byte aligned"

    for f in fields(m.config):
        expected = getattr(m.config, f.name)
        if isinstance(expected, float):
            assert np.float32(float(config[f.name])) == np.float32(expected), f.name
        else:
            assert int(config[f.name]) == expected, f.name

    tied = bool(m.config.tied_embeddings)
    names = [n for n, _ in llmbin.expected_tensors(m.config)] + (["lm_head.weight"] if tied else [])
    assert list(tensors) == names  # every typed-struct field, in file order

    for name, (numel, checksum, values, alias) in tensors.items():
        source = "model.embed_tokens.weight" if (tied and name == "lm_head.weight") else name
        assert alias == (source != name), name
        arr = m.array(source)
        assert numel == arr.size, name
        assert checksum == numpy_checksum(arr), name
        assert values == list(np.asarray(arr).reshape(-1)[:4]), name
        del arr


def test_checksum_is_position_sensitive():
    a = np.arange(1, 9, dtype=np.float32)
    b = a.copy()
    b[[2, 5]] = b[[5, 2]]
    assert numpy_checksum(a) != numpy_checksum(b)


# ---------------------------------------------------------------- C++ loader reads correctly

@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("rope_scaling", [None, LLAMA3_SCALING])
def test_cpp_loader_matches_file_synthetic(tmp_path, tied, rope_scaling):
    out = tmp_path / "model.bin"
    convert.convert(make_checkpoint(tmp_path / "hf", tie_word_embeddings=tied, rope_scaling=rope_scaling),
                    out, log=None)
    check_cpp_matches_file(out)


@pytest.mark.parametrize("repo", list(REAL_MODELS))
def test_cpp_loader_matches_file_real_model(converted_model, repo):
    _, out = converted_model(repo)
    check_cpp_matches_file(out)


# ---------------------------------------------------------------- both readers reject bad files

def _set_u32(pos, value):
    return lambda p: corrupt(p, pos, struct.pack("<I", value))


def _set_i32(pos, value):
    return lambda p: corrupt(p, pos, struct.pack("<i", value))


def _set_tensor_field(tensor, field, fmt, value):
    return lambda p: corrupt(p, field_pos(p.read_bytes(), tensor, field), struct.pack(fmt, value))


def _truncate(p: Path):
    p.write_bytes(p.read_bytes()[:-4])


CORRUPTIONS = {
    "bad_magic": (lambda p: corrupt(p, 0, b"GGUF"), "bad magic"),
    "unknown_version": (_set_u32(8, 2), "unsupported version 2"),
    "nonzero_reserved": (_set_u32(12, 7), "reserved field is 7"),
    "bad_data_offset": (lambda p: corrupt(p, 16, struct.pack("<Q", 100)), "bad data_offset 100"),
    "bad_gqa_ratio": (_set_i32(36, 3), "n_heads=2 is not a multiple of n_kv_heads=3"),
    "bad_tied_flag": (_set_i32(84, 2), "tied_embeddings must be 0 or 1"),
    "one_tensor_dropped": (_set_u32(88, 20), "missing tensor"),
    "truncated": (_truncate, "lm_head.weight: ends at"),
    "unknown_dtype": (_set_tensor_field("model.norm.weight", "dtype", "<I", 9), "unknown dtype 9"),
    "misaligned_offset": (_set_tensor_field("model.norm.weight", "offset", "<Q", 4), "not a multiple of 256"),
    "overlapping": (_set_tensor_field("model.norm.weight", "offset", "<Q", 0), "overlaps"),
    "wrong_nbytes": (_set_tensor_field("model.norm.weight", "nbytes", "<Q", 12), "nbytes=12"),
}


@pytest.fixture
def good_file(tmp_path) -> Path:
    out = tmp_path / "model.bin"
    convert.convert(make_checkpoint(tmp_path / "hf"), out, log=None)  # untied, 21 tensors
    return out


@pytest.mark.parametrize("reader", ["python", "cpp"])
@pytest.mark.parametrize("case", list(CORRUPTIONS))
def test_readers_reject_corrupt_file(good_file, reader, case):
    mutate, match = CORRUPTIONS[case]
    mutate(good_file)
    if reader == "python":
        with pytest.raises(llmbin.FormatError, match=match):
            llmbin.read(good_file)
    else:
        r = run_cpp(good_file)
        assert r.returncode == 1, r.stdout
        assert re.search(match, r.stderr), r.stderr


def test_cpp_weights_requires_f32(good_file):
    # A valid file whose final norm is f16: both readers accept the file, but the
    # Phase 1 typed accessor must refuse it rather than misread 2-byte values as floats.
    raw = good_file.read_bytes()
    corrupt(good_file, field_pos(raw, "model.norm.weight", "dtype"), struct.pack("<I", llmbin.DTYPE_F16))
    corrupt(good_file, field_pos(raw, "model.norm.weight", "nbytes"), struct.pack("<Q", 8 * 2))
    assert llmbin.read(good_file).tensors["model.norm.weight"].dtype == llmbin.DTYPE_F16
    r = run_cpp(good_file)
    assert r.returncode == 1
    assert "model.norm.weight: dtype f16; weights() needs f32" in r.stderr
