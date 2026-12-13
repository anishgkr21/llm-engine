"""Tests for tools/convert.py and tools/llmbin.py (DESIGN.md D6, D9).

Reference values come from the official safetensors library + torch, never from our own
safetensors parser, so the converter is checked against an independent implementation.
"""

from __future__ import annotations

import gc
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import convert
import llmbin

# ---------------------------------------------------------------- helpers

TINY_HF_CONFIG = dict(
    model_type="llama", hidden_act="silu",
    hidden_size=8, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
    intermediate_size=16, vocab_size=10, max_position_embeddings=64,
    rms_norm_eps=1e-5, rope_theta=10000.0, rope_scaling=None, tie_word_embeddings=False,
)
LLAMA3_SCALING = dict(rope_type="llama3", factor=32.0, low_freq_factor=1.0,
                      high_freq_factor=4.0, original_max_position_embeddings=8192)


def make_checkpoint(d: Path, *, shards=1, dtype=torch.bfloat16, edit_tensors=None, **config_overrides) -> Path:
    """Write a tiny random Llama checkpoint (config.json + safetensors shards) into d."""
    hf = {**TINY_HF_CONFIG, **config_overrides}
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(hf))
    gen = torch.Generator().manual_seed(0)
    tensors = {name: torch.randn(shape, generator=gen).to(dtype)
               for name, shape in llmbin.expected_tensors(convert.config_from_hf(hf))}
    if edit_tensors:
        edit_tensors(tensors)
    names = list(tensors)
    for s in range(shards):
        part = {n: tensors[n] for n in names[s::shards]}
        save_file(part, str(d / f"model-{s:05d}-of-{shards:05d}.safetensors"))
    return d


def reference_tensors(model_dir: Path):
    """Yield (name, f32 numpy array) using the official safetensors library."""
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            for name in f.keys():
                yield name, f.get_tensor(name).to(torch.float32).numpy()


def assert_bitwise_equal(actual: np.ndarray, expected: np.ndarray, name: str):
    assert actual.shape == expected.shape, name
    # Compare bit patterns, so -0.0 vs 0.0 and NaN payloads count as differences.
    assert np.array_equal(np.asarray(actual).view("<u4"), expected.astype("<f4").view("<u4")), name


def field_pos(buf: bytes, tensor_name: str, field: str) -> int:
    """Byte position of a tensor table entry's 'offset' or 'nbytes' field."""
    name = tensor_name.encode()
    start = buf.index(struct.pack("<H", len(name)) + name) + 2 + len(name)
    (ndim,) = struct.unpack_from("<I", buf, start + 4)
    pos = start + 8 + 8 * ndim
    return pos if field == "offset" else pos + 8


# ---------------------------------------------------------------- dtype conversion

def test_bf16_to_f32_is_exact_including_special_values():
    t = torch.tensor([0.0, -0.0, 1.0, -2.5, 3.3e38, 1e-40, 1.2e-38,
                      float("inf"), float("-inf"), float("nan")], dtype=torch.bfloat16)
    raw = t.view(torch.int16).numpy().tobytes()
    assert_bitwise_equal(convert.to_f32(raw, "BF16"), t.to(torch.float32).numpy(), "bf16")


def test_f16_to_f32_is_exact():
    t = torch.tensor([0.0, -0.0, 1.0, 65504.0, 6e-8, float("inf"), float("nan")], dtype=torch.float16)
    raw = t.view(torch.int16).numpy().tobytes()
    assert_bitwise_equal(convert.to_f32(raw, "F16"), t.to(torch.float32).numpy(), "f16")


# ---------------------------------------------------------------- round trip

@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("shards", [1, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("rope_scaling", [None, LLAMA3_SCALING])
def test_roundtrip_synthetic(tmp_path, tied, shards, dtype, rope_scaling):
    src = make_checkpoint(tmp_path / "hf", shards=shards, dtype=dtype,
                          tie_word_embeddings=tied, rope_scaling=rope_scaling)
    out = tmp_path / "model.bin"
    convert.convert(src, out, log=None)

    m = llmbin.read(out)
    cfg = convert.config_from_hf(json.loads((src / "config.json").read_text()))
    assert m.config == cfg
    assert list(m.tensors) == [n for n, _ in llmbin.expected_tensors(cfg)]  # file order
    assert ("lm_head.weight" in m.tensors) == (not tied)

    refs = dict(reference_tensors(src))
    for name in m.tensors:
        assert_bitwise_equal(m.array(name), refs[name], name)

    last = max(m.tensors.values(), key=lambda t: t.offset)
    assert os.path.getsize(out) == m.data_offset + last.offset + last.nbytes


def test_header_matches_documented_byte_offsets(tmp_path):
    """Pin the fixed header to the byte table in DESIGN.md D6, independently of llmbin's structs."""
    src = make_checkpoint(tmp_path / "hf", rope_scaling=LLAMA3_SCALING, tie_word_embeddings=True)
    out = tmp_path / "model.bin"
    convert.convert(src, out, log=None)
    b = out.read_bytes()

    u32 = lambda off: struct.unpack_from("<I", b, off)[0]
    i32 = lambda off: struct.unpack_from("<i", b, off)[0]
    f32 = lambda off: struct.unpack_from("<f", b, off)[0]
    assert b[0:8] == b"LLMENG\0\0"
    assert u32(8) == 1 and u32(12) == 0
    data_offset = struct.unpack_from("<Q", b, 16)[0]
    assert data_offset % 4096 == 0
    assert [i32(o) for o in range(24, 56, 4)] == [8, 2, 2, 1, 4, 16, 10, 64]
    assert f32(56) == np.float32(1e-5) and f32(60) == 10000.0
    assert i32(64) == 1 and (f32(68), f32(72), f32(76)) == (32.0, 1.0, 4.0) and i32(80) == 8192
    assert i32(84) == 1
    assert u32(88) == 1 + 2 * 9 + 1  # tied: no lm_head
    # First table entry starts at byte 92 with the embedding table.
    name = b"model.embed_tokens.weight"
    assert struct.unpack_from("<H", b, 92)[0] == len(name) and b[94:94 + len(name)] == name
    # Padding between the table and the data section is zeros.
    assert set(b[data_offset - 16:data_offset]) == {0}


# ---------------------------------------------------------------- converter rejects bad input

def _expect_convert_error(tmp_path, match, **kw):
    src = make_checkpoint(tmp_path / "hf", **kw)
    with pytest.raises(convert.ConvertError, match=match):
        convert.convert(src, tmp_path / "model.bin", log=None)
    assert not (tmp_path / "model.bin").exists()


def test_rejects_missing_tensor(tmp_path):
    _expect_convert_error(tmp_path, "missing tensor model.layers.1.mlp.up_proj.weight",
                          edit_tensors=lambda t: t.pop("model.layers.1.mlp.up_proj.weight"))


def test_rejects_wrong_shape(tmp_path):
    def edit(t):
        t["model.layers.0.self_attn.k_proj.weight"] = torch.zeros(8, 8, dtype=torch.bfloat16)
    _expect_convert_error(tmp_path, "k_proj.weight: shape", edit_tensors=edit)


def test_rejects_unexpected_tensor(tmp_path):
    def edit(t):
        t["model.layers.0.self_attn.rotary_emb.inv_freq"] = torch.zeros(2)
    _expect_convert_error(tmp_path, "unexpected tensors", edit_tensors=edit)


def test_tied_checkpoint_with_identical_lm_head_copy_is_accepted(tmp_path):
    def edit(t):
        t["lm_head.weight"] = t["model.embed_tokens.weight"].clone()
    src = make_checkpoint(tmp_path / "hf", tie_word_embeddings=True, edit_tensors=edit)
    convert.convert(src, tmp_path / "model.bin", log=None)
    assert "lm_head.weight" not in llmbin.read(tmp_path / "model.bin").tensors


def test_rejects_tied_checkpoint_whose_lm_head_differs(tmp_path):
    def edit(t):
        t["lm_head.weight"] = t["model.embed_tokens.weight"] + 1
    _expect_convert_error(tmp_path, "lm_head differs", tie_word_embeddings=True, edit_tensors=edit)


@pytest.mark.parametrize("override, match", [
    (dict(model_type="mistral"), "model_type"),
    (dict(hidden_act="gelu"), "hidden_act"),
    (dict(attention_bias=True), "biases"),
    (dict(rope_scaling=dict(rope_type="yarn", factor=4.0)), "yarn"),
])
def test_config_rejects_unsupported(override, match):
    with pytest.raises(convert.ConvertError, match=match):
        convert.config_from_hf({**TINY_HF_CONFIG, **override})


def test_config_requires_rope_theta():
    hf = {k: v for k, v in TINY_HF_CONFIG.items() if k != "rope_theta"}
    with pytest.raises(convert.ConvertError, match="rope_theta"):
        convert.config_from_hf(hf)


def test_config_reads_nested_rope_parameters():
    hf = {k: v for k, v in TINY_HF_CONFIG.items() if k not in ("rope_theta", "rope_scaling")}
    hf["rope_parameters"] = {**LLAMA3_SCALING, "rope_theta": 500000.0}
    cfg = convert.config_from_hf(hf)
    assert cfg.rope_theta == 500000.0 and cfg.rope_scaling_type == llmbin.ROPE_SCALING_LLAMA3


# ---------------------------------------------------------------- reader rejects bad files

@pytest.fixture
def good_file(tmp_path) -> Path:
    out = tmp_path / "model.bin"
    convert.convert(make_checkpoint(tmp_path / "hf"), out, log=None)
    return out


def _corrupt(path: Path, pos: int, data: bytes):
    b = bytearray(path.read_bytes())
    b[pos:pos + len(data)] = data
    path.write_bytes(bytes(b))


def test_reader_rejects_bad_magic(good_file):
    _corrupt(good_file, 0, b"GGUF")
    with pytest.raises(llmbin.FormatError, match="bad magic"):
        llmbin.read(good_file)


def test_reader_rejects_unknown_version(good_file):
    _corrupt(good_file, 8, struct.pack("<I", 2))
    with pytest.raises(llmbin.FormatError, match="unsupported version 2"):
        llmbin.read(good_file)


def test_reader_rejects_truncated_file(good_file):
    b = good_file.read_bytes()
    good_file.write_bytes(b[:-4])
    with pytest.raises(llmbin.FormatError, match="lm_head.weight: ends at"):
        llmbin.read(good_file)


def test_reader_rejects_misaligned_offset(good_file):
    pos = field_pos(good_file.read_bytes(), "model.norm.weight", "offset")
    _corrupt(good_file, pos, struct.pack("<Q", 4))
    with pytest.raises(llmbin.FormatError, match="not a multiple of 256"):
        llmbin.read(good_file)


def test_reader_rejects_overlapping_tensors(good_file):
    pos = field_pos(good_file.read_bytes(), "model.norm.weight", "offset")
    _corrupt(good_file, pos, struct.pack("<Q", 0))  # aligned, but on top of embed_tokens
    with pytest.raises(llmbin.FormatError, match="overlaps"):
        llmbin.read(good_file)


def test_reader_rejects_wrong_nbytes(good_file):
    pos = field_pos(good_file.read_bytes(), "model.norm.weight", "nbytes")
    _corrupt(good_file, pos, struct.pack("<Q", 12))
    with pytest.raises(llmbin.FormatError, match="nbytes=12"):
        llmbin.read(good_file)


# ---------------------------------------------------------------- real checkpoints

# Expected values computed by hand from each model's published config (DESIGN.md D6),
# so the test also checks our arithmetic, not just self-consistency.
REAL_MODELS = {
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": dict(n_tensors=201, params=1_100_048_384),
}


@pytest.mark.parametrize("repo", list(REAL_MODELS))
def test_roundtrip_real_model(tmp_path, repo):
    from huggingface_hub import snapshot_download
    try:
        src = Path(snapshot_download(repo, allow_patterns=convert.HF_PATTERNS, local_files_only=True))
    except Exception:
        pytest.skip(f"{repo} is not in the local Hugging Face cache")

    out = tmp_path / "model.bin"
    try:
        convert.convert(src, out, log=None)
        m = llmbin.read(out)
        assert len(m.tensors) == REAL_MODELS[repo]["n_tensors"]
        assert sum(t.numel for t in m.tensors.values()) == REAL_MODELS[repo]["params"]
        assert m.config == convert.config_from_hf(json.loads((src / "config.json").read_text()))
        seen = set()
        for name, ref in reference_tensors(src):
            arr = m.array(name)
            assert_bitwise_equal(arr, ref, name)
            del arr
            seen.add(name)
        assert seen == set(m.tensors)
    finally:
        gc.collect()  # release memory maps so Windows can delete the 4+ GB file
        out.unlink(missing_ok=True)
