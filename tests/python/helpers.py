"""Shared test helpers: tiny synthetic checkpoints, the independent reference reader,
and byte-level file corruption."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import convert
import llmbin

TINY_HF_CONFIG = dict(
    model_type="llama", hidden_act="silu",
    hidden_size=8, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
    intermediate_size=16, vocab_size=10, max_position_embeddings=64,
    rms_norm_eps=1e-5, rope_theta=10000.0, rope_scaling=None, tie_word_embeddings=False,
)
LLAMA3_SCALING = dict(rope_type="llama3", factor=32.0, low_freq_factor=1.0,
                      high_freq_factor=4.0, original_max_position_embeddings=8192)

# Real checkpoints we test against. Expected values were computed by hand from each
# model's published config (DESIGN.md D6), so tests also check that arithmetic.
# "header" is the raw header fields at the byte offsets documented in D6:
# (rope_theta@60, rope_scaling_type@64, rope_factor@68, low_freq@72, high_freq@76,
#  orig_max_pos@80, tied_embeddings@84).
REAL_MODELS = {
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": dict(
        n_tensors=201, params=1_100_048_384,
        header=(10000.0, 0, 0.0, 0.0, 0.0, 0, 0)),
    "meta-llama/Llama-3.2-1B": dict(
        n_tensors=146, params=1_235_814_400,
        header=(500000.0, 1, 32.0, 1.0, 4.0, 8192, 1)),
}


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
    """Byte position of a tensor table entry's 'dtype', 'offset' or 'nbytes' field."""
    name = tensor_name.encode()
    start = buf.index(struct.pack("<H", len(name)) + name) + 2 + len(name)
    if field == "dtype":
        return start
    (ndim,) = struct.unpack_from("<I", buf, start + 4)
    pos = start + 8 + 8 * ndim
    return pos if field == "offset" else pos + 8


def corrupt(path: Path, pos: int, data: bytes):
    b = bytearray(path.read_bytes())
    b[pos:pos + len(data)] = data
    path.write_bytes(bytes(b))


def raw_rope_and_tied_fields(path: Path) -> tuple:
    with path.open("rb") as f:
        b = f.read(llmbin.HEADER_SIZE)
    return (struct.unpack_from("<f", b, 60)[0], struct.unpack_from("<i", b, 64)[0],
            *struct.unpack_from("<3f", b, 68), *struct.unpack_from("<2i", b, 80))
