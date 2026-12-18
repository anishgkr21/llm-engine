"""Tests for tools/convert.py (DESIGN.md D6, D9).

Reference values come from the official safetensors library + torch, never from our own
safetensors parser, so the converter is checked against an independent implementation.
Reader validation (llmbin.py and the C++ loader) is tested in test_loader.py.
"""

from __future__ import annotations

import json
import math
import os
import struct

import numpy as np
import pytest
import torch

import convert
import llmbin
from helpers import (LLAMA3_SCALING, REAL_MODELS, TINY_HF_CONFIG, assert_bitwise_equal,
                     make_checkpoint, raw_rope_and_tied_fields, reference_tensors)

# ---------------------------------------------------------------- dtype conversion

def test_bf16_to_f32_is_exact_including_special_values():
    t = torch.tensor([0.0, -0.0, 1.0, -2.5, 3.3e38, 1e-40, 1.2e-38,
                      float("inf"), float("-inf"), float("nan")], dtype=torch.bfloat16)
    raw = t.view(torch.int16).numpy().tobytes()
    assert_bitwise_equal(convert.to_f32(raw, "BF16"), t.to(torch.float32).numpy(), "bf16")


def f16_reference_bits(h: int) -> int:
    """f32 bits of the f16 pattern h, by value: (-1)^s * (m/1024 + implicit 1) * 2^(e-15),
    computed exactly in Python's double and packed as f32 (exact: every f16 value fits).
    Inf and NaN: all-ones exponent with the payload kept, as the converter documents."""
    sign, exp, man = h >> 15, (h >> 10) & 0x1F, h & 0x3FF
    if exp == 31:
        return (sign << 31) | 0x7F800000 | (man << 13)
    value = math.ldexp(man / 1024 + (1 if exp else 0), max(exp, 1) - 15)
    return struct.unpack("<I", struct.pack("<f", -value if sign else value))[0]


def test_f16_to_f32_is_exact_for_every_bit_pattern():
    """All 65,536 f16 patterns against an independent by-value reference. Neither side uses
    numpy's or torch's half conversion: on Kaggle's Linux (2026-12-18) torch's f16 -> f32 and
    numpy's disagreed on the bits of a NaN, so the old test depended on the CPU."""
    h = np.arange(1 << 16, dtype=np.uint32)
    ours = convert.to_f32(h.astype("<u2").tobytes(), "F16").view("<u4")
    want = np.array([f16_reference_bits(int(x)) for x in h], dtype="<u4")
    bad = np.flatnonzero(ours != want)
    assert bad.size == 0, [f"{h[i]:#06x}: {ours[i]:#010x} != {want[i]:#010x}" for i in bad[:5]]
    # Cross-check where every correct conversion agrees, i.e. everything but NaN: numpy too.
    finite_or_inf = ((h >> 10) & 0x1F) != 31
    finite_or_inf |= (h & 0x3FF) == 0
    lib = h.astype("<u2").view("<f2").astype("<f4").view("<u4")
    assert np.array_equal(ours[finite_or_inf], lib[finite_or_inf])
    assert finite_or_inf.sum() == 65536 - 2 * 1023  # every pattern except the 2046 NaNs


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


def test_config_reads_transformers5_saved_config(tmp_path):
    """A config.json written by transformers 5's save_pretrained: it omits top-level
    rope_theta / rope_scaling and keeps them only inside rope_parameters."""
    from transformers import LlamaConfig
    LlamaConfig(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                intermediate_size=128, num_hidden_layers=1, vocab_size=10, max_position_embeddings=131072,
                rope_parameters={**LLAMA3_SCALING, "rope_theta": 500000.0}).save_pretrained(tmp_path)
    hf = json.loads((tmp_path / "config.json").read_text())
    assert "rope_theta" not in hf and "rope_scaling" not in hf  # only the nested form
    cfg = convert.config_from_hf(hf)
    assert cfg.rope_theta == 500000.0 and cfg.rope_scaling_type == llmbin.ROPE_SCALING_LLAMA3
    assert (cfg.rope_factor, cfg.rope_orig_max_pos) == (32.0, 8192)


# ---------------------------------------------------------------- real checkpoints

@pytest.mark.parametrize("repo", list(REAL_MODELS))
def test_roundtrip_real_model(converted_model, repo):
    src, out = converted_model(repo)
    m = llmbin.read(out)
    expected = REAL_MODELS[repo]
    assert len(m.tensors) == expected["n_tensors"]
    assert sum(t.numel for t in m.tensors.values()) == expected["params"]
    assert m.config == convert.config_from_hf(json.loads((src / "config.json").read_text()))
    # Read straight from the documented byte offsets, not through llmbin.
    assert raw_rope_and_tied_fields(out) == expected["header"]
    assert ("lm_head.weight" in m.tensors) == (not m.config.tied_embeddings)

    seen = set()
    for name, ref in reference_tensors(src):
        if name not in m.tensors:
            # Only allowed case: a tied checkpoint that also stores lm_head. The converter
            # dropped it after checking it equals the embedding; check that too.
            assert name == "lm_head.weight" and m.config.tied_embeddings
            name = "model.embed_tokens.weight"
        arr = m.array(name)
        assert_bitwise_equal(arr, ref, name)
        del arr
        seen.add(name)
    assert seen == set(m.tensors)


@pytest.mark.parametrize("repo", list(REAL_MODELS))
def test_real_model_snapshot_is_the_pinned_revision(repo):
    """Tests read each checkpoint at the revision every result was measured on (D1)."""
    from helpers import hf_snapshot
    try:
        snap = hf_snapshot(repo)
    except Exception:
        pytest.skip(f"{repo} at its pinned revision is not in the local Hugging Face cache")
    assert snap.name == REAL_MODELS[repo]["revision"]
