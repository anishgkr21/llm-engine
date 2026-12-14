"""Tests for tools/convert.py (DESIGN.md D6, D9).

Reference values come from the official safetensors library + torch, never from our own
safetensors parser, so the converter is checked against an independent implementation.
Reader validation (llmbin.py and the C++ loader) is tested in test_loader.py.
"""

from __future__ import annotations

import json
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


# ---------------------------------------------------------------- reader rejects bad files

from helpers import corrupt, field_pos  # noqa: E402


@pytest.fixture
def good_file(tmp_path):
    out = tmp_path / "model.bin"
    convert.convert(make_checkpoint(tmp_path / "hf"), out, log=None)
    return out


def test_reader_rejects_bad_magic(good_file):
    corrupt(good_file, 0, b"GGUF")
    with pytest.raises(llmbin.FormatError, match="bad magic"):
        llmbin.read(good_file)


def test_reader_rejects_unknown_version(good_file):
    corrupt(good_file, 8, struct.pack("<I", 2))
    with pytest.raises(llmbin.FormatError, match="unsupported version 2"):
        llmbin.read(good_file)


def test_reader_rejects_truncated_file(good_file):
    good_file.write_bytes(good_file.read_bytes()[:-4])
    with pytest.raises(llmbin.FormatError, match="lm_head.weight: ends at"):
        llmbin.read(good_file)


def test_reader_rejects_misaligned_offset(good_file):
    corrupt(good_file, field_pos(good_file.read_bytes(), "model.norm.weight", "offset"), struct.pack("<Q", 4))
    with pytest.raises(llmbin.FormatError, match="not a multiple of 256"):
        llmbin.read(good_file)


def test_reader_rejects_overlapping_tensors(good_file):
    corrupt(good_file, field_pos(good_file.read_bytes(), "model.norm.weight", "offset"), struct.pack("<Q", 0))
    with pytest.raises(llmbin.FormatError, match="overlaps"):
        llmbin.read(good_file)


def test_reader_rejects_wrong_nbytes(good_file):
    corrupt(good_file, field_pos(good_file.read_bytes(), "model.norm.weight", "nbytes"), struct.pack("<Q", 12))
    with pytest.raises(llmbin.FormatError, match="nbytes=12"):
        llmbin.read(good_file)
