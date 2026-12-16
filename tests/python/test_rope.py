"""RoPE (src/kernels/cpu_ops.cpp) vs Hugging Face's LlamaRotaryEmbedding (DESIGN.md D12).

Targets:
  inv_freq: 0 ULP difference from HF's buffer.
  cos/sin, positions 0..2047: report max abs error and ULPs (differences can only come
    from the cos/sin implementation, since the fp32 angles are computed identically).
  rotation: bit-identical to HF's apply_rotary_pos_emb when given the same cos/sin;
    within the isolated tolerance (D13) with our own cos/sin.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from transformers import AutoConfig, LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb

import convert
from helpers import hf_snapshot, max_errors, ulp_diff, write_report

ISOLATED_TOL = 1e-5  # DESIGN.md D13
MAX_SEQ = 2048       # DESIGN.md D14 context cap

REAL = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]


def llama3(factor, low, high, orig, theta=500000.0):
    return dict(rope_type="llama3", rope_theta=theta, factor=factor, low_freq_factor=low,
                high_freq_factor=high, original_max_position_embeddings=orig)


# Extra configurations exercising more of the arithmetic than the two real models.
SYNTHETIC = {
    "llama3.1-8b-like (hd128, f8)": (128, llama3(8.0, 1.0, 4.0, 8192)),
    "llama3.2-3b-like (hd128, f32)": (128, llama3(32.0, 1.0, 4.0, 8192)),
    "unscaled hd128 theta1e4": (128, dict(rope_type="default", rope_theta=10000.0)),
    "odd llama3 (hd96, f16, low2, high8, 4096, theta1e6)": (96, llama3(16.0, 2.0, 8.0, 4096, theta=1e6)),
}


def hf_config(name: str):
    if name in REAL:
        return AutoConfig.from_pretrained(hf_snapshot(name))
    head_dim, rope = SYNTHETIC[name]
    return LlamaConfig(hidden_size=32 * head_dim, num_attention_heads=32, head_dim=head_dim,
                       max_position_embeddings=131072, rope_parameters=rope)


def our_config(hf_cfg):
    """The values the converter writes into model.bin, f32-rounded as stored."""
    return convert.config_from_hf(hf_cfg.to_dict())


def hf_rotary(hf_cfg) -> LlamaRotaryEmbedding:
    return LlamaRotaryEmbedding(hf_cfg)


ALL = REAL + list(SYNTHETIC)


def _skip_if_missing(name):
    if name in REAL:
        try:
            hf_snapshot(name)
        except Exception:
            pytest.skip(f"{name} is not in the local Hugging Face cache")


# ---------------------------------------------------------------- inv_freq: 0 ULP

def test_inv_freq_is_bit_identical_to_hf(ops):
    rows, bad = [], []
    for name in ALL:
        if name in REAL:
            try:
                hf_snapshot(name)
            except Exception:
                continue
        hf_cfg = hf_config(name)
        rot = hf_rotary(hf_cfg)
        assert rot.attention_scaling == 1.0  # cos/sin are not rescaled for these RoPE types
        hf = rot.inv_freq.numpy()
        ours = ops.rope_inv_freq_for(our_config(hf_cfg))
        ulp = ulp_diff(ours, hf)
        rows.append(f"{name:52} {hf.size:6d} {int((ulp > 0).sum()):10d} {int(ulp.max()):8d}")
        if ulp.max() > 0:
            bad.append((name, np.nonzero(ulp)[0].tolist()))
    write_report("rope_inv_freq_vs_hf", f"{'config':52} {'n_freq':>6} {'mismatch':>10} {'max_ulp':>8}", rows)
    assert not bad, bad


# ---------------------------------------------------------------- cos/sin over the whole context

def test_cos_sin_match_hf_for_all_positions(ops):
    rows, worst = [], 0.0
    for name in REAL + ["llama3.1-8b-like (hd128, f8)"]:
        if name in REAL:
            try:
                hf_snapshot(name)
            except Exception:
                continue
        hf_cfg = hf_config(name)
        rot = hf_rotary(hf_cfg)
        head_dim = 2 * rot.inv_freq.numel()
        pos = torch.arange(MAX_SEQ)[None]
        with torch.no_grad():
            hf_cos, hf_sin = (t[0].numpy() for t in rot(torch.zeros(1, MAX_SEQ, head_dim), pos))
        cos, sin = ops.rope_cos_sin(ops.rope_inv_freq_for(our_config(hf_cfg)), 0, MAX_SEQ)
        for what, a, b in (("cos", cos, hf_cos), ("sin", sin, hf_sin)):
            err = float(np.abs(a.astype(np.float64) - b).max())
            u = ulp_diff(a, b)
            rows.append(f"{name:32} {what:4} {err:11.3e} {int(u.max()):8d} {100 * (u > 0).mean():9.3f}%")
            worst = max(worst, err)
    write_report("rope_cos_sin_vs_hf_pos0-2047",
                 f"{'config':32} {'':4} {'max_abs_err':>11} {'max_ulp':>8} {'differ':>10}", rows)
    # Identical fp32 angles, so only cos/sin's last bit can differ: |cos|, |sin| <= 1 and
    # one ULP below 1 is 2^-24, so 2^-23 allows a 1-ULP disagreement at any magnitude.
    assert worst <= 2.0 ** -23, worst


def test_cos_sin_with_start_pos_equals_rows_of_full_table(ops):
    inv = ops.rope_inv_freq(64, 500000.0, 1, 32.0, 1.0, 4.0, 8192)
    full_cos, full_sin = ops.rope_cos_sin(inv, 0, MAX_SEQ)
    cos, sin = ops.rope_cos_sin(inv, 1000, 48)  # a decode-style call at an offset
    assert np.array_equal(cos.view(np.uint32), full_cos[1000:1048].view(np.uint32))
    assert np.array_equal(sin.view(np.uint32), full_sin[1000:1048].view(np.uint32))


# ---------------------------------------------------------------- applying the rotation

def to_hf_layout(x, T, n_heads, head_dim):
    return torch.from_numpy(x).view(1, T, n_heads, head_dim).transpose(1, 2)


def from_hf_layout(t, T, n_heads, head_dim):
    return t.transpose(1, 2).reshape(T, n_heads * head_dim).numpy()


@pytest.mark.parametrize("positions", [(0, 5), (2043, 5)], ids=["pos0-4", "pos2043-2047"])
def test_rotation_bit_identical_to_hf_given_same_cos_sin(ops, positions):
    start, T = positions
    n_heads, n_kv, head_dim = 32, 8, 64
    rng = np.random.default_rng(6)
    q = rng.standard_normal((T, n_heads * head_dim)).astype(np.float32)
    k = rng.standard_normal((T, n_kv * head_dim)).astype(np.float32)
    rot = LlamaRotaryEmbedding(LlamaConfig(hidden_size=2048, num_attention_heads=32, head_dim=64,
                                           max_position_embeddings=131072,
                                           rope_parameters=llama3(32.0, 1.0, 4.0, 8192)))
    with torch.no_grad():
        cos, sin = rot(torch.zeros(1, T, head_dim), torch.arange(start, start + T)[None])
        hf_q, hf_k = apply_rotary_pos_emb(to_hf_layout(q, T, n_heads, head_dim),
                                          to_hf_layout(k, T, n_kv, head_dim), cos, sin)
    c, s = cos[0].numpy(), sin[0].numpy()
    ours_q, ours_k = ops.rope_apply(q, n_heads, c, s), ops.rope_apply(k, n_kv, c, s)
    assert np.array_equal(ours_q.view(np.uint32), from_hf_layout(hf_q, T, n_heads, head_dim).view(np.uint32))
    assert np.array_equal(ours_k.view(np.uint32), from_hf_layout(hf_k, T, n_kv, head_dim).view(np.uint32))


def test_interleaved_pairing_would_be_caught(ops):
    """Guard on the test itself: rotating pairs (2i, 2i+1), the other common RoPE
    convention, gives clearly different output from HF's (i, i + head_dim/2)."""
    head_dim, T = 8, 3
    rng = np.random.default_rng(7)
    x = rng.standard_normal((T, head_dim)).astype(np.float32)
    inv = ops.rope_inv_freq(head_dim, 10000.0)
    cos, sin = ops.rope_cos_sin(inv, 1, T)
    ours = ops.rope_apply(x, 1, cos, sin)
    inter = x.copy()
    for i in range(head_dim // 2):
        c, s = cos[:, i], sin[:, i]
        a, b = x[:, 2 * i], x[:, 2 * i + 1]
        inter[:, 2 * i], inter[:, 2 * i + 1] = a * c - b * s, b * c + a * s
    assert np.abs(ours - inter).max() > 0.1


@pytest.mark.parametrize("repo", REAL, ids=[r.split("/")[1] for r in REAL])
def test_rope_on_real_activations(ops, hf_reference, repo):
    """Every layer's q and k from HF: with HF's cos/sin ours is bit-identical; with our own
    cos/sin (the real engine path) the error stays within the isolated tolerance."""
    ref = hf_reference(repo, "paragraph")
    hf_cfg = AutoConfig.from_pretrained(hf_snapshot(repo))
    cfg = our_config(hf_cfg)
    T = len(ref.token_ids)

    inv = ops.rope_inv_freq_for(cfg)
    assert np.array_equal(inv.view(np.uint32), ref["inv_freq"].view(np.uint32)), "inv_freq vs the dumped model"
    cos, sin = ops.rope_cos_sin(inv, 0, T)
    hf_cos, hf_sin = ref["rope_cos"], ref["rope_sin"]

    rows, failures = [], []
    for what, a, b in (("rope_cos", cos, hf_cos), ("rope_sin", sin, hf_sin)):
        err, scale, rel = max_errors(a, b)
        rows.append(f"{what:16} {err:11.3e} {scale:11.3e} {rel:11.3e} {'-':>10}")
    for i in range(ref.n_layers):
        for x_name, n_heads in (("q", cfg.n_heads), ("k", cfg.n_kv_heads)):
            L = f"layer{i:02d}."
            x, want = ref[L + x_name], ref[L + x_name + "_rope"]
            exact = ops.rope_apply(x, n_heads, hf_cos, hf_sin)
            bit_identical = np.array_equal(exact.view(np.uint32), want.view(np.uint32))
            err, scale, rel = max_errors(ops.rope_apply(x, n_heads, cos, sin), want)
            ok = bit_identical and rel <= ISOLATED_TOL
            rows.append(f"{L + x_name + '_rope':16} {err:11.3e} {scale:11.3e} {rel:11.3e} "
                        f"{'yes' if bit_identical else 'NO':>10}  {'ok' if ok else 'FAIL'}")
            if not ok:
                failures.append((L + x_name, bit_identical, rel))
    write_report(f"rope_real_{repo.split('/')[1]}_paragraph_T{T}",
                 f"{'checkpoint':16} {'max_abs_err':>11} {'max_abs_ref':>11} {'err/ref':>11} "
                 f"{'bits_eq*':>10}   (*with HF's cos/sin)", rows)
    assert not failures, failures[:5]


# ---------------------------------------------------------------- errors

def test_rope_errors_reach_python(ops):
    import cops
    with pytest.raises(cops.OpError, match="head_dim must be positive and even"):
        ops.rope_inv_freq(63, 10000.0)
    with pytest.raises(cops.OpError, match="unknown scaling_type 5"):
        ops.rope_inv_freq(64, 10000.0, 5)
