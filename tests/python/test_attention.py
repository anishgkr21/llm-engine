"""Grouped-query attention and the KV cache (DESIGN.md D14) vs Hugging Face.

Reference: transformers' eager_attention_forward (repeat_kv, fp32 matmuls, an additive
causal mask, fp32 softmax), the code the reference dumper runs (D13).

Targets:
  random q/k/v: err / max|ref| <= 1e-5 vs HF (isolated tolerance, D13), and <= 1e-6 vs an
    exact float64 computation (ours accumulates in double, so only the final rounding is left).
  real activations: every layer of both models, ours from HF's q_rope and HF's own cache
    contents vs HF's attention output, within 1e-5.
  decode equivalence: rows computed with start_pos > 0 are bit-identical to the same rows
    of a full prefill.
  KV cache: rows written through the C API read back bit-identical to HF's cache.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers.models.llama.modeling_llama import eager_attention_forward

import cops
from helpers import max_errors, write_report

ISOLATED_TOL = 1e-5  # DESIGN.md D13
EXACT_TOL = 1e-6
REAL = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]


class _FakeAttention(torch.nn.Module):
    """The two attributes eager_attention_forward reads from LlamaAttention."""

    def __init__(self, groups: int):
        super().__init__()
        self.num_key_value_groups = groups
        self.training = False


def hf_attention(q, k, v, start_pos, n_heads, n_kv):
    """HF eager attention for query rows start_pos..start_pos+T-1 over keys 0..start_pos+T-1.
    q [T, n_heads*hd]; k, v [>= start_pos+T, n_kv*hd]. Returns [T, n_heads*hd]."""
    T = q.shape[0]
    hd = q.shape[1] // n_heads
    S = start_pos + T
    qt = torch.from_numpy(np.ascontiguousarray(q)).view(1, T, n_heads, hd).transpose(1, 2)
    kt = torch.from_numpy(np.ascontiguousarray(k[:S])).view(1, S, n_kv, hd).transpose(1, 2)
    vt = torch.from_numpy(np.ascontiguousarray(v[:S])).view(1, S, n_kv, hd).transpose(1, 2)
    # Query row t sits at position start_pos + t and may see keys 0..start_pos + t.
    rows = torch.arange(start_pos, S)[:, None]
    cols = torch.arange(S)[None, :]
    mask = torch.zeros(T, S).masked_fill(cols > rows, torch.finfo(torch.float32).min)[None, None]
    with torch.no_grad():
        out, _ = eager_attention_forward(_FakeAttention(n_heads // n_kv), qt, kt, vt, mask, hd ** -0.5)
    return out.reshape(T, n_heads * hd).numpy()


def exact_attention(q, k, v, start_pos, n_heads, n_kv):
    """Float64 attention with the same head mapping (query head h -> KV head h // group)."""
    T = q.shape[0]
    hd = q.shape[1] // n_heads
    group = n_heads // n_kv
    q64 = q.astype(np.float64).reshape(T, n_heads, hd)
    k64 = k.astype(np.float64).reshape(-1, n_kv, hd)
    v64 = v.astype(np.float64).reshape(-1, n_kv, hd)
    out = np.empty((T, n_heads, hd))
    for t in range(T):
        n = start_pos + t + 1
        for h in range(n_heads):
            s = k64[:n, h // group] @ q64[t, h] / np.sqrt(hd)
            p = np.exp(s - s.max())
            out[t, h] = p @ v64[:n, h // group] / p.sum()
    return out.reshape(T, n_heads * hd)


def random_qkv(seed, T, start_pos, n_heads, n_kv, hd, scale=1.0):
    rng = np.random.default_rng(seed)
    q = (scale * rng.standard_normal((T, n_heads * hd))).astype(np.float32)
    k = (scale * rng.standard_normal((start_pos + T, n_kv * hd))).astype(np.float32)
    v = rng.standard_normal((start_pos + T, n_kv * hd)).astype(np.float32)
    return q, k, v


# (T, start_pos, n_heads, n_kv, head_dim)
CASES = {
    "prefill T7 32/8/64": (7, 0, 32, 8, 64),
    "decode pos50 32/8/64": (1, 50, 32, 8, 64),
    "chunk pos20 T5 32/8/64": (5, 20, 32, 8, 64),
    "MHA 8/8/32": (9, 3, 8, 8, 32),
    "MQA 8/1/32": (9, 3, 8, 1, 32),
    "tinyllama 32/4/64": (6, 10, 32, 4, 64),
    "long pos2000 T48 32/8/64": (48, 2000, 32, 8, 64),
    "peaky scores x4 32/8/64": (16, 0, 32, 8, 64),
}


def test_attention_matches_hf_on_random_inputs(ops):
    rows, failures = [], []
    for i, (name, (T, start, nh, nkv, hd)) in enumerate(CASES.items()):
        q, k, v = random_qkv(i, T, start, nh, nkv, hd, scale=4.0 if "peaky" in name else 1.0)
        ours = ops.attention(q, k, v, start, nh, nkv)
        hf = hf_attention(q, k, v, start, nh, nkv)
        exact = exact_attention(q, k, v, start, nh, nkv)
        err, scale, rel = max_errors(ours, hf)
        _, _, rel_exact = max_errors(ours, exact)
        _, _, hf_exact = max_errors(hf, exact)
        ok = rel <= ISOLATED_TOL and rel_exact <= EXACT_TOL
        rows.append(f"{name:28} {err:11.3e} {rel:11.3e} {rel_exact:11.3e} {hf_exact:11.3e}  {'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append((name, rel, rel_exact))
    write_report("attention_random_vs_hf",
                 f"{'case':28} {'max_abs_err':>11} {'err/ref':>11} {'ours-exact':>11} {'hf-exact':>11}", rows)
    assert not failures, failures


def test_future_positions_are_never_read(ops):
    """Causality: rows past start_pos+T (not yet written) are NaN; the output must not change."""
    T, start, nh, nkv, hd = 4, 6, 8, 2, 16
    q, k, v = random_qkv(1, T, start, nh, nkv, hd)
    want = ops.attention(q, k, v, start, nh, nkv)
    pad = np.full((5, nkv * hd), np.nan, dtype=np.float32)
    got = ops.attention(q, np.vstack([k, pad]), np.vstack([v, pad]), start, nh, nkv)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
    # And within the visible window, each row only sees its own past: poisoning key
    # start+T-1 (the last one) must leave every row except the last unchanged.
    k2, v2 = k.copy(), v.copy()
    k2[-1], v2[-1] = np.nan, np.nan
    got2 = ops.attention(q, k2, v2, start, nh, nkv)
    assert np.array_equal(got2[:-1].view(np.uint32), want[:-1].view(np.uint32))
    assert np.isnan(got2[-1]).all()


def test_wrong_head_mapping_would_be_caught(ops):
    """Guard on the test itself: mapping query head h to KV head h % n_kv (interleaved)
    instead of h // group gives clearly different output, so the HF comparison would fail."""
    T, start, nh, nkv, hd = 3, 2, 8, 2, 16
    q, k, v = random_qkv(2, T, start, nh, nkv, hd)
    ours = ops.attention(q, k, v, start, nh, nkv)
    # Interleaved mapping == our mapping applied to a reordered set of query heads.
    order = [(h % nkv) * (nh // nkv) + h // nkv for h in range(nh)]
    q_perm = q.reshape(T, nh, hd)[:, order].reshape(T, nh * hd)
    wrong = ops.attention(q_perm, k, v, start, nh, nkv).reshape(T, nh, hd)
    wrong = wrong[:, np.argsort(order)].reshape(T, nh * hd)
    assert np.abs(wrong - hf_attention(q, k, v, start, nh, nkv)).max() > 0.05
    assert max_errors(ours, hf_attention(q, k, v, start, nh, nkv))[2] <= ISOLATED_TOL


def test_attention_is_bit_identical_across_thread_counts(ops):
    q, k, v = random_qkv(3, 13, 30, 32, 8, 64)
    default = ops.max_threads()
    try:
        results = {}
        for n in sorted({1, 2, 3, default}):
            ops.set_num_threads(n)
            results[n] = ops.attention(q, k, v, 30, 32, 8)
    finally:
        ops.set_num_threads(default)
    first = results[1].view(np.uint32)
    for n, y in results.items():
        assert np.array_equal(y.view(np.uint32), first), f"{n} threads differ from 1 thread"


def test_attention_errors_reach_python(ops):
    q = np.zeros((1, 6 * 8), dtype=np.float32)
    kv = np.zeros((1, 4 * 8), dtype=np.float32)
    with pytest.raises(cops.OpError, match="n_heads"):
        ops.attention(q, kv, kv, 0, 6, 4)


# ---------------------------------------------------------------- real activations

def _shape(repo):
    return {"meta-llama/Llama-3.2-1B": (32, 8, 64), "TinyLlama/TinyLlama-1.1B-Chat-v1.0": (32, 4, 64)}[repo]


@pytest.mark.parametrize("repo", REAL, ids=[r.split("/")[1] for r in REAL])
def test_attention_on_real_activations(ops, hf_reference, repo):
    """Each layer: HF's post-RoPE q and HF's cache contents in, HF's attention output (the
    input of o_proj) out. Also: the last 3 rows recomputed decode-style are bit-identical."""
    ref = hf_reference(repo, "paragraph")
    nh, nkv, hd = _shape(repo)
    T = len(ref.token_ids)
    rows, failures = [], []
    for i in range(ref.n_layers):
        L = f"layer{i:02d}."
        q, k, v, want = ref[L + "q_rope"], ref[L + "k_cache"], ref[L + "v_cache"], ref[L + "attn_out"]
        assert k.shape == (T, nkv, hd) and want.shape == (T, nh * hd)
        # HF's cache must hold exactly the post-RoPE K it computed (the dumper's own check).
        assert np.array_equal(k.reshape(T, -1).view(np.uint32), ref[L + "k_rope"].view(np.uint32))
        assert np.array_equal(v.reshape(T, -1).view(np.uint32), ref[L + "v"].view(np.uint32))
        ours = ops.attention(q, k, v, 0, nh, nkv)
        err, scale, rel = max_errors(ours, want)
        tail = ops.attention(q[T - 3:], k, v, T - 3, nh, nkv)
        same = np.array_equal(tail.view(np.uint32), ours[T - 3:].view(np.uint32))
        ok = rel <= ISOLATED_TOL and same
        rows.append(f"{L + 'attn_out':16} {err:11.3e} {scale:11.3e} {rel:11.3e} {'yes' if same else 'NO':>10}  "
                    f"{'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append((i, rel, same))
    write_report(f"attention_real_{repo.split('/')[1]}_paragraph_T{T}",
                 f"{'checkpoint':16} {'max_abs_err':>11} {'max_abs_ref':>11} {'err/ref':>11} {'decode_eq*':>10}"
                 f"   (*last 3 rows from start_pos=T-3, bitwise)", rows)
    assert not failures, failures[:5]


# ---------------------------------------------------------------- KV cache through the C API

def test_kv_cache_size_for_llama(ops):
    with ops.kv_cache(16, 2048, 8, 64) as c:
        # 2 (K and V) * 16 layers * 2048 positions * 8 heads * 64 dims * 4 bytes = 128 MiB.
        assert c.bytes == 2 * 16 * 2048 * 8 * 64 * 4 == 134_217_728
        assert c.length == 0


@pytest.mark.parametrize("repo", REAL, ids=[r.split("/")[1] for r in REAL])
def test_kv_cache_holds_exactly_what_hf_cached(ops, hf_reference, repo):
    """Prefill T-3 positions for every layer, then 3 single-token steps, the order the engine
    will use. The cache must read back bit-identical to HF's own cache, and attention over
    what we read back must reproduce HF's attention output."""
    ref = hf_reference(repo, "paragraph")
    nh, nkv, hd = _shape(repo)
    T = len(ref.token_ids)
    layers = range(ref.n_layers)
    k_ref = {i: ref[f"layer{i:02d}.k_rope"] for i in layers}
    v_ref = {i: ref[f"layer{i:02d}.v"] for i in layers}
    with ops.kv_cache(ref.n_layers, 2048, nkv, hd) as c:
        P = T - 3
        for i in layers:
            c.write(i, 0, k_ref[i][:P], v_ref[i][:P])
        c.advance(P)
        for pos in range(P, T):
            for i in layers:
                c.write(i, pos, k_ref[i][pos:pos + 1], v_ref[i][pos:pos + 1])
            c.advance(1)
        assert c.length == T
        for i in layers:
            L = f"layer{i:02d}."
            k, v = c.read(i, 0, T)
            assert np.array_equal(k.view(np.uint32), ref[L + "k_cache"].reshape(T, -1).view(np.uint32)), L
            assert np.array_equal(v.view(np.uint32), ref[L + "v_cache"].reshape(T, -1).view(np.uint32)), L
            out = ops.attention(ref[L + "q_rope"], k, v, 0, nh, nkv)
            assert max_errors(out, ref[L + "attn_out"])[2] <= ISOLATED_TOL, L


def test_kv_cache_errors_reach_python(ops):
    kv = np.zeros((4, 2 * 8), dtype=np.float32)
    with ops.kv_cache(2, 6, 2, 8) as c:
        with pytest.raises(cops.OpError, match=r"write at start_pos 1 but cache length is 0"):
            c.write(0, 1, kv[:1], kv[:1])
        c.write(0, 0, kv, kv)
        c.write(1, 0, kv, kv)
        c.advance(4)
        with pytest.raises(cops.OpError, match=r"exceed max_seq 6"):
            c.write(0, 4, kv[:3], kv[:3])
        with pytest.raises(cops.OpError, match=r"read of positions 2\.\.4 past length 4"):
            c.read(0, 2, 3)
        with pytest.raises(cops.OpError, match="layer"):
            c.write(2, 4, kv[:1], kv[:1])
    assert ops.lib.llm_kv_cache_length(None) == -1


def test_kv_cache_rows_are_independent_per_layer(ops):
    """Writing layer 1 must not touch layer 0 (offsets include the layer stride)."""
    rng = np.random.default_rng(4)
    a = rng.standard_normal((3, 16)).astype(np.float32)
    b = rng.standard_normal((3, 16)).astype(np.float32)
    with ops.kv_cache(2, 8, 2, 8) as c:
        c.write(0, 0, a, -a)
        c.write(1, 0, b, -b)
        c.advance(3)
        k0, v0 = c.read(0, 0, 3)
        k1, v1 = c.read(1, 0, 3)
    assert np.array_equal(k0, a) and np.array_equal(v0, -a)
    assert np.array_equal(k1, b) and np.array_equal(v1, -b)
