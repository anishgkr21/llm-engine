"""CUDA attention (src/kernels/cuda_ops.cu, DESIGN.md D25 15) through the llm_cuda_ops bridge.

The rule (approved 2026-12-21; the bound written into D25 before this code existed):
  1. Bit for bit equal to the fp32 model of the kernel (tools/attention_fp32_model.py) on
     every element of the random cases, and on every row and head of every real layer.
     Any difference is a bug, and we stop.
  2. Against the CPU op (sums in double, D14), on every element: within D25's derived bound
     (attention_fp32_model.allowed_error), which follows the error through the scores, the
     max, exp_rn, the sum, the weighted sum of V and the division.
  No err/ref gate: err/ref (vs the CPU op, and vs HF on real activations) is reported, as is
  max err/allowed.
Also: causality (a poisoned future key changes nothing before it), decode rows equal prefill
rows, in place, attention read from the GPU KV cache equals the plain call, and bad arguments
get the CPU's messages. Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import numpy as np
import pytest

import cops
from attention_fp32_model import allowed_error, model_attention
from helpers import max_errors, write_report
from test_attention import CASES, random_qkv

pytestmark = pytest.mark.cuda

# The CPU test's cases, plus: head_dim 40 (lanes with one and two elements), a single key,
# the last position of the 2048 context, and a 64-row prefill.
GPU_CASES = dict(CASES)
GPU_CASES.update({
    "hd40 GQA 4/2 T3 pos2": (3, 2, 4, 2, 40),
    "single key 1/1/64": (1, 0, 1, 1, 64),
    "decode pos2047 32/8/64": (1, 2047, 32, 8, 64),
    "prefill T64 32/8/64": (64, 0, 32, 8, 64),
})
HEADER = f"{'case':28} {'bits_off_model':>14} {'max_err/allowed':>15} {'err/ref_vs_cpu':>14}"


def bits_off(gpu: np.ndarray, model: np.ndarray) -> int:
    same = (gpu.view(np.uint32) == model.view(np.uint32)) | (np.isnan(gpu) & np.isnan(model))
    return int(np.count_nonzero(~same))


def check(gpu, cpu, q, k, v, start, nh, nkv, rows=None, heads=None):
    """Both rules. Returns (bits off the model, worst err/allowed, err/ref vs the CPU op)."""
    T = q.shape[0]
    model = model_attention(q, k, v, start, nh, nkv, rows=rows, heads=heads)
    g = gpu.reshape(T, nh, -1)
    if rows is not None:
        g = g[np.asarray(rows)]
    if heads is not None:
        g = g[:, np.asarray(heads)]
    off = bits_off(np.ascontiguousarray(g), model)
    allowed, _ = allowed_error(q, k, v, start, nh, nkv, cpu)
    ratio = float((np.abs(gpu.astype(np.float64) - cpu) / allowed).max())
    return off, ratio, max_errors(gpu, cpu)[2]


def test_attention_bitwise_model_and_bound_random(cuda_ops, ops):
    rows, off_model, over = [], [], []
    for i, (name, (T, start, nh, nkv, hd)) in enumerate(GPU_CASES.items()):
        q, k, v = random_qkv(i, T, start, nh, nkv, hd, scale=4.0 if "peaky" in name else 1.0)
        gpu, cpu = cuda_ops.attention(q, k, v, start, nh, nkv), ops.attention(q, k, v, start, nh, nkv)
        off, ratio, rel = check(gpu, cpu, q, k, v, start, nh, nkv)
        rows.append(f"{name:28} {off:14d} {ratio:15.4f} {rel:14.3e}  {'ok' if off == 0 and ratio <= 1 else 'FAIL'}")
        if off:
            off_model.append((name, off))
        if ratio > 1:
            over.append((name, ratio))
    write_report("cuda_attention_random_vs_cpu", HEADER, rows)
    assert not off_model, f"GPU attention differs from the fp32 model (D25: stop): {off_model}"
    assert not over, over


def test_attention_causal_and_decode_equals_prefill(cuda_ops):
    T, start, nh, nkv, hd = 6, 10, 8, 2, 64
    q, k, v = random_qkv(40, T, start, nh, nkv, hd)
    full = cuda_ops.attention(q, k, v, start, nh, nkv)
    bits = lambda a: a.view(np.uint32)
    # Rows past start_pos + T are never copied or read.
    pad = np.full((5, nkv * hd), np.nan, dtype=np.float32)
    assert np.array_equal(bits(cuda_ops.attention(q, np.vstack([k, pad]), np.vstack([v, pad]), start, nh, nkv)),
                          bits(full))
    # Inside the window: poisoning the last key changes only the last row.
    k2, v2 = k.copy(), v.copy()
    k2[-1], v2[-1] = np.nan, np.nan
    poisoned = cuda_ops.attention(q, k2, v2, start, nh, nkv)
    assert np.array_equal(bits(poisoned[:-1]), bits(full[:-1])) and np.isnan(poisoned[-1]).all()
    # Each row computed alone at its own position (decode) equals that row of the prefill.
    for t in range(T):
        one = cuda_ops.attention(q[t:t + 1], k, v, start + t, nh, nkv)
        assert np.array_equal(bits(one), bits(full[t:t + 1])), t


def test_attention_in_place_and_repeatable(cuda_ops):
    q, k, v = random_qkv(41, 5, 3, 32, 8, 64)
    want = cuda_ops.attention(q, k, v, 3, 32, 8)
    assert np.array_equal(cuda_ops.attention(q, k, v, 3, 32, 8).view(np.uint32), want.view(np.uint32))
    q2 = q.copy()
    got = cuda_ops.attention(q2, k, v, 3, 32, 8, inplace=True)
    assert got is q2 and np.array_equal(q2.view(np.uint32), want.view(np.uint32))


def test_attention_from_gpu_cache_equals_plain_call(cuda_ops):
    T, start, nh, nkv, hd = 4, 9, 32, 8, 64
    q, k, v = random_qkv(42, T, start, nh, nkv, hd)
    want = cuda_ops.attention(q, k, v, start, nh, nkv)
    with cuda_ops.kv_cache(3, 64, nkv, hd) as c:
        for layer in range(3):  # layer 1 holds k, v; the others hold something else
            c.write(layer, 0, k if layer == 1 else v, v if layer == 1 else k)
        c.advance(start + T)
        got = cuda_ops.cache_attention(c, 1, q, start, nh)
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
        with pytest.raises(cops.OpError, match="not in the cache"):
            cuda_ops.cache_attention(c, 1, q, start + 1, nh)
        with pytest.raises(cops.OpError, match="layer 3 out of range"):
            cuda_ops.cache_attention(c, 3, q, start, nh)


def test_attention_bad_arguments(cuda_ops, ops):
    q = np.ones((2, 8), dtype=np.float32)
    kv = np.ones((4, 8), dtype=np.float32)
    out = np.empty_like(q)
    for args in ((-1, 0, 1, 1, 8), (2, -1, 1, 1, 8), (2, 0, 3, 2, 4), (2, 0, 0, 1, 8), (2, 0, 1, 1, 0)):
        T, start, nh, nkv, hd = args
        rc_gpu = cuda_ops.lib.llm_cuda_attention(q, kv, kv, T, start, nh, nkv, hd, out)
        rc_cpu = ops.lib.llm_attention(q, kv, kv, T, start, nh, nkv, hd, out)
        assert rc_gpu == rc_cpu == 1, args
        assert cuda_ops.lib.llm_cuda_last_error().decode() == ops.lib.llm_last_error().decode(), args
    with pytest.raises(cops.OpError, match="at most 2048 on the GPU"):
        cuda_ops._check(cuda_ops.lib.llm_cuda_attention(q, kv, kv, 2, 2047, 1, 1, 8, out))
    assert cuda_ops.attention(np.zeros((0, 8), np.float32), kv, kv, 0, 1, 1).shape == (0, 8)


REAL = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]


@pytest.mark.parametrize("repo", REAL, ids=[r.split("/")[1] for r in REAL])
def test_attention_real_activations(cuda_ops, ops, hf_reference, repo):
    """Every layer, the engine's way: HF's post-RoPE K and V written into the GPU cache, HF's
    q_rope in, attention read from the cache. Both rules on every element; err/ref against
    the CPU op and against HF's attention output (the o_proj input) reported."""
    ref = hf_reference(repo, "paragraph")
    T = len(ref.token_ids)
    n_kv, hd = ref["layer00.k_cache"].shape[1:]
    nh = ref["layer00.q_rope"].shape[1] // hd
    rows, off_model, over = [], [], []
    with cuda_ops.kv_cache(ref.n_layers, 2048, n_kv, hd) as c:
        for i in range(ref.n_layers):
            L = f"layer{i:02d}."
            c.write(i, 0, ref[L + "k_cache"].reshape(T, -1), ref[L + "v_cache"].reshape(T, -1))
        c.advance(T)
        for i in range(ref.n_layers):
            L = f"layer{i:02d}."
            q = ref[L + "q_rope"]
            k, v = ref[L + "k_cache"].reshape(T, -1), ref[L + "v_cache"].reshape(T, -1)
            gpu = cuda_ops.cache_attention(c, i, q, 0, nh)
            cpu = ops.attention(q, k, v, 0, nh, n_kv)
            off, ratio, rel = check(gpu, cpu, q, k, v, 0, nh, n_kv)
            rel_hf = max_errors(gpu, ref[L + "attn_out"])[2]
            ok = off == 0 and ratio <= 1
            rows.append(f"{L + 'attn':28} {off:14d} {ratio:15.4f} {rel:14.3e} {rel_hf:14.3e}  {'ok' if ok else 'FAIL'}")
            if off:
                off_model.append((L, off))
            if ratio > 1:
                over.append((L, ratio))
    write_report(f"cuda_attention_real_{repo.split('/')[1]}_paragraph_T{T}", HEADER + f" {'err/ref_vs_hf':>14}", rows)
    assert not off_model, f"GPU attention differs from the fp32 model (D25: stop): {off_model[:5]}"
    assert not over, over[:5]
