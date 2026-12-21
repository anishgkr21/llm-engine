"""The fp32 model of the CUDA attention kernel (tools/attention_fp32_model.py, DESIGN.md D25 15),
checked on its own, without a GPU: the CUDA test requires the GPU to equal it bit for bit.
  - the vectorized model equals a scalar implementation written separately, one row, head,
    lane and step at a time, every fma rounded from exact rationals;
  - selecting rows and heads gives the same bits as the full model, and rows past a query's
    own position are never used (NaN there changes nothing);
  - the model stays within D25's derived bound of the CPU op (which sums in double), on the
    CPU attention test's cases, and the bound is not vacuous.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from attention_fp32_model import allowed_error, model_attention, scale_f32
from exp_fp32_model import model_exp
from rmsnorm_fp32_model import _round_f32
from test_attention import CASES, random_qkv

F32 = np.float32
LANES = 32


def fma(a, b, c) -> np.float32:
    return _round_f32(Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)))


def scalar_attention(q, k, v, start_pos, n_heads, n_kv):
    T = q.shape[0]
    hd = q.shape[1] // n_heads
    group = n_heads // n_kv
    c = scale_f32(hd)
    out = np.empty((T, n_heads, hd), F32)

    def tree(vals):
        vals = list(vals)
        off = LANES // 2
        while off:
            for i in range(off):
                vals[i] = F32(vals[i] + vals[i + off])
            off //= 2
        return vals[0]

    for t in range(T):
        n = start_pos + t + 1
        for h in range(n_heads):
            g = h // group
            qv = q[t, h * hd:(h + 1) * hd]
            s = []
            for j in range(n):
                kj = k[j, g * hd:(g + 1) * hd]
                lanes = [F32(0)] * LANES
                for d in range(hd):
                    lanes[d % LANES] = fma(qv[d], kj[d], lanes[d % LANES])
                s.append(F32(tree(lanes) * c))
            m = max(s)
            e = [model_exp(np.array([F32(sj - m)], F32))[0] for sj in s]
            lanes = [F32(0)] * LANES
            for j in range(n):
                lanes[j % LANES] = F32(lanes[j % LANES] + e[j])
            S = tree(lanes)
            for d in range(hd):
                A = F32(0)
                for j in range(n):
                    A = fma(e[j], v[j, g * hd + d], A)
                out[t, h, d] = F32(A / S)
    return out


def test_model_equals_scalar_implementation():
    for seed, (T, start, nh, nkv, hd) in enumerate([(3, 2, 4, 2, 40), (2, 33, 2, 1, 8), (1, 0, 1, 1, 70)]):
        q, k, v = random_qkv(100 + seed, T, start, nh, nkv, hd, scale=2.0)
        got = model_attention(q, k, v, start, nh, nkv)
        want = scalar_attention(q, k, v, start, nh, nkv)
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), (T, start, nh, nkv, hd)


def test_selection_and_causality():
    T, start, nh, nkv, hd = 6, 5, 8, 2, 16
    q, k, v = random_qkv(7, T, start, nh, nkv, hd)
    full = model_attention(q, k, v, start, nh, nkv)
    part = model_attention(q, k, v, start, nh, nkv, rows=[1, 5], heads=[0, 3, 7])
    assert np.array_equal(part.view(np.uint32), full[[1, 5]][:, [0, 3, 7]].view(np.uint32))
    # Poison the last visible key: every row but the last must keep its bits.
    k2, v2 = k.copy(), v.copy()
    k2[-1], v2[-1] = np.nan, np.nan
    poisoned = model_attention(q, k2, v2, start, nh, nkv)
    assert np.array_equal(poisoned[:-1].view(np.uint32), full[:-1].view(np.uint32))
    assert np.isnan(poisoned[-1]).all()


def test_model_within_bound_of_cpu_op(ops):
    for i, (name, (T, start, nh, nkv, hd)) in enumerate(CASES.items()):
        if "pos2000" in name:
            continue  # the CUDA test covers it; slow for a fast test
        q, k, v = random_qkv(i, T, start, nh, nkv, hd, scale=4.0 if "peaky" in name else 1.0)
        cpu = ops.attention(q, k, v, start, nh, nkv)
        model = model_attention(q, k, v, start, nh, nkv).reshape(T, -1)
        allowed, exact = allowed_error(q, k, v, start, nh, nkv, cpu)
        ratio = np.abs(model.astype(np.float64) - cpu) / allowed
        assert ratio.max() <= 1, (name, ratio.max())
        # Not vacuous: the bound stays a small fraction of the output's scale.
        assert (allowed.max() / np.abs(exact).max()) < 1e-3, name
