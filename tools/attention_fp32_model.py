"""A bit-exact fp32 model of the CUDA attention kernel, and its error bound (DESIGN.md D25 15).

The kernel computes, for query row t (position start_pos + t, keys j = 0 .. n_t - 1 with
n_t = start_pos + t + 1) and head h (KV head g = h // (n_heads / n_kv_heads)):
  1. s_j  = fl(dot(q, k_j) * c), dot as in matmul (lanes over d, then the shuffle tree),
           c = fl(1 / sqrt(head_dim)) computed on the host
  2. m    = max_j s_j                                   (exact)
  3. e_j  = exp_rn(fl(s_j - m))                         (tools/exp_fp32_model.py)
  4. S    = sum_j e_j: lane l adds e_l, e_(l+32), ... from 0, then the tree
  5. A_d  = fma(e_j, v_jd, A_d) for j = 0 .. n_t-1 in order, from 0
  6. out_d = fl(A_d / S)
every step a round-to-nearest fp32 operation. model_attention repeats this exactly, and
tests/python/test_cuda_attention.py requires the GPU to equal it bit for bit.
allowed_error is D25's derived bound on |out_gpu - out_cpu| for every element.
"""

from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from exp_fp32_model import derived_ulp_bound, model_exp  # noqa: E402
from matmul_fp32_model import LANES, gamma, roundings  # noqa: E402
from rmsnorm_fp32_model import F32, U, fma32  # noqa: E402

TINY = 2.0 ** -149  # smallest subnormal
MAX_CTX = 2048      # the kernel keeps start_pos + T scores per warp in shared memory


def scale_f32(head_dim: int) -> np.float32:
    """c = fl(1/sqrt(head_dim)), as the host computes it: double sqrt and divide, then fp32."""
    return F32(1.0 / math.sqrt(head_dim))


def _tree(acc: np.ndarray) -> np.ndarray:
    """The 5-level shuffle tree over the last axis (32 lanes); returns lane 0."""
    acc = acc.copy()
    off = LANES // 2
    with np.errstate(invalid="ignore", over="ignore"):
        while off > 0:
            acc[..., :off] = acc[..., :off] + acc[..., off:2 * off]
            off //= 2
    return acc[..., 0]


def _split(q, k, v, n_heads, n_kv_heads):
    q = np.ascontiguousarray(q, dtype=F32)
    T = q.shape[0]
    hd = q.shape[1] // n_heads
    K = np.ascontiguousarray(k, dtype=F32).reshape(-1, n_kv_heads, hd)
    V = np.ascontiguousarray(v, dtype=F32).reshape(-1, n_kv_heads, hd)
    return q.reshape(T, n_heads, hd), K, V, T, hd, n_heads // n_kv_heads


def model_attention(q, k, v, start_pos: int, n_heads: int, n_kv_heads: int, rows=None, heads=None,
                    budget: int = 1 << 22) -> np.ndarray:
    """The kernel's output for the selected query rows and heads: [len(rows), len(heads), head_dim].
    q [T, n_heads*hd]; k, v [>= start_pos+T, n_kv_heads*hd]. Rows are processed in chunks so
    the per-lane score array stays under `budget` elements."""
    Q, K, V, T, hd, group = _split(q, k, v, n_heads, n_kv_heads)
    rows = np.arange(T) if rows is None else np.asarray(rows)
    heads = np.arange(n_heads) if heads is None else np.asarray(heads)
    c = scale_f32(hd)
    H = heads.size
    out = np.empty((rows.size, H, hd), dtype=F32)
    n_ctx = start_pos + int(rows.max()) + 1 if rows.size else 0
    chunk = max(1, budget // max(1, H * n_ctx * LANES))
    for c0 in range(0, rows.size, chunk):
        r = rows[c0:c0 + chunk]
        R = r.size
        n_t = start_pos + r + 1                          # keys each row sees
        n = int(n_t.max())
        vis = np.arange(n)[None, :] < n_t[:, None]       # [R, n]
        g = heads // group
        Qr = Q[r][:, heads]                              # [R, H, hd]
        Kg = K[:n][:, g].transpose(1, 0, 2)              # [H, n, hd]
        Vg = V[:n][:, g]                                 # [n, H, hd]
        with np.errstate(invalid="ignore", over="ignore"):
            # 1. scores: lane partials over d, then the tree; masked keys are never used.
            acc = np.zeros((R, H, n, LANES), dtype=F32)
            for d0 in range(0, hd, LANES):
                nn = min(LANES, hd - d0)
                acc[..., :nn] = fma32(Qr[:, :, None, d0:d0 + nn], Kg[None, :, :, d0:d0 + nn], acc[..., :nn])
            s = _tree(acc) * c                           # [R, H, n]
            s = np.where(vis[:, None, :], s, F32(-np.inf))
            # 2-3. max (fmaxf ignores NaN, as np.fmax does), then exp of the shifted scores.
            m = np.fmax.reduce(s, axis=2)
            x = np.where(vis[:, None, :], s - m[..., None], F32(-np.inf))
            e = np.where(vis[:, None, :], model_exp(x), F32(0.0))
            # 4. sum: lane l takes j = l, l+32, ... in order, starting from 0.
            lanes = np.zeros((R, H, LANES), dtype=F32)
            for j0 in range(0, n, LANES):
                nn = min(LANES, n - j0)
                upd = lanes[..., :nn] + e[..., j0:j0 + nn]
                lanes[..., :nn] = np.where(vis[:, None, j0:j0 + nn], upd, lanes[..., :nn])
            S = _tree(lanes)                             # [R, H]
            # 5. weighted sum of V, sequential over j; rows stop at their own n_t.
            A = np.zeros((R, H, hd), dtype=F32)
            for j in range(n):
                upd = fma32(e[:, :, j, None], Vg[j][None], A)
                A = np.where(vis[:, j, None, None], upd, A)
            # 6. one division.
            out[c0:c0 + R] = A / S[..., None]
    return out


@lru_cache(maxsize=None)
def exp_bound() -> float:
    return derived_ulp_bound()[0]


def allowed_error(q, k, v, start_pos: int, n_heads: int, n_kv_heads: int, y_cpu: np.ndarray):
    """D25's per-element bound on |out_gpu - out_cpu|, and the float64 attention it is built
    around. Both [T, n_heads*hd]."""
    Q, K, V, T, hd, group = _split(q, k, v, n_heads, n_kv_heads)
    Q64, K64, V64 = Q.astype(np.float64), K.astype(np.float64), V.astype(np.float64)
    E = exp_bound()
    n1 = roundings(hd)
    allowed = np.empty((T, n_heads, hd))
    exact = np.empty((T, n_heads, hd))
    y_cpu = np.asarray(y_cpu, F32).reshape(T, n_heads, hd)
    for t in range(T):
        n = start_pos + t + 1
        for g in range(n_heads // group):
            hs = slice(g * group, (g + 1) * group)
            q_ = Q64[t, hs]                                    # [G, hd]
            k_, v_ = K64[:n, g], V64[:n, g]                    # [n, hd]
            s = q_ @ k_.T / math.sqrt(hd)                      # exact scores [G, n]
            D = np.abs(q_) @ np.abs(k_).T / math.sqrt(hd)
            delta = gamma(n1 + 2) * D                          # step 1
            Delta = delta.max(axis=1, keepdims=True)
            sm = s - s.max(axis=1, keepdims=True)
            w = np.exp(sm)
            P = w / w.sum(axis=1, keepdims=True)
            a = delta + U * (1 + U) * (np.abs(sm) + delta + Delta)   # step 2
            r = (1 + 2 * E * U) * np.expm1(a) + 2 * E * U            # step 3
            tiny = E * TINY * np.exp(Delta[:, 0])                    # subnormal results, per row
            g2, gn = gamma(math.ceil(n / LANES) + 5), gamma(n)
            sigma = (1 + (P * r).sum(axis=1)) * (1 + g2) - 1 + n * tiny          # step 4
            av = np.abs(v_)
            nu = (P * (r + gn * (1 + r))) @ av + (1 + gn) * tiny[:, None] * av.sum(axis=0)  # step 5
            y = P @ v_
            bound = (nu * (1 + U) + np.abs(y) * (U + sigma[:, None])) / (1 - sigma[:, None])  # step 6
            ulp = np.spacing(np.abs(y_cpu[t, hs]).astype(F32)).astype(np.float64)
            allowed[t, hs] = bound + ulp
            exact[t, hs] = y
    return allowed.reshape(T, -1), exact.reshape(T, -1)
