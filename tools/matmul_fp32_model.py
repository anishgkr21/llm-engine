"""A bit-exact fp32 model of the CUDA matmul kernel, and its error bound (DESIGN.md D24).

The kernel (src/kernels/cuda_ops.cu) computes each y[t, o] = sum_k x[t, k] * W[o, k] with
one warp of 32 lanes:
  lane j:  s_j = fma(x[t, k], W[o, k], s_j) for k = j, j+32, j+64, ...   (s_j starts at 0)
  tree:    s_i = s_i + s_{i+off} for off = 16, 8, 4, 2, 1                 (lane 0 keeps the total)
every operation in fp32, round to nearest even (__fmaf_rn, __fadd_rn). This module repeats
that arithmetic exactly in numpy, and tests/python/test_cuda_matmul.py requires the GPU to
equal it bit for bit.

The error bound. A term x_k * w_k passes through at most ceil(in/32) roundings in its lane
(the first fma rounds the product) and 5 in the tree, n = ceil(in/32) + 5 in all. The
standard bound for a sum computed that way is
    |y_gpu - y_exact| <= gamma_n * sum_k |x_k * w_k|,   gamma_n = n*u / (1 - n*u),  u = 2^-24.
It scales with sum |x*w|, not |y|: a dot product can cancel, leaving a small y that still
carries the rounding error of large terms. The CPU op (sums in double, D11) is within half
an ULP of y_exact plus a double-precision error far below that, so the test allows
    |y_gpu - y_cpu| <= gamma_n * sum_k |x_k * w_k| + ulp(y_cpu)
on every element.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from rmsnorm_fp32_model import F32, U, fma32  # noqa: E402

LANES = 32
TREE_LEVELS = 5  # log2(32)
OUTPUTS_PER_BLOCK = 8  # 256 threads / 32: block boundaries fall every 8 outputs


def model_matmul(x: np.ndarray, W: np.ndarray, rows=None, cols=None) -> np.ndarray:
    """The kernel's arithmetic for y[rows][:, cols] (all rows / all columns by default)."""
    x = np.ascontiguousarray(x, dtype=F32)
    W = np.ascontiguousarray(W, dtype=F32)
    xs = x if rows is None else x[np.asarray(rows)]
    ws = W if cols is None else W[np.asarray(cols)]
    n_in = x.shape[1]
    acc = np.zeros((xs.shape[0], ws.shape[0], LANES), dtype=F32)
    for start in range(0, n_in, LANES):
        n = min(LANES, n_in - start)
        a = xs[:, None, start:start + n]   # [rows, 1, n]
        b = ws[None, :, start:start + n]   # [1, cols, n]
        acc[:, :, :n] = fma32(a, b, acc[:, :, :n])
    off = LANES // 2
    with np.errstate(invalid="ignore", over="ignore"):
        while off > 0:
            acc[:, :, :off] = acc[:, :, :off] + acc[:, :, off:2 * off]
            off //= 2
    return np.ascontiguousarray(acc[:, :, 0])


def roundings(n_in: int) -> int:
    """Most roundings any term passes through: ceil(in/32) in its lane plus 5 in the tree."""
    return math.ceil(n_in / LANES) + TREE_LEVELS


def gamma(n: int) -> float:
    return n * U / (1 - n * U)


def magnitude_and_exact(x: np.ndarray, W: np.ndarray, chunk: int = 8192):
    """sum_k |x[t,k] * W[o,k]| and the float64 dot product, both [T, out], in chunks of
    output rows so a 128,256-row lm_head never needs a full float64 copy."""
    x64 = x.astype(np.float64)
    ax = np.abs(x64)
    T, out = x.shape[0], W.shape[0]
    mag, exact = np.empty((T, out)), np.empty((T, out))
    for s in range(0, out, chunk):
        w64 = W[s:s + chunk].astype(np.float64)
        mag[:, s:s + chunk] = ax @ np.abs(w64).T
        exact[:, s:s + chunk] = x64 @ w64.T
    return mag, exact


def allowed_error(mag: np.ndarray, y_cpu: np.ndarray, n_in: int) -> np.ndarray:
    """The per-element bound on |y_gpu - y_cpu| (D24)."""
    return gamma(roundings(n_in)) * mag + np.spacing(np.abs(y_cpu).astype(F32)).astype(np.float64)


def sample_cols(out: int, k: int = 256, seed: int = 24) -> np.ndarray:
    """A fixed set of output columns for the bitwise check on large matmuls: the first and
    last 8, both sides of the first few block boundaries (every 8 outputs), and the rest
    drawn at random; every column when out <= k."""
    if out <= k:
        return np.arange(out)
    fixed = set(range(8)) | set(range(out - 8, out))
    for b in (8, 16, 24, 256, 512):
        fixed |= {c for c in (b - 1, b) if c < out}
    rng = np.random.default_rng(seed)
    rest = rng.choice(np.setdiff1d(np.arange(out), sorted(fixed)), size=k - len(fixed), replace=False)
    return np.sort(np.concatenate([np.array(sorted(fixed)), rest]))
