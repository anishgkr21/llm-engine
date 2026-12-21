"""The fp32 model of the CUDA matmul kernel (tools/matmul_fp32_model.py, DESIGN.md D24).

The CUDA test requires the GPU to equal this model bit for bit, so the model is checked
here on its own, without a GPU:
  - its fma equals an exact rational computation rounded once to fp32, with signs and
    cancellation;
  - the vectorized model equals a scalar implementation written separately, in exact
    rational arithmetic, lane by lane and step by step through the tree;
  - the model stays within the D24 bound of the CPU op, including a case built to cancel;
  - roundings() and sample_cols() give what D24 states.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from matmul_fp32_model import allowed_error, magnitude_and_exact, model_matmul, roundings, sample_cols
from rmsnorm_fp32_model import _round_f32, fma32


def test_roundings():
    # ceil(in/32) lane roundings + 5 tree levels (D24).
    assert roundings(2048) == 69
    assert roundings(8192) == 261
    assert roundings(5632) == 181  # TinyLlama's down_proj input
    assert [roundings(n) for n in (1, 31, 32, 33)] == [6, 6, 6, 7]


def test_fma32_equals_exact_rounding():
    rng = np.random.default_rng(5)
    n = 4000
    a = (rng.standard_normal(n) * 2.0 ** rng.integers(-20, 20, n)).astype(np.float32)
    b = (rng.standard_normal(n) * 2.0 ** rng.integers(-20, 20, n)).astype(np.float32)
    c = (rng.standard_normal(n) * 2.0 ** rng.integers(-40, 40, n)).astype(np.float32)
    c[:500] = -(a[:500].astype(np.float64) * b[:500]).astype(np.float32)  # near-total cancellation
    a[500:800] *= np.float32(2.0 ** -70)  # results in the fp32 subnormal range, where the grid differs
    b[500:800] *= np.float32(2.0 ** -60)
    c[500:800] = (c[500:800] * np.float32(2.0 ** -100)).astype(np.float32)
    got = fma32(a, b, c)
    want = np.array([_round_f32(Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z)))
                     for x, y, z in zip(a, b, c)], dtype=np.float32)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def scalar_model(x: np.ndarray, W: np.ndarray) -> np.ndarray:
    """The kernel's arithmetic written out per element with exact rationals and one
    rounding per operation: independent of model_matmul's vectorized code."""
    T, n_in = x.shape
    out = W.shape[0]
    y = np.empty((T, out), dtype=np.float32)
    for t in range(T):
        for o in range(out):
            lanes = []
            for j in range(32):
                s = np.float32(0.0)
                for k in range(j, n_in, 32):
                    s = _round_f32(Fraction(float(x[t, k])) * Fraction(float(W[o, k])) + Fraction(float(s)))
                lanes.append(s)
            off = 16
            while off > 0:
                for i in range(off):
                    lanes[i] = _round_f32(Fraction(float(lanes[i])) + Fraction(float(lanes[i + off])))
                off //= 2
            y[t, o] = lanes[0]
    return y


def test_model_equals_scalar_exact_implementation():
    rng = np.random.default_rng(6)
    for T, n_in, out in [(2, 70, 3), (1, 31, 2), (1, 1, 1), (2, 33, 9)]:
        x = rng.standard_normal((T, n_in)).astype(np.float32)
        W = rng.standard_normal((out, n_in)).astype(np.float32)
        assert np.array_equal(model_matmul(x, W).view(np.uint32), scalar_model(x, W).view(np.uint32)), (T, n_in, out)


def test_model_rows_and_cols_select_the_same_bits():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((5, 100)).astype(np.float32)
    W = rng.standard_normal((40, 100)).astype(np.float32)
    full = model_matmul(x, W)
    rows, cols = [0, 3, 4], [1, 7, 8, 39]
    assert np.array_equal(model_matmul(x, W, rows, cols).view(np.uint32), full[np.ix_(rows, cols)].view(np.uint32))


def test_model_within_bound_of_cpu(ops):
    rng = np.random.default_rng(8)
    cases = []
    for T, n_in, out in [(3, 2048, 64), (2, 8192, 16), (4, 33, 9)]:
        cases.append((rng.standard_normal((T, n_in)).astype(np.float32),
                      rng.standard_normal((out, n_in)).astype(np.float32)))
    # Built to cancel: x = [a, -a], W rows = [w, w], so every exact y is 0 while the terms
    # are large. A ULP or err/ref bound would be meaningless here; sum |x*w| is not.
    a = rng.standard_normal((2, 1024)).astype(np.float32)
    w = rng.standard_normal((5, 1024)).astype(np.float32)
    cases.append((np.concatenate([a, -a], axis=1), np.concatenate([w, w], axis=1)))
    for x, W in cases:
        y, cpu = model_matmul(x, W), ops.matmul(x, W)
        mag, _ = magnitude_and_exact(x, W)
        err = np.abs(y.astype(np.float64) - cpu.astype(np.float64))
        assert (err <= allowed_error(mag, cpu, x.shape[1])).all(), x.shape


def test_sample_cols():
    c = sample_cols(128256)
    assert c.size == 256 and np.array_equal(c, np.unique(c))
    assert {0, 7, 8, 15, 16, 255, 256, 128255} <= set(c.tolist())
    assert np.array_equal(sample_cols(100), np.arange(100))
    assert np.array_equal(sample_cols(128256), c)  # fixed: the same columns every run
