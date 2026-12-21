"""The fp32 model of the CUDA RMSNorm kernel (tools/rmsnorm_fp32_model.py, DESIGN.md D23).

The CUDA test requires the GPU to equal this model bit for bit, so the model is checked
here on its own, without a GPU:
  - its fma equals an exact rational computation rounded once to fp32;
  - its round-to-fp32 helper breaks ties to even;
  - the model stays within worst_case_ulp(dim) of the CPU op on the CUDA test's cases;
  - worst_case_ulp gives the values derived in D23.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from helpers import GPU_MAX_REL, max_errors, ulp_diff
from rmsnorm_fp32_model import _round_f32, fma_sq, model_rmsnorm, worst_case_ulp
from test_cpu_ops import EPS, RANDOM_CASES, make_x

CASES = RANDOM_CASES + [(T, dim, "normal") for dim in (7, 255, 256, 257) for T in (1, 92)]


def test_worst_case_ulp_values():
    # D23: dim 2048 -> 12 (both real models), 8192 -> 24, <= 256 -> 9, 257 -> 10.
    assert worst_case_ulp(2048) == 12
    assert worst_case_ulp(8192) == 24
    assert [worst_case_ulp(d) for d in (1, 7, 64, 255, 256, 257)] == [9, 9, 9, 9, 9, 10]


def test_fma_equals_exact_rounding():
    rng = np.random.default_rng(3)
    n = 4000
    # Spread exponents so that a*a and c overlap in every way: c far larger, comparable, far smaller.
    a = (rng.standard_normal(n) * 2.0 ** rng.integers(-20, 20, n)).astype(np.float32)
    c = (np.abs(rng.standard_normal(n)) * 2.0 ** rng.integers(-40, 40, n)).astype(np.float32)
    got = fma_sq(a, c)
    want = np.array([_round_f32(Fraction(float(ai)) ** 2 + Fraction(float(ci))) for ai, ci in zip(a, c)],
                    dtype=np.float32)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def test_round_f32_ties_to_even():
    one = Fraction(1)
    half_ulp = Fraction(1, 2 ** 24)  # half an fp32 ULP at 1.0
    assert _round_f32(one + half_ulp) == np.float32(1.0)  # tie: 1.0 has the even mantissa
    up = np.nextafter(np.float32(1.0), np.float32(2.0))
    assert _round_f32(Fraction(float(up)) + half_ulp) == np.nextafter(up, np.float32(2.0))  # tie: to even, upward
    assert _round_f32(one + half_ulp + Fraction(1, 2 ** 60)) == up  # just above the tie


def test_model_within_bound_of_cpu(ops):
    rng = np.random.default_rng(10)  # the CUDA test's seed and draw order
    for T, dim, kind in CASES:
        x = make_x(rng, T, dim, kind)
        w = rng.uniform(-0.5, 2.0, dim).astype(np.float32)
        model, _, _ = model_rmsnorm(x, w, EPS)
        cpu = ops.rmsnorm(x, w, EPS)
        assert int(ulp_diff(model, cpu).max()) <= worst_case_ulp(dim), (T, dim, kind)
        assert max_errors(model, cpu)[2] <= GPU_MAX_REL, (T, dim, kind)
