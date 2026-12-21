"""The fp32 model of exp_rn (tools/exp_fp32_model.py, DESIGN.md D25 14c), checked on its own,
without a GPU: the CUDA test requires the GPU to equal it bit for bit.
  - the vectorized model equals a scalar implementation written separately, every step
    rounded from exact rationals;
  - its error on a random sample stays within the derived bound;
  - the bound itself is the value D25 states, from the parts D25 lists;
  - special values.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from exp_fp32_model import COEF, LN2_HI, LN2_LO, LOG2E, derived_ulp_bound, model_exp, ulp_error
from rmsnorm_fp32_model import _round_f32

F32 = np.float32


def scalar_exp(x: float) -> np.float32:
    """exp_rn one step at a time, each step an exact rational rounded once to fp32."""
    x = F32(x)
    if math.isnan(x):
        return x
    if x < -104:
        return F32(0)
    if x > F32(88.8):
        return F32(np.inf)
    Q = lambda v: Fraction(float(v))
    k = F32(np.rint(_round_f32(Q(x) * Q(LOG2E))))
    r = _round_f32(-Q(k) * Q(LN2_HI) + Q(x))
    r = _round_f32(-Q(k) * Q(LN2_LO) + Q(r))
    p = COEF[7]
    for i in range(6, -1, -1):
        p = _round_f32(Q(p) * Q(r) + Q(COEF[i]))
    v = Q(p) * Fraction(2) ** int(k)
    if v >= Fraction(2) ** 128 - Fraction(2) ** 103:  # at or past halfway from FLT_MAX to 2^128
        return F32(np.inf)
    return _round_f32(v)  # one rounding, also into subnormals


def test_model_equals_scalar_exact_implementation():
    rng = np.random.default_rng(31)
    x = np.concatenate([
        rng.integers(0x80000000, 0xC2D00001, size=1500, dtype=np.uint64).astype(np.uint32).view(F32),  # [-104, 0]
        rng.uniform(-104.0, -87.0, size=300).astype(F32),   # subnormal and near-subnormal results
        rng.uniform(0.0, 88.72, size=200).astype(F32),
        np.array([0.0, -0.0, -0.34657, 0.34657, -103.97, -104.0, 88.72283, 88.7229, 1e-30, -1e-30], F32),
    ])
    model = model_exp(x)
    for xi, mi in zip(x, model):
        s = scalar_exp(xi)
        assert s.view(np.uint32) == mi.view(np.uint32), (float(xi), float(s), float(mi))


def test_model_within_derived_bound_on_a_sample():
    E, _ = derived_ulp_bound()
    rng = np.random.default_rng(32)
    x = rng.integers(0x80000000, 0xC2D00001, size=1_000_000, dtype=np.uint64).astype(np.uint32).view(F32)
    assert ulp_error(model_exp(x), x).max() <= E


def test_derived_bound_is_what_d25_states():
    E, parts = derived_ulp_bound()
    assert round(E, 4) == 1.4873
    assert parts["D"] < 1
    assert round(parts["reduction"], 3) == 0.347      # u|r| at |r| = ln2/2
    assert round(parts["horner"], 3) == 0.500
    assert round(parts["truncation"], 3) == 0.123
    assert parts["r_interval"][0] < -0.3465          # the worst case is at r = -ln2/2


def test_special_values():
    x = np.array([0.0, -0.0, np.nan, -np.inf, np.inf, -104.5, -1e30, 89.0, 1e30], F32)
    y = model_exp(x)
    assert y[0] == 1 and y[1] == 1 and np.isnan(y[2])
    assert y[3] == 0 and y[4] == np.inf and y[5] == 0 and y[6] == 0 and y[7] == np.inf and y[8] == np.inf
