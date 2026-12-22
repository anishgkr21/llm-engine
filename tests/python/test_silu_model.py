"""The fp32 model of the CUDA SiLU-multiply (tools/silu_fp32_model.py, DESIGN.md D26 16a),
checked on its own, without a GPU: the CUDA test requires the GPU to equal it bit for bit.
  - the model equals a scalar version built on the exact-rational exp_rn of test_exp_model,
    every later step rounded once from exact rationals;
  - in the domain it is within R of the exact result and within A of the CPU op;
  - R and A are the values D26 states.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from rmsnorm_fp32_model import _round_f32
from silu_fp32_model import bounds, exact, in_domain, model_silu_mul
from test_exp_model import scalar_exp

F32 = np.float32


def scalar_silu_mul(g: float, up: float) -> np.float32:
    g, up = F32(g), F32(up)
    e = scalar_exp(-g)
    with np.errstate(all="ignore"):
        if not (np.isfinite(g) and np.isfinite(e) and np.isfinite(up)) or g == 0 or up == 0:
            return (g / (F32(1) + e)) * up  # specials and zeros (signed): exact, IEEE rules
    Q = lambda v: Fraction(float(v))

    def rnd(q: Fraction) -> np.float32:  # _round_f32 plus overflow (halfway past FLT_MAX)
        if abs(q) >= Fraction(2) ** 128 - Fraction(2) ** 103:
            return F32(np.inf) if q > 0 else F32(-np.inf)
        return _round_f32(q)

    d = rnd(1 + Q(e))
    s = rnd(Q(g) / Q(d))
    return rnd(Q(s) * Q(up))


def sample(rng, n):
    gate = np.concatenate([rng.standard_normal(n) * 4, rng.uniform(-100, 100, n // 4),
                           [0.0, -0.0, 1e-30, -1e-30, 3e-37, 20.0, -20.0, -80.0, -88.0, -88.8, -90.0,
                            -104.5, 87.5, 104.5, 1e30]]).astype(F32)
    up = np.concatenate([rng.standard_normal(gate.size - 4), [0.0, 1e-38, 3e38, -2.5]]).astype(F32)
    return gate, up


def test_model_equals_scalar_exact_implementation():
    gate, up = sample(np.random.default_rng(41), 400)
    model = model_silu_mul(gate, up)
    for g, u, m in zip(gate, up, model):
        s = scalar_silu_mul(g, u)
        assert (np.isnan(s) and np.isnan(m)) or s.view(np.uint32) == m.view(np.uint32), (float(g), float(u))


def test_model_within_bound_of_exact_and_cpu(ops):
    R, A = bounds()
    gate, up = sample(np.random.default_rng(42), 200_000)
    dom = in_domain(gate, up)
    assert dom.mean() > 0.9  # the domain is the ordinary case, not a corner
    model = model_silu_mul(gate, up)[dom].astype(np.float64)
    y = exact(gate, up)[dom]
    assert np.all(np.abs(model - y) <= R * np.abs(y))
    cpu = ops.silu_mul(gate, up)[dom].astype(np.float64)
    assert np.all(np.abs(model - cpu) <= A * np.abs(cpu))


def test_bounds_are_what_d26_states():
    R, A = bounds()
    u = 2.0 ** -24
    assert round(R / u, 4) == 5.9745 and round(A / u, 4) == 6.9745
