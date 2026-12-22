"""The fp32 model of the CUDA SiLU-multiply (src/kernels/cuda_ops.cu, DESIGN.md D26 16a) and
the bound on its error, derived before measuring.

The kernel is built only from correctly rounded fp32 operations:
    e   = exp_rn(-g)            tools/exp_fp32_model.py (within E = 1.4873 ULP)
    d   = fl(1 + e)
    s   = fl(g / d)
    out = fl(s * up)
so numpy float32 arithmetic on model_exp's result repeats it bit for bit.

The bound (D26): |out - y| <= R |y| for y = g up / (1 + e^-g), with
    R = (1 + u)^2 / ((1 - 2Eu - 2^-148)(1 - u)) - 1                    (5.9745 u)
and, against the CPU op (one rounding of a double result),
    |out - cpu| <= A |cpu|,  A = (R + u + 2^-50) / (1 - u - 2^-50)     (6.9745 u)
inside the domain where every intermediate is a normal number (in_domain).

  python tools/silu_fp32_model.py          prints R and A
"""

from __future__ import annotations

import sys
from fractions import Fraction

import numpy as np

from exp_fp32_model import derived_ulp_bound, model_exp

F32 = np.float32
G_MIN = -80.0        # below this e^-g nears the top of the fp32 range and s nears 2^-126
G_TINY = 2.0 ** -124  # |g| below this (and nonzero): g / d could be subnormal


def model_silu_mul(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """The kernel elementwise, bit for bit (NaN payloads are not modelled)."""
    g = np.asarray(gate, F32)
    u = np.asarray(up, F32)
    with np.errstate(all="ignore"):
        e = model_exp(-g)
        return (g / (F32(1) + e)) * u


def bounds() -> tuple[float, float]:
    """(R, A) of D26 16a, from exp_rn's derived bound E, in exact rationals."""
    E, _ = derived_ulp_bound()
    u = Fraction(1, 2 ** 24)
    eta = 2 * Fraction(E) * u + Fraction(1, 2 ** 148)
    R = (1 + u) ** 2 / ((1 - eta) * (1 - u)) - 1
    slack = u + Fraction(1, 2 ** 50)
    A = (R + slack) / (1 - slack)
    return float(R), float(A)


def exact(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """y = g up / (1 + e^-g) in float64 (relative error ~1e-16, far below the bound)."""
    g = np.asarray(gate, np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        return g / (1 + np.exp(-g)) * np.asarray(up, np.float64)


def in_domain(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Where the relative bound applies (D26 16a): g finite, g >= -80, g == 0 or
    |g| >= 2^-124; up finite; y == 0 or 2^-126 <= |y| <= 2^127."""
    g = np.asarray(gate, np.float64)
    u = np.asarray(up, np.float64)
    with np.errstate(invalid="ignore"):
        y = np.abs(exact(gate, up))
        ok_g = np.isfinite(g) & (g >= G_MIN) & ((g == 0) | (np.abs(g) >= G_TINY))
        ok_y = (y == 0) | ((y >= 2.0 ** -126) & (y <= 2.0 ** 127))
    return ok_g & np.isfinite(u) & ok_y


def main() -> int:
    R, A = bounds()
    u = 2.0 ** -24
    print(f"R = {R:.4e} = {R / u:.4f} u   (GPU vs exact)")
    print(f"A = {A:.4e} = {A / u:.4f} u   (GPU vs CPU op)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
