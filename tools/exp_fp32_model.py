"""The fp32 model of exp_rn, our exp for the CUDA softmax (src/kernels/exp_rn.cuh, DESIGN.md
D25 14c), and the bound on its error, derived before measuring.

exp_rn is built only from correctly rounded fp32 operations (fma, multiply, round to
integer), so this model repeats it bit for bit:
    k  = rint(x * LOG2E)                     x = k ln2 + r, |r| <= ln2/2 (plus a hair)
    r  = fma(-k, LN2_HI, x)                  exact (see derived_ulp_bound)
    r  = fma(-k, LN2_LO, r)                  ln2 = LN2_HI + LN2_LO to ~2^-54
    p  = C7; p = fma(p, r, Ci) for i = 6..1; p = fma(p, r, 1)     Taylor degree 7, Horner
    exp(x) = p * 2^k                         exact for normal results; one rounding for
                                             subnormal ones (k < -126 is split in two
                                             exact steps first)
Special cases: NaN -> NaN; x < -104 -> 0 (e^-104 is below half the smallest subnormal);
x > 88.8 -> inf.

  python tools/exp_fp32_model.py          prints the derived bound and its parts
"""

from __future__ import annotations

import math
import sys

import numpy as np

from rmsnorm_fp32_model import U, fma32

F32 = np.float32
LOG2E = F32(float.fromhex("0x1.715476p+0"))     # log2(e) rounded to fp32
LN2_HI = F32(float.fromhex("0x1.62e43p-1"))     # ln2 rounded to fp32
LN2_LO = F32(float.fromhex("-0x1.05c61p-29"))   # ln2 - LN2_HI rounded to fp32
COEF = [F32(1.0 / math.factorial(i)) for i in range(8)]  # 1/i! rounded to fp32; C0 = C1 = 1
X_ZERO = -104.0   # below this the result is 0
X_INF = 88.8      # above this the result is inf
R_MAX = math.log(2) / 2 + 1e-5  # |r| bound: k is rint of a rounded product (|x| <= 104)


def model_exp(x: np.ndarray) -> np.ndarray:
    """exp_rn elementwise, bit for bit (NaN payloads are not modelled)."""
    x = np.asarray(x, F32)
    out = np.empty_like(x)
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        nan = np.isnan(x)
        zero = x < F32(X_ZERO)
        inf = x > F32(X_INF)
        mid = ~(nan | zero | inf)
        xm = x[mid]
        k = np.rint(xm * LOG2E)                      # fp32 multiply, then exact rint
        r = fma32(-k, LN2_HI, xm)
        r = fma32(-k, LN2_LO, r)
        p = np.full_like(r, COEF[7])
        for i in range(6, -1, -1):
            p = fma32(p, r, COEF[i])
        ki = k.astype(np.int64)
        low = ki < -126                               # 2^k not normal: scale by 2^-100 first (exact)
        p = np.where(low, p * F32(2.0 ** -100), p)
        ki = np.where(low, ki + 100, ki)
        high = ki == 128                              # 2^128 is not a float: 2 * 2^127
        p = np.where(high, p * F32(2.0), p)
        ki = np.where(high, 127, ki)
        scale = ((ki + 127) << 23).astype(np.uint32).view(F32)
        out[mid] = p * scale                          # exact, or one rounding into subnormals
    out[nan] = x[nan]
    out[zero] = F32(0.0)
    out[inf] = F32(np.inf)
    return out


def ulp_error(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """|y - e^x| in ULPs of e^x (the exact value's own fp32 spacing; 2^-149 below 2^-126).
    e^x comes from double exp, whose own error (~1e-16 relative) is far below these."""
    exact = np.exp(np.asarray(x, np.float64))
    e = np.frexp(np.maximum(exact, 2.0 ** -126))[1]  # exact in [2^(e-1), 2^e)
    ulp = np.ldexp(1.0, e - 24)
    return np.abs(np.asarray(y, np.float64) - exact) / ulp


def derived_ulp_bound(pieces: int = 20000) -> tuple[float, dict]:
    """The worst-case error of exp_rn in ULPs of the exact e^x, for every x with a finite,
    nonzero result. Set before measuring (D25). Returns (E, parts at the worst r).

    1. Reduction. r1 = x - k*LN2_HI is exact: x and k*LN2_HI are multiples of 2^-24 when
       |x| >= 1/2 (or of 2^-25 when k = +-1 and |x| < 1/2; k = 0 gives r1 = x), and
       |r1| < 1/2 needs at most 24 bits on that grid. The second fma rounds once (<= u|r|),
       and the 2-term ln2 is off by |ln2 - LN2_HI - LN2_LO| per unit of k (|k| <= 150).
       An absolute error d in r is a relative error d in e^r.
    2. Polynomial. Taylor remainder r^8/8! * e^max(r,0), plus the fp32 rounding of each
       coefficient, |Ci - 1/i!| |r|^i.
    3. Horner. Each fma rounds once: e_i <= |r| e_(i+1) + u (|q_i| + |r| e_(i+1)), where q_i
       is the exact intermediate (monotone in r on [-R, R], so its max is at an end). The
       error of q_1 * r enters the last fma; the last fma's own rounding is step 4.
       Steps 1-3 are bounded on `pieces` sub-intervals of r and divided by min e^r there:
       D = (relative error before the last rounding) / u.
    4. The last rounding. Normal result: p * 2^k is exact, so the only rounding left is the
       last fma's, <= 1/2 ULP; and while D < 1 the computed value cannot cross a power of
       two by a full ULP, so E = 1/2 + D. Subnormal result: the last fma rounds (relative
       u, under 1/2 subnormal ULP because e^x < 2^-126), then the scaling rounds
       (<= 1/2 ULP), and D counts at most half: E_sub = 1 + D/2.
    """
    c = [float(v) for v in COEF]
    ln2_gap = abs(math.log(2) - float(LN2_HI) - float(LN2_LO))

    def q(i: int, r: float) -> float:
        v = c[7]
        for j in range(6, i - 1, -1):
            v = v * r + c[j]
        return v

    worst = (-1.0, {})
    for j in range(pieces):
        lo = -R_MAX + 2 * R_MAX * j / pieces
        hi = -R_MAX + 2 * R_MAX * (j + 1) / pieces
        ra = max(abs(lo), abs(hi))
        e = 0.0
        for i in range(6, 0, -1):
            e = ra * e + U * (max(abs(q(i, lo)), abs(q(i, hi))) + ra * e)
        y_min = math.exp(lo)
        parts = {
            "reduction": (U * ra + 150 * ln2_gap) / U,
            "truncation": ra ** 8 / math.factorial(8) * math.exp(max(hi, 0.0)) / y_min / U,
            "coefficients": sum(abs(c[i] - 1 / math.factorial(i)) * ra ** i for i in range(8)) / y_min / U,
            "horner": ra * e / y_min / U,
        }
        d = sum(parts.values()) * (1 + 1e-6)  # second-order terms
        if d > worst[0]:
            worst = (d, dict(parts, r_interval=(lo, hi)))
    D = worst[0]
    assert D < 1, D  # step 4's argument needs it
    E = max(0.5 + D, 1 + D / 2)
    return E, dict(worst[1], D=D, normal=0.5 + D, subnormal=1 + D / 2)


def main() -> int:
    E, parts = derived_ulp_bound()
    for name, v in parts.items():
        print(f"{name:14} {v}")
    print(f"E = {E:.4f} ULP")
    return 0


if __name__ == "__main__":
    sys.exit(main())
