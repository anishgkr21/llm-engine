"""exp_rn on the GPU (src/kernels/exp_rn.cuh, DESIGN.md D25 14c) through the llm_cuda_ops bridge.

The rule (approved 2026-12-21, set before measuring):
  1. Bit for bit equal to the fp32 model (tools/exp_fp32_model.py) on every value tried:
     special values, a random sample of [-104, 0] and of every bit pattern. Any difference
     is a bug, and we stop.
  2. Exhaustively, over every float in [-104, 0] (about 1.12e9 values): the error is at most
     E = derived_ulp_bound() = 1.4873 ULP of the exact e^x (under the approved ceiling of 2).
     The same check runs over every float in [0, 88.72283], where e^x is finite.
Reported, not gated: the worst x and how many results are not correctly rounded.
Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import numpy as np
import pytest

import cops
from exp_fp32_model import derived_ulp_bound, model_exp
from helpers import write_report

pytestmark = pytest.mark.cuda

F32 = np.float32
NEG_FIRST, NEG_LAST = 0x80000000, 0xC2D00000   # -0 .. -104, ascending magnitude
POS_FIRST, POS_LAST = 0x00000000, 0x42B17217   # 0 .. 88.72283, the largest x with e^x <= FLT_MAX


def bits_off(gpu: np.ndarray, model: np.ndarray) -> int:
    same = (gpu.view(np.uint32) == model.view(np.uint32)) | (np.isnan(gpu) & np.isnan(model))
    return int(np.count_nonzero(~same))


def test_exp_bit_identical_to_model(cuda_ops):
    rng = np.random.default_rng(33)
    cases = {
        "special": np.array([0.0, -0.0, np.nan, -np.inf, np.inf, -104.0, -104.0001, -103.97, -87.33, -87.34,
                             -0.34657, 0.34657, 1e-30, -1e-30, 88.72283, 88.7229, 88.8, 89.0, -1e30, 1e30], F32),
        "random [-104, 0]": rng.integers(NEG_FIRST, NEG_LAST + 1, size=4_000_000, dtype=np.uint64)
                               .astype(np.uint32).view(F32),
        "random subnormal results": rng.uniform(-104.0, -87.3, size=1_000_000).astype(F32),
        "random (0, 88.8]": rng.uniform(0.0, 88.8, size=1_000_000).astype(F32),
        "random bit patterns": rng.integers(0, 2 ** 32, size=1_000_000, dtype=np.uint64).astype(np.uint32).view(F32),
    }
    rows, failed = [], []
    for name, x in cases.items():
        off = bits_off(cuda_ops.exp(x), model_exp(x))
        rows.append(f"{name:26} {x.size:10d} {off:14d}  {'ok' if off == 0 else 'FAIL'}")
        if off:
            failed.append((name, off))
    write_report("cuda_exp_vs_model", f"{'case':26} {'values':>10} {'bits_off_model':>14}", rows)
    assert not failed, f"GPU exp_rn differs from its fp32 model (D25: stop): {failed}"


def test_exp_exhaustive_within_derived_bound(cuda_ops):
    E, _ = derived_ulp_bound()
    rows, over = [], []
    for name, first, last in (("[-104, 0]", NEG_FIRST, NEG_LAST), ("[0, 88.72283]", POS_FIRST, POS_LAST)):
        s = cuda_ops.exp_sweep(first, last)
        assert s["count"] == last - first + 1
        frac = s["not_correctly_rounded"] / s["count"]
        ok = s["max_ulp"] <= E
        rows.append(f"{name:14} {s['count']:11d} {s['max_ulp']:9.4f} {E:7.4f} {s['worst_x']!r:>16} "
                    f"{s['not_correctly_rounded']:12d} {100 * frac:9.4f}%  {'ok' if ok else 'FAIL'}")
        if not ok:
            over.append((name, s))
    write_report("cuda_exp_exhaustive", f"{'range':14} {'floats':>11} {'max_ulp':>9} {'bound':>7} "
                 f"{'worst_x':>16} {'not_cr':>12} {'not_cr_%':>10}", rows)
    assert not over, over


def test_exp_exact_values(cuda_ops):
    y = cuda_ops.exp(np.array([0.0, -0.0, -np.inf, -105.0, np.inf, 100.0, np.nan], F32))
    assert y[0] == 1 and y[1] == 1      # exactly 1: the softmax's largest term
    assert y[2] == 0 and y[3] == 0 and y[4] == np.inf and y[5] == np.inf and np.isnan(y[6])


def test_exp_bad_arguments(cuda_ops):
    x = np.ones(4, F32)
    with pytest.raises(cops.OpError, match="exp_rn: need n >= 0"):
        cuda_ops._check(cuda_ops.lib.llm_cuda_exp(x, -1, x))
    with pytest.raises(cops.OpError, match="first_bits <= last_bits"):
        cuda_ops.exp_sweep(5, 4)
    assert cuda_ops.exp(np.zeros(0, F32)).shape == (0,)
