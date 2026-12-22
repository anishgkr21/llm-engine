"""CUDA residual add, x += y in fp32 (src/kernels/cuda_ops.cu, DESIGN.md D26 16b), through the
llm_cuda_ops bridge. One correctly rounded add per element, so the rule is exact: the GPU
equals numpy's float32 add (the same IEEE operation as the CPU forward pass's add_inplace)
bit for bit, special values and signed zeros included (NaN where numpy gives NaN).
Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import numpy as np
import pytest

import cops

pytestmark = pytest.mark.cuda


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    nan = np.isnan(a) & np.isnan(b)
    return bool(np.all((a.view(np.uint32) == b.view(np.uint32)) | nan)) and np.array_equal(np.isnan(a), np.isnan(b))


def test_add_is_bitwise_float32_add(cuda_ops):
    rng = np.random.default_rng(61)
    cases = {
        "residual-like [92, 2048]": (rng.standard_normal((92, 2048)) * 3, rng.standard_normal((92, 2048)) * 0.1),
        "wide exponents": (rng.standard_normal(100_000) * 10.0 ** rng.integers(-40, 38, 100_000),
                           rng.standard_normal(100_000) * 10.0 ** rng.integers(-40, 38, 100_000)),
        "n = 1": (np.array([1.0]), np.array([2.0 ** -24])),  # a tie: rounds to even
        "n = 257": (rng.standard_normal(257), rng.standard_normal(257)),
    }
    for name, (x, y) in cases.items():
        x, y = x.astype(np.float32), y.astype(np.float32)
        with np.errstate(over="ignore"):
            want = x + y
        assert same_bits(cuda_ops.add(x, y), want), name
    specials = np.array([0.0, -0.0, 1e-45, -1e-45, 3.4e38, -3.4e38, np.inf, -np.inf, np.nan], np.float32)
    x, y = np.repeat(specials, specials.size), np.tile(specials, specials.size)
    with np.errstate(over="ignore", invalid="ignore"):
        want = x + y
    assert same_bits(cuda_ops.add(x, y), want)
    assert cuda_ops.add(np.zeros(0, np.float32), np.zeros(0, np.float32)).size == 0


def test_add_bad_arguments(cuda_ops):
    import ctypes
    x = np.zeros(4, np.float32)
    with pytest.raises(cops.OpError, match="add_inplace: need n >= 0"):
        cuda_ops._check(cuda_ops.lib.llm_cuda_add_inplace(x, x, -1))
    lib = ctypes.CDLL(str(cuda_ops.path))  # untyped, to pass NULL
    assert lib.llm_cuda_add_inplace(None, x.ctypes.data, ctypes.c_int64(4)) != 0
    assert "add_inplace: null pointer" in cuda_ops.lib.llm_cuda_last_error().decode()
