"""ctypes bindings for the C ops bridge (src/kernels/c_api.h, DESIGN.md D13).

Each wrapper takes numpy arrays, checks shapes on the Python side, allocates the
output, and raises OpError with the C++ message if the op fails.

Build first: cmake --build build   (or set LLM_BUILD_DIR).
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ABI_VERSION = 10  # must match LLM_ABI_VERSION in c_api.h
LIB_NAMES = ("libllm_ops.dll", "llm_ops.dll", "libllm_ops.so", "libllm_ops.dylib")

_F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
_I32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_c_int, _c_float = ctypes.c_int, ctypes.c_float


class OpError(RuntimeError):
    """A C op returned an error code."""


BUILD = Path(os.environ.get("LLM_BUILD_DIR", REPO / "build"))
CUDA_REQUESTED = os.environ.get("LLM_CUDA") == "1"  # run.sh exports it (D21)


def cuda_unavailable(why: str):
    """Skip a CUDA test when the CUDA build was not requested (Windows, CPU runs);
    fail it when it was (LLM_CUDA=1), so a GPU run cannot pass by skipping (D21)."""
    import pytest
    if CUDA_REQUESTED:
        pytest.fail(f"LLM_CUDA=1 but {why}")
    pytest.skip(f"{why} (CUDA build not requested: LLM_CUDA is not 1)")


CUDA_ABI_VERSION = 12  # must match LLM_CUDA_ABI_VERSION in cuda_c_api.h
CUDA_LIB_NAMES = ("libllm_cuda_ops.so",)  # Linux only: nvcc does not work with MinGW (D21)


def find_cuda_library() -> Path | None:
    for name in CUDA_LIB_NAMES:
        if (BUILD / name).is_file():
            return BUILD / name
    return None


class CudaOps:
    """The CUDA ops bridge (src/kernels/cuda_c_api.h, D22). Same wrappers and shapes as
    Ops; each call copies its inputs to the GPU, runs the kernel and copies back."""

    def __init__(self, path: Path):
        self.path = path
        lib = ctypes.CDLL(str(path))
        lib.llm_cuda_abi_version.argtypes, lib.llm_cuda_abi_version.restype = [], _c_int
        lib.llm_cuda_last_error.argtypes, lib.llm_cuda_last_error.restype = [], ctypes.c_char_p
        lib.llm_cuda_embed.argtypes = [_F32, _c_int, _c_int, _I32, _c_int, _F32]
        lib.llm_cuda_rmsnorm.argtypes = [_F32, _F32, _c_int, _c_int, _c_float, _F32]
        lib.llm_cuda_silu_mul.argtypes = [_F32, _F32, ctypes.c_int64, _F32]
        lib.llm_cuda_matmul.argtypes = [_F32, _F32, _c_int, _c_int, _c_int, _F32]
        lib.llm_cuda_add_inplace.argtypes = [_F32, _F32, ctypes.c_int64]
        lib.llm_cuda_rope_apply.argtypes = [_F32, _c_int, _c_int, _c_int, _F32, _F32]
        lib.llm_cuda_exp.argtypes = [_F32, ctypes.c_int64, _F32]
        lib.llm_cuda_attention.argtypes = [_F32, _F32, _F32, _c_int, _c_int, _c_int, _c_int, _c_int, _F32]
        lib.llm_cuda_kv_cache_attention.argtypes = [ctypes.c_void_p, _c_int, _F32, _c_int, _c_int, _c_int, _F32]
        _pi64 = ctypes.POINTER(ctypes.c_int64)
        lib.llm_cuda_exp_sweep.argtypes = [ctypes.c_uint32, ctypes.c_uint32, _pi64, ctypes.POINTER(ctypes.c_double),
                                           ctypes.POINTER(ctypes.c_uint32), _pi64]
        _h = ctypes.c_void_p
        lib.llm_cuda_kv_cache_create.argtypes = [_c_int, _c_int, _c_int, _c_int, ctypes.POINTER(_h)]
        lib.llm_cuda_kv_cache_destroy.argtypes, lib.llm_cuda_kv_cache_destroy.restype = [_h], None
        lib.llm_cuda_kv_cache_write.argtypes = [_h, _c_int, _c_int, _c_int, _F32, _F32]
        lib.llm_cuda_kv_cache_advance.argtypes = [_h, _c_int]
        lib.llm_cuda_kv_cache_length.argtypes = [_h]
        lib.llm_cuda_kv_cache_bytes.argtypes, lib.llm_cuda_kv_cache_bytes.restype = [_h], ctypes.c_int64
        lib.llm_cuda_kv_cache_read.argtypes = [_h, _c_int, _c_int, _c_int, _F32, _F32]
        _p = ctypes.c_void_p
        lib.llm_cuda_model_load.argtypes = [ctypes.c_char_p, _c_int, ctypes.POINTER(_h)]
        lib.llm_cuda_model_destroy.argtypes, lib.llm_cuda_model_destroy.restype = [_h], None
        lib.llm_cuda_model_forward.argtypes = [_h, _I32, _c_int, _c_int, _c_int, _p, TRACE_FN, _p]
        lib.llm_cuda_model_run_layer.argtypes = [_h, _c_int, _F32, _c_int, _c_int, TRACE_FN, _p]
        lib.llm_cuda_model_run_head.argtypes = [_h, _F32, _c_int, _F32, TRACE_FN, _p]
        lib.llm_cuda_model_reset.argtypes = [_h]
        lib.llm_cuda_model_cache_length.argtypes = [_h]
        lib.llm_cuda_model_generate_greedy.argtypes = [_h, _I32, _c_int, _c_int, _I32, _c_int, _I32, _F32,
                                                       ctypes.POINTER(_c_int), ctypes.POINTER(_c_int)]
        if lib.llm_cuda_abi_version() != CUDA_ABI_VERSION:
            raise OpError(f"{path}: ABI version {lib.llm_cuda_abi_version()}, expected {CUDA_ABI_VERSION}")
        self.lib = lib

    def _check(self, rc: int) -> None:
        if rc != 0:
            raise OpError(self.lib.llm_cuda_last_error().decode())

    def embed(self, table: np.ndarray, tokens) -> np.ndarray:
        table = np.ascontiguousarray(table, dtype=np.float32)
        tokens = np.ascontiguousarray(tokens, dtype=np.int32)
        assert table.ndim == 2 and tokens.ndim == 1
        out = np.empty((tokens.size, table.shape[1]), dtype=np.float32)
        self._check(self.lib.llm_cuda_embed(table, table.shape[0], table.shape[1], tokens, tokens.size, out))
        return out

    def rmsnorm(self, x: np.ndarray, w: np.ndarray, eps: float, inplace: bool = False) -> np.ndarray:
        """x [T, dim], w [dim] -> [T, dim]. inplace=True passes out == x, so the kernel
        runs in place on the device; x itself is then overwritten."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        w = np.ascontiguousarray(w, dtype=np.float32)
        assert x.ndim == 2 and w.shape == (x.shape[1],), (x.shape, w.shape)
        out = x if inplace else np.empty_like(x)
        self._check(self.lib.llm_cuda_rmsnorm(x, w, x.shape[0], x.shape[1], eps, out))
        return out

    def silu_mul(self, gate: np.ndarray, up: np.ndarray, into: str | None = None) -> np.ndarray:
        """silu(gate) * up, elementwise, any shape. into="gate" or "up" passes that array
        as out, so the kernel writes into the matching device buffer."""
        gate = np.ascontiguousarray(gate, dtype=np.float32)
        up = np.ascontiguousarray(up, dtype=np.float32)
        assert gate.shape == up.shape
        out = {"gate": gate, "up": up, None: None}[into]
        if out is None:
            out = np.empty_like(gate)
        self._check(self.lib.llm_cuda_silu_mul(gate, up, gate.size, out))
        return out

    def add(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """x + y in fp32 by the residual-add kernel (D26 16b), any shape; x is not modified."""
        out = np.array(x, dtype=np.float32, order="C", copy=True)
        y = np.ascontiguousarray(y, dtype=np.float32)
        assert out.shape == y.shape
        self._check(self.lib.llm_cuda_add_inplace(out, y, out.size))
        return out

    def matmul(self, x: np.ndarray, W: np.ndarray) -> np.ndarray:
        """x [T, in], W [out, in] -> x @ W.T, shape [T, out]."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        W = np.ascontiguousarray(W, dtype=np.float32)
        assert x.ndim == 2 and W.ndim == 2 and x.shape[1] == W.shape[1], (x.shape, W.shape)
        y = np.empty((x.shape[0], W.shape[0]), dtype=np.float32)
        self._check(self.lib.llm_cuda_matmul(x, W, x.shape[0], x.shape[1], W.shape[0], y))
        return y

    def rope_apply(self, x: np.ndarray, n_heads: int, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        """x [T, n_heads * head_dim] -> rotated copy, as Ops.rope_apply."""
        out = np.array(x, dtype=np.float32, order="C", copy=True)
        cos = np.ascontiguousarray(cos, dtype=np.float32)
        sin = np.ascontiguousarray(sin, dtype=np.float32)
        T, head_dim = out.shape[0], cos.shape[1]
        assert out.shape == (T, n_heads * head_dim) and cos.shape == sin.shape == (T, head_dim)
        self._check(self.lib.llm_cuda_rope_apply(out, T, n_heads, head_dim, cos, sin))
        return out

    def attention(self, q: np.ndarray, k: np.ndarray, v: np.ndarray, start_pos: int, n_heads: int,
                  n_kv_heads: int, inplace: bool = False) -> np.ndarray:
        """As Ops.attention. inplace=True passes out == q (q is then overwritten)."""
        q = np.ascontiguousarray(q, dtype=np.float32)
        T = q.shape[0]
        head_dim = q.shape[1] // n_heads
        k = np.ascontiguousarray(k, dtype=np.float32).reshape(-1, n_kv_heads * head_dim)
        v = np.ascontiguousarray(v, dtype=np.float32).reshape(-1, n_kv_heads * head_dim)
        assert q.shape == (T, n_heads * head_dim) and k.shape == v.shape and k.shape[0] >= start_pos + T
        out = q if inplace else np.empty_like(q)
        self._check(self.lib.llm_cuda_attention(q, k, v, T, start_pos, n_heads, n_kv_heads, head_dim, out))
        return out

    def cache_attention(self, cache: "KVCache", layer: int, q: np.ndarray, start_pos: int, n_heads: int) -> np.ndarray:
        """Attention over one layer of a GPU KV cache (CudaOps.kv_cache), reading its device memory."""
        q = np.ascontiguousarray(q, dtype=np.float32)
        out = np.empty_like(q)
        self._check(self.lib.llm_cuda_kv_cache_attention(cache.handle, layer, q, q.shape[0], start_pos, n_heads, out))
        return out

    def exp(self, x: np.ndarray) -> np.ndarray:
        """exp_rn elementwise (D25), any shape."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        y = np.empty_like(x)
        self._check(self.lib.llm_cuda_exp(x, x.size, y))
        return y

    def exp_sweep(self, first_bits: int, last_bits: int) -> dict:
        """Every float with bits in [first_bits, last_bits] through exp_rn, against double exp."""
        count, worst, bad = ctypes.c_int64(), ctypes.c_uint32(), ctypes.c_int64()
        max_ulp = ctypes.c_double()
        self._check(self.lib.llm_cuda_exp_sweep(first_bits, last_bits, ctypes.byref(count), ctypes.byref(max_ulp),
                                                ctypes.byref(worst), ctypes.byref(bad)))
        x = float(np.array(worst.value, dtype=np.uint32).view(np.float32))
        return dict(count=count.value, max_ulp=max_ulp.value, worst_x=x, not_correctly_rounded=bad.value)

    def kv_cache(self, n_layers: int, max_seq: int, n_kv_heads: int, head_dim: int) -> "KVCache":
        """The GPU cache, with the same Python interface as Ops.kv_cache."""
        return KVCache(self, n_layers, max_seq, n_kv_heads, head_dim, prefix="llm_cuda_kv_cache_")

    def model(self, path, max_seq: int = 2048) -> "Model":
        """llm::GpuModel over a model.bin (D26), with the same Python interface as Model."""
        return Model(self, path, max_seq, prefix="llm_cuda_model_")


def cuda_exe(name: str) -> Path:
    """A program built only with -DLLM_CUDA=ON, e.g. llm_device_info."""
    for n in (f"{name}.exe", name):
        if (BUILD / n).is_file():
            return BUILD / n
    cuda_unavailable(f"{name} is not built in {BUILD}")


# void (*)(void* user, const char* name, const float* data, int rows, int cols)
TRACE_FN = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_float),
                            ctypes.c_int, ctypes.c_int)
_NO_TRACE = TRACE_FN()  # NULL function pointer


def find_library() -> Path | None:
    build = Path(os.environ.get("LLM_BUILD_DIR", REPO / "build"))
    for name in LIB_NAMES:
        if (build / name).is_file():
            return build / name
    return None


class Ops:
    def __init__(self, path: Path):
        self.path = path
        lib = ctypes.CDLL(str(path))
        lib.llm_abi_version.argtypes, lib.llm_abi_version.restype = [], _c_int
        lib.llm_last_error.argtypes, lib.llm_last_error.restype = [], ctypes.c_char_p
        lib.llm_embed.argtypes = [_F32, _c_int, _c_int, _I32, _c_int, _F32]
        lib.llm_rmsnorm.argtypes = [_F32, _F32, _c_int, _c_int, _c_float, _F32]
        lib.llm_matmul.argtypes = [_F32, _F32, _c_int, _c_int, _c_int, _F32]
        lib.llm_silu_mul.argtypes = [_F32, _F32, ctypes.c_int64, _F32]
        lib.llm_rope_inv_freq.argtypes = [_c_int, _c_float, _c_int, _c_float, _c_float, _c_float, _c_int, _F32]
        lib.llm_rope_cos_sin.argtypes = [_F32, _c_int, _c_int, _c_int, _F32, _F32]
        lib.llm_rope_apply.argtypes = [_F32, _c_int, _c_int, _c_int, _F32, _F32]
        lib.llm_attention.argtypes = [_F32, _F32, _F32, _c_int, _c_int, _c_int, _c_int, _c_int, _F32]
        _h = ctypes.c_void_p
        lib.llm_kv_cache_create.argtypes = [_c_int, _c_int, _c_int, _c_int, ctypes.POINTER(_h)]
        lib.llm_kv_cache_destroy.argtypes, lib.llm_kv_cache_destroy.restype = [_h], None
        lib.llm_kv_cache_write.argtypes = [_h, _c_int, _c_int, _c_int, _F32, _F32]
        lib.llm_kv_cache_advance.argtypes = [_h, _c_int]
        lib.llm_kv_cache_length.argtypes = [_h]
        lib.llm_kv_cache_bytes.argtypes, lib.llm_kv_cache_bytes.restype = [_h], ctypes.c_int64
        lib.llm_kv_cache_read.argtypes = [_h, _c_int, _c_int, _c_int, _F32, _F32]
        _p = ctypes.c_void_p  # nullable array pointer (ndpointer rejects None)
        lib.llm_model_load.argtypes = [ctypes.c_char_p, _c_int, ctypes.POINTER(_h)]
        lib.llm_model_destroy.argtypes, lib.llm_model_destroy.restype = [_h], None
        lib.llm_model_forward.argtypes = [_h, _I32, _c_int, _c_int, _c_int, _p, TRACE_FN, _p]
        lib.llm_model_run_layer.argtypes = [_h, _c_int, _F32, _c_int, _c_int, TRACE_FN, _p]
        lib.llm_model_run_head.argtypes = [_h, _F32, _c_int, _F32, TRACE_FN, _p]
        lib.llm_model_reset.argtypes = [_h]
        lib.llm_model_cache_length.argtypes = [_h]
        lib.llm_model_generate_greedy.argtypes = [_h, _I32, _c_int, _c_int, _I32, _c_int, _I32, _F32,
                                                  ctypes.POINTER(_c_int), ctypes.POINTER(_c_int)]
        _i64p = ctypes.POINTER(ctypes.c_int64)
        lib.llm_tokenizer_load.argtypes = [ctypes.c_char_p, ctypes.POINTER(_h)]
        lib.llm_tokenizer_destroy.argtypes, lib.llm_tokenizer_destroy.restype = [_h], None
        lib.llm_tokenizer_n_tokens.argtypes = [_h]
        lib.llm_tokenizer_decode.argtypes = [_h, _I32, _c_int, _c_int, ctypes.c_char_p, ctypes.c_int64, _i64p]
        lib.llm_tokenizer_stream_decode.argtypes = [_h, _I32, _c_int, _c_int, ctypes.c_char_p,
                                                    ctypes.c_int64, _i64p]
        lib.llm_set_num_threads.argtypes = [_c_int]
        lib.llm_get_max_threads.argtypes = []
        _u64 = ctypes.c_uint64
        _U64 = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
        lib.llm_philox4x64.argtypes = [_U64, _U64, _U64]
        lib.llm_philox_uniform.argtypes = [_u64, _u64, _u64, ctypes.c_int64,
                                           np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")]
        _F64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        lib.llm_apply_temperature.argtypes = [_F32, _c_int, _c_float, _F32]
        lib.llm_filter_logits.argtypes = [_F32, _c_int, _c_float, _c_int, ctypes.c_double, _I32, _F64,
                                          ctypes.POINTER(_c_int)]
        lib.llm_sample.argtypes = [_F32, _c_int, _c_float, _c_int, ctypes.c_double, _u64, _u64, _u64,
                                   ctypes.c_int64, _I32]
        lib.llm_model_generate_sample.argtypes = [_h, _I32, _c_int, _c_int, _I32, _c_int, _c_float, _c_int,
                                                  ctypes.c_double, _u64, _u64, _I32, _F64, _I32,
                                                  ctypes.POINTER(_c_int), ctypes.POINTER(_c_int)]
        for f in (lib.llm_embed, lib.llm_rmsnorm, lib.llm_matmul, lib.llm_silu_mul,
                  lib.llm_rope_inv_freq, lib.llm_rope_cos_sin, lib.llm_rope_apply, lib.llm_attention,
                  lib.llm_kv_cache_create, lib.llm_kv_cache_write, lib.llm_kv_cache_advance,
                  lib.llm_kv_cache_length, lib.llm_kv_cache_read,
                  lib.llm_model_load, lib.llm_model_forward, lib.llm_model_run_layer,
                  lib.llm_model_run_head, lib.llm_model_reset, lib.llm_model_cache_length,
                  lib.llm_model_generate_greedy,
                  lib.llm_tokenizer_load, lib.llm_tokenizer_n_tokens, lib.llm_tokenizer_decode,
                  lib.llm_tokenizer_stream_decode,
                  lib.llm_set_num_threads, lib.llm_get_max_threads,
                  lib.llm_philox4x64, lib.llm_philox_uniform,
                  lib.llm_apply_temperature, lib.llm_filter_logits, lib.llm_sample,
                  lib.llm_model_generate_sample):
            f.restype = _c_int
        self.lib = lib
        if lib.llm_abi_version() != ABI_VERSION:
            raise OpError(f"{path}: ABI version {lib.llm_abi_version()}, expected {ABI_VERSION}")

    def _check(self, rc: int) -> None:
        if rc != 0:
            raise OpError(self.lib.llm_last_error().decode())

    def embed(self, table: np.ndarray, tokens) -> np.ndarray:
        """table [vocab, dim] f32, tokens [T] -> [T, dim]."""
        table = np.ascontiguousarray(table, dtype=np.float32)  # no copy if already f32 + contiguous
        tokens = np.ascontiguousarray(tokens, dtype=np.int32)
        assert table.ndim == 2 and tokens.ndim == 1
        out = np.empty((tokens.size, table.shape[1]), dtype=np.float32)
        self._check(self.lib.llm_embed(table, table.shape[0], table.shape[1], tokens, tokens.size, out))
        return out

    def rmsnorm(self, x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
        """x [T, dim], w [dim] -> [T, dim]."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        w = np.ascontiguousarray(w, dtype=np.float32)
        assert x.ndim == 2 and w.shape == (x.shape[1],), (x.shape, w.shape)
        out = np.empty_like(x)
        self._check(self.lib.llm_rmsnorm(x, w, x.shape[0], x.shape[1], eps, out))
        return out

    def matmul(self, x: np.ndarray, W: np.ndarray) -> np.ndarray:
        """x [T, in], W [out, in] -> x @ W.T, shape [T, out]."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        W = np.ascontiguousarray(W, dtype=np.float32)
        assert x.ndim == 2 and W.ndim == 2 and W.shape[1] == x.shape[1], (x.shape, W.shape)
        y = np.empty((x.shape[0], W.shape[0]), dtype=np.float32)
        self._check(self.lib.llm_matmul(x, W, x.shape[0], x.shape[1], W.shape[0], y))
        return y

    def silu_mul(self, gate: np.ndarray, up: np.ndarray) -> np.ndarray:
        """silu(gate) * up, elementwise, any shape."""
        gate = np.ascontiguousarray(gate, dtype=np.float32)
        up = np.ascontiguousarray(up, dtype=np.float32)
        assert gate.shape == up.shape
        out = np.empty_like(gate)
        self._check(self.lib.llm_silu_mul(gate, up, gate.size, out))
        return out

    def rope_inv_freq(self, head_dim: int, theta: float, scaling_type: int = 0, factor: float = 0.0,
                      low_freq_factor: float = 0.0, high_freq_factor: float = 0.0,
                      orig_max_pos: int = 0) -> np.ndarray:
        out = np.empty(head_dim // 2, dtype=np.float32)
        self._check(self.lib.llm_rope_inv_freq(head_dim, theta, scaling_type, factor, low_freq_factor,
                                               high_freq_factor, orig_max_pos, out))
        return out

    def rope_inv_freq_for(self, cfg) -> np.ndarray:
        """inv_freq from a llmbin.ModelConfig: exactly the values stored in model.bin."""
        return self.rope_inv_freq(cfg.head_dim, cfg.rope_theta, cfg.rope_scaling_type, cfg.rope_factor,
                                  cfg.rope_low_freq_factor, cfg.rope_high_freq_factor, cfg.rope_orig_max_pos)

    def rope_cos_sin(self, inv_freq: np.ndarray, start_pos: int, T: int) -> tuple[np.ndarray, np.ndarray]:
        """-> cos, sin, each [T, head_dim]."""
        inv_freq = np.ascontiguousarray(inv_freq, dtype=np.float32)
        head_dim = 2 * inv_freq.size
        cos = np.empty((T, head_dim), dtype=np.float32)
        sin = np.empty((T, head_dim), dtype=np.float32)
        self._check(self.lib.llm_rope_cos_sin(inv_freq, head_dim, start_pos, T, cos, sin))
        return cos, sin

    def rope_apply(self, x: np.ndarray, n_heads: int, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        """x [T, n_heads * head_dim] -> rotated copy (the C op works in place)."""
        out = np.array(x, dtype=np.float32, order="C", copy=True)
        cos = np.ascontiguousarray(cos, dtype=np.float32)
        sin = np.ascontiguousarray(sin, dtype=np.float32)
        T, head_dim = out.shape[0], cos.shape[1]
        assert out.shape == (T, n_heads * head_dim) and cos.shape == sin.shape == (T, head_dim)
        self._check(self.lib.llm_rope_apply(out, T, n_heads, head_dim, cos, sin))
        return out

    def attention(self, q: np.ndarray, k: np.ndarray, v: np.ndarray, start_pos: int,
                  n_heads: int, n_kv_heads: int) -> np.ndarray:
        """q [T, n_heads*hd]; k, v [>= start_pos+T, n_kv_heads, hd] (or flattened rows)."""
        q = np.ascontiguousarray(q, dtype=np.float32)
        T = q.shape[0]
        head_dim = q.shape[1] // n_heads
        k = np.ascontiguousarray(k, dtype=np.float32).reshape(-1, n_kv_heads * head_dim)
        v = np.ascontiguousarray(v, dtype=np.float32).reshape(-1, n_kv_heads * head_dim)
        assert q.shape == (T, n_heads * head_dim) and k.shape == v.shape and k.shape[0] >= start_pos + T
        out = np.empty_like(q)
        self._check(self.lib.llm_attention(q, k, v, T, start_pos, n_heads, n_kv_heads, head_dim, out))
        return out

    def kv_cache(self, n_layers: int, max_seq: int, n_kv_heads: int, head_dim: int) -> "KVCache":
        return KVCache(self, n_layers, max_seq, n_kv_heads, head_dim)

    def set_num_threads(self, n: int) -> None:
        self._check(self.lib.llm_set_num_threads(n))

    def max_threads(self) -> int:
        return self.lib.llm_get_max_threads()

    def philox4x64(self, counter, key) -> list[int]:
        """One Philox4x64-10 block: 4 words for counter (4 words) and key (2 words)."""
        c = np.array(counter, dtype=np.uint64)
        k = np.array(key, dtype=np.uint64)
        assert c.shape == (4,) and k.shape == (2,)
        out = np.empty(4, dtype=np.uint64)
        self._check(self.lib.llm_philox4x64(c, k, out))
        return [int(x) for x in out]

    def philox_uniform(self, seed: int, stream: int, step0: int, n: int) -> np.ndarray:
        """[n] f64: the sampler's uniform draws for steps step0 .. step0+n-1."""
        out = np.empty(n, dtype=np.float64)
        self._check(self.lib.llm_philox_uniform(seed, stream, step0, n, out))
        return out

    def apply_temperature(self, logits: np.ndarray, temperature: float) -> np.ndarray:
        """[n] f32 -> logits / float32(temperature), as computed in C++."""
        x = np.ascontiguousarray(logits, dtype=np.float32)
        assert x.ndim == 1
        out = np.empty_like(x)
        self._check(self.lib.llm_apply_temperature(x, x.size, temperature, out))
        return out

    def filter_logits(self, logits: np.ndarray, temperature: float = 1.0, top_k: int = 0,
                      top_p: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        """[n] f32 -> (kept ids most likely first [m] i32, their probabilities [m] f64)."""
        x = np.ascontiguousarray(logits, dtype=np.float32)
        assert x.ndim == 1
        ids = np.empty(x.size, dtype=np.int32)
        probs = np.empty(x.size, dtype=np.float64)
        m = _c_int()
        self._check(self.lib.llm_filter_logits(x, x.size, temperature, top_k, top_p, ids, probs,
                                               ctypes.byref(m)))
        return ids[:m.value].copy(), probs[:m.value].copy()

    def sample(self, logits: np.ndarray, temperature: float, top_k: int = 0, top_p: float = 1.0,
               seed: int = 0, stream: int = 0, step0: int = 0, count: int = 1) -> np.ndarray:
        """[count] i32: the tokens drawn at steps step0 .. step0+count-1 from one logit row."""
        x = np.ascontiguousarray(logits, dtype=np.float32)
        assert x.ndim == 1
        out = np.empty(count, dtype=np.int32)
        self._check(self.lib.llm_sample(x, x.size, temperature, top_k, top_p, seed, stream, step0, count, out))
        return out


class KVCache:
    """Owns an llm_kv_cache handle (or, with prefix "llm_cuda_kv_cache_", the GPU cache's
    llm_cuda_kv_cache handle); use as a context manager (or call close())."""

    def __init__(self, ops, n_layers: int, max_seq: int, n_kv_heads: int, head_dim: int,
                 prefix: str = "llm_kv_cache_"):
        self.ops, self.kv_dim = ops, n_kv_heads * head_dim
        self.fn = lambda name: getattr(ops.lib, prefix + name)
        self.handle = ctypes.c_void_p()
        ops._check(self.fn("create")(n_layers, max_seq, n_kv_heads, head_dim, ctypes.byref(self.handle)))

    def write(self, layer: int, start_pos: int, k_rows: np.ndarray, v_rows: np.ndarray) -> None:
        k = np.ascontiguousarray(k_rows, dtype=np.float32).reshape(-1, self.kv_dim)
        v = np.ascontiguousarray(v_rows, dtype=np.float32).reshape(-1, self.kv_dim)
        self.ops._check(self.fn("write")(self.handle, layer, start_pos, k.shape[0], k, v))

    def advance(self, T: int) -> None:
        self.ops._check(self.fn("advance")(self.handle, T))

    @property
    def length(self) -> int:
        return self.fn("length")(self.handle)

    @property
    def bytes(self) -> int:
        return self.fn("bytes")(self.handle)

    def read(self, layer: int, start_pos: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        k = np.empty((n, self.kv_dim), dtype=np.float32)
        v = np.empty((n, self.kv_dim), dtype=np.float32)
        self.ops._check(self.fn("read")(self.handle, layer, start_pos, n, k, v))
        return k, v

    def close(self) -> None:
        if self.handle:
            self.fn("destroy")(self.handle)
            self.handle = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


class Model:
    """llm::CpuModel over a model.bin (the whole file is read into RAM: ~5 GB for the
    1B models), or with prefix "llm_cuda_model_" (CudaOps.model) llm::GpuModel, whose
    weights live on the GPU. Use as a context manager so the memory is released promptly.

    Traced calls return (result, trace) where trace maps checkpoint name -> a copy of
    the [rows, cols] array the C++ side reported."""

    def __init__(self, ops, path, max_seq: int = 2048, prefix: str = "llm_model_"):
        import llmbin  # tools/, on sys.path in the tests
        self.ops, self.config = ops, llmbin.read(path).config
        self.fn = lambda name: getattr(ops.lib, prefix + name)
        self.handle = ctypes.c_void_p()
        ops._check(self.fn("load")(os.fsencode(path), max_seq, ctypes.byref(self.handle)))

    @staticmethod
    def _tracer(enabled: bool):
        trace: dict[str, np.ndarray] = {}
        if not enabled:
            return trace, _NO_TRACE

        def cb(_user, name, data, rows, cols):
            trace[name.decode()] = np.ctypeslib.as_array(data, shape=(rows, cols)).copy()
        return trace, TRACE_FN(cb)

    def forward(self, tokens, start_pos: int, all_positions: bool = False, logits: bool = True,
                trace: bool = False):
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        rows = len(toks) if all_positions else 1
        out = np.empty((rows, self.config.vocab_size), dtype=np.float32) if logits else None
        tr, fn = self._tracer(trace)
        self.ops._check(self.fn("forward")(
            self.handle, toks, len(toks), start_pos, int(all_positions),
            out.ctypes.data if out is not None else None, fn, None))
        return (out, tr) if trace else out

    def run_layer(self, layer: int, x: np.ndarray, start_pos: int = 0, trace: bool = False):
        x = np.array(x, dtype=np.float32, order="C", copy=True)
        tr, fn = self._tracer(trace)
        self.ops._check(self.fn("run_layer")(self.handle, layer, x, x.shape[0], start_pos,
                                                         fn, None))
        return (x, tr) if trace else x

    def run_head(self, x: np.ndarray, trace: bool = False):
        x = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty((x.shape[0], self.config.vocab_size), dtype=np.float32)
        tr, fn = self._tracer(trace)
        self.ops._check(self.fn("run_head")(self.handle, x, x.shape[0], out, fn, None))
        return (out, tr) if trace else out

    def reset(self) -> None:
        self.ops._check(self.fn("reset")(self.handle))

    def generate_greedy(self, prompt, max_new: int, stop_ids=()) -> tuple[list[int], list[float], bool]:
        """(generated ids, top-2 logit gap per step, stopped at a stop id)."""
        prompt = np.ascontiguousarray(prompt, dtype=np.int32)
        stop = np.ascontiguousarray(list(stop_ids) or [0], dtype=np.int32)
        toks = np.zeros(max(max_new, 1), dtype=np.int32)
        gaps = np.zeros(max(max_new, 1), dtype=np.float32)
        n, stopped = _c_int(), _c_int()
        self.ops._check(self.fn("generate_greedy")(
            self.handle, prompt, len(prompt), max_new, stop, len(stop_ids), toks, gaps,
            ctypes.byref(n), ctypes.byref(stopped)))
        return toks[:n.value].tolist(), gaps[:n.value].tolist(), bool(stopped.value)

    def generate_sample(self, prompt, max_new: int, stop_ids=(), temperature: float = 1.0, top_k: int = 0,
                        top_p: float = 1.0, seed: int = 0, stream: int = 0):
        """(generated ids, chosen token's probability per step, kept tokens per step, stopped)."""
        prompt = np.ascontiguousarray(prompt, dtype=np.int32)
        stop = np.ascontiguousarray(list(stop_ids) or [0], dtype=np.int32)
        size = max(max_new, 1)
        toks, probs, kept = np.zeros(size, np.int32), np.zeros(size, np.float64), np.zeros(size, np.int32)
        n, stopped = _c_int(), _c_int()
        self.ops._check(self.fn("generate_sample")(
            self.handle, prompt, len(prompt), max_new, stop, len(stop_ids), temperature, top_k, top_p,
            seed, stream, toks, probs, kept, ctypes.byref(n), ctypes.byref(stopped)))
        k = n.value
        return toks[:k].tolist(), probs[:k].tolist(), kept[:k].tolist(), bool(stopped.value)

    @property
    def cache_length(self) -> int:
        return self.fn("cache_length")(self.handle)

    def close(self) -> None:
        if self.handle:
            self.fn("destroy")(self.handle)
            self.handle = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


class Tokenizer:
    """llm::Tokenizer over a tokenizer.bin (decoding only). Returns bytes, not str:
    a token sequence need not be valid UTF-8."""

    def __init__(self, ops: Ops, path):
        self.ops = ops
        self.handle = ctypes.c_void_p()
        ops._check(ops.lib.llm_tokenizer_load(os.fsencode(path), ctypes.byref(self.handle)))

    @property
    def n_tokens(self) -> int:
        return self.ops.lib.llm_tokenizer_n_tokens(self.handle)

    def decode(self, ids, skip_special: bool = False) -> bytes:
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        n = ctypes.c_int64()
        self.ops._check(self.ops.lib.llm_tokenizer_decode(self.handle, ids, len(ids), int(skip_special),
                                                          None, 0, ctypes.byref(n)))
        buf = ctypes.create_string_buffer(max(n.value, 1))
        self.ops._check(self.ops.lib.llm_tokenizer_decode(self.handle, ids, len(ids), int(skip_special),
                                                          buf, n.value, ctypes.byref(n)))
        return buf.raw[:n.value]

    def stream_decode(self, ids, skip_special: bool = False) -> list[bytes]:
        """The chunks a streaming decoder emits: one per id, then the final flush."""
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        total = len(self.decode(ids, skip_special))
        lens = (ctypes.c_int64 * (len(ids) + 1))()
        buf = ctypes.create_string_buffer(max(total, 1))
        self.ops._check(self.ops.lib.llm_tokenizer_stream_decode(
            self.handle, ids, len(ids), int(skip_special), buf, total, lens))
        out, pos = [], 0
        for n in lens:
            out.append(buf.raw[pos:pos + n])
            pos += n
        return out

    def close(self) -> None:
        if self.handle:
            self.ops.lib.llm_tokenizer_destroy(self.handle)
            self.handle = ctypes.c_void_p()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()
