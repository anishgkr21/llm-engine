"""KV cache in GPU memory (src/runtime/device_kv_cache.h, DESIGN.md D25 14b) through the
llm_cuda_ops bridge, against the CPU cache (D14).

The rule (approved 2026-12-21, set before measuring): every read is bit-identical to the
CPU cache after the same calls, and every call the CPU cache rejects is rejected with the
same return code and message. A cache only copies, so any difference is a bug.
Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.cuda


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


@pytest.mark.parametrize("shape", [(16, 2048, 8, 64), (22, 2048, 4, 64)], ids=["Llama-3.2-1B", "TinyLlama"])
def test_gpu_cache_size_matches_cpu(cuda_ops, ops, shape):
    with cuda_ops.kv_cache(*shape) as g, ops.kv_cache(*shape) as c:
        n_layers, max_seq, n_kv, hd = shape
        assert g.bytes == c.bytes == 2 * n_layers * max_seq * n_kv * hd * 4
        assert g.length == c.length == 0


def test_gpu_cache_reads_back_what_cpu_cache_holds(cuda_ops, ops):
    """Prefill, decode steps and an empty write, on both caches. Layer 2 is skipped for the
    last step, so its last position holds the zeros both caches start with."""
    rng = np.random.default_rng(29)
    n_layers, max_seq, n_kv, hd = 3, 40, 2, 8
    with cuda_ops.kv_cache(n_layers, max_seq, n_kv, hd) as g, ops.kv_cache(n_layers, max_seq, n_kv, hd) as c:
        def step(start: int, T: int, skip_layer: int | None = None):
            for layer in range(n_layers):
                if layer == skip_layer:
                    continue
                k = rng.standard_normal((T, n_kv * hd)).astype(np.float32)
                v = rng.standard_normal((T, n_kv * hd)).astype(np.float32)
                if T:
                    k[0, 0] = np.nan  # a NaN is stored as is
                g.write(layer, start, k, v)
                c.write(layer, start, k, v)
            g.advance(T)
            c.advance(T)

        step(0, 13)
        for pos in range(13, 17):
            step(pos, 1)
        step(17, 0)
        step(17, 1, skip_layer=2)
        assert g.length == c.length == 18
        for layer in range(n_layers):
            gk, gv = g.read(layer, 0, 18)
            ck, cv = c.read(layer, 0, 18)
            assert same_bits(gk, ck) and same_bits(gv, cv), layer
            pk, pv = g.read(layer, 5, 7)  # a read from the middle
            assert same_bits(pk, ck[5:12]) and same_bits(pv, cv[5:12]), layer
        assert not np.any(g.read(2, 17, 1)[0])  # zeros, never written


def test_gpu_cache_rejects_what_cpu_cache_rejects(cuda_ops, ops):
    import ctypes

    kv = np.zeros((4, 2 * 8), dtype=np.float32)
    calls = [  # (name, args after the handle)
        ("write", (0, 1, 1, kv, kv)),   # gap: length is 0
        ("write", (0, 0, -1, kv, kv)),  # negative T
        ("write", (0, 0, 7, kv, kv)),   # past max_seq 6
        ("write", (2, 0, 1, kv, kv)),   # no layer 2
        ("write", (-1, 0, 1, kv, kv)),
        ("advance", (7,)),
        ("read", (0, 0, 1, kv, kv)),    # past length 0
        ("read", (0, -1, 0, kv, kv)),
    ]
    with cuda_ops.kv_cache(2, 6, 2, 8) as g, ops.kv_cache(2, 6, 2, 8) as c:
        for name, args in calls:
            rc_g, rc_c = g.fn(name)(g.handle, *args), c.fn(name)(c.handle, *args)
            msg_g = cuda_ops.lib.llm_cuda_last_error().decode()
            msg_c = ops.lib.llm_last_error().decode()
            assert rc_g == rc_c == 1 and msg_g == msg_c, (name, args, msg_g, msg_c)
        assert g.length == c.length == 0  # nothing above changed either cache
    h = ctypes.c_void_p()
    for dims in ((0, 6, 2, 8), (2, 6, 2, -1)):
        assert cuda_ops.lib.llm_cuda_kv_cache_create(*dims, ctypes.byref(h)) == 1
        assert ops.lib.llm_kv_cache_create(*dims, ctypes.byref(h)) == 1
        assert cuda_ops.lib.llm_cuda_last_error().decode() == ops.lib.llm_last_error().decode()
    assert cuda_ops.lib.llm_cuda_kv_cache_length(None) == -1
    assert cuda_ops.lib.llm_cuda_kv_cache_bytes(None) == -1


def test_gpu_cache_rows_are_independent_per_layer(cuda_ops):
    rng = np.random.default_rng(30)
    a = rng.standard_normal((3, 16)).astype(np.float32)
    b = rng.standard_normal((3, 16)).astype(np.float32)
    with cuda_ops.kv_cache(2, 8, 2, 8) as g:
        g.write(0, 0, a, -a)
        g.write(1, 0, b, -b)
        g.advance(3)
        k0, v0 = g.read(0, 0, 3)
        k1, v1 = g.read(1, 0, 3)
    assert same_bits(k0, a) and same_bits(v0, -a) and same_bits(k1, b) and same_bits(v1, -b)


REAL = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]


@pytest.mark.parametrize("repo", REAL, ids=[r.split("/")[1] for r in REAL])
def test_gpu_cache_holds_exactly_what_hf_cached(cuda_ops, hf_reference, repo):
    """D14's test on the GPU cache: prefill T-3 positions in every layer, then 3 single-token
    steps; every layer reads back bit-identical to HF's own cache."""
    ref = hf_reference(repo, "paragraph")
    T = len(ref.token_ids)
    n_kv, hd = ref["layer00.k_cache"].shape[1:]
    layers = range(ref.n_layers)
    with cuda_ops.kv_cache(ref.n_layers, 2048, n_kv, hd) as g:
        P = T - 3
        for i in layers:
            g.write(i, 0, ref[f"layer{i:02d}.k_rope"][:P], ref[f"layer{i:02d}.v"][:P])
        g.advance(P)
        for pos in range(P, T):
            for i in layers:
                g.write(i, pos, ref[f"layer{i:02d}.k_rope"][pos:pos + 1], ref[f"layer{i:02d}.v"][pos:pos + 1])
            g.advance(1)
        for i in layers:
            L = f"layer{i:02d}."
            k, v = g.read(i, 0, T)
            assert same_bits(k, ref[L + "k_cache"].reshape(T, -1)), L
            assert same_bits(v, ref[L + "v_cache"].reshape(T, -1)), L
