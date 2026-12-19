"""CUDA embedding lookup (src/kernels/cuda_ops.cu, DESIGN.md D22) against the CPU op
(llm_ops) and numpy, through the llm_cuda_ops bridge.

A lookup is a copy, so the criterion is bit-identical, not a tolerance. Row widths are
chosen so the 256-thread loop ends at every kind of boundary: fewer elements than
threads (1, 7, 255), exactly one pass (256), one element into a second pass (257), and
Llama's width (2048). The real models' uploaded tables are checked by
gpu_weights_check's embed check (test_gpu_weights.py).
Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import numpy as np
import pytest

import cops

pytestmark = pytest.mark.cuda

VOCAB = 1000


def random_table(dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((VOCAB, dim)).astype(np.float32)


def tokens_for(T: int, seed: int = 1) -> np.ndarray:
    """Both ends of the vocabulary and a repeat, then random ids."""
    fixed = [0, VOCAB - 1, 0, 17, 17]
    rng = np.random.default_rng(seed)
    ids = np.concatenate([fixed, rng.integers(0, VOCAB, size=max(0, T - len(fixed)))])[:T]
    return ids.astype(np.int32)


@pytest.mark.parametrize("dim", [1, 7, 255, 256, 257, 2048])
@pytest.mark.parametrize("T", [1, 5, 300])
def test_embed_bitwise_equal_to_cpu_and_numpy(cuda_ops, ops, dim, T):
    table, tokens = random_table(dim), tokens_for(T)
    got = cuda_ops.embed(table, tokens)
    assert got.shape == (T, dim)
    # Compare the bits, so -0.0 vs 0.0 or a changed NaN payload would also count.
    assert np.array_equal(got.view(np.uint32), ops.embed(table, tokens).view(np.uint32))
    assert np.array_equal(got.view(np.uint32), table[tokens].view(np.uint32))


def test_embed_copies_special_values_exactly(cuda_ops):
    # A copy must keep every bit pattern: signed zeros, subnormals, inf, NaN payloads.
    patterns = np.array([0x00000000, 0x80000000, 0x00000001, 0x807FFFFF, 0x7F800000, 0xFF800000,
                         0x7FC00001, 0x7FA00000, 0x3F800000], dtype=np.uint32)
    table = patterns.view(np.float32).reshape(-1, 1).repeat(3, axis=1).copy()
    tokens = np.arange(len(patterns), dtype=np.int32)[::-1].copy()
    got = cuda_ops.embed(table, tokens)
    assert np.array_equal(got.view(np.uint32), table[tokens].view(np.uint32))


def test_embed_zero_tokens(cuda_ops):
    out = cuda_ops.embed(random_table(8), np.zeros(0, dtype=np.int32))
    assert out.shape == (0, 8)


@pytest.mark.parametrize("bad", [-1, VOCAB])
def test_embed_rejects_out_of_range_ids_like_cpu(cuda_ops, ops, bad):
    table = random_table(4)
    tokens = np.array([3, 5, bad, 7], dtype=np.int32)
    with pytest.raises(cops.OpError) as gpu_err:
        cuda_ops.embed(table, tokens)
    with pytest.raises(cops.OpError) as cpu_err:
        ops.embed(table, tokens)
    # The same check runs on the host before anything is copied (D22): same message.
    assert str(gpu_err.value) == str(cpu_err.value)
    assert f"token id {bad} at position 2 out of range [0, {VOCAB})" in str(gpu_err.value)
    # A failed call leaves the bridge usable.
    assert np.array_equal(cuda_ops.embed(table, tokens[:2]), table[tokens[:2]])
