"""CUDA RoPE (src/kernels/cuda_ops.cu, DESIGN.md D25) through the llm_cuda_ops bridge.

The rule (approved 2026-12-21, set before measuring): bit-identical to the CPU op
llm::cpu::rope_apply, given the same cos/sin, on every element. No tolerance.
  The CPU op is already an exact fp32 description of the kernel: each output is two
  products, each rounded, then one rounded sum, with no order to choose. So any
  difference is a bug (most likely nvcc contracting a*c + b*s into an fma), and we stop.
Also checked: given HF's cos/sin the GPU is bit-identical to HF's apply_rotary_pos_emb
(the CPU op is, D12). Reported, not gated: err/ref against HF with our own cos/sin.
Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import numpy as np
import pytest

import cops
from helpers import max_errors, write_report

pytestmark = pytest.mark.cuda

LLAMA32_ROPE = (500000.0, 1, 32.0, 1.0, 4.0, 8192)  # theta, llama3 scaling, factor, low, high, orig

# (T, n_heads, head_dim, start_pos). Llama's q and k (32 and 8 heads of 64), decode steps,
# the end of the 2048 context, and widths that end the 256-thread blocks unevenly:
# head_dim 2 (one pair), 96 (half = 48) and 128.
CASES = [(5, 32, 64, 0), (5, 8, 64, 2043), (1, 32, 64, 50), (1, 8, 64, 2047), (92, 32, 64, 0),
         (101, 4, 64, 0), (7, 3, 2, 0), (1, 1, 2, 9), (3, 1, 128, 1000), (300, 3, 96, 17)]


def bits_off(gpu: np.ndarray, want: np.ndarray) -> int:
    """Elements whose bits differ; any NaN matches any NaN (payloads are not modelled)."""
    same = (gpu.view(np.uint32) == want.view(np.uint32)) | (np.isnan(gpu) & np.isnan(want))
    return int(np.count_nonzero(~same))


def table(ops, head_dim: int, start: int, T: int):
    theta, *scaling = LLAMA32_ROPE
    return ops.rope_cos_sin(ops.rope_inv_freq(head_dim, theta, *scaling), start, T)


def test_rope_bit_identical_to_cpu_random(cuda_ops, ops):
    rng = np.random.default_rng(25)
    rows, failed = [], []
    for T, n_heads, head_dim, start in CASES:
        cos, sin = table(ops, head_dim, start, T)
        x = (rng.standard_normal((T, n_heads * head_dim)) * 4).astype(np.float32)
        gpu, cpu = cuda_ops.rope_apply(x, n_heads, cos, sin), ops.rope_apply(x, n_heads, cos, sin)
        off = bits_off(gpu, cpu)
        rows.append(f"{f'T={T} heads={n_heads} hd={head_dim} pos={start}':36} {off:12d} {x.size:9d}  "
                    f"{'ok' if off == 0 else 'FAIL'}")
        if off:
            failed.append((T, n_heads, head_dim, start, off))
    write_report("cuda_rope_random_vs_cpu", f"{'case':36} {'bits_off_cpu':>12} {'elements':>9}", rows)
    assert not failed, f"GPU RoPE differs from the CPU op (D25: stop): {failed}"


def test_rope_special_values_follow_the_cpu(cuda_ops, ops):
    specials = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 3e38, -3e38, 1e-45, 1.0, -2.5], dtype=np.float32)
    rng = np.random.default_rng(26)
    T, n_heads, head_dim = 4, 6, 64
    x = rng.choice(specials, size=(T, n_heads * head_dim)).astype(np.float32)
    cos, sin = table(ops, head_dim, 1500, T)
    assert bits_off(cuda_ops.rope_apply(x, n_heads, cos, sin), ops.rope_apply(x, n_heads, cos, sin)) == 0


def test_rope_decode_rows_equal_prefill_rows(cuda_ops, ops):
    """Each position rotated alone, with its own row of the table, equals that row of
    a prefill: a row's result does not depend on T or on the other rows."""
    rng = np.random.default_rng(27)
    T, n_heads, head_dim = 12, 8, 64
    x = rng.standard_normal((T, n_heads * head_dim)).astype(np.float32)
    cos, sin = table(ops, head_dim, 0, T)
    full = cuda_ops.rope_apply(x, n_heads, cos, sin)
    for t in range(T):
        one = cuda_ops.rope_apply(x[t:t + 1], n_heads, cos[t:t + 1], sin[t:t + 1])
        assert bits_off(one, full[t:t + 1]) == 0, t


def test_rope_bit_identical_to_hf_given_hf_cos_sin(cuda_ops):
    torch = pytest.importorskip("torch")
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb
    from test_rope import from_hf_layout, llama3, to_hf_layout

    rng = np.random.default_rng(28)
    for start, T in ((0, 5), (2043, 5)):
        n_heads, n_kv, head_dim = 32, 8, 64
        q = rng.standard_normal((T, n_heads * head_dim)).astype(np.float32)
        k = rng.standard_normal((T, n_kv * head_dim)).astype(np.float32)
        rot = LlamaRotaryEmbedding(LlamaConfig(hidden_size=2048, num_attention_heads=32, head_dim=64,
                                               max_position_embeddings=131072,
                                               rope_parameters=llama3(32.0, 1.0, 4.0, 8192)))
        with torch.no_grad():
            cos, sin = rot(torch.zeros(1, T, head_dim), torch.arange(start, start + T)[None])
            hf_q, hf_k = apply_rotary_pos_emb(to_hf_layout(q, T, n_heads, head_dim),
                                              to_hf_layout(k, T, n_kv, head_dim), cos, sin)
        c, s = cos[0].numpy(), sin[0].numpy()
        assert bits_off(cuda_ops.rope_apply(q, n_heads, c, s), from_hf_layout(hf_q, T, n_heads, head_dim)) == 0
        assert bits_off(cuda_ops.rope_apply(k, n_kv, c, s), from_hf_layout(hf_k, T, n_kv, head_dim)) == 0


def test_rope_zero_rows_and_bad_arguments(cuda_ops, ops):
    cos = sin = np.zeros((0, 64), dtype=np.float32)
    assert cuda_ops.rope_apply(np.zeros((0, 128), dtype=np.float32), 2, cos, sin).shape == (0, 128)
    x = np.ones((1, 6), dtype=np.float32)
    c = np.ones((1, 3), dtype=np.float32)
    for args in ((x, 1, 2, 3, c, c), (x, -1, 2, 2, c, c), (x, 1, 0, 2, c, c)):
        rc_gpu, rc_cpu = cuda_ops.lib.llm_cuda_rope_apply(*args), ops.lib.llm_rope_apply(*args)
        assert rc_gpu == rc_cpu == 1
        assert cuda_ops.lib.llm_cuda_last_error().decode() == ops.lib.llm_last_error().decode()
    with pytest.raises(cops.OpError, match="head_dim must be positive and even"):
        cuda_ops._check(cuda_ops.lib.llm_cuda_rope_apply(x, 1, 2, 3, c, c))


REAL = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]


@pytest.mark.parametrize("repo", REAL, ids=[r.split("/")[1] for r in REAL])
def test_rope_real_activations(cuda_ops, ops, hf_reference, repo):
    """Every layer's q and k from HF: with our cos/sin the GPU equals the CPU op bit for
    bit; with HF's cos/sin it equals HF's q_rope/k_rope bit for bit."""
    from transformers import AutoConfig
    from helpers import hf_snapshot
    from test_rope import our_config

    ref = hf_reference(repo, "paragraph")
    cfg = our_config(AutoConfig.from_pretrained(hf_snapshot(repo)))
    T = len(ref.token_ids)
    cos, sin = ops.rope_cos_sin(ops.rope_inv_freq_for(cfg), 0, T)
    hf_cos, hf_sin = ref["rope_cos"], ref["rope_sin"]

    rows, failed = [], []
    for i in range(ref.n_layers):
        for name, n_heads in (("q", cfg.n_heads), ("k", cfg.n_kv_heads)):
            L = f"layer{i:02d}."
            x, want = ref[L + name], ref[L + name + "_rope"]
            gpu = cuda_ops.rope_apply(x, n_heads, cos, sin)
            off_cpu = bits_off(gpu, ops.rope_apply(x, n_heads, cos, sin))
            off_hf = bits_off(cuda_ops.rope_apply(x, n_heads, hf_cos, hf_sin), want)
            rel = max_errors(gpu, want)[2]
            ok = off_cpu == 0 and off_hf == 0
            rows.append(f"{L + name + '_rope':16} {off_cpu:12d} {off_hf:16d} {rel:14.3e}  {'ok' if ok else 'FAIL'}")
            if not ok:
                failed.append((L + name, off_cpu, off_hf))
    write_report(f"cuda_rope_real_{repo.split('/')[1]}_paragraph_T{T}",
                 f"{'checkpoint':16} {'bits_off_cpu':>12} {'bits_off_hf*':>16} {'err/ref_vs_hf':>14}"
                 "   (*with HF's cos/sin; err/ref with ours)", rows)
    assert not failed, f"GPU RoPE differs (D25: stop): {failed[:5]}"
