"""CUDA matmul (src/kernels/cuda_ops.cu, DESIGN.md D24) through the llm_cuda_ops bridge.

The rule (approved 2026-12-21, set before measuring):
  1. Bit for bit equal to the fp32 model of the kernel (tools/matmul_fp32_model.py): every
     element of the random shapes; every row and a fixed sample of 256 output columns of
     each real matmul (sample_cols).
  2. Against the CPU op (sums in double, D11), on every element:
         |y_gpu - y_cpu| <= gamma_n * sum_k |x_k * w_k| + ulp(y_cpu),  n = ceil(in/32) + 5.
     The worst-case error of this summation order. It scales with sum |x*w|, not |y|,
     because dot products cancel.
  No err/ref gate: err/ref (vs the CPU op, and vs HF on real activations) is reported, as
  is k_eff = max |y_gpu - y_exact| / (u * sum |x*w|), the effective number of roundings,
  next to its bound n. For the element where k_eff peaks the report gives its row t and
  output column o, and top3%: the share of sum |x*w| held by the 3 largest terms (high
  when a few huge inputs dominate, so the roundings cannot average out; D24).
Also: bit-identical on repeated runs, a row computed alone equals the same row in a batch
(decode == prefill), special values follow the model, bad arguments get the CPU's messages.
Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import numpy as np
import pytest

import cops
from helpers import hf_tensor, max_errors, write_report
from matmul_fp32_model import allowed_error, magnitude_and_exact, model_matmul, roundings, sample_cols
from rmsnorm_fp32_model import U

pytestmark = pytest.mark.cuda

# The CPU test's Llama shapes, plus shapes that end the 32-lane loop and the 8-output
# blocks in every way: in = 1, 31, 33, 100; out = 1, 7, 9, 257.
SHAPES = [(7, 2048, 2048), (7, 2048, 512), (5, 2048, 8192), (5, 8192, 2048), (1, 2048, 2048),
          (3, 5, 7), (1, 1, 1), (2, 31, 9), (2, 33, 257), (92, 100, 7), (1, 2048, 1)]
HEADER = (f"{'case':30} {'bits_off_model':>14} {'n':>4} {'max_err/allowed':>15} {'k_eff':>8} "
          f"{'sqrt(n)':>7} {'k_eff_at(t,o)':>13} {'top3%':>6} {'err/ref_vs_cpu':>14}")


def bits_off(gpu: np.ndarray, model: np.ndarray) -> int:
    return int(np.count_nonzero(gpu.view(np.uint32) != model.view(np.uint32)))


def worst_k_eff(gpu, exact, mag, x, W):
    """k_eff, the (t, o) where it peaks, and the % of that element's sum |x*w| held by
    its 3 largest terms."""
    pos = mag > 0
    if not pos.any():
        return 0.0, "-", 0.0
    k = np.zeros_like(mag)
    k[pos] = np.abs(gpu.astype(np.float64) - exact)[pos] / (U * mag[pos])
    t, o = np.unravel_index(int(np.argmax(k)), k.shape)
    terms = np.abs(x[t].astype(np.float64) * W[o].astype(np.float64))
    top3 = 100.0 * float(np.sort(terms)[-3:].sum() / terms.sum())
    return float(k[t, o]), f"{t},{o}", top3


def check(gpu, cpu, x, W, model, label, cols=None):
    """Both rules for one matmul. Returns (report columns, bits off the model, worst ratio)."""
    mag, exact = magnitude_and_exact(x, W)
    err = np.abs(gpu.astype(np.float64) - cpu.astype(np.float64))
    ratio = float((err / allowed_error(mag, cpu, x.shape[1])).max())
    sub = gpu if cols is None else gpu[:, cols]
    off = bits_off(sub, model)
    k_eff, at, top3 = worst_k_eff(gpu, exact, mag, x, W)
    n = roundings(x.shape[1])
    cols_txt = (f"{off:14d} {n:4d} {ratio:15.3f} {k_eff:8.2f} {np.sqrt(n):7.2f} {at:>13} {top3:6.1f} "
                f"{max_errors(gpu, cpu)[2]:14.3e}")
    return f"{label:30} {cols_txt}", off, ratio


def test_matmul_bitwise_model_and_bound_random(cuda_ops, ops):
    rng = np.random.default_rng(12)
    rows, off_model, over = [], [], []
    for T, n_in, n_out in SHAPES:
        x = rng.standard_normal((T, n_in)).astype(np.float32)
        W = (rng.standard_normal((n_out, n_in)) / np.sqrt(n_in)).astype(np.float32)
        gpu, cpu = cuda_ops.matmul(x, W), ops.matmul(x, W)
        line, off, ratio = check(gpu, cpu, x, W, model_matmul(x, W), f"[{T}, {n_in}] x [{n_out}, {n_in}]^T")
        rows.append(line + ("  ok" if off == 0 and ratio <= 1 else "  FAIL"))
        if off:
            off_model.append((T, n_in, n_out, off))
        if ratio > 1:
            over.append((T, n_in, n_out, ratio))
    # Built to cancel: every exact y is 0 while the terms are large (D24).
    a = rng.standard_normal((4, 1024)).astype(np.float32)
    w = rng.standard_normal((300, 1024)).astype(np.float32)
    x, W = np.concatenate([a, -a], axis=1), np.concatenate([w, w], axis=1)
    gpu, cpu = cuda_ops.matmul(x, W), ops.matmul(x, W)
    line, off, ratio = check(gpu, cpu, x, W, model_matmul(x, W), "cancelling [4, 2048] x [300]")
    rows.append(line + ("  ok" if off == 0 and ratio <= 1 else "  FAIL"))
    if off:
        off_model.append(("cancelling", off))
    if ratio > 1:
        over.append(("cancelling", ratio))
    write_report("cuda_matmul_random_vs_cpu", HEADER, rows)
    assert not off_model, f"GPU differs from the fp32 model (D24: stop): {off_model}"
    assert not over, over


def test_matmul_special_values_follow_the_model(cuda_ops):
    """inf, NaN, overflow and signed zeros: NaN in the same places, every other element
    with the model's exact bits (the NaN payload is not modelled)."""
    specials = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 3e38, -3e38, 1e-45, 1.0, -2.5], dtype=np.float32)
    rng = np.random.default_rng(13)
    x = rng.choice(specials, size=(6, 40)).astype(np.float32)
    x[0] = 1.0                    # one ordinary row
    x[1] = 3e38                   # overflows to inf in the sum
    W = rng.choice(specials, size=(17, 40)).astype(np.float32)
    W[0] = 0.5
    gpu, model = cuda_ops.matmul(x, W), model_matmul(x, W)
    assert np.array_equal(np.isnan(gpu), np.isnan(model))
    keep = ~np.isnan(model)
    assert np.array_equal(gpu[keep].view(np.uint32), model[keep].view(np.uint32))


def test_matmul_repeatable_and_row_independent(cuda_ops):
    rng = np.random.default_rng(14)
    x = rng.standard_normal((92, 2048)).astype(np.float32)
    W = rng.standard_normal((520, 2048)).astype(np.float32)
    batch = cuda_ops.matmul(x, W)
    bits = lambda a: a.view(np.uint32)
    assert np.array_equal(bits(cuda_ops.matmul(x, W)), bits(batch))
    for t in (0, 45, 91):  # one row alone (decode) == the same row of the batch (prefill)
        assert np.array_equal(bits(cuda_ops.matmul(x[t:t + 1], W)[0]), bits(batch[t])), t


def test_matmul_zero_rows_and_bad_arguments(cuda_ops, ops):
    W = np.ones((3, 4), dtype=np.float32)
    assert cuda_ops.matmul(np.zeros((0, 4), dtype=np.float32), W).shape == (0, 3)
    x = np.ones((2, 4), dtype=np.float32)
    # y overlapping x: the same check and message as the CPU op (host pointers, D24).
    rc_gpu = cuda_ops.lib.llm_cuda_matmul(x, W, 2, 4, 3, x)
    rc_cpu = ops.lib.llm_matmul(x, W, 2, 4, 3, x)
    assert rc_gpu == rc_cpu == 1
    assert cuda_ops.lib.llm_cuda_last_error().decode() == ops.lib.llm_last_error().decode() == \
        "matmul: y must not overlap x"
    with pytest.raises(cops.OpError, match=r"matmul: need T >= 0, in > 0, out > 0"):
        cuda_ops._check(cuda_ops.lib.llm_cuda_matmul(x, W, 2, 0, 3, np.empty((2, 3), dtype=np.float32)))


REAL = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]


@pytest.mark.parametrize("repo", REAL, ids=[r.split("/")[1] for r in REAL])
def test_matmul_real_activations(cuda_ops, ops, hf_reference, repo):
    """Every matmul in the model, each fed HF's captured input: bitwise against the model
    on every row and 256 sampled columns, the bound on every element; err/ref against the
    CPU op and HF reported."""
    ref = hf_reference(repo, "paragraph")
    rows, off_model, over = [], [], []

    def run(out_name: str, x: np.ndarray, W: np.ndarray):
        cols = sample_cols(W.shape[0])
        gpu, cpu = cuda_ops.matmul(x, W), ops.matmul(x, W)
        line, off, ratio = check(gpu, cpu, x, W, model_matmul(x, W, cols=cols), out_name, cols)
        rel_hf = max_errors(gpu, ref[out_name])[2]
        rows.append(f"{line} {cols.size:6d} {rel_hf:14.3e}  {'ok' if off == 0 and ratio <= 1 else 'FAIL'}")
        if off:
            off_model.append((out_name, off))
        if ratio > 1:
            over.append((out_name, ratio))

    for i in range(ref.n_layers):
        p, L = f"model.layers.{i}.", f"layer{i:02d}."
        W = lambda name: hf_tensor(repo, p + name).numpy()
        h = ref[L + "attn_norm"]
        run(L + "q", h, W("self_attn.q_proj.weight"))
        run(L + "k", h, W("self_attn.k_proj.weight"))
        run(L + "v", h, W("self_attn.v_proj.weight"))
        run(L + "o_proj", ref[L + "attn_out"], W("self_attn.o_proj.weight"))
        h2 = ref[L + "ffn_norm"]
        run(L + "gate", h2, W("mlp.gate_proj.weight"))
        run(L + "up", h2, W("mlp.up_proj.weight"))
        run(L + "down", ref[L + "mlp_act"], W("mlp.down_proj.weight"))
    lm_head = "lm_head.weight" if "TinyLlama" in repo else "model.embed_tokens.weight"  # Llama 3.2: tied
    run("logits", ref["final_norm"], hf_tensor(repo, lm_head).numpy())
    write_report(f"cuda_matmul_real_{repo.split('/')[1]}_paragraph_T{len(ref.token_ids)}",
                 HEADER + f" {'cols':>6} {'err/ref_vs_hf':>14}", rows)
    assert not off_model, f"GPU differs from the fp32 model (D24: stop): {off_model[:5]}"
    assert not over, over[:5]
