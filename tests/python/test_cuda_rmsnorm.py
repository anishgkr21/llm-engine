"""CUDA RMSNorm (src/kernels/cuda_ops.cu, DESIGN.md D23) through the llm_cuda_ops bridge.

The rule (approved 2026-12-21, after the 5-ULP miss at f1e7a38):
  1. Bit for bit equal to the fp32 model of the kernel (tools/rmsnorm_fp32_model.py). The
     kernel writes every fp32 operation as a round-to-nearest intrinsic, so its result is
     fixed by its source, and the model repeats that arithmetic exactly. Any difference is
     a bug, or the GPU not doing what the analysis assumes; either way we stop.
  2. Against the CPU op (sums in double, D11): at most worst_case_ulp(dim) ULP, the
     first-order fp32 error bound of this algorithm (12 at dim 2048), and err/ref <= 1e-6.
Also: bit-identical on repeated runs, a row's bits do not depend on the other rows
(decode == prefill), and in place (out == x) gives the same bits as out-of-place.
Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import cops
from helpers import GPU_MAX_REL, hf_snapshot, hf_tensor, max_errors, ulp_diff, write_report
from rmsnorm_fp32_model import U, exact_parts, model_rmsnorm, ulp_of, worst_case_ulp
from test_cpu_ops import EPS, RANDOM_CASES, exact_rmsnorm, make_x

pytestmark = pytest.mark.cuda

# The CPU test's cases, plus row widths that end the 256-thread loop at each boundary,
# at T = 1 (decode) and T = 92 (the Llama paragraph prompt).
CASES = RANDOM_CASES + [(T, dim, "normal") for dim in (7, 255, 256, 257) for T in (1, 92)]
HEADER = (f"{'case':24} {'bits_off_model':>14} {'max_ulp_vs_cpu':>14} {'bound':>5} {'err/ref_vs_cpu':>14} "
          f"{'max_ulp_vs_exact':>16} {'cpu_ulp_vs_exact':>16}")


def bits_off(gpu: np.ndarray, model: np.ndarray) -> int:
    """Number of elements whose bits differ from the model's."""
    return int(np.count_nonzero(gpu.view(np.uint32) != model.view(np.uint32)))


def first_difference(gpu: np.ndarray, model: np.ndarray) -> str:
    t, j = (int(v) for v in np.argwhere(gpu.view(np.uint32) != model.view(np.uint32))[0])
    return f"row {t}, col {j}: gpu {gpu[t, j]!r} model {model[t, j]!r}"


def test_rmsnorm_bitwise_model_and_bound_random(cuda_ops, ops):
    rng = np.random.default_rng(10)
    rows, off_model, over_bound = [], [], []
    for T, dim, kind in CASES:
        x = make_x(rng, T, dim, kind)
        w = rng.uniform(-0.5, 2.0, dim).astype(np.float32)
        gpu, cpu = cuda_ops.rmsnorm(x, w, EPS), ops.rmsnorm(x, w, EPS)
        model, _, _ = model_rmsnorm(x, w, EPS)
        exact = exact_rmsnorm(x, w, EPS)
        off = bits_off(gpu, model)
        ulp, rel, bound = int(ulp_diff(gpu, cpu).max()), max_errors(gpu, cpu)[2], worst_case_ulp(dim)
        ok = off == 0 and ulp <= bound and rel <= GPU_MAX_REL
        rows.append(f"{f'[{T}, {dim}] {kind}':24} {off:14d} {ulp:14d} {bound:5d} {rel:14.3e} "
                    f"{int(ulp_diff(gpu, exact).max()):16d} {int(ulp_diff(cpu, exact).max()):16d}  {'ok' if ok else 'FAIL'}")
        if off:
            off_model.append((T, dim, kind, off, first_difference(gpu, model)))
        if ulp > bound or rel > GPU_MAX_REL:
            over_bound.append((T, dim, kind, ulp, bound, rel))
    write_report("cuda_rmsnorm_random_vs_cpu", HEADER, rows)
    assert not off_model, f"GPU differs from the fp32 model (D23: stop): {off_model}"
    assert not over_bound, over_bound


def test_rmsnorm_repeatable_row_independent_and_in_place(cuda_ops):
    rng = np.random.default_rng(11)
    x = make_x(rng, 92, 2048, "outliers")
    w = rng.uniform(-0.5, 2.0, 2048).astype(np.float32)
    batch = cuda_ops.rmsnorm(x, w, EPS)
    bits = lambda a: a.view(np.uint32)
    # The same input twice: the fixed reduction order gives the same bits.
    assert np.array_equal(bits(cuda_ops.rmsnorm(x, w, EPS)), bits(batch))
    # One row alone (T = 1, as in decode) gives that row's bits from the batch of 92.
    for t in (0, 45, 91):
        assert np.array_equal(bits(cuda_ops.rmsnorm(x[t:t + 1], w, EPS)[0]), bits(batch[t])), t
    # In place on the device (out == x): the same bits, and x was overwritten.
    x2 = x.copy()
    out = cuda_ops.rmsnorm(x2, w, EPS, inplace=True)
    assert out is x2
    assert np.array_equal(bits(x2), bits(batch))


def test_rmsnorm_zero_rows_and_bad_arguments(cuda_ops, ops):
    w = np.ones(16, dtype=np.float32)
    assert cuda_ops.rmsnorm(np.zeros((0, 16), dtype=np.float32), w, EPS).shape == (0, 16)
    x = np.ones((2, 16), dtype=np.float32)
    with pytest.raises(cops.OpError) as gpu_err:
        cuda_ops.rmsnorm(x, w, -1.0)
    with pytest.raises(cops.OpError) as cpu_err:
        ops.rmsnorm(x, w, -1.0)
    # Same check, same message as the CPU op.
    assert str(gpu_err.value) == str(cpu_err.value) == "rmsnorm: eps must be >= 0"


def worst_element_split(x, w, eps, gpu, cpu, hf) -> str:
    """For the element farthest (in ULP) from the CPU op: the split of D23,
    gpu - cpu = shared + elem - cpu, in ULPs of the exact y, plus HF's ULP vs the CPU op at
    that element and over its row. It uses the model's inv_rms, which is the GPU's when
    the bitwise check passes."""
    d = ulp_diff(gpu, cpu)
    t, j = (int(v) for v in np.unravel_index(int(np.argmax(d)), d.shape))
    xr, gr = x[t:t + 1], gpu[t:t + 1]
    _, S, inv = model_rmsnorm(xr, w, eps)
    S_e, inv_e, y_e = exact_parts(xr, w, eps)
    ul = ulp_of(y_e[:, j])[0]
    rel_inv = float(inv[0]) / inv_e[0] - 1
    shared = rel_inv * y_e[0, j] / ul
    elem = (float(gr[0, j]) - float(w[j]) * float(xr[0, j]) * float(inv[0])) / ul
    cpu_part = (float(cpu[t, j]) - y_e[0, j]) / ul
    mant = abs(y_e[0, j]) / 2.0 ** np.floor(np.log2(abs(y_e[0, j])))
    dh = ulp_diff(hf, cpu)
    return (f"row {t} col {j}: {int(d[t, j])} ULP = shared {shared:+.2f} + elem {elem:+.2f} - cpu {cpu_part:+.2f}; "
            f"sum err {(float(S[0]) / S_e[0] - 1) / U:+.2f}u, inv_rms err {rel_inv / U:+.2f}u, mantissa {mant:.3f}; "
            f"HF vs CPU {int(dh[t, j])} ULP here, {int(dh[t].max())} max on the row")


REAL = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]


@pytest.mark.parametrize("repo", REAL, ids=[r.split("/")[1] for r in REAL])
def test_rmsnorm_real_activations(cuda_ops, ops, hf_reference, repo):
    """Every RMSNorm in the model, fed HF's captured input and the checkpoint's weight:
    the GPU bitwise against the fp32 model and within the bound of the CPU op; HF's output
    reported alongside, with the split of each norm's worst element."""
    ref = hf_reference(repo, "paragraph")
    eps = json.loads((hf_snapshot(repo) / "config.json").read_text())["rms_norm_eps"]
    checks = []
    for i in range(ref.n_layers):
        p, L = f"model.layers.{i}.", f"layer{i:02d}."
        checks.append((L + "attn_norm", L + "in", p + "input_layernorm.weight"))
        checks.append((L + "ffn_norm", L + "resid_mid", p + "post_attention_layernorm.weight"))
    checks.append(("final_norm", f"layer{ref.n_layers - 1:02d}.out", "model.norm.weight"))

    rows, splits, off_model, over_bound = [], [], [], []
    for out_name, in_name, weight in checks:
        w = hf_tensor(repo, weight).numpy()
        x = ref[in_name]
        gpu, cpu = cuda_ops.rmsnorm(x, w, eps), ops.rmsnorm(x, w, eps)
        model, _, _ = model_rmsnorm(x, w, eps)
        off = bits_off(gpu, model)
        ulp, rel, bound = int(ulp_diff(gpu, cpu).max()), max_errors(gpu, cpu)[2], worst_case_ulp(x.shape[1])
        rel_hf = max_errors(gpu, ref[out_name])[2]
        ok = off == 0 and ulp <= bound and rel <= GPU_MAX_REL
        rows.append(f"{out_name:20} {off:14d} {ulp:14d} {bound:5d} {rel:14.3e} {rel_hf:14.3e}  {'ok' if ok else 'FAIL'}")
        splits.append(f"  {out_name:20} {worst_element_split(x, w, eps, gpu, cpu, ref[out_name])}")
        if off:
            off_model.append((out_name, off, first_difference(gpu, model)))
        if ulp > bound or rel > GPU_MAX_REL:
            over_bound.append((out_name, ulp, bound, rel))
    write_report(f"cuda_rmsnorm_real_{repo.split('/')[1]}_paragraph_T{len(ref.token_ids)}",
                 f"{'checkpoint':20} {'bits_off_model':>14} {'max_ulp_vs_cpu':>14} {'bound':>5} "
                 f"{'err/ref_vs_cpu':>14} {'err/ref_vs_hf':>14}",
                 rows + ["worst element of each norm (D23 split, in ULPs of the exact y):"] + splits)
    assert not off_model, f"GPU differs from the fp32 model (D23: stop): {off_model[:5]}"
    assert not over_bound, over_bound[:5]
