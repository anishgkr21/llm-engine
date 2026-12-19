"""CUDA RMSNorm (src/kernels/cuda_ops.cu, DESIGN.md D23) against the CPU op, through
the llm_cuda_ops bridge.

The kernel sums in fp32 in a fixed tree order; the CPU op sums in double (D11) and is
within 1 ULP of exact. So the GPU is compared with a bound, approved before measuring
(D23): at most GPU_MAX_ULP (4) ULP and err/ref <= GPU_MAX_REL (1e-6) against the CPU op,
on every element. ULPs against an exact float64 computation are reported alongside.
Also: bit-identical on repeated runs, a row's bits do not depend on the other rows
(decode == prefill), and in place (out == x) gives the same bits as out-of-place.
Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import cops
from helpers import GPU_MAX_REL, GPU_MAX_ULP, hf_snapshot, hf_tensor, max_errors, ulp_diff, write_report
from test_cpu_ops import EPS, RANDOM_CASES, exact_rmsnorm, make_x

pytestmark = pytest.mark.cuda

# The CPU test's cases, plus row widths that end the 256-thread loop at each boundary,
# at T = 1 (decode) and T = 92 (the Llama paragraph prompt).
CASES = RANDOM_CASES + [(T, dim, "normal") for dim in (7, 255, 256, 257) for T in (1, 92)]
HEADER = f"{'case':24} {'max_ulp_vs_cpu':>14} {'err/ref_vs_cpu':>14} {'max_ulp_vs_exact':>16} {'cpu_ulp_vs_exact':>16}"


def compare(gpu: np.ndarray, cpu: np.ndarray, exact: np.ndarray | None = None) -> tuple[int, float, str]:
    ulp = int(ulp_diff(gpu, cpu).max()) if gpu.size else 0
    _, _, rel = max_errors(gpu, cpu)
    extra = ""
    if exact is not None:
        extra = f" {int(ulp_diff(gpu, exact).max()):16d} {int(ulp_diff(cpu, exact).max()):16d}"
    return ulp, rel, f"{ulp:14d} {rel:14.3e}{extra}"


def test_rmsnorm_within_bound_of_cpu_random(cuda_ops, ops):
    rng = np.random.default_rng(10)
    rows, failures = [], []
    for T, dim, kind in CASES:
        x = make_x(rng, T, dim, kind)
        w = rng.uniform(-0.5, 2.0, dim).astype(np.float32)
        gpu, cpu = cuda_ops.rmsnorm(x, w, EPS), ops.rmsnorm(x, w, EPS)
        ulp, rel, cols = compare(gpu, cpu, exact_rmsnorm(x, w, EPS))
        ok = ulp <= GPU_MAX_ULP and rel <= GPU_MAX_REL
        rows.append(f"{f'[{T}, {dim}] {kind}':24} {cols}  {'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append((T, dim, kind, ulp, rel))
    write_report("cuda_rmsnorm_random_vs_cpu", HEADER, rows)
    assert not failures, failures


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


REAL = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]


@pytest.mark.parametrize("repo", REAL, ids=[r.split("/")[1] for r in REAL])
def test_rmsnorm_real_activations(cuda_ops, ops, hf_reference, repo):
    """Every RMSNorm in the model, fed HF's captured input and the checkpoint's weight:
    the GPU against the CPU op (the bound), and against HF's captured output (reported)."""
    ref = hf_reference(repo, "paragraph")
    eps = json.loads((hf_snapshot(repo) / "config.json").read_text())["rms_norm_eps"]
    checks = []
    for i in range(ref.n_layers):
        p, L = f"model.layers.{i}.", f"layer{i:02d}."
        checks.append((L + "attn_norm", L + "in", p + "input_layernorm.weight"))
        checks.append((L + "ffn_norm", L + "resid_mid", p + "post_attention_layernorm.weight"))
    checks.append(("final_norm", f"layer{ref.n_layers - 1:02d}.out", "model.norm.weight"))

    rows, failures = [], []
    for out_name, in_name, weight in checks:
        w = hf_tensor(repo, weight).numpy()
        gpu, cpu = cuda_ops.rmsnorm(ref[in_name], w, eps), ops.rmsnorm(ref[in_name], w, eps)
        ulp, rel, cols = compare(gpu, cpu)
        _, _, rel_hf = max_errors(gpu, ref[out_name])
        ok = ulp <= GPU_MAX_ULP and rel <= GPU_MAX_REL
        rows.append(f"{out_name:20} {cols} {rel_hf:14.3e}  {'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append((out_name, ulp, rel))
    write_report(f"cuda_rmsnorm_real_{repo.split('/')[1]}_paragraph_T{len(ref.token_ids)}",
                 f"{'checkpoint':20} {'max_ulp_vs_cpu':>14} {'err/ref_vs_cpu':>14} {'err/ref_vs_hf':>14}", rows)
    assert not failures, failures[:5]
