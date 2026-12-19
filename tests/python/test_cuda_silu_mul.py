"""CUDA SiLU-multiply, silu(gate) * up (src/kernels/cuda_ops.cu, DESIGN.md D23), against
the CPU op through the llm_cuda_ops bridge.

The bound (D23): err/ref <= GPU_MAX_REL (1e-6) against the CPU op on every element,
and at most GPU_MAX_ULP (4) ULP in the ULP domain: |gate| <= 20 (where HF's fp32 result
was measured within 2 ULP of exact, D13) and gate either 0 or a normal fp32 number.
Outside it the ULP count is reported, not bounded:
  - below gate ~ -88, fp32 expf(-gate) overflows and the result is -0 where the exact
    value is a subnormal (HF's "1572 ULP" case, D13): thousands of ULP, < 1e-37 absolute;
  - for a subnormal gate, the fp32 intermediate gate / 2 underflows to +-0 (half of the
    smallest subnormal rounds to 0), so the result is +-0, or NaN times +-inf, where the
    CPU's double intermediate keeps the value. HF's fp32 silu does the same as ours.
For the special values, whose fp32 results are exactly determined, the GPU outside the
domain must equal the fp32 formula bit for bit.
Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import numpy as np
import pytest

from helpers import GPU_MAX_REL, GPU_MAX_ULP, max_errors, ulp_diff, write_report

pytestmark = pytest.mark.cuda

ULP_RANGE = 20.0  # |gate| <= this: ULP-bounded (D23)
HEADER = (f"{'case':28} {'n':>8} {'max_ulp_|g|<=20':>16} {'max_ulp_outside':>16} {'err/ref_vs_cpu':>14} "
          f"{'max_ulp_vs_exact_|g|<=20':>24}")


def exact_silu_mul(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    g = gate.astype(np.float64)
    with np.errstate(over="ignore"):  # exp(1000) -> inf on purpose: g / inf = -0 is the right limit
        return (g / (1 + np.exp(-g)) * up.astype(np.float64)).astype(np.float32)


def ulp_domain(gate: np.ndarray) -> np.ndarray:
    """Where the ULP bound applies: |gate| <= 20, and gate is 0 or a normal fp32 number."""
    a = np.abs(gate)
    return (a <= ULP_RANGE) & ((a >= np.finfo(np.float32).tiny) | (gate == 0))


def fp32_formula(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """The kernel's expression evaluated in numpy float32. Exactly the GPU's result for
    inputs where expf is exact (0, +-inf, and arguments whose exp is 0, 1 or inf)."""
    with np.errstate(all="ignore"):
        return gate / (np.float32(1) + np.exp(-gate)) * up


def check(name: str, gpu: np.ndarray, cpu: np.ndarray, gate: np.ndarray, up: np.ndarray, rows: list):
    """Append a report row; return a failure description or None."""
    inside = ulp_domain(gate)
    ulp = ulp_diff(gpu, cpu)
    ulp_in = int(ulp[inside].max()) if inside.any() else 0
    ulp_out = int(ulp[~inside].max()) if (~inside).any() else 0
    _, _, rel = max_errors(gpu, cpu)
    ulp_exact = int(ulp_diff(gpu, exact_silu_mul(gate, up))[inside].max()) if inside.any() else 0
    ok = ulp_in <= GPU_MAX_ULP and rel <= GPU_MAX_REL
    rows.append(f"{name:28} {gpu.size:8d} {ulp_in:16d} {ulp_out:16d} {rel:14.3e} {ulp_exact:24d}  "
                f"{'ok' if ok else 'FAIL'}")
    return None if ok else (name, ulp_in, rel)


def test_silu_mul_within_bound_of_cpu_random(cuda_ops, ops):
    rng = np.random.default_rng(20)
    cases = {
        # The CPU test's inputs: wide normal gates plus the edge values it uses.
        "cpu test's gates": np.concatenate([
            rng.standard_normal(20000) * 4,
            [0.0, -0.0, 1e-30, -1e-30, 20.0, -20.0, 88.0, -88.0, 100.0, -100.0, -1000.0]]),
        "uniform [-20, 20]": rng.uniform(-20, 20, 50000),
        "n = 1": np.array([-3.5]),
        "n = 257": rng.standard_normal(257) * 4,
        "n = 92 x 8192": rng.standard_normal(92 * 8192) * 4,
    }
    rows, failures = [], []
    for name, gate in cases.items():
        gate = gate.astype(np.float32)
        up = rng.standard_normal(gate.size).astype(np.float32)
        fail = check(name, cuda_ops.silu_mul(gate, up), ops.silu_mul(gate, up), gate, up, rows)
        if fail:
            failures.append(fail)
    write_report("cuda_silu_mul_random_vs_cpu", HEADER, rows)
    assert not failures, failures


def test_silu_mul_special_values_and_aliasing(cuda_ops, ops):
    specials = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-45, -1e-45, 3.4e38, -3.4e38], dtype=np.float32)
    gate = np.repeat(specials, len(specials))
    up = np.tile(specials, len(specials))  # every pair of special values
    gpu, cpu = cuda_ops.silu_mul(gate, up), ops.silu_mul(gate, up)
    dom = ulp_domain(gate)
    # In the domain: NaN exactly where the CPU gives NaN (0 * inf), the rest within the bound.
    assert np.array_equal(np.isnan(gpu[dom]), np.isnan(cpu[dom]))
    ok = dom & ~np.isnan(cpu)
    assert int(ulp_diff(gpu[ok], cpu[ok]).max()) <= GPU_MAX_ULP
    # Outside (gate +-inf, +-3.4e38, +-1e-45): the fp32 result is exactly determined, so
    # the GPU must match it bit for bit (NaN where it is NaN), e.g. silu(-inf) = -inf/inf.
    f32 = fp32_formula(gate, up)
    out = ~dom
    assert np.array_equal(np.isnan(gpu[out]), np.isnan(f32[out]))
    both = out & ~np.isnan(f32)
    assert np.array_equal(gpu[both].view(np.uint32), f32[both].view(np.uint32))

    # Writing into gate's or up's buffer gives the same bits as a separate output.
    rng = np.random.default_rng(21)
    g = (rng.standard_normal(1000) * 4).astype(np.float32)
    u = rng.standard_normal(1000).astype(np.float32)
    want = cuda_ops.silu_mul(g, u).view(np.uint32)
    for into in ("gate", "up"):
        g2, u2 = g.copy(), u.copy()
        out = cuda_ops.silu_mul(g2, u2, into=into)
        assert out is (g2 if into == "gate" else u2)
        assert np.array_equal(out.view(np.uint32), want), into

    assert cuda_ops.silu_mul(np.zeros(0, np.float32), np.zeros(0, np.float32)).size == 0


REAL = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]


@pytest.mark.parametrize("repo", REAL, ids=[r.split("/")[1] for r in REAL])
def test_silu_mul_real_activations(cuda_ops, ops, hf_reference, repo):
    """Every layer's SwiGLU on HF's captured gate and up: the GPU against the CPU op (the
    bound) and against HF's captured mlp_act (reported)."""
    ref = hf_reference(repo, "paragraph")
    rows, failures, rel_hf_worst, gate_max = [], [], 0.0, 0.0
    for i in range(ref.n_layers):
        L = f"layer{i:02d}."
        gate, up = ref[L + "gate"], ref[L + "up"]
        gpu = cuda_ops.silu_mul(gate, up)
        fail = check(L + "mlp_act", gpu, ops.silu_mul(gate, up), gate, up, rows)
        if fail:
            failures.append(fail)
        rel_hf_worst = max(rel_hf_worst, max_errors(gpu, ref[L + "mlp_act"])[2])
        gate_max = max(gate_max, float(np.abs(gate).max()))
    rows.append(f"worst err/ref vs HF's mlp_act: {rel_hf_worst:.3e}; largest |gate|: {gate_max:.3f}")
    write_report(f"cuda_silu_mul_real_{repo.split('/')[1]}_paragraph_T{len(ref.token_ids)}", HEADER, rows)
    assert not failures, failures[:5]
