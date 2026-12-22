"""CUDA SiLU-multiply, silu(gate) * up (src/kernels/cuda_ops.cu, DESIGN.md D26 16a), against
its fp32 model and the CPU op, through the llm_cuda_ops bridge.

Rule 1: the GPU equals tools/silu_fp32_model.py bit for bit on every element, special
values included (NaN in the same places; payloads are not compared).
Rule 2: where every intermediate is normal (silu_fp32_model.in_domain: g >= -80, g == 0 or
|g| >= 2^-124, 2^-126 <= |y| <= 2^127 or y == 0), every element is within A |cpu| of the
CPU op, A = 6.9745 u = 4.157e-7, derived in D26 before measuring.
Reported: max ULP and err/ref against the CPU op, and err/ref against HF's mlp_act.
Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import numpy as np
import pytest

from helpers import max_errors, ulp_diff, write_report
from silu_fp32_model import bounds, in_domain, model_silu_mul

pytestmark = pytest.mark.cuda

R_BOUND, A_BOUND = bounds()
HEADER = (f"{'case':28} {'n':>8} {'bits_off_model':>14} {'in_domain':>9} {'max_err/allowed':>15} "
          f"{'max_ulp_vs_cpu':>14} {'err/ref_vs_cpu':>14}")


def bits_off(gpu: np.ndarray, model: np.ndarray) -> int:
    """Elements whose bits differ (NaN against NaN counts as equal)."""
    both_nan = np.isnan(gpu) & np.isnan(model)
    return int(np.count_nonzero((gpu.view(np.uint32) != model.view(np.uint32)) & ~both_nan))


def check(name: str, gpu: np.ndarray, cpu: np.ndarray, gate: np.ndarray, up: np.ndarray, rows: list):
    """Append a report row; return a failure description or None."""
    off = bits_off(gpu, model_silu_mul(gate, up))
    dom = in_domain(gate, up)
    g64, c64 = gpu[dom].astype(np.float64), cpu[dom].astype(np.float64)
    err = np.abs(g64 - c64)
    allowed = A_BOUND * np.abs(c64)
    ratio = float(np.max(np.where(err == 0, 0.0, err / np.where(allowed == 0, np.inf, allowed)))) if dom.any() else 0.0
    over = int(np.count_nonzero(err > allowed))
    ulp = int(ulp_diff(gpu[dom], cpu[dom]).max()) if dom.any() else 0
    _, _, rel = max_errors(gpu[dom], cpu[dom]) if dom.any() else (0, 0, 0.0)
    ok = off == 0 and over == 0
    rows.append(f"{name:28} {gpu.size:8d} {off:14d} {int(dom.sum()):9d} {ratio:15.3f} {ulp:14d} {rel:14.3e}  "
                f"{'ok' if ok else 'FAIL'}")
    return None if ok else (name, off, over)


def test_silu_mul_within_bound_of_cpu_random(cuda_ops, ops):
    rng = np.random.default_rng(20)
    cases = {
        # The CPU test's inputs: wide normal gates plus the edge values it uses.
        "cpu test's gates": np.concatenate([
            rng.standard_normal(20000) * 4,
            [0.0, -0.0, 1e-30, -1e-30, 20.0, -20.0, 88.0, -88.0, 100.0, -100.0, -1000.0]]),
        "uniform [-20, 20]": rng.uniform(-20, 20, 50000),
        "uniform [-110, 110]": rng.uniform(-110, 110, 50000),  # past both ends of the domain and of exp_rn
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
    specials = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-45, -1e-45, 3.4e38, -3.4e38, -88.0, -89.0,
                         -104.5, 90.0], dtype=np.float32)
    gate = np.repeat(specials, len(specials))
    up = np.tile(specials, len(specials))  # every pair of special values
    rows = []
    assert check("every pair of specials", cuda_ops.silu_mul(gate, up), ops.silu_mul(gate, up), gate, up, rows) is None, rows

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
