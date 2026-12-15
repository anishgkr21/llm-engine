"""CPU ops through the C bridge (src/kernels/c_api.h) vs Hugging Face (DESIGN.md D11, D13).

Tolerance: isolated ops must satisfy max abs error <= 1e-5 * max |reference| (D13).
Error tables are printed and saved to build/reports/.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm

import cops
from helpers import hf_snapshot, hf_tensor, max_errors, ulp_diff, write_report

ISOLATED_TOL = 1e-5  # DESIGN.md D13
EPS = 1e-5


@pytest.fixture(scope="module")
def ops() -> cops.Ops:
    path = cops.find_library()
    if path is None:
        pytest.skip("llm_ops is not built; run cmake --build build first")
    return cops.Ops(path)


def hf_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    m = LlamaRMSNorm(w.size, eps=eps)
    with torch.no_grad():
        m.weight.copy_(torch.from_numpy(w))
        return m(torch.from_numpy(x)).numpy()


def exact_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """float64 computation rounded once to f32: the most accurate f32 answer (up to 1 ULP)."""
    x64 = x.astype(np.float64)
    inv = 1.0 / np.sqrt((x64 * x64).mean(axis=-1, keepdims=True) + np.float64(np.float32(eps)))
    return (w.astype(np.float64) * x64 * inv).astype(np.float32)


def make_x(rng, T: int, dim: int, kind: str) -> np.ndarray:
    x = rng.standard_normal((T, dim))
    if kind == "tiny":        # mean square ~1e-8, far below eps: eps dominates
        x *= 1e-4
    elif kind == "large":
        x *= 300.0
    elif kind == "outliers":  # Llama's residual stream has a few huge channels
        x[:, rng.choice(dim, size=min(3, dim), replace=False)] = 2000.0
    elif kind == "zeros":
        x[:] = 0.0
    return x.astype(np.float32)


RANDOM_CASES = [
    (1, 2048, "normal"), (7, 2048, "normal"), (5, 2048, "tiny"), (5, 2048, "large"),
    (5, 2048, "outliers"), (3, 8192, "normal"), (2, 5, "normal"), (4, 1, "normal"), (2, 64, "zeros"),
]


# ---------------------------------------------------------------- RMSNorm vs HF, random inputs

def test_rmsnorm_matches_hf_random(ops):
    rng = np.random.default_rng(0)
    rows, failures = [], []
    for T, dim, kind in RANDOM_CASES:
        x = make_x(rng, T, dim, kind)
        w = rng.uniform(-0.5, 2.0, dim).astype(np.float32)
        ours, ref = ops.rmsnorm(x, w, EPS), hf_rmsnorm(x, w, EPS)
        err, scale, rel = max_errors(ours, ref)
        ok = rel <= ISOLATED_TOL or err == 0.0
        rows.append(f"{f'[{T}, {dim}] {kind}':24} {err:11.3e} {scale:11.3e} {rel:11.3e} "
                    f"{int(ulp_diff(ours, ref).max()):8d}  {'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append((T, dim, kind, rel))
    write_report("rmsnorm_random_vs_hf",
                 f"{'case':24} {'max_abs_err':>11} {'max_abs_ref':>11} {'err/ref':>11} {'max_ulp':>8}", rows)
    assert not failures, failures


def test_rmsnorm_is_within_one_ulp_of_exact(ops):
    """Double accumulation (D11) makes ours essentially correctly rounded; HF's fp32 math need not be."""
    rng = np.random.default_rng(1)
    rows, worst = [], 0
    for T, dim, kind in RANDOM_CASES:
        x = make_x(rng, T, dim, kind)
        w = rng.uniform(-0.5, 2.0, dim).astype(np.float32)
        exact = exact_rmsnorm(x, w, EPS)
        ours_ulp = int(ulp_diff(ops.rmsnorm(x, w, EPS), exact).max())
        hf_ulp = int(ulp_diff(hf_rmsnorm(x, w, EPS), exact).max())
        rows.append(f"{f'[{T}, {dim}] {kind}':24} {ours_ulp:10d} {hf_ulp:10d}")
        worst = max(worst, ours_ulp)
    write_report("rmsnorm_ulp_vs_exact", f"{'case':24} {'ours_ulp':>10} {'hf_ulp':>10}", rows)
    assert worst <= 1


# ---------------------------------------------------------------- real model activations

REAL = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]


@pytest.mark.parametrize("repo", REAL, ids=[r.split("/")[1] for r in REAL])
def test_rmsnorm_and_embed_on_real_activations(ops, hf_reference, repo):
    """Feed HF's own captured inputs and the checkpoint's weights through our ops,
    for every RMSNorm in the model, and compare with HF's captured outputs."""
    ref = hf_reference(repo, "paragraph")
    eps = json.loads((hf_snapshot(repo) / "config.json").read_text())["rms_norm_eps"]

    # Embedding: a copy, so it must be bit-identical.
    table = hf_tensor(repo, "model.embed_tokens.weight").numpy()
    assert np.array_equal(ops.embed(table, ref.token_ids).view(np.uint32), ref["embed"].view(np.uint32))
    del table

    checks = []
    for i in range(ref.n_layers):
        p, L = f"model.layers.{i}.", f"layer{i:02d}."
        checks.append((L + "attn_norm", L + "in", p + "input_layernorm.weight"))
        checks.append((L + "ffn_norm", L + "resid_mid", p + "post_attention_layernorm.weight"))
    checks.append(("final_norm", f"layer{ref.n_layers - 1:02d}.out", "model.norm.weight"))

    rows, failures = [], []
    for out_name, in_name, weight in checks:
        ours = ops.rmsnorm(ref[in_name], hf_tensor(repo, weight).numpy(), eps)
        err, scale, rel = max_errors(ours, ref[out_name])
        ok = rel <= ISOLATED_TOL
        rows.append(f"{out_name:20} {err:11.3e} {scale:11.3e} {rel:11.3e}  {'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append((out_name, rel))
    T = len(ref.token_ids)
    write_report(f"rmsnorm_real_{repo.split('/')[1]}_paragraph_T{T}",
                 f"{'checkpoint':20} {'max_abs_err':>11} {'max_abs_ref':>11} {'err/ref':>11}", rows)
    assert not failures, failures[:5]


# ---------------------------------------------------------------- errors cross the C boundary safely

def test_embed_bad_token_reports_message(ops):
    table = np.zeros((10, 4), dtype=np.float32)
    with pytest.raises(cops.OpError, match=r"token id 10 at position 2 out of range \[0, 10\)"):
        ops.embed(table, [0, 3, 10])
    with pytest.raises(cops.OpError, match="token id -1"):
        ops.embed(table, [-1])


def test_bad_shape_returns_error_code_not_crash(ops):
    x = np.zeros((1, 4), dtype=np.float32)
    rc = ops.lib.llm_rmsnorm(x, x[0], -1, 4, EPS, x)
    assert rc == 1
    assert ops.lib.llm_last_error().decode() == "rmsnorm: need dim > 0, T >= 0"


def test_process_exits_cleanly_after_an_error(ops):
    """Regression: a thread_local std::string in the DLL crashed the host process at exit
    (0xC0000005) once an error message had been stored. Every test still passed; only the
    exit code showed it. Run the scenario in a child process and require a clean exit."""
    import subprocess
    import sys
    code = (
        "import ctypes, sys, numpy as np\n"
        "lib = ctypes.CDLL(sys.argv[1])\n"
        "x = np.zeros(4, dtype=np.float32); p = x.ctypes.data_as(ctypes.c_void_p)\n"
        "assert lib.llm_rmsnorm(p, p, -1, 4, ctypes.c_float(1e-5), p) == 1\n"
    )
    r = subprocess.run([sys.executable, "-c", code, str(ops.path)], capture_output=True, text=True)
    assert r.returncode == 0, (r.returncode, r.stderr)


def test_successful_call_clears_last_error(ops):
    x = np.ones((1, 4), dtype=np.float32)
    ops.lib.llm_rmsnorm(x, x[0], -1, 4, EPS, x)
    ops.rmsnorm(x, x[0], EPS)
    assert ops.lib.llm_last_error() == b""
