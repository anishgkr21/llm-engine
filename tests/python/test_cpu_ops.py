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


# ---------------------------------------------------------------- matmul and SwiGLU, random inputs

# (T, in, out): Llama 3.2 shapes (q/o, k/v, gate/up, down), a decode step, odd sizes.
MATMUL_SHAPES = [(7, 2048, 2048), (7, 2048, 512), (5, 2048, 8192), (5, 8192, 2048),
                 (1, 2048, 2048), (3, 5, 7), (1, 1, 1), (0, 4, 3)]


def test_matmul_matches_f_linear_random(ops):
    rng = np.random.default_rng(2)
    rows, failures = [], []
    for T, n_in, n_out in MATMUL_SHAPES:
        x = rng.standard_normal((T, n_in)).astype(np.float32)
        W = (rng.standard_normal((n_out, n_in)) / np.sqrt(n_in)).astype(np.float32)
        ours = ops.matmul(x, W)
        ref = torch.nn.functional.linear(torch.from_numpy(x), torch.from_numpy(W)).numpy()
        assert ours.shape == ref.shape == (T, n_out)
        if T == 0:
            continue
        err, scale, rel = max_errors(ours, ref)
        ok = rel <= ISOLATED_TOL
        rows.append(f"{f'[{T}, {n_in}] x [{n_out}, {n_in}]^T':28} {err:11.3e} {scale:11.3e} {rel:11.3e}  "
                    f"{'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append((T, n_in, n_out, rel))
    write_report("matmul_random_vs_f_linear",
                 f"{'case':28} {'max_abs_err':>11} {'max_abs_ref':>11} {'err/ref':>11}", rows)
    assert not failures, failures


def test_matmul_within_one_ulp_of_exact_when_well_conditioned(ops):
    """Double accumulation (D11): ours rounds the float64 result once. Where heavy cancellation
    makes the output tiny compared with its terms, even float64 rounding order matters, so
    the 1-ULP claim is checked on outputs with |y| >= 1e-3 * sum_k |x_k * W_rk|."""
    rng = np.random.default_rng(3)
    for T, n_in, n_out in [(4, 2048, 512), (3, 8192, 256), (2, 7, 9)]:
        x = rng.standard_normal((T, n_in)).astype(np.float32)
        W = rng.standard_normal((n_out, n_in)).astype(np.float32)
        exact64 = x.astype(np.float64) @ W.astype(np.float64).T
        magnitude = np.abs(x).astype(np.float64) @ np.abs(W).astype(np.float64).T
        well = np.abs(exact64) >= 1e-3 * magnitude
        assert well.mean() > 0.9
        ulp = ulp_diff(ops.matmul(x, W), exact64.astype(np.float32))
        assert int(ulp[well].max()) <= 1, (T, n_in, n_out, int(ulp[well].max()))


def test_matmul_bit_identical_for_any_thread_count(ops):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((7, 2048)).astype(np.float32)
    W = rng.standard_normal((1000, 2048)).astype(np.float32)  # 1000 rows: uneven split
    default = ops.max_threads()
    try:
        results = {}
        for n in sorted({1, 2, 3, default}):
            ops.set_num_threads(n)
            assert ops.max_threads() == n
            results[n] = ops.matmul(x, W)
    finally:
        ops.set_num_threads(default)
    first = results[1].view(np.uint32)
    for n, y in results.items():
        assert np.array_equal(y.view(np.uint32), first), f"{n} threads differ from 1 thread"


def test_openmp_is_enabled(ops):
    # Not required for correctness (D11), but this dev machine's build should use it.
    assert ops.max_threads() > 1


def test_silu_mul_matches_hf_random(ops):
    rng = np.random.default_rng(5)
    gate = np.concatenate([rng.standard_normal(20000) * 4,
                           [0.0, -0.0, 1e-30, -1e-30, 20.0, -20.0, 88.0, -88.0, 100.0, -100.0, -1000.0]])
    gate = gate.astype(np.float32)
    up = rng.standard_normal(gate.size).astype(np.float32)
    ours = ops.silu_mul(gate, up)
    ref = (torch.nn.functional.silu(torch.from_numpy(gate)) * torch.from_numpy(up)).numpy()
    assert not np.isnan(ours).any()
    err, scale, rel = max_errors(ours, ref)
    with np.errstate(over="ignore"):  # exp(1000) -> inf on purpose: g / inf = -0 is the right limit
        exact = (gate.astype(np.float64) / (1 + np.exp(-gate.astype(np.float64))) * up).astype(np.float32)
    write_report("silu_mul_random_vs_hf", f"{'max_abs_err':>11} {'max_abs_ref':>11} {'err/ref':>11} "
                 f"{'ours_ulp_vs_exact':>18} {'hf_ulp_vs_exact':>16}",
                 [f"{err:11.3e} {scale:11.3e} {rel:11.3e} {int(ulp_diff(ours, exact).max()):18d} "
                  f"{int(ulp_diff(ref, exact).max()):16d}"])
    assert rel <= ISOLATED_TOL
    assert int(ulp_diff(ours, exact).max()) <= 1


@pytest.mark.parametrize("repo", REAL, ids=[r.split("/")[1] for r in REAL])
def test_matmul_and_swiglu_on_real_activations(ops, hf_reference, repo):
    """Every matmul and SwiGLU in the model, each fed HF's own captured input, so each
    checkpoint's error comes from that op alone (isolated mode, D13)."""
    ref = hf_reference(repo, "paragraph")
    rows, failures = [], []

    def check(out_name: str, ours: np.ndarray):
        err, scale, rel = max_errors(ours, ref[out_name])
        ok = rel <= ISOLATED_TOL
        rows.append(f"{out_name:18} {err:11.3e} {scale:11.3e} {rel:11.3e}  {'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append((out_name, rel))

    for i in range(ref.n_layers):
        p, L = f"model.layers.{i}.", f"layer{i:02d}."
        W = lambda name: hf_tensor(repo, p + name).numpy()
        h = ref[L + "attn_norm"]
        check(L + "q", ops.matmul(h, W("self_attn.q_proj.weight")))
        check(L + "k", ops.matmul(h, W("self_attn.k_proj.weight")))
        check(L + "v", ops.matmul(h, W("self_attn.v_proj.weight")))
        check(L + "o_proj", ops.matmul(ref[L + "attn_out"], W("self_attn.o_proj.weight")))
        h2 = ref[L + "ffn_norm"]
        check(L + "gate", ops.matmul(h2, W("mlp.gate_proj.weight")))
        check(L + "up", ops.matmul(h2, W("mlp.up_proj.weight")))
        check(L + "mlp_act", ops.silu_mul(ref[L + "gate"], ref[L + "up"]))
        check(L + "down", ops.matmul(ref[L + "mlp_act"], W("mlp.down_proj.weight")))
    lm_head = "lm_head.weight" if "TinyLlama" in repo else "model.embed_tokens.weight"  # Llama 3.2: tied
    check("logits", ops.matmul(ref["final_norm"], hf_tensor(repo, lm_head).numpy()))

    write_report(f"matmul_swiglu_real_{repo.split('/')[1]}_paragraph_T{len(ref.token_ids)}",
                 f"{'checkpoint':18} {'max_abs_err':>11} {'max_abs_ref':>11} {'err/ref':>11}", rows)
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


EXIT_SCENARIOS = {
    # A stored error message (thread_local state in the DLL).
    "after_error": "assert lib.llm_rmsnorm(p, p, -1, 4, ctypes.c_float(1e-5), p) == 1\n",
    # OpenMP worker threads, statically linked into the DLL, still alive at exit.
    "after_parallel_matmul": (
        "W = np.ones((4096, 64), dtype=np.float32); y = np.zeros((2, 4096), dtype=np.float32)\n"
        "xx = np.ones((2, 64), dtype=np.float32)\n"
        "f = lambda a: a.ctypes.data_as(ctypes.c_void_p)\n"
        "assert lib.llm_matmul(f(xx), f(W), 2, 64, 4096, f(y)) == 0 and y[1, 4095] == 64\n"
    ),
    # attention's own parallel region (per-thread scratch, collapse(2)).
    "after_parallel_attention": (
        "q = np.ones((64, 32 * 64), dtype=np.float32); kv = np.ones((64, 8 * 64), dtype=np.float32)\n"
        "o = np.zeros_like(q); f = lambda a: a.ctypes.data_as(ctypes.c_void_p)\n"
        "assert lib.llm_attention(f(q), f(kv), f(kv), 64, 0, 32, 8, 64, f(o)) == 0 and o[63, -1] == 1\n"
    ),
    # A KV cache handle the caller never destroyed.
    "kv_cache_leaked": (
        "h = ctypes.c_void_p()\n"
        "assert lib.llm_kv_cache_create(2, 16, 2, 8, ctypes.byref(h)) == 0 and h.value\n"
    ),
}


@pytest.mark.parametrize("scenario", list(EXIT_SCENARIOS))
def test_process_exits_cleanly(ops, scenario):
    """Regression: a thread_local std::string in the DLL crashed the host process at exit
    (0xC0000005) once an error message had been stored. Every test still passed; only the
    exit code showed it. Run each scenario in a child process and require a clean, prompt exit."""
    import subprocess
    import sys
    code = (
        "import ctypes, sys, numpy as np\n"
        "lib = ctypes.CDLL(sys.argv[1])\n"
        "x = np.zeros(4, dtype=np.float32); p = x.ctypes.data_as(ctypes.c_void_p)\n"
        + EXIT_SCENARIOS[scenario]
    )
    r = subprocess.run([sys.executable, "-c", code, str(ops.path)], capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, (r.returncode, r.stderr)


def test_successful_call_clears_last_error(ops):
    x = np.ones((1, 4), dtype=np.float32)
    ops.lib.llm_rmsnorm(x, x[0], -1, 4, EPS, x)
    ops.rmsnorm(x, x[0], EPS)
    assert ops.lib.llm_last_error() == b""
