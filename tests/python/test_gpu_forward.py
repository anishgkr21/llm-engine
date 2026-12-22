"""The GPU forward pass, llm::GpuModel (src/model/gpu_model.cpp, DESIGN.md D26 16c), through
the llm_cuda_ops bridge.

The accuracy rule, set in D26 before measuring:
  1. Wiring, bitwise: every traced op equals the standalone GPU op (already verified against
     its fp32 model, D22-D26) run on the same traced inputs; each layer's input is the
     previous layer's output; RoPE's table equals the CPU's rope_cos_sin. By transitivity the
     forward pass equals its fp32 model.
  2. D13's tolerances against HF, unchanged: end to end err/ref <= 1e-4 at every checkpoint
     (short, paragraph, unicode), isolated layers <= 1e-5 (paragraph).
  3. Top-1 at every position equals HF's (stricter than the CPU test: no near-tie excuse).
  4. Greedy generation equals HF generate token for token (test_gpu_generate.py, 16d).
Also: decode = prefill bit for bit, here on paragraph and in gpu_forward_check (under
compute-sanitizer) on tiny synthetic checkpoints.

The e2e test saves each prompt's GPU logits and ids to build/reports/gpu_logits/ for the
dev-PC replay against the CPU model (tools/gpu_cpu_drift.py, reported, not gated).
One real model on the GPU at a time; every HF run happens before the upload.
Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import gc
import os
import subprocess

import numpy as np
import pytest

import convert
import llmbin
from cops import OpError, cuda_exe
from helpers import PROMPTS, REPORTS_DIR, Reference, make_checkpoint, max_errors, run_hf_reference, write_report
from test_forward import (E2E_TOL, HEADER, ISOLATED_TOL, LAYER, TINY, TINY_TOKENS, checkpoint_order, compare,
                          first_failure)
from test_gpu_weights import SANITIZER_ARGS

pytestmark = pytest.mark.cuda

REAL = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]
WIRING_HEADER = f"{'checkpoint':20} {'shape':>14} {'bits_off':>9}"


# ---------------------------------------------------------------- rule 1: the wiring check

def wiring_check(cuda_ops, ops, wb: llmbin.LlmBin, trace: dict, ids, start_pos: int = 0):
    """Each traced value against the standalone GPU op on the traced inputs. Returns
    (report rows, failing checkpoint names). For start_pos == 0 only (the cache holds
    exactly this call's K and V)."""
    assert start_pos == 0
    c = wb.config
    eps = c.norm_eps
    W = wb.array
    rows, failures = [], []

    def check(name, want):
        got = trace[name]
        want = np.ascontiguousarray(want, np.float32).reshape(got.shape)
        off = int(np.count_nonzero(got.view(np.uint32) != want.view(np.uint32)))
        rows.append(f"{name:20} {'x'.join(map(str, got.shape)):>14} {off:9d}  {'ok' if off == 0 else 'FAIL'}")
        if off:
            failures.append(name)

    T = len(ids)
    check("embed", cuda_ops.embed(W("model.embed_tokens.weight"), ids))
    inv_freq = ops.rope_inv_freq_for(c)
    check("inv_freq", inv_freq)
    cos, sin = ops.rope_cos_sin(inv_freq, start_pos, T)
    check("rope_cos", cos)
    check("rope_sin", sin)
    prev = trace["embed"]
    for i in range(c.n_layers):
        L, p = f"layer{i:02d}.", f"model.layers.{i}."
        t = lambda w: trace[L + w]
        check(L + "in", prev)
        check(L + "attn_norm", cuda_ops.rmsnorm(t("in"), W(p + "input_layernorm.weight"), eps))
        check(L + "q", cuda_ops.matmul(t("attn_norm"), W(p + "self_attn.q_proj.weight")))
        check(L + "k", cuda_ops.matmul(t("attn_norm"), W(p + "self_attn.k_proj.weight")))
        check(L + "v", cuda_ops.matmul(t("attn_norm"), W(p + "self_attn.v_proj.weight")))
        check(L + "q_rope", cuda_ops.rope_apply(t("q"), c.n_heads, trace["rope_cos"], trace["rope_sin"]))
        check(L + "k_rope", cuda_ops.rope_apply(t("k"), c.n_kv_heads, trace["rope_cos"], trace["rope_sin"]))
        check(L + "k_cache", t("k_rope"))
        check(L + "v_cache", t("v"))
        check(L + "attn_out", cuda_ops.attention(t("q_rope"), t("k_cache"), t("v_cache"), start_pos, c.n_heads,
                                                 c.n_kv_heads))
        check(L + "o_proj", cuda_ops.matmul(t("attn_out"), W(p + "self_attn.o_proj.weight")))
        check(L + "resid_mid", cuda_ops.add(t("in"), t("o_proj")))
        check(L + "ffn_norm", cuda_ops.rmsnorm(t("resid_mid"), W(p + "post_attention_layernorm.weight"), eps))
        check(L + "gate", cuda_ops.matmul(t("ffn_norm"), W(p + "mlp.gate_proj.weight")))
        check(L + "up", cuda_ops.matmul(t("ffn_norm"), W(p + "mlp.up_proj.weight")))
        check(L + "mlp_act", cuda_ops.silu_mul(t("gate"), t("up")))
        check(L + "down", cuda_ops.matmul(t("mlp_act"), W(p + "mlp.down_proj.weight")))
        check(L + "out", cuda_ops.add(t("resid_mid"), t("down")))
        prev = t("out")
    rows_in = prev[-trace["final_norm"].shape[0]:]  # all positions, or the last row
    check("final_norm", cuda_ops.rmsnorm(rows_in, W("model.norm.weight"), eps))
    lm_head = W("model.embed_tokens.weight" if c.tied_embeddings else "lm_head.weight")
    check("logits", cuda_ops.matmul(trace["final_norm"], lm_head))
    return rows, failures


def top1_rows(logits: np.ndarray, hf_logits: np.ndarray):
    """Rule 3: (report rows, positions where our argmax differs from HF's)."""
    ours, hf = logits.argmax(-1), hf_logits.argmax(-1)
    srt = np.sort(hf_logits, axis=-1)
    gaps = srt[:, -1] - srt[:, -2]
    bad = np.nonzero(ours != hf)[0]
    T = len(ours)
    rows = [f"top-1 agreement: {T - len(bad)}/{T} positions (strict, D26); smallest HF top-2 gap "
            f"{gaps.min():.3e} at position {int(gaps.argmin())}"]
    rows += [f"  position {p}: ours {ours[p]}, HF {hf[p]}, HF top-2 gap {gaps[p]:.3e}" for p in bad]
    return rows, [int(p) for p in bad]


# ---------------------------------------------------------------- tiny synthetic checkpoints

@pytest.fixture(scope="module")
def tiny(cuda_ops, tmp_path_factory):
    """{variant: (model.bin, HF Reference)} for test_forward's two tiny checkpoints."""
    out = {}
    for variant, kw in TINY.items():
        tmp = tmp_path_factory.mktemp(variant)
        src = make_checkpoint(tmp / "hf", **kw)
        (src / "model-00000-of-00001.safetensors").rename(src / "model.safetensors")
        convert.convert(src, tmp / "model.bin", log=None)
        out[variant] = (tmp / "model.bin", Reference(run_hf_reference(src, TINY_TOKENS, tmp / "ref")))
    return out


@pytest.mark.parametrize("variant", list(TINY))
def test_tiny_gpu_model_wiring_hf_and_decode(cuda_ops, ops, tiny, variant):
    model_bin, ref = tiny[variant]
    with cuda_ops.model(model_bin, max_seq=64) as m:
        logits, trace = m.forward(TINY_TOKENS, 0, all_positions=True, trace=True)
        assert np.array_equal(logits, trace["logits"])
        wrows, wfail = wiring_check(cuda_ops, ops, llmbin.read(model_bin), trace, TINY_TOKENS)
        rows, failures = compare(trace, ref, checkpoint_order(ref.n_layers), E2E_TOL)
        write_report(f"gpu_forward_{variant}", HEADER, rows + ["", WIRING_HEADER] + wrows)
        assert not wfail, wfail
        assert not failures, first_failure(failures)
        m.reset()
        for pos, tok in enumerate(TINY_TOKENS):  # decode from the start: each row is the full run's
            row = m.forward([tok], pos)
            assert np.array_equal(row[0].view(np.uint32), logits[pos].view(np.uint32)), pos
        assert m.cache_length == len(TINY_TOKENS)


def run_forward_check(model_bin, sanitizer: str | None = None) -> subprocess.CompletedProcess:
    cmd = [*([sanitizer, *SANITIZER_ARGS] if sanitizer else []), str(cuda_exe("gpu_forward_check")),
           str(model_bin), "12"]
    return subprocess.run(cmd, capture_output=True, text=True)


def test_tiny_decode_equals_prefill_under_compute_sanitizer(cuda_ops, tiny):
    sanitizer = os.environ.get("LLM_SANITIZER")
    for variant, (model_bin, _) in tiny.items():
        r = run_forward_check(model_bin, sanitizer)
        out = r.stdout + r.stderr
        assert r.returncode == 0 and "result: ok" in r.stdout, out
        assert "prefill 8 + 4 decode steps: bit-identical to the full run" in r.stdout, out
        assert "12 single-token steps from position 0: bit-identical to the full run" in r.stdout, out
        assert "with an event recorder: bit-identical to the full run" in r.stdout, out  # D27
        if sanitizer:
            assert "ERROR SUMMARY: 0 errors" in out, out
    if not sanitizer:
        pytest.skip("ran without compute-sanitizer: LLM_SANITIZER not set")


def test_gpu_model_errors_reach_python(cuda_ops, tiny):
    import ctypes
    model_bin, _ = tiny["tiny_untied_unscaled"]
    with pytest.raises(OpError, match=r"GPU max_seq must be in \[1, 2048\], got 4096"):
        cuda_ops.model(model_bin, max_seq=4096)
    h = ctypes.c_void_p()
    with pytest.raises(OpError, match="bad magic"):
        bad = model_bin.with_name("not_a_model.bin")
        bad.write_bytes(b"\0" * 200)
        cuda_ops._check(cuda_ops.lib.llm_cuda_model_load(os.fsencode(bad), 16, ctypes.byref(h)))
    assert not h.value
    with cuda_ops.model(model_bin, max_seq=300) as m:
        m.forward([1, 2, 3], 0, logits=False)
        with pytest.raises(OpError, match="forward at start_pos 0 but the cache holds 3 positions"):
            m.forward([4], 0)
        with pytest.raises(OpError, match="token id"):
            m.forward([m.config.vocab_size], 3)
        with pytest.raises(OpError, match="exceed max_seq 300"):
            m.forward([1] * 298, 3)
        assert m.cache_length == 3
        m.reset()
        with pytest.raises(OpError, match="all-positions logits on the GPU need T <= 256, got 257"):
            m.forward([1] * 257, 0, all_positions=True)
        assert m.cache_length == 0
        m.forward([1] * 257, 0)  # last row only: fine
        assert m.cache_length == 257


# ---------------------------------------------------------------- real models

class GpuEngine:
    def __init__(self, repo, refs, model, wb):
        self.repo, self.refs, self.model, self.wb = repo, refs, model, wb
        self.short_name = repo.split("/")[1]


@pytest.fixture(scope="module", params=REAL, ids=[r.split("/")[1] for r in REAL])
def gpu_engine(request, cuda_ops, hf_reference, converted_model):
    """One real model on the GPU at a time, uploaded after all of its HF references exist."""
    repo = request.param
    refs = {prompt: hf_reference(repo, prompt) for prompt in PROMPTS}  # HF subprocesses first
    _, model_bin = converted_model(repo)
    gc.collect()
    m = cuda_ops.model(model_bin, max_seq=2048)
    yield GpuEngine(repo, refs, m, llmbin.read(model_bin))
    m.close()
    gc.collect()


def test_wiring_is_bitwise(gpu_engine, cuda_ops, ops):
    """Rule 1 on paragraph: every op of the forward pass equals its standalone GPU op."""
    ref, m = gpu_engine.refs["paragraph"], gpu_engine.model
    m.reset()
    _, trace = m.forward(ref.token_ids, 0, all_positions=True, trace=True)
    rows, failures = wiring_check(cuda_ops, ops, gpu_engine.wb, trace, ref.token_ids)
    rows.append(f"checkpoints: {len(rows)}, failing: {len(failures)}")
    write_report(f"gpu_wiring_{gpu_engine.short_name}_paragraph_T{len(ref.token_ids)}", WIRING_HEADER, rows)
    assert not failures, failures[:5]


@pytest.mark.parametrize("prompt", list(PROMPTS))
def test_end_to_end_matches_hf_and_top1(gpu_engine, prompt):
    """Rules 2 and 3 end to end; saves the logits for the dev-PC GPU-vs-CPU replay."""
    ref, m = gpu_engine.refs[prompt], gpu_engine.model
    T = len(ref.token_ids)
    m.reset()
    logits, trace = m.forward(ref.token_ids, 0, all_positions=True, trace=True)
    assert m.cache_length == T
    assert np.array_equal(logits, trace["logits"])
    rows, failures = compare(trace, ref, checkpoint_order(ref.n_layers), E2E_TOL)
    trows, bad = top1_rows(logits, ref["logits"])
    write_report(f"gpu_forward_e2e_{gpu_engine.short_name}_{prompt}_T{T}", HEADER, rows + trows)
    out = REPORTS_DIR / "gpu_logits"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{gpu_engine.short_name}_{prompt}.npz", ids=np.asarray(ref.token_ids, np.int32), logits=logits)
    assert not failures, first_failure(failures)
    assert not bad, f"top-1 differs from HF at positions {bad}"


def test_isolated_layers_match_hf(gpu_engine):
    """Rule 2 isolated: each layer fed HF's input for it; the head fed HF's last hidden state."""
    ref, m = gpu_engine.refs["paragraph"], gpu_engine.model
    rows, failures = [], []
    m.reset()
    for i in range(ref.n_layers):
        L = f"layer{i:02d}."
        _, trace = m.run_layer(i, ref[L + "in"], 0, trace=True)
        r, f = compare(trace, ref, [L + w for w in LAYER], ISOLATED_TOL)
        rows += r
        failures += f
    assert m.cache_length == 0  # run_layer never advances
    _, trace = m.run_head(ref[f"layer{ref.n_layers - 1:02d}.out"], trace=True)
    r, f = compare(trace, ref, ["final_norm", "logits"], ISOLATED_TOL)
    rows += r
    failures += f
    write_report(f"gpu_forward_isolated_{gpu_engine.short_name}_paragraph_T{len(ref.token_ids)}", HEADER, rows)
    assert not failures, first_failure(failures)


def test_prefill_then_decode_matches_full_prompt(gpu_engine):
    """Prefill T-4 tokens, then 4 single-token steps: bit-identical to the full run's rows."""
    ref, m = gpu_engine.refs["paragraph"], gpu_engine.model
    ids, T, k = ref.token_ids, len(ref.token_ids), 4
    m.reset()
    full = m.forward(ids, 0, all_positions=True)
    m.reset()
    steps = [m.forward(ids[:T - k], 0)[0]]
    for pos in range(T - k, T):
        steps.append(m.forward([ids[pos]], pos)[0])
    assert m.cache_length == T
    rows, same_all = [], True
    for pos, got in zip(range(T - k - 1, T), steps):
        same = np.array_equal(got.view(np.uint32), full[pos].view(np.uint32))
        same_all &= same
        rel = max_errors(got, ref["logits"][pos])[2]
        rows.append(f"position {pos:4d} {'prefill' if pos == T - k - 1 else 'decode':8} "
                    f"bits_eq_full={'yes' if same else 'NO':3} vs_hf err/ref {rel:.3e}")
    write_report(f"gpu_forward_decode_{gpu_engine.short_name}_paragraph", "", rows)
    assert same_all, rows
