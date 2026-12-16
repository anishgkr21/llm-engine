"""The full CPU forward pass (src/model/cpu_model.cpp) vs Hugging Face, checkpoint by
checkpoint (DESIGN.md D10, D13).

Modes:
  end-to-end: our forward over the whole prompt; every checkpoint (embedding, RoPE
    tables, each op of each layer, final norm, logits) is compared with HF's.
    Errors accumulate through the layers. Tolerance: err / max|ref| <= 1e-4.
  isolated: each layer gets HF's input for that layer (and the head gets HF's last
    hidden state), so an error can only come from that layer's own ops.
    Tolerance: err / max|ref| <= 1e-5.
  prefill then decode: a prefix in one call, then one token per call; each step's
    logits must equal the same row of the full-prompt run bit for bit, and HF's
    within the end-to-end tolerance.

Tables are written to build/reports/. The real models are loaded into this process
(~5 GB) only after their HF references were produced in a subprocess (D13: RAM).
"""

from __future__ import annotations

import gc

import numpy as np
import pytest

import convert
import cops
from helpers import (LLAMA3_SCALING, PROMPTS, Reference, encode, hf_snapshot, make_checkpoint,
                     max_errors, run_hf_reference, write_report)

E2E_TOL = 1e-4       # DESIGN.md D13
ISOLATED_TOL = 1e-5
REAL = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]
LAYER = ["in", "attn_norm", "q", "k", "v", "q_rope", "k_rope", "k_cache", "v_cache",
         "attn_out", "o_proj", "resid_mid", "ffn_norm", "gate", "up", "mlp_act", "down", "out"]
HEADER = (f"{'checkpoint':20} {'shape':>14} {'max_abs_err':>11} {'max_abs_ref':>11} "
          f"{'err/ref':>11} {'tol':>7}")


def checkpoint_order(n_layers: int) -> list[str]:
    names = ["embed", "inv_freq", "rope_cos", "rope_sin"]
    for i in range(n_layers):
        names += [f"layer{i:02d}.{w}" for w in LAYER]
    return names + ["final_norm", "logits"]


def compare(ours: dict[str, np.ndarray], ref: Reference, names: list[str], tol: float):
    """Table rows and the list of failing checkpoints (in forward order)."""
    rows, failures = [], []
    for name in names:
        want = ref[name]
        got = ours[name].reshape(want.shape)  # ours are [rows, cols]; HF's k_cache is [T, n_kv, hd]
        err, scale, rel = max_errors(got, want)
        ok = rel <= tol and np.isfinite(got).all()
        rows.append(f"{name:20} {'x'.join(map(str, want.shape)):>14} {err:11.3e} {scale:11.3e} "
                    f"{rel:11.3e} {tol:7.0e}  {'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append((name, rel))
    return rows, failures


def first_failure(failures):
    """'layer07.attn_out (rel 3.1e-4)': the op where the error first exceeds tolerance."""
    return None if not failures else f"{failures[0][0]} (err/ref {failures[0][1]:.2e}); {len(failures)} failing"


# ---------------------------------------------------------------- tiny synthetic checkpoints
# Fast and self-contained: no download, so these run everywhere. Two variants cover
# both code paths of everything config-dependent (RoPE scaling, tied lm_head).

TINY = {
    "tiny_untied_unscaled": {},
    "tiny_tied_llama3": dict(tie_word_embeddings=True, rope_theta=500000.0,
                             rope_scaling=dict(LLAMA3_SCALING, original_max_position_embeddings=16)),
}
TINY_TOKENS = [1, 4, 7, 2, 9, 0, 3, 3, 8, 5, 6, 1]


@pytest.mark.parametrize("variant", list(TINY))
def test_tiny_model_matches_hf_at_every_checkpoint(ops, tmp_path, variant):
    src = make_checkpoint(tmp_path / "hf", **TINY[variant])
    # transformers only loads an unsharded checkpoint under this exact name.
    (src / "model-00000-of-00001.safetensors").rename(src / "model.safetensors")
    out = tmp_path / "model.bin"
    convert.convert(src, out, log=None)
    ref = Reference(run_hf_reference(src, TINY_TOKENS, tmp_path / "ref"))
    with cops.Model(ops, out, max_seq=64) as m:
        logits, trace = m.forward(TINY_TOKENS, 0, all_positions=True, trace=True)
        rows, failures = compare(trace, ref, checkpoint_order(ref.n_layers), E2E_TOL)
        write_report(f"forward_{variant}", HEADER, rows)
        assert np.array_equal(logits, trace["logits"])
        assert not failures, first_failure(failures)
        # Decode one token at a time from the start; each row is the full run's row.
        m.reset()
        for pos, tok in enumerate(TINY_TOKENS):
            row = m.forward([tok], pos)
            assert np.array_equal(row[0].view(np.uint32), logits[pos].view(np.uint32)), pos
        assert m.cache_length == len(TINY_TOKENS)


# ---------------------------------------------------------------- real models

class Engine:
    def __init__(self, repo, refs, model):
        self.repo, self.refs, self.model = repo, refs, model
        self.short_name = repo.split("/")[1]


@pytest.fixture(scope="module", params=REAL, ids=[r.split("/")[1] for r in REAL])
def engine(request, ops, converted_model, tmp_path_factory):
    """One real model at a time, loaded after all of its HF references exist."""
    repo = request.param
    try:
        snap = hf_snapshot(repo)
    except Exception:
        pytest.skip(f"{repo} is not in the local Hugging Face cache")
    refs = {}
    for prompt, text in PROMPTS.items():  # HF runs (subprocesses) before we take ~5 GB
        refs[prompt] = Reference(run_hf_reference(snap, encode(snap, text), tmp_path_factory.mktemp("ref")))
    _, model_bin = converted_model(repo)
    gc.collect()
    m = cops.Model(ops, model_bin, max_seq=2048)
    yield Engine(repo, refs, m)
    m.close()
    gc.collect()


@pytest.mark.parametrize("prompt", list(PROMPTS))
def test_end_to_end_every_checkpoint_matches_hf(engine, prompt):
    ref, m = engine.refs[prompt], engine.model
    T = len(ref.token_ids)
    m.reset()
    logits, trace = m.forward(ref.token_ids, 0, all_positions=True, trace=True)
    assert m.cache_length == T
    rows, failures = compare(trace, ref, checkpoint_order(ref.n_layers), E2E_TOL)
    # Top-1 agreement at every position: the quantity greedy decoding depends on.
    hf_logits = ref["logits"]
    ours_top, hf_top = logits.argmax(-1), hf_logits.argmax(-1)
    srt = np.sort(hf_logits, axis=-1)
    gaps = srt[:, -1] - srt[:, -2]
    disagree = np.nonzero(ours_top != hf_top)[0]
    rows.append(f"top-1 agreement: {T - len(disagree)}/{T} positions; smallest HF top-2 gap "
                f"{gaps.min():.3e} at position {int(gaps.argmin())}")
    for p in disagree:
        rows.append(f"  position {p}: ours {ours_top[p]}, HF {hf_top[p]}, HF top-2 gap {gaps[p]:.3e}")
    write_report(f"forward_e2e_{engine.short_name}_{prompt}_T{T}", HEADER, rows)
    assert not failures, first_failure(failures)
    # A disagreement is acceptable only where HF itself has a near-tie.
    assert all(gaps[p] < 1e-3 for p in disagree), [(int(p), float(gaps[p])) for p in disagree]


def test_isolated_layers_match_hf(engine):
    """Each layer fed HF's input for that layer; the head fed HF's last hidden state."""
    ref, m = engine.refs["paragraph"], engine.model
    rows, failures = [], []
    m.reset()
    for i in range(ref.n_layers):
        L = f"layer{i:02d}."
        out, trace = m.run_layer(i, ref[L + "in"], 0, trace=True)
        r, f = compare(trace, ref, [L + w for w in LAYER], ISOLATED_TOL)
        rows += r
        failures += f
    assert m.cache_length == 0  # run_layer never advances
    _, trace = m.run_head(ref[f"layer{ref.n_layers - 1:02d}.out"], trace=True)
    r, f = compare(trace, ref, ["final_norm", "logits"], ISOLATED_TOL)
    rows += r
    failures += f
    write_report(f"forward_isolated_{engine.short_name}_paragraph_T{len(ref.token_ids)}", HEADER, rows)
    assert not failures, first_failure(failures)


def test_prefill_then_decode_matches_full_prompt(engine):
    """Prefill T-4 tokens, then 4 single-token steps: the way generation runs."""
    ref, m = engine.refs["paragraph"], engine.model
    ids, T, k = ref.token_ids, len(ref.token_ids), 4
    m.reset()
    full = m.forward(ids, 0, all_positions=True)
    m.reset()
    steps = [m.forward(ids[:T - k], 0)[0]]
    for pos in range(T - k, T):
        steps.append(m.forward([ids[pos]], pos)[0])
    positions = list(range(T - k - 1, T))  # prefill's last row, then each decode step
    assert m.cache_length == T
    rows = []
    for pos, got in zip(positions, steps):
        same = np.array_equal(got.view(np.uint32), full[pos].view(np.uint32))
        err, scale, rel = max_errors(got, ref["logits"][pos])
        rows.append(f"position {pos:4d} {'prefill' if pos == T - k - 1 else 'decode':8} "
                    f"bits_eq_full={'yes' if same else 'NO':3} vs_hf err/ref {rel:.3e}")
        assert same, pos
        assert rel <= E2E_TOL, (pos, rel)
    write_report(f"forward_decode_{engine.short_name}_paragraph", "", rows)


def test_forward_errors_reach_python(engine):
    m = engine.model
    m.reset()
    m.forward([1, 2, 3], 0, logits=False)
    with pytest.raises(cops.OpError, match="forward at start_pos 0 but the cache holds 3 positions"):
        m.forward([4], 0)
    with pytest.raises(cops.OpError, match="token id"):
        m.forward([m.config.vocab_size], 3)
    assert m.cache_length == 3
    m.reset()


def test_model_load_errors_reach_python(ops, tmp_path):
    import ctypes
    import os
    bad = tmp_path / "not_a_model.bin"
    bad.write_bytes(b"\0" * 200)
    h = ctypes.c_void_p()
    with pytest.raises(cops.OpError, match="bad magic"):
        ops._check(ops.lib.llm_model_load(os.fsencode(bad), 16, ctypes.byref(h)))
    assert not h.value  # no handle on failure
