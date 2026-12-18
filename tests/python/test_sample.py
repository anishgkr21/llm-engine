"""The sampler and sampled generation (llm::sample_token, llm::generate_sample,
DESIGN.md D18).

Our random numbers are not torch's, so individual draws cannot be compared with HF.
Instead:
  - Statistics: the frequencies of our draws must fit the distribution HF samples from,
    softmax(HF warper chain(logits)), by a chi-square test. As in test_philox.py, a test
    fails only if p < 0.001, a threshold fixed before running, and a negative control
    (the same draws against a slightly different distribution) must fail.
  - Reproducibility: the same (seed, stream) gives the same tokens, across calls,
    thread counts, the C API and the CLI; seeds and streams change the output.
  - Real model (slow): every sampled token of Llama 3.2 1B is in HF's kept set for the
    logits at that step, and the probability we report is our filter's.
"""

from __future__ import annotations

import gc
import subprocess
from collections import Counter

import numpy as np
import pytest
import torch
from scipy import stats

import convert
import convert_tokenizer as ct
import cops
from helpers import PROMPTS, encode, hf_snapshot, make_checkpoint, write_report
from test_filter import Tally, compare_row, hf_apply, hf_chain
from test_generate import cli_exe

ALPHA = 1e-3  # fixed before running
N_DRAWS = 200_000
LLAMA = "meta-llama/Llama-3.2-1B"
LLAMA_DEFAULTS = (0.6, 50, 0.9)


def hf_probs(row: np.ndarray, temperature: float, top_k: int, top_p: float) -> np.ndarray:
    """The distribution HF's generate() samples from: softmax of the warped scores (fp32)."""
    scores = hf_apply(hf_chain(temperature, top_k, top_p), row) if (temperature != 1.0 or top_k or top_p < 1.0) \
        else np.asarray(row, np.float32)
    p = torch.softmax(torch.from_numpy(scores), dim=-1).numpy().astype(np.float64)
    return p / p.sum()


def chi_square(counts: Counter, probs: dict, n: int) -> tuple[float, float, int, int]:
    """(statistic, p, bins, draws outside probs' support). Categories with an expected count
    below 5 are pooled into one bin (added to the smallest bin if the pool is still < 5)."""
    outside = sum(c for t, c in counts.items() if probs.get(t, 0.0) <= 0.0)
    cats = sorted((t for t, q in probs.items() if q > 0), key=lambda t: -probs[t])
    big = [t for t in cats if probs[t] * n >= 5]
    small = [t for t in cats if probs[t] * n < 5]
    obs = [counts.get(t, 0) for t in big]
    exp = [probs[t] * n for t in big]
    if small:
        o, e = sum(counts.get(t, 0) for t in small), sum(probs[t] for t in small) * n
        if e >= 5 or not obs:
            obs.append(o)
            exp.append(e)
        else:
            obs[-1] += o
            exp[-1] += e
    exp = np.array(exp) * (sum(obs) / sum(exp))  # scale expected counts to the observed total
    if len(obs) < 2:
        return 0.0, 1.0, len(obs), outside
    res = stats.chisquare(obs, exp)
    return float(res.statistic), float(res.pvalue), len(obs), outside


def as_dict(p: np.ndarray) -> dict:
    return {int(i): float(p[i]) for i in np.flatnonzero(p > 0)}


# ---------------------------------------------------------------- the sampler alone

def sampler_cases():
    small = np.array([2.0, 1.5, 1.4, 1.0, 0.3, 0.0, -0.5, -1.0, -2.0, -3.0], np.float32)
    normal = (np.random.default_rng(31).standard_normal(128256) * 2).astype(np.float32)
    return [
        ("small n=10", small, (1.0, 0, 1.0)),
        ("small n=10", small, (0.7, 3, 1.0)),
        ("small n=10", small, (1.0, 0, 0.8)),
        ("small n=10", small, LLAMA_DEFAULTS),
        ("normal n=128256 sigma=2", normal, LLAMA_DEFAULTS),
        ("normal n=128256 sigma=2", normal, (1.0, 0, 0.9)),
    ]


def test_sampler_draws_follow_hf_distribution(ops):
    """N_DRAWS draws along the step axis (one request, many tokens) from one logit row."""
    rows, failures = [], []
    for i, (label, row, (T, k, p)) in enumerate(sampler_cases()):
        draws = ops.sample(row, T, k, p, seed=1000 + i, stream=0, step0=0, count=N_DRAWS)
        counts = Counter(draws.tolist())
        want = as_dict(hf_probs(row, T, k, p))
        chi2, pv, bins, outside = chi_square(counts, want, N_DRAWS)
        # Negative control: the same draws against HF's distribution at 1.1 x temperature.
        _, pv_ctl, _, _ = chi_square(counts, as_dict(hf_probs(row, T * 1.1, k, p)), N_DRAWS)
        rows.append(f"{label:<24} T={T:<4} k={k:<3} p={p:<4} {len(want):>7} {bins:>6} {chi2:>12.1f} "
                    f"{pv:>8.4f} {outside:>8}   {pv_ctl:.2e}")
        if pv < ALPHA or outside:
            failures.append((label, T, k, p, pv, outside))
        if pv_ctl >= ALPHA:
            failures.append((label, T, k, p, "control did not fail", pv_ctl))
    write_report("sample_vs_hf_distribution",
                 f"{N_DRAWS} draws per case (steps 0..N-1 of one stream) vs softmax(HF warpers(row)).\n"
                 f"Fails if p < {ALPHA} or any draw has HF probability 0. Control: the same draws against\n"
                 f"HF's distribution at 1.1 x T (must fail).\n"
                 f"{'case':<24} {'settings':<20} {'support':>7} {'bins':>6} {'chi2':>12} {'p':>8} "
                 f"{'outside':>8}   control p", rows)
    assert not failures, failures


def test_sampler_draws_across_streams_follow_hf_distribution(ops):
    """The stream axis: many requests, one draw each at the same step."""
    label, row, (T, k, p) = sampler_cases()[2]
    n = 20_000
    draws = [int(ops.sample(row, T, k, p, seed=3, stream=s, step0=7, count=1)[0]) for s in range(n)]
    chi2, pv, bins, outside = chi_square(Counter(draws), as_dict(hf_probs(row, T, k, p)), n)
    write_report("sample_streams_vs_hf_distribution",
                 f"{n} draws, one per stream (seed 3, step 7), {label}, T={T} k={k} p={p}.\n"
                 f"{'bins':>6} {'chi2':>10} {'p':>8} {'outside':>8}",
                 [f"{bins:>6} {chi2:>10.2f} {pv:>8.4f} {outside:>8}"])
    assert pv >= ALPHA and outside == 0


def test_sample_count_equals_single_draws(ops):
    """llm_sample(count) filters once; each draw must equal a separate one-draw call."""
    row = (np.random.default_rng(5).standard_normal(5000) * 3).astype(np.float32)
    many = ops.sample(row, 0.9, 40, 0.95, seed=77, stream=2, step0=100, count=50)
    single = [int(ops.sample(row, 0.9, 40, 0.95, seed=77, stream=2, step0=100 + i)[0]) for i in range(50)]
    assert many.tolist() == single
    assert len(set(single)) > 1
    assert ops.sample(row, 0.0, 40, 0.95, count=3).tolist() == [int(np.argmax(row))] * 3


# ---------------------------------------------------------------- generation, tiny checkpoint

TINY_PROMPT = [1, 5, 7]
TINY_SETTINGS = (0.9, 8, 0.8)


@pytest.fixture(scope="module")
def tiny(ops, tmp_path_factory):
    """A tiny random checkpoint (vocab 24): our engine and HF's model on it. lm_head is
    scaled by 0.2: with the raw random weights one token has nearly all the probability."""
    from transformers import LlamaForCausalLM

    def soften(t):
        t["lm_head.weight"] = (t["lm_head.weight"].float() * 0.2).to(torch.bfloat16)

    d = tmp_path_factory.mktemp("tiny_sample")
    src = make_checkpoint(d / "hf", vocab_size=24, edit_tensors=soften)
    (src / "model-00000-of-00001.safetensors").rename(src / "model.safetensors")
    out = d / "model.bin"
    convert.convert(src, out, log=None)
    hf = LlamaForCausalLM.from_pretrained(src, dtype=torch.float32, attn_implementation="eager").eval()
    with cops.Model(ops, out, max_seq=64) as m:
        yield m, hf


def hf_last_logits(hf, ids: list[int]) -> np.ndarray:
    with torch.no_grad():
        return hf(torch.tensor([ids])).logits[0, -1].float().numpy()


def test_generated_pairs_follow_hf_joint_distribution(ops, tiny):
    """First two generated tokens over many seeds vs HF's exact joint distribution
    P(t1) P(t2 | t1), each factor from HF's model and HF's warpers. This covers the whole
    loop: prefill, filter, draw at step 0, feed back, decode, draw at step 1."""
    m, hf = tiny
    T, k, p = TINY_SETTINGS
    n = 20_000
    p1 = hf_probs(hf_last_logits(hf, TINY_PROMPT), T, k, p)
    joint = {}
    for t1 in np.flatnonzero(p1 > 0):
        p2 = hf_probs(hf_last_logits(hf, TINY_PROMPT + [int(t1)]), T, k, p)
        for t2 in np.flatnonzero(p2 > 0):
            joint[(int(t1), int(t2))] = float(p1[t1] * p2[t2])
    pairs = Counter()
    threads = ops.max_threads()
    try:
        ops.set_num_threads(1)  # same bits at any thread count; 8 threads only add overhead here
        for seed in range(n):
            toks, _, _, _ = m.generate_sample(TINY_PROMPT, 2, (), T, k, p, seed=seed, stream=0)
            pairs[tuple(toks)] += 1
    finally:
        ops.set_num_threads(threads)
    chi2, pv, bins, outside = chi_square(pairs, joint, n)
    # Control: the joint distribution if the second token ignored the first (P(t1) P(t2 | prompt)).
    indep = {(int(a), int(b)): float(p1[a] * p1[b]) for a in np.flatnonzero(p1 > 0) for b in np.flatnonzero(p1 > 0)}
    _, pv_ctl, _, _ = chi_square(pairs, indep, n)
    write_report("sample_tiny_joint_vs_hf",
                 f"{n} seeds (stream 0), 2 tokens each, tiny checkpoint (vocab 24, lm_head x 0.2), prompt {TINY_PROMPT}, "
                 f"T={T} k={k} p={p}.\nControl: the same pairs against P(t1) P(t2 | prompt) (must fail).\n"
                 f"{'cells':>6} {'bins':>6} {'chi2':>10} {'p':>8} {'outside':>8}   control p",
                 [f"{len(joint):>6} {bins:>6} {chi2:>10.2f} {pv:>8.4f} {outside:>8}   {pv_ctl:.2e}"])
    assert len(joint) >= 20, "degenerate distribution: the test would show little"
    assert outside == 0 and pv >= ALPHA, (pv, outside)
    assert pv_ctl < ALPHA


def test_generate_sample_reproducible(ops, tiny):
    m, _ = tiny
    T, k, p = TINY_SETTINGS
    run = lambda seed, stream=0: m.generate_sample(TINY_PROMPT, 20, (), T, k, p, seed=seed, stream=stream)[0]
    base = {s: run(s) for s in range(50)}
    assert all(run(s) == base[s] for s in range(50))
    assert len({tuple(v) for v in base.values()}) > 40  # seeds change the output
    assert run(0, stream=1) != base[0]
    assert run(0, stream=(1 << 64) - 1) != base[0]
    threads = ops.max_threads()
    try:
        ops.set_num_threads(1)
        assert all(run(s) == base[s] for s in range(50))
    finally:
        ops.set_num_threads(threads)
    # Temperature 0 is greedy.
    assert m.generate_sample(TINY_PROMPT, 20, (), 0.0, k, p, seed=9)[0] == m.generate_greedy(TINY_PROMPT, 20)[0]


def test_generate_sample_errors_reach_python(tiny):
    m, _ = tiny
    with pytest.raises(cops.OpError, match="temperature"):
        m.generate_sample(TINY_PROMPT, 2, (), -1.0)
    with pytest.raises(cops.OpError, match="top_p"):
        m.generate_sample(TINY_PROMPT, 2, (), 1.0, 0, 2.0)
    with pytest.raises(cops.OpError, match="exceed max_seq"):
        m.generate_sample(TINY_PROMPT, 100, (), 1.0)


def test_cli_rejects_bad_sampling_flags():
    exe = cli_exe()
    if exe is None:
        pytest.skip("llm_generate is not built")
    for flag, value in [("--seed", "-1"), ("--seed", "1x"), ("--temperature", "hot"), ("--top-p", ""),
                        ("--top-k", "2.5")]:
        r = subprocess.run([str(exe), "--model", "m", "--tokenizer", "t", "--tokens", "1", flag, value],
                           capture_output=True, text=True)
        assert r.returncode == 2 and f"bad {flag}" in r.stderr, (flag, value, r.stderr)


# ---------------------------------------------------------------- real model (slow)

SEEDS = [1, 2, 3]
MAX_NEW = 32


@pytest.fixture(scope="module")
def llama(ops, converted_model, tmp_path_factory):
    try:
        snap = hf_snapshot(LLAMA)
    except Exception:
        pytest.skip(f"{LLAMA} is not in the local Hugging Face cache")
    from transformers import AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(snap)
    ids = encode(snap, PROMPTS["short"])
    _, model_bin = converted_model(LLAMA)
    tok_path = tmp_path_factory.mktemp("sample_tok") / "tokenizer.bin"
    ct.convert(snap, tok_path)
    cli = None
    if cli_exe():  # before this process loads the model: two 5 GB copies at once is too many
        T, k, p = LLAMA_DEFAULTS
        r = subprocess.run([str(cli_exe()), "--model", str(model_bin), "--tokenizer", str(tok_path),
                            "--tokens", ",".join(map(str, ids)), "--max-new", str(MAX_NEW),
                            "--temperature", str(T), "--top-k", str(k), "--top-p", str(p),
                            "--seed", str(SEEDS[0])], capture_output=True)
        cli = (r.returncode, r.stdout, r.stderr.decode("utf-8", "replace"))
    gc.collect()
    with cops.Model(ops, model_bin, max_seq=2048) as m:
        yield m, ids, hf_tok, cli
    gc.collect()


def test_llama_sampling(ops, llama):
    m, ids, hf_tok, cli = llama
    T, k, p = LLAMA_DEFAULTS
    eos = [hf_tok.eos_token_id]
    rows, failures, outputs = [], [], {}
    tally = Tally()  # 9b's comparison: each kept-set difference from HF needs a reason
    runs = [(s, 0) for s in SEEDS] + [(SEEDS[0], 1)]
    for seed, stream in runs:
        toks, probs, kept, stopped = m.generate_sample(ids, MAX_NEW, eos, T, k, p, seed=seed, stream=stream)
        outputs[(seed, stream)] = toks
        # Teacher-forced: the logits at every step from one full forward pass over the
        # sequence (bit-identical to the incremental decode, D13).
        m.reset()
        logits = m.forward(ids + toks[:-1], 0, all_positions=True)[len(ids) - 1:]
        m.reset()
        text = hf_tok.decode(toks, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        rows.append(f"seed {seed} stream {stream}: {len(toks)} tokens, stopped at EOS: {stopped}")
        rows.append(f"  text: {text!r}")
        rows.append(f"  {'step':>4} {'token':>7} {'prob':>9} {'kept':>5} {'HF kept':>8} {'sets equal':>10}  text")
        for i, tok in enumerate(toks):
            ours_ids, ours_p = ops.filter_logits(logits[i], T, k, p)
            hf_kept = set(np.flatnonzero(np.isfinite(hf_apply(hf_chain(T, k, p), logits[i]))).tolist())
            j = ours_ids.tolist().index(tok) if tok in ours_ids else None
            equal = set(ours_ids.tolist()) == hf_kept
            rows.append(f"  {i:>4} {tok:>7} {probs[i]:>9.4f} {kept[i]:>5} {len(hf_kept):>8} {str(equal):>10}  "
                        f"{hf_tok.decode([tok], clean_up_tokenization_spaces=False)!r}")
            if j is None or tok not in hf_kept:
                failures.append((seed, stream, i, tok, "not in kept set"))
            elif probs[i] != ours_p[j] or kept[i] != len(ours_ids):
                failures.append((seed, stream, i, tok, "probability or kept count differs from filter"))
            compare_row(ops, f"seed {seed} stream {stream} step {i}", logits[i], LLAMA_DEFAULTS, tally)
        rows.append("")
    again = m.generate_sample(ids, MAX_NEW, eos, T, k, p, seed=SEEDS[0], stream=0)[0]
    greedy = m.generate_greedy(ids, MAX_NEW, eos)[0]
    t0 = m.generate_sample(ids, MAX_NEW, eos, 0.0, k, p, seed=SEEDS[0])[0]
    rows.append(f"seed {SEEDS[0]} rerun equal: {again == outputs[(SEEDS[0], 0)]}; "
                f"temperature 0 equals greedy: {t0 == greedy}")
    distinct = len({tuple(v) for v in outputs.values()})
    rows.append(f"distinct outputs among the {len(runs)} runs: {distinct}")
    rows.append(f"kept sets equal to HF's: {tally.equal_hf}/{tally.rows} steps")
    rows += tally.details + tally.failures
    failures += tally.failures
    write_report("sample_Llama-3.2-1B_short",
                 f"prompt: {PROMPTS['short']!r}; T={T} k={k} p={p}; {MAX_NEW} new tokens; each step's\n"
                 f"token checked against our filter and HF's warpers on the same logits.\n", rows)
    assert not failures, failures[:5]
    assert again == outputs[(SEEDS[0], 0)]
    assert t0 == greedy
    assert distinct == len(runs)

    if cli is None:
        pytest.skip("llm_generate is not built")
    code, out, err = cli
    assert code == 0, err
    ids_line = [line for line in err.splitlines() if line.startswith("generated ")][-1]
    assert [int(x) for x in ids_line.split(":")[1].split()] == outputs[(SEEDS[0], 0)]
    want_text = PROMPTS["short"] + hf_tok.decode(outputs[(SEEDS[0], 0)], skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)
    assert out.decode("utf-8").replace("\r\n", "\n") == want_text + "\n"
