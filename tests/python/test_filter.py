"""Temperature, top-k and top-p filtering (llm::filter_logits, DESIGN.md D18) against
Hugging Face's logits warpers.

Every logit row is filtered three ways:
  - ours, through the C bridge;
  - HF: the processor chain HF's own `_get_logits_processor` builds for
    GenerationConfig(do_sample=True, temperature, top_k, top_p), on a weightless
    (meta-device) model, applied to the same fp32 row;
  - exact: an independent Python statement of the same rule, with float64
    probabilities and the cumulative sums near the cutoff recomputed with math.fsum.

Ours must equal exact on every row, and temperature and top-k must be bit-identical
to HF. Top-p may differ from HF, because HF's probabilities come from an fp32 softmax
and cumsum, and because HF's sort does not define an order for equal logits. Every
row where the kept sets differ is listed in a report with its reason:
  tie       the differing tokens have exactly equal logits; HF kept other members of
            the tie than ours (lower id first, D18).
  rounding  HF's fp32 cumulative probability for the token lies on the other side of
            the threshold from the exact value, and ours agrees with the exact side.
Any other difference fails the test.

Fast tests use synthetic rows. The slow test uses the engine's own logits at every
position of the test prompts: 278 rows over both models (D13).
"""

from __future__ import annotations

import functools
import gc
import math

import numpy as np
import pytest
import torch

import cops
from helpers import PROMPTS, encode, hf_snapshot, write_report

# (temperature, top_k, top_p). First: Llama 3.2's generate() defaults (D18).
PARAMS = [
    (0.6, 50, 0.9),
    (1.0, 0, 0.9),
    (1.0, 0, 0.95),
    (0.8, 0, 0.5),
    (1.2, 0, 0.99),
    (1.0, 0, 0.999),
    (0.7, 40, 1.0),  # no top-p: must equal HF exactly
]
REAL_CASES = {
    "meta-llama/Llama-3.2-1B": ["short", "paragraph", "unicode"],
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": ["short", "paragraph", "unicode"],
}
# A difference between our decision and the exact rule is accepted only if the exact
# cumulative probability is this close to the threshold (float64 cannot decide it).
UNDECIDABLE = 1e-13


# ---------------------------------------------------------------- the three filters

@functools.lru_cache(maxsize=1)
def _meta_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                      intermediate_size=16, vocab_size=16)
    with torch.device("meta"):
        return LlamaForCausalLM(cfg)


def hf_chain(temperature: float, top_k: int, top_p: float):
    """The LogitsProcessorList HF's generate() would use for these settings."""
    from transformers import GenerationConfig
    gcfg = GenerationConfig(do_sample=True, temperature=temperature, top_k=top_k, top_p=top_p)
    chain = _meta_model()._get_logits_processor(gcfg, input_ids_seq_length=1, device="cpu")
    want = ([("TemperatureLogitsWarper")] if temperature != 1.0 else []) + \
           (["TopKLogitsWarper"] if top_k else []) + (["TopPLogitsWarper"] if top_p < 1.0 else [])
    assert [type(p).__name__ for p in chain] == want, chain
    return chain


def hf_apply(chain, row: np.ndarray) -> np.ndarray:
    ids = torch.zeros((1, 1), dtype=torch.long)
    with torch.no_grad():
        return chain(ids, torch.from_numpy(np.ascontiguousarray(row, dtype=np.float32))[None].clone())[0].numpy()


def our_order(s: np.ndarray) -> np.ndarray:
    """Finite tokens of s, most likely first, equal values by lower id first."""
    ids = np.flatnonzero(np.isfinite(s))
    return ids[np.lexsort((ids, -s[ids].astype(np.float64)))]


class Exact:
    """The top-p rule on float64 probabilities, independent of the C++ code.

    s: the row after temperature and top-k (filtered tokens are -inf)."""

    def __init__(self, s: np.ndarray, top_p: float):
        self.order = our_order(s)
        v = s[self.order].astype(np.float64)
        e = np.exp(v - v[0])
        self.p = e / math.fsum(e)
        self.rank = {int(t): i for i, t in enumerate(self.order)}
        self.threshold = float(np.float32(1.0 - top_p))
        self.keep = len(self.order)
        self.margin = math.inf  # distance of the deciding cumulative sum from the threshold
        if top_p < 1.0:
            # Suffix sums from the least likely token: tail[j] = sum of p[j:].
            tail = np.cumsum(self.p[::-1])[::-1]
            removed = np.flatnonzero(tail[1:] <= self.threshold) + 1
            j = int(removed[0]) if removed.size else len(self.order)
            # Recompute the deciding sums near the cutoff exactly (fsum) and redo the decision.
            lo, hi = max(1, j - 2), min(len(self.order), j + 3)
            for i in range(lo, hi):
                tail[i] = self.tail_sum(i)
            removed = np.flatnonzero(tail[1:] <= self.threshold) + 1
            self.keep = int(removed[0]) if removed.size else len(self.order)
            self.margin = min(abs(tail[i] - self.threshold) for i in range(lo, hi))

    def tail_sum(self, rank: int) -> float:
        return math.fsum(self.p[rank:])

    def cum(self, token: int) -> float:
        """Exact cumulative probability of token and every less likely token."""
        return self.tail_sum(self.rank[token])

    def kept(self) -> set[int]:
        return set(int(t) for t in self.order[:self.keep])


def hf_cumsum(s: np.ndarray) -> dict[int, float]:
    """HF's fp32 cumulative probabilities (TopPLogitsWarper's arithmetic) by token."""
    t = torch.from_numpy(np.ascontiguousarray(s))[None]
    sorted_logits, idx = torch.sort(t, descending=False)
    cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)[0].numpy()
    return {int(i): float(c) for i, c in zip(idx[0].numpy(), cum)}


# ---------------------------------------------------------------- comparison

class Tally:
    def __init__(self):
        self.rows = 0
        self.equal_hf = 0
        self.by_reason: dict[str, int] = {}
        self.min_margin = math.inf
        self.details: list[str] = []
        self.failures: list[str] = []


def compare_row(ops, label: str, row: np.ndarray, params, tally: Tally) -> None:
    T, k, p = params
    tally.rows += 1
    ours_ids, ours_probs = ops.filter_logits(row, T, k, p)
    ours = set(int(i) for i in ours_ids)
    fail = lambda msg: tally.failures.append(f"{label} T={T} k={k} p={p}: {msg}")

    # Temperature: bit-identical to HF.
    hf_t = hf_apply(hf_chain(T, 0, 1.0), row) if T != 1.0 else row
    if not np.array_equal(ops.apply_temperature(row, T).view(np.uint32), hf_t.view(np.uint32)):
        fail("temperature output differs from HF")
    # The row after temperature and top-k, from HF (top-k must match it exactly).
    s = hf_apply(hf_chain(T, k, 1.0), row) if (T != 1.0 or k) else row.copy()
    exact = Exact(s, p)
    if p < 1.0:
        tally.min_margin = min(tally.min_margin, exact.margin)
    if p >= 1.0 and ours != set(int(i) for i in np.flatnonzero(np.isfinite(s))):
        fail("top-k kept set differs from HF")

    # Ordering and probabilities.
    if not np.array_equal(ours_ids, exact.order[:len(ours_ids)]):
        fail("kept tokens are not in exact order")
    if len(ours_ids) == exact.keep:
        want = exact.p[:exact.keep] / math.fsum(exact.p[:exact.keep])
        pos = want > 0
        err = float(np.max(np.abs(ours_probs[pos] - want[pos]) / want[pos]))
        if err > 1e-12 or np.any(ours_probs[~pos] != 0):
            fail(f"probabilities off by relative {err:.2e}")

    if ours != exact.kept():
        if exact.margin <= UNDECIDABLE:
            tally.details.append(f"{label} T={T} k={k} p={p}: ours != exact, but the exact cumulative "
                                 f"sum is {exact.margin:.1e} from the threshold (undecidable in float64)")
        else:
            fail(f"ours != exact rule: ours {len(ours)} tokens, exact {exact.keep}")

    hf_out = hf_apply(hf_chain(T, k, p), row)
    hf = set(int(i) for i in np.flatnonzero(np.isfinite(hf_out)))
    if ours == hf:
        tally.equal_hf += 1
        return

    only_ours, only_hf = sorted(ours - hf), sorted(hf - ours)
    hf_cum = hf_cumsum(s)
    thr32 = np.float32(1.0 - p)
    reasons, lines = set(), []
    # Ties: a group of equal logits that straddles the cutoff in both filters. Explained
    # if both keep the same number of the group and ours keeps its lowest ids (D18).
    explained = set()
    for value in sorted({float(s[t]) for t in only_ours + only_hf}, reverse=True):
        group = np.flatnonzero(s == np.float32(value))
        n_ours = sum(int(t) in ours for t in group)
        n_hf = sum(int(t) in hf for t in group)
        if n_ours == n_hf and set(int(t) for t in group[:n_ours]) <= ours:
            d = sum(int(t) in ours and int(t) not in hf for t in group)
            explained.update(int(t) for t in group)
            reasons.add("tie")
            lines.append(f"    tie: {len(group)} tokens have logit {value!r}; both keep {n_ours} of them "
                         f"(ours: the lowest ids); {d} kept by ours only, e.g. "
                         f"{[t for t in only_ours if s[t] == value][:3]}, {d} by HF only, e.g. "
                         f"{[t for t in only_hf if s[t] == value][:3]}")
    for tok in only_ours + only_hf:
        if tok in explained:
            continue
        side = "kept by ours only" if tok in ours else "kept by HF only"
        c_exact, c_hf = exact.cum(tok), hf_cum[tok]
        if ((c_exact > exact.threshold) == (tok in ours)
              and (np.float32(c_hf) > thr32) == (tok in hf)):
            reason = "rounding"
            note = (f"exact cum {c_exact:.10e} vs threshold {exact.threshold:.10e} "
                    f"(margin {c_exact - exact.threshold:+.2e}); HF fp32 cum {c_hf:.10e} "
                    f"(error {c_hf - c_exact:+.2e})")
        else:
            reason = "UNEXPLAINED"
            note = f"exact cum {c_exact:.10e}, HF fp32 cum {c_hf:.10e}, threshold {exact.threshold:.10e}"
        reasons.add(reason)
        lines.append(f"    token {tok} ({side}): {reason}: {note}")
    reason = "UNEXPLAINED" if "UNEXPLAINED" in reasons else "+".join(sorted(reasons))
    tally.by_reason[reason] = tally.by_reason.get(reason, 0) + 1
    tally.details.append(f"{label} T={T} k={k} p={p}: ours {len(ours)} tokens, HF {len(hf)}; {reason}")
    tally.details.extend(lines)
    if reason == "UNEXPLAINED":
        fail("kept set differs from HF for no listed reason")


def run_and_report(ops, name: str, rows: dict[str, np.ndarray], params_list, extra: list[str] = ()):
    summary, details, failures = [], [], []
    for params in params_list:
        tally = Tally()
        for label, row in rows.items():
            compare_row(ops, label, row, params, tally)
        T, k, p = params
        reasons = ", ".join(f"{r}: {n}" for r, n in sorted(tally.by_reason.items())) or "-"
        margin = f"{tally.min_margin:.2e}" if tally.min_margin < math.inf else "-"
        summary.append(f"{T:>5} {k:>4} {p:>6} {tally.rows:>6} {tally.equal_hf:>9} "
                       f"{tally.rows - tally.equal_hf:>8}   {margin:>10}   {reasons}")
        details += tally.details
        failures += tally.failures
    header = ("Kept sets: ours (llm::filter_logits) vs HF's warper chain, on the same fp32 rows.\n"
              "Ours equals the exact float64 rule on every row unless listed below. 'min margin' is the\n"
              "smallest distance between an exact deciding cumulative sum and the threshold.\n"
              + "".join(f"{x}\n" for x in extra) +
              f"\n{'T':>5} {'k':>4} {'p':>6} {'rows':>6} {'equal HF':>9} {'differ':>8}   "
              f"{'min margin':>10}   differences by reason")
    rows_out = summary + ["", "Every row where the kept sets differ:" if details else "No differences.", *details]
    if failures:
        rows_out += ["", "FAILURES:", *failures]
    write_report(name, header, rows_out)
    assert not failures, failures[:10]


# ---------------------------------------------------------------- fast tests

def synthetic_rows() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(20261218)
    rows = {}
    for n in (32000, 128256):
        for sigma in (1.0, 2.5, 4.0):
            for i in range(2):
                rows[f"normal n={n} sigma={sigma} #{i}"] = (rng.standard_normal(n) * sigma).astype(np.float32)
        rows[f"gumbel n={n}"] = (rng.gumbel(size=n) * 3).astype(np.float32)
    # Coarse values: many exact ties everywhere, as in real fp32 logits.
    rows["rounded to 1/8, n=128256"] = (np.round(rng.standard_normal(128256) * 24) / 8).astype(np.float32)
    # Masked tokens.
    r = (rng.standard_normal(1000) * 3).astype(np.float32)
    r[rng.choice(1000, 300, replace=False)] = -np.inf
    rows["30% -inf, n=1000"] = r
    return rows


def test_hf_chain_for_llama_is_temperature_topk_topp():
    """generate(do_sample=True) on Llama 3.2 1B runs exactly the chain we implement (D18)."""
    from transformers import AutoConfig, AutoModelForCausalLM, GenerationConfig
    try:
        snap = hf_snapshot("meta-llama/Llama-3.2-1B")
    except Exception:
        pytest.skip("meta-llama/Llama-3.2-1B is not in the local Hugging Face cache")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(snap))
    model.generation_config = GenerationConfig.from_pretrained(snap)
    gcfg, _ = model._prepare_generation_config(None)
    chain = model._get_logits_processor(gcfg, input_ids_seq_length=6, device="cpu")
    got = [(type(c).__name__, getattr(c, "temperature", None), getattr(c, "top_k", None),
            getattr(c, "top_p", None)) for c in chain]
    assert got == [("TemperatureLogitsWarper", 0.6, None, None), ("TopKLogitsWarper", None, 50, None),
                   ("TopPLogitsWarper", None, None, 0.9)]
    assert PARAMS[0] == (0.6, 50, 0.9)


def test_filter_vs_hf_synthetic(ops):
    run_and_report(ops, "filter_vs_hf_synthetic", synthetic_rows(), PARAMS)


def test_filter_vs_hf_tie_at_cutoff(ops):
    """A tie straddling the top-p cutoff: ours keeps the lower id, HF does not.

    n = 1000: token 10 has logit 5, tokens 20 and 30 have logit 4, the rest 0. top_p is
    set so the cutoff falls halfway through the tied pair. torch's sort happens to put
    the tied pair in index order here, so HF treats token 20 as less likely and removes it.
    """
    row = np.zeros(1000, dtype=np.float32)
    row[10], row[20], row[30] = 5.0, 4.0, 4.0
    e = np.exp(row.astype(np.float64))
    pz = e / e.sum()
    rest = 1.0 - pz[10] - 2 * pz[20]
    top_p = 1.0 - (rest + 1.5 * pz[20])
    ours, _ = ops.filter_logits(row, 1.0, 0, top_p)
    assert list(ours) == [10, 20]
    hf = set(np.flatnonzero(np.isfinite(hf_apply(hf_chain(1.0, 0, top_p), row))).tolist())
    assert hf == {10, 30}
    run_and_report(ops, "filter_vs_hf_tie", {"tie at cutoff, n=1000": row}, [(1.0, 0, top_p)],
                   extra=[f"Constructed case: logits 5 (token 10), 4 (tokens 20, 30), 0 elsewhere; "
                          f"top_p = {top_p!r}."])


def test_filter_vs_hf_rounding_at_cutoff(ops):
    """HF's fp32 cumulative probability on the wrong side of the threshold.

    In a random row, pick the untied token nearest the 0.9 cutoff whose HF cumulative
    sum (fp32) is below its exact one, and set top_p so the fp32 threshold equals HF's
    value: HF removes the token (cum <= threshold) and the exact rule keeps it. The
    report must give "rounding" as the reason.
    """
    rng = np.random.default_rng(7)
    row = (rng.standard_normal(128256) * 2).astype(np.float32)
    ex = Exact(row, 0.9)
    hf_cum = hf_cumsum(row)
    values, counts = np.unique(row, return_counts=True)
    tied = set(values[counts > 1].tolist())
    for j in range(ex.keep, 1, -1):  # from the 0.9 cutoff towards more likely tokens
        tok = int(ex.order[j - 1])
        if float(row[tok]) not in tied and hf_cum[tok] < ex.tail_sum(j - 1):
            break
    else:
        pytest.fail("no candidate token")
    top_p = 1.0 - hf_cum[tok]  # exact in double; float32(1 - top_p) == hf_cum[tok]
    assert float(np.float32(1.0 - top_p)) == hf_cum[tok]
    ours, _ = ops.filter_logits(row, 1.0, 0, top_p)
    hf_kept = np.isfinite(hf_apply(hf_chain(1.0, 0, top_p), row))
    assert tok in set(ours.tolist()) and not hf_kept[tok]
    run_and_report(ops, "filter_vs_hf_rounding", {"normal n=128256 sigma=2": row}, [(1.0, 0, top_p)],
                   extra=[f"Constructed case: top_p chosen so the fp32 threshold equals HF's cumulative "
                          f"sum for token {tok}."])
    text = (cops.REPO / "build" / "reports" / "filter_vs_hf_rounding.txt").read_text(encoding="utf-8")
    assert f"token {tok} (kept by ours only): rounding" in text


def test_filter_errors_reach_python(ops):
    with pytest.raises(cops.OpError, match="temperature"):
        ops.filter_logits(np.zeros(4, np.float32), 0.0)
    with pytest.raises(cops.OpError, match="top_p"):
        ops.filter_logits(np.zeros(4, np.float32), 1.0, 0, 1.5)
    with pytest.raises(cops.OpError, match="NaN"):
        ops.filter_logits(np.array([0.0, np.nan], np.float32))
    with pytest.raises(cops.OpError, match="-inf"):
        ops.filter_logits(np.full(3, -np.inf, np.float32))


# ---------------------------------------------------------------- slow test: real logits

@pytest.fixture(scope="module")
def real_rows(ops, converted_model):
    """Our engine's logits at every position of every test prompt, by model."""
    out = {}
    for repo, prompts in REAL_CASES.items():
        try:
            snap = hf_snapshot(repo)
        except Exception:
            continue
        _, model_bin = converted_model(repo)
        gc.collect()
        rows = {}
        with cops.Model(ops, model_bin, max_seq=2048) as m:
            for prompt in prompts:
                ids = encode(snap, PROMPTS[prompt])
                logits = m.forward(ids, 0, all_positions=True)
                m.reset()
                for pos in range(len(ids)):
                    rows[f"{repo.split('/')[1]} {prompt} pos {pos}"] = logits[pos].copy()
        out[repo] = rows
        gc.collect()
    if not out:
        pytest.skip("no real checkpoint in the local Hugging Face cache")
    return out


def test_filter_vs_hf_real_logits(ops, real_rows):
    rows = {label: r for model_rows in real_rows.values() for label, r in model_rows.items()}
    counts = ", ".join(f"{repo.split('/')[1]}: {len(r)}" for repo, r in real_rows.items())
    run_and_report(ops, "filter_vs_hf_real", rows, PARAMS,
                   extra=[f"Rows: the engine's logits at every position of the test prompts ({counts})."])
