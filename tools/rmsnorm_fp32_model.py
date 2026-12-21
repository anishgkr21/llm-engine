"""A bit-exact fp32 model of the CUDA RMSNorm kernel, and the error analysis built on it
(DESIGN.md D23, the 5-ULP miss at f1e7a38).

The kernel (src/kernels/cuda_ops.cu) computes, per row, with 256 threads:
  thread t:  s = fma(x[i], x[i], s) for i = t, t+256, ...
  tree:      p[t] = p[t] + p[t+k] for k = 128, 64, ..., 1
  inv_rms  = 1 / sqrt(p[0] / dim + eps)
  y[i]     = w[i] * (x[i] * inv_rms)
every operation in fp32, round to nearest even. Since 2026-12-21 the kernel writes each
operation as a round-to-nearest intrinsic (__fmaf_rn, __fadd_rn, __fdiv_rn, __fsqrt_rn,
__fmul_rn), so this arithmetic is fixed by its source. This file repeats it exactly in
numpy, so it runs without a GPU, and tests/python/test_cuda_rmsnorm.py requires the GPU to
equal it bit for bit. model_rmsnorm(fma=False) models plain multiply-then-add instead.

What it reports (build/reports/rmsnorm_fp32_model.txt):
  1. The D23 random cases through the model. With --t4-reports DIR, each row is compared
     with the T4's cuda_rmsnorm_random_vs_cpu.txt: equal rows support (do not prove) that
     the model is what the GPU executes.
  2. Every RMSNorm of both real models on HF's captured inputs (paragraph prompt, captured
     on THIS machine: HF's tensors differ by platform, RESULTS section 10), the model and HF
     each against the CPU op, as ULP histograms.
  3. The tail: each real input row perturbed by a relative 1e-3 Gaussian, many times, to
     sample the rounding errors of rows from the same distribution. Every element at
     >= 4 ULP is split into
       shared = (inv_rms_model / inv_rms_exact - 1) * y_exact / ulp(y)   one value per row
       elem   = (y_model - w*x*inv_rms_model) / ulp(y)                   the two fp32 roundings
       cpu    = (y_cpu - y_exact) / ulp(y)                               the CPU op's rounding
     so that y_model - y_cpu = shared + elem - cpu (in ULPs of y).

  4. The BOS row: how much of row 0's sum of squares its few massive activations hold, and
     the sum and inv_rms errors of perturbed copies of row 0 against an ordinary row.

Usage: python tools/rmsnorm_fp32_model.py [--t4-reports DIR] [--reps-all 64] [--reps-focus 1000]
       python tools/rmsnorm_fp32_model.py --bos-only   (section 4 only, report rmsnorm_fp32_model_bos.txt)
Needs the built llm_ops library and both checkpoints in the HF cache. About 7 minutes here.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tests" / "python"), str(REPO / "tools")]

import numpy as np  # noqa: E402

F32 = np.float32
THREADS = 256
U = 2.0 ** -24  # unit roundoff of fp32
MODELS = [("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "paragraph"), ("meta-llama/Llama-3.2-1B", "paragraph")]
FOCUS = [  # the two TinyLlama norms that reached 4 and 5 ULP on the T4 at f1e7a38
    ("layer06.attn_norm", "layer06.in", "model.layers.6.input_layernorm.weight"),
    ("layer05.ffn_norm", "layer05.resid_mid", "model.layers.5.post_attention_layernorm.weight"),
]


# ---------------------------------------------------------------- the model

def _round_f32(q: Fraction) -> np.float32:
    """Correctly round an exact rational to fp32 (ties to even)."""
    c = F32(float(q))
    cands = [np.nextafter(c, F32(-np.inf)), c, np.nextafter(c, F32(np.inf))]
    return F32(min(cands, key=lambda v: (abs(Fraction(float(v)) - q), int(F32(v).view(np.uint32)) & 1)))


def fma32(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """round_f32(a*b + c) exactly, elementwise with broadcasting: an fp32 fused multiply-add.
    a*b is exact in double (24+24 <= 53 bits), so s = a*b + c rounds at most once, in
    double. Rounding s to fp32 then gives the correctly rounded fp32 result, unless that
    double rounding happened AND s sits exactly on an fp32 midpoint (round-half-even would
    then decide, but the exact sum was just off it), or lies in the fp32 subnormal range,
    where the grid is different. A double whose low 29 mantissa bits are 1000...0 is an
    fp32 midpoint. Only those candidates get the TwoSum test of whether the add rounded,
    and only the ones that did are redone in exact rational arithmetic. (Weights from bf16
    have 8 significant bits, so exact midpoints, true ties, are common in real matmuls;
    round-half-even already handles them.) inf and NaN follow double arithmetic (the NaN
    payload is not modelled)."""
    with np.errstate(invalid="ignore", over="ignore"):
        p = np.asarray(a, np.float64) * np.asarray(b, np.float64)  # 0 * inf is NaN, as in fp32
        s = p + np.asarray(c, np.float64)
        r = s.astype(F32)
    low = s.view(np.int64) & ((1 << 29) - 1)
    mag = np.abs(s)
    cand = (((low == (1 << 28)) | (mag < 2.0 ** -126)) & (mag < 2.0 ** 128) & (s != 0)) & np.isfinite(s)
    if cand.any():
        idx = np.nonzero(cand)
        ps = np.broadcast_to(p, s.shape)[idx]
        cs = np.broadcast_to(np.asarray(c, np.float64), s.shape)[idx]
        ss = s[idx]
        bb = ss - ps
        err = (ps - (ss - bb)) + (cs - bb)  # TwoSum: ss + err == ps + cs exactly
        for k in np.nonzero(err != 0)[0]:
            r[tuple(i[k] for i in idx)] = _round_f32(Fraction(float(ps[k])) + Fraction(float(cs[k])))
    return r


def fma_sq(a: np.ndarray, c: np.ndarray) -> np.ndarray:
    """round_f32(a*a + c): the RMSNorm kernel's sum-of-squares step."""
    return fma32(a, a, c)


def model_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float, fma: bool = True):
    """The kernel's arithmetic. Returns (y, sum of squares, inv_rms), all fp32."""
    x = np.ascontiguousarray(x, dtype=F32)
    T, dim = x.shape
    part = np.zeros((T, THREADS), dtype=F32)
    for start in range(0, dim, THREADS):
        cols = x[:, start:start + THREADS]
        n = cols.shape[1]
        part[:, :n] = fma_sq(cols, part[:, :n]) if fma else part[:, :n] + cols * cols
    k = THREADS // 2
    while k > 0:
        part[:, :k] = part[:, :k] + part[:, k:2 * k]
        k //= 2
    S = part[:, 0]
    inv = F32(1.0) / np.sqrt(S / F32(dim) + F32(eps))
    return w[None, :] * (x * inv[:, None]), S, inv


def exact_parts(x: np.ndarray, w: np.ndarray, eps: float):
    """Exact sum of squares (fsum of exact squares, one rounding to double), inv_rms and y."""
    x64 = x.astype(np.float64)
    S = np.array([math.fsum(r * r) for r in x64])
    inv = 1.0 / np.sqrt(S / x.shape[1] + float(F32(eps)))
    return S, inv, w.astype(np.float64)[None] * x64 * inv[:, None]


def ulp_of(v: np.ndarray) -> np.ndarray:
    a = np.abs(v).astype(F32)
    out = (np.nextafter(a, F32(np.inf)) - a).astype(np.float64)
    out[out == 0] = np.nan
    return out


def worst_case_ulp(dim: int, threads: int = THREADS) -> int:
    """First-order worst-case bound on |GPU - CPU op| in ULPs (DESIGN.md D23).
    Roundings a term of the sum of squares passes through: ceil(dim/threads) in its thread
    (the first FMA rounds the square) plus log2(threads) tree levels; all terms are >= 0, so
    the sum's relative error is <= that many u. Then: / dim (exact if a power of two), + eps,
    sqrt (halves the relative error, then rounds), divide, x*inv, and the final w*() rounding
    (<= 0.5 ULP); the CPU op adds <= 0.5 ULP. A relative error r is at most r/u ULPs."""
    n_sum = math.ceil(dim / threads) + int(math.log2(threads))
    n_div = 0 if dim & (dim - 1) == 0 else 1
    total = (n_sum + n_div + 1) / 2 + 1 + 1 + 1 + 0.5 + 0.5
    return math.floor(total)


# ---------------------------------------------------------------- the analysis

def checks_for(ref) -> list[tuple[str, str, str]]:
    out = []
    for i in range(ref.n_layers):
        p, L = f"model.layers.{i}.", f"layer{i:02d}."
        out.append((L + "attn_norm", L + "in", p + "input_layernorm.weight"))
        out.append((L + "ffn_norm", L + "resid_mid", p + "post_attention_layernorm.weight"))
    out.append(("final_norm", f"layer{ref.n_layers - 1:02d}.out", "model.norm.weight"))
    return out


class Tail:
    """Accumulates the tail statistics over perturbed copies of real rows."""

    def __init__(self):
        self.hist, self.invs, self.sums, self.split = Counter(), [], [], []

    def add(self, ops, x0, w, eps, reps, rng, chunk=50):
        """reps perturbed copies of every row of x0, chunk copies at a time."""
        from helpers import ulp_diff
        for start in range(0, reps, chunk):
            x = np.repeat(x0, min(chunk, reps - start), axis=0)
            x = (x * (1 + 1e-3 * rng.standard_normal(x.shape))).astype(F32)
            y, S, inv = model_rmsnorm(x, w, eps)
            cpu = ops.rmsnorm(x, w, eps)
            Se, inv_e, y_e = exact_parts(x, w, eps)
            d = ulp_diff(y, cpu)
            self.hist.update(d.ravel().tolist())
            self.invs.append(np.abs(inv / inv_e - 1) / U)
            self.sums.append(np.abs(S / Se - 1) / U)
            for t, j in zip(*np.nonzero(d >= 4)):
                ul = ulp_of(y_e[t:t + 1, j])[0]
                mant = abs(y_e[t, j]) / 2.0 ** math.floor(math.log2(abs(y_e[t, j])))
                self.split.append((int(d[t, j]), (S[t] / Se[t] - 1) / U, (inv[t] / inv_e[t] - 1) / U,
                                   (inv[t] / inv_e[t] - 1) * y_e[t, j] / ul,
                                   (float(y[t, j]) - float(w[j]) * float(x[t, j]) * float(inv[t])) / ul,
                                   (float(cpu[t, j]) - y_e[t, j]) / ul, mant))

    def summary(self, label: str, n_split: int = 3) -> list[str]:
        invs, sums = np.concatenate(self.invs), np.concatenate(self.sums)
        out = [f"{label}: {invs.size} rows; model vs CPU ULP histogram {dict(sorted(self.hist.items()))}",
               f"    |sum rel err|/u max {sums.max():.2f}, p99.9 {np.percentile(sums, 99.9):.2f}; "
               f"|inv_rms rel err|/u max {invs.max():.2f}, p99.9 {np.percentile(invs, 99.9):.2f}; "
               f"rows with |inv_rms rel err| > 3u: {int((invs > 3).sum())}"]
        for s in sorted(self.split, key=lambda r: (-r[0], -abs(r[3])))[:n_split]:
            out.append(f"    {s[0]} ULP: sum {s[1]:+.2f}u, inv_rms {s[2]:+.2f}u | shared {s[3]:+.2f}, "
                       f"elem {s[4]:+.2f}, cpu {s[5]:+.2f} ULP | mantissa of |y| {s[6]:.3f}")
        return out


def bos_row_section(lines: list[str], copies: int = 5000) -> None:
    """Why the T4's worst elements sit in row 0 (the BOS position): how much of each row's
    sum of squares its largest terms hold, and the sum and inv_rms errors of perturbed
    copies of row 0 against an ordinary row (TinyLlama layer06.attn_norm)."""
    from helpers import PROMPTS, Reference, encode, hf_snapshot, hf_tensor, run_hf_reference
    repo = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    snap = hf_snapshot(repo)
    eps = json.loads((snap / "config.json").read_text())["rms_norm_eps"]
    with tempfile.TemporaryDirectory() as tmp:
        ref = Reference(run_hf_reference(snap, encode(snap, PROMPTS["paragraph"]), Path(tmp)))
        lines.append("BOS row (row 0), TinyLlama, HF inputs captured on this machine:")
        for name in ("layer06.in", "layer05.resid_mid"):
            sq = ref[name].astype(np.float64) ** 2
            top1 = sq.max(1) / sq.sum(1)
            top3 = np.sort(sq, 1)[:, -3:].sum(1) / sq.sum(1)
            lines.append(f"  {name}: largest x^2 holds {top1[0]:.3f} of row 0's sum of squares (top 3: {top3[0]:.3f}); "
                         f"other rows: median {np.median(top1[1:]):.4f}, max {top1[1:].max():.4f}")
        w = hf_tensor(repo, "model.layers.6.input_layernorm.weight").numpy()
        x_all = ref["layer06.in"]
    rng = np.random.default_rng(1)
    for r in (0, 50):
        x0 = x_all[r:r + 1]
        x = (np.repeat(x0, copies, 0) * (1 + 1e-3 * rng.standard_normal((copies, x0.shape[1])))).astype(F32)
        _, S, inv = model_rmsnorm(x, w, eps)
        Se, inv_e, _ = exact_parts(x, w, eps)
        se, ie = np.abs(S / Se - 1) / U, np.abs(inv / inv_e - 1) / U
        lines.append(f"  layer06.attn_norm row {r}, {copies} perturbed copies: |sum rel err| mean {se.mean():.2f}u, "
                     f"max {se.max():.2f}u; |inv_rms rel err| max {ie.max():.2f}u; copies above 3u: {int((ie > 3).sum())}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--t4-reports", type=Path, help="a T4 run's reports/ directory to compare the random cases with")
    ap.add_argument("--reps-all", type=int, default=64, help="perturbed copies of every row of every norm")
    ap.add_argument("--reps-focus", type=int, default=1000, help="perturbed copies for the two focus norms")
    ap.add_argument("--bos-only", action="store_true", help="only the BOS-row section (about a minute)")
    args = ap.parse_args()

    import cops
    from helpers import (PROMPTS, Reference, encode, hf_snapshot, hf_tensor, max_errors, run_hf_reference,
                         ulp_diff, write_report)
    from test_cpu_ops import EPS, exact_rmsnorm, make_x
    from test_cuda_rmsnorm import CASES

    ops = cops.Ops(next(p for p in cops.BUILD.glob("*llm_ops.*") if p.suffix in (".dll", ".so")))
    lines = [f"worst-case bound, model vs CPU op (first order): dim 2048 -> {worst_case_ulp(2048)} ULP; "
             + ", ".join(f"{d} -> {worst_case_ulp(d)}" for d in (1, 7, 64, 255, 256, 257, 8192))]

    if args.bos_only:
        bos_row_section(lines)
        write_report("rmsnorm_fp32_model_bos", "RMSNorm fp32 model, BOS row (tools/rmsnorm_fp32_model.py, DESIGN.md D23)", lines)
        return 0

    # 1. random cases
    t4 = None
    if args.t4_reports:
        t4 = (args.t4_reports / "cuda_rmsnorm_random_vs_cpu.txt").read_text().splitlines()[1:]
    for fma in (True, False):
        rng = np.random.default_rng(10)  # test_rmsnorm_within_bound_of_cpu_random's seed and draw order
        same = 0
        for k, (T, dim, kind) in enumerate(CASES):
            x = make_x(rng, T, dim, kind)
            w = rng.uniform(-0.5, 2.0, dim).astype(F32)
            y, _, _ = model_rmsnorm(x, w, EPS, fma)
            cpu, ex = ops.rmsnorm(x, w, EPS), exact_rmsnorm(x, w, EPS)
            mine = (f"{int(ulp_diff(y, cpu).max())} {max_errors(y, cpu)[2]:.3e} "
                    f"{int(ulp_diff(y, ex).max())} {int(ulp_diff(cpu, ex).max())}")
            if t4 is not None:
                same += mine == " ".join(t4[k].split()[-5:-1])
        if t4 is not None:
            lines.append(f"random cases, model ({'fma' if fma else 'no fma'}) equal to the T4 report: "
                         f"{same}/{len(CASES)} rows (max ULP vs CPU, err/ref, max ULP vs exact, CPU ULP vs exact)")

    # 2. real activations, unperturbed; 3. the tail
    rng_all, rng_focus = np.random.default_rng(2026), np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmp:
        for repo, prompt in MODELS:
            name = repo.split("/")[1]
            snap = hf_snapshot(repo)
            out = Path(tmp) / name
            out.mkdir()
            ref = Reference(run_hf_reference(snap, encode(snap, PROMPTS[prompt]), out))
            eps = json.loads((snap / "config.json").read_text())["rms_norm_eps"]
            h_model, h_hf, per_norm = Counter(), Counter(), []
            weights = {}
            for out_name, in_name, wname in checks_for(ref):
                w = weights[wname] = hf_tensor(repo, wname).numpy()
                x = ref[in_name]
                y, _, _ = model_rmsnorm(x, w, eps)
                cpu = ops.rmsnorm(x, w, eps)
                dm, dh = ulp_diff(y, cpu), ulp_diff(ref[out_name], cpu)
                h_model.update(dm.ravel().tolist())
                h_hf.update(dh.ravel().tolist())
                per_norm.append((out_name, int(dm.max()), int(dh.max())))
            lines.append(f"{name}, {prompt} T{len(ref.token_ids)}, HF inputs captured on this machine, "
                         f"{len(per_norm)} norms:")
            lines.append(f"  model vs CPU ULP histogram {dict(sorted(h_model.items()))}")
            lines.append(f"  HF    vs CPU ULP histogram {dict(sorted(h_hf.items()))}")
            if name.startswith("TinyLlama"):
                for out_name, _, _ in FOCUS:
                    m, h = next((a, b) for n, a, b in per_norm if n == out_name)
                    lines.append(f"  {out_name}: model max {m} ULP, HF max {h} ULP vs CPU")
            tail = Tail()
            for out_name, in_name, wname in checks_for(ref):
                tail.add(ops, ref[in_name], weights[wname], eps, args.reps_all, rng_all)
            lines += tail.summary(f"  tail, every norm, x{args.reps_all} copies of each row")
            if name.startswith("TinyLlama"):
                for out_name, in_name, wname in FOCUS:
                    t = Tail()
                    t.add(ops, ref[in_name], weights[wname], eps, args.reps_focus, rng_focus)
                    lines += t.summary(f"  tail, {out_name}, x{args.reps_focus} copies of each row")
    bos_row_section(lines)
    write_report("rmsnorm_fp32_model", "RMSNorm fp32 model (tools/rmsnorm_fp32_model.py, DESIGN.md D23)", lines)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
