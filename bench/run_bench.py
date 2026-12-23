"""Phase 2 benchmarks (DESIGN.md D27, D28): our GPU engine, its control run, the bandwidth
ceiling and our CPU engine, measured in one session at a steady GPU clock, with every row's
clocks, power and energy taken from the nvidia-smi samples inside its timed windows.

  python bench/run_bench.py --repo meta-llama/Llama-3.2-1B --raw-dir OUT/bench_raw
                            [--summary-dir bench/results/<date>_<commit>] [--build build]
  (one command line)

Order (D28): pre-heat, bandwidth, ours (decode, prefill, breakdown), HF (bench/hf_bench.py in
its own venv, given by --hf-python; it pre-heats after loading its model), pre-heat, llama.cpp
(bench/llamacpp.py; --llamacpp-bench and --llamacpp-gguf), pre-heat, ours again
(decode at every context: the control), bandwidth again, the CPU engine, then nsys/ncu.
A baseline that fails is logged and recorded; the session continues.
Every GPU program runs with CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=0.

Outputs:
  raw-dir/      every program's JSON lines (all raw timings), smi.csv (nvidia-smi every 200 ms,
                all GPUs, the whole session), nsys/ncu reports, run_bench.log. Kept with the run
                (kaggle_runs/), not committed.
  summary-dir/  summary.json and summary.md: the tables docs/RESULTS.md quotes; the PNG plots
                (bench/plot.py). Committed.

Statistics (D27): per repetition the median step, then the median of those medians, min-max
and the coefficient of variation. Tokens/s = 1000 / median wall ms per token. Achieved
bandwidth = compulsory bytes / median time per token, from GPU time where the system has it
and from wall time for every system. Nothing here is estimated: every number comes from
the records and the samples.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "bench"), str(REPO / "tools"), str(REPO / "tests" / "python")]
import clocks  # noqa: E402

MATMUL_OPS = ("q", "k", "v", "o_proj", "gate", "up", "down", "lm_head")
# Table labels and order of the systems (D28).
SYSTEMS = {"ours": "ours (GPU)", "ours-control": "ours (GPU), control at the end",
           "hf": "HF transformers (sdpa, DynamicCache)", "llamacpp": "llama.cpp F32 (f32 KV, FA off)",
           "llamacpp-fa": "llama.cpp F32 (f32 KV, FA on)", "cpu": "ours (CPU)"}


# ---------------------------------------------------------------- statistics (pure)

def median(v):
    return float(statistics.median(v))


def rep_stats(reps: list[list[float]]) -> dict:
    """Per-repetition medians, then their median, min, max and coefficient of variation."""
    meds = [median(r) for r in reps]
    mean = statistics.fmean(meds)
    cv = statistics.pstdev(meds) / mean if len(meds) > 1 and mean > 0 else 0.0
    return {"median": median(meds), "min": min(meds), "max": max(meds), "cv": cv, "rep_medians": meds}


def flat_stats(v: list[float]) -> dict:
    """For one value per repetition (prefill, bandwidth)."""
    mean = statistics.fmean(v)
    cv = statistics.pstdev(v) / mean if len(v) > 1 and mean > 0 else 0.0
    return {"median": median(v), "min": min(v), "max": max(v), "cv": cv}


def per(x: float, ms: float) -> float | None:
    """x per millisecond, or None for a time that read as 0 (a clock too coarse for the work)."""
    return x / ms if ms > 0 else None


def compulsory_bytes(model: dict, context: int, steps: int) -> float:
    """Mean compulsory bytes over the steps at positions context .. context+steps-1: the
    weights once, plus (position + 1) cached positions of K and V (D27)."""
    mean_positions = context + (steps - 1) / 2 + 1
    return model["weight_bytes"] + model["kv_bytes_per_position"] * mean_positions


def decode_row(rec: dict, model: dict, peak_gbs: float | None, read_ceiling_gbs: float | None,
               system: str) -> dict:
    """One decode measurement. gpu_ms is optional (llama.cpp and the CPU have none)."""
    if rec.get("skipped"):
        return {"system": system, "context": rec["context"], "skipped": rec["skipped"]}
    wall = rep_stats(rec["wall_ms"])
    gpu = rep_stats(rec["gpu_ms"]) if rec.get("gpu_ms") else None
    b = compulsory_bytes(model, rec["context"], rec["steps"])
    gbs_wall = per(b / 1e6, wall["median"])
    gbs_gpu = per(b / 1e6, gpu["median"]) if gpu else None
    gbs = gbs_gpu if gbs_gpu is not None else gbs_wall
    return {"system": system, "context": rec["context"], "steps": rec["steps"], "reps": rec["reps"],
            "reps_requested": rec.get("reps_requested", rec["reps"]), "budget_hit": rec.get("budget_hit", False),
            "gpu_ms": gpu, "wall_ms": wall, "tokens_per_s": per(1000.0, wall["median"]), "compulsory_gb": b / 1e9,
            "achieved_gbs_gpu": gbs_gpu, "achieved_gbs_wall": gbs_wall,
            "pct_of_peak": 100 * gbs / peak_gbs if peak_gbs and gbs is not None else None,
            "pct_of_read_ceiling": 100 * gbs / read_ceiling_gbs if read_ceiling_gbs and gbs is not None else None,
            "windows": rec.get("windows", []), "tokens": rec.get("tokens")}


def prefill_row(rec: dict, system: str) -> dict:
    if rec.get("skipped"):
        return {"system": system, "length": rec["length"], "skipped": rec["skipped"]}
    wall = flat_stats(rec["wall_ms"])
    gpu = flat_stats(rec["gpu_ms"]) if rec.get("gpu_ms") else None
    return {"system": system, "length": rec["length"], "reps": rec["reps"],
            "reps_requested": rec.get("reps_requested", rec["reps"]), "budget_hit": rec.get("budget_hit", False),
            "gpu_ms": gpu, "ttft_ms": wall, "prompt_tokens_per_s": per(rec["length"] * 1000.0, wall["median"]),
            "windows": rec.get("windows", [])}


def bandwidth_row(rec: dict) -> dict:
    read = [rec["bytes"] / ms / 1e6 for ms in rec["read_ms"]]
    copy = [2 * rec["bytes"] / ms / 1e6 for ms in rec["copy_ms"]]
    peak = rec["device"]["peak_bandwidth_gbs"]
    r, c = flat_stats(read), flat_stats(copy)
    return {"bytes": rec["bytes"], "reps": rec["reps"], "read_gbs": r, "copy_gbs": c, "peak_gbs": peak,
            "read_pct_of_peak": 100 * r["median"] / peak, "copy_pct_of_peak": 100 * c["median"] / peak,
            "windows": rec.get("windows", [])}


def breakdown_rows(rec: dict) -> dict:
    """Per op: median over every timed step of its time summed over the layers."""
    steps = [s for rep in rec["ops"] for s in rep]
    names = list(steps[0].keys())
    ops = []
    for n in names:
        ms = [s[n][0] for s in steps]
        ops.append({"op": n, "calls_per_step": int(steps[0][n][1]), "median_ms": median(ms)})
    step_ms = rep_stats(rec["gpu_ms"])["median"]
    total = sum(o["median_ms"] for o in ops)
    for o in ops:
        o["pct_of_step"] = 100 * o["median_ms"] / step_ms
    ops.sort(key=lambda o: -o["median_ms"])
    return {"context": rec["context"], "steps": rec["steps"], "reps": rec["reps"], "step_gpu_ms": step_ms,
            "sum_of_op_medians_ms": total, "wall_ms": rep_stats(rec["wall_ms"])["median"], "ops": ops,
            "windows": rec.get("windows", [])}


def first_difference(a: list[int] | None, b: list[int] | None) -> int | None:
    """Index of the first differing id (None if equal over the shorter length)."""
    if not a or not b:
        return None
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def parse_ncu_csv(text: str) -> dict:
    """ncu --csv --print-units base details page: per kernel name, launches, time (ns), DRAM
    bytes read and written; and the totals."""
    lines = [l for l in text.splitlines() if l.startswith('"')]
    if not lines:
        return {}
    kernels: dict[str, dict] = {}
    seen = set()
    for row in csv.DictReader(io.StringIO("\n".join(lines))):
        name = row.get("Kernel Name", "").split("(")[0]
        metric, value = row.get("Metric Name"), row.get("Metric Value", "").replace(",", "")
        try:
            v = float(value)
        except ValueError:
            continue
        k = kernels.setdefault(name, {"launches": 0, "time_ns": 0.0, "dram_read_bytes": 0.0, "dram_write_bytes": 0.0})
        if (row.get("ID"), name) not in seen:
            seen.add((row.get("ID"), name))
            k["launches"] += 1
        if metric == "gpu__time_duration.sum":
            k["time_ns"] += v
        elif metric == "dram__bytes_read.sum":
            k["dram_read_bytes"] += v
        elif metric == "dram__bytes_write.sum":
            k["dram_write_bytes"] += v
    total = {key: sum(k[key] for k in kernels.values()) for key in ("launches", "time_ns", "dram_read_bytes",
                                                                       "dram_write_bytes")}
    return {"kernels": kernels, "total": total}


# ---------------------------------------------------------------- the summary (pure)

GPU_PHASES = {"ours_decode": "ours", "ours_control": "ours-control"}


def by_phase(recs: list[dict], phase: str) -> list[dict]:
    return [r for r in recs if r.get("phase") == phase]


def build_summary(recs: list[dict], samples: list[dict], meta: dict) -> dict:
    """Every table of summary.json from the tagged records and the session's samples."""
    ours = by_phase(recs, "ours_decode")
    model_rec = next(r for r in ours if not r.get("skipped"))
    model, peak = model_rec["model"], model_rec["device"]["peak_bandwidth_gbs"]
    bw = {k: bandwidth_row(by_phase(recs, f"bandwidth_{k}")[-1]) for k in ("start", "end")
          if by_phase(recs, f"bandwidth_{k}")}
    ceiling = bw["start"]["read_gbs"]["median"] if "start" in bw else None

    decode = [decode_row(r, model, peak, ceiling, system) for phase, system in GPU_PHASES.items()
              for r in by_phase(recs, phase)]
    decode += [decode_row(r, model, peak, ceiling, r["system"]) for r in recs if r.get("phase") == "baseline_decode"]
    prefill = [prefill_row(r, "ours") for r in by_phase(recs, "ours_prefill")]
    prefill += [prefill_row(r, r["system"]) for r in recs if r.get("phase") == "baseline_prefill"]
    breakdown = [breakdown_rows(r) for r in by_phase(recs, "ours_breakdown")]
    cpu_decode = [decode_row(r, model, None, None, "cpu") for r in by_phase(recs, "cpu_decode")]
    cpu_prefill = [prefill_row(r, "cpu") for r in by_phase(recs, "cpu_prefill")]

    # Clocks per GPU row, the session's steady state, the flag, energy (D28).
    gpu_rows = [r for r in decode + prefill + breakdown + list(bw.values()) if not r.get("skipped")]
    for r in gpu_rows:
        r["clock"] = clocks.window_stats(samples, r["windows"])
    steady = clocks.steady_state_mhz(samples, [w for r in gpu_rows for w in r["windows"]])
    for r in gpu_rows:
        r["flagged"] = clocks.flagged(r["clock"], steady)
    for r in decode:
        if not r.get("skipped"):
            r["j_per_token"] = clocks.joules(r["clock"], r["wall_ms"]["median"] / 1000)
    for r in prefill:
        if not r.get("skipped"):
            r["j_per_prompt"] = clocks.joules(r["clock"], r["ttft_ms"]["median"] / 1000)

    plain = {r["context"]: r for r in decode if r["system"] == "ours" and not r.get("skipped")}
    for b in breakdown:  # the recorder's own cost: step time with it against without it, same session
        b["no_recorder_step_gpu_ms"] = plain[b["context"]]["gpu_ms"]["median"] if b["context"] in plain else None
    drift = []
    for r in decode:
        if r["system"] == "ours-control" and not r.get("skipped") and r["context"] in plain:
            first = plain[r["context"]]["gpu_ms"]["median"]
            drift.append({"context": r["context"], "first_gpu_ms": first, "control_gpu_ms": r["gpu_ms"]["median"],
                          "change_pct": 100 * (r["gpu_ms"]["median"] / first - 1)})
    ids = []
    for r in decode:
        if r["system"] not in ("ours", "ours-control") and r.get("tokens") and r["context"] in plain:
            ids.append({"system": r["system"], "context": r["context"], "n": len(r["tokens"]),
                        "first_difference": first_difference(plain[r["context"]]["tokens"], r["tokens"])})
    preheats = dict(meta.get("conditions", {}).get("preheats", {}))
    for r in recs:  # a baseline that pre-heats itself reports it in its environment record
        if str(r.get("phase", "")).endswith("_env") and r.get("preheat"):
            preheats[label(r["system"])] = r["preheat"]
    end_t = max((w[1] for r in gpu_rows for w in r["windows"]), default=None)
    start_t = min((w[0] for r in gpu_rows for w in r["windows"]), default=None)
    other = [s for s in clocks.busy(samples, 1) if start_t is not None and start_t <= s["t"] <= end_t]
    return {
        "meta": {**meta, "device": model_rec["device"], "peak_gbs": peak, "nvcc": model_rec["device"]["nvcc"],
                 "weight_bytes": model["weight_bytes"], "file_data_bytes": model["file_data_bytes"],
                 "kv_bytes_per_position": model["kv_bytes_per_position"],
                 "footprint_mib": model_rec["device_footprint_bytes"] / 2**20,
                 "cpu_host": next((r["host"] for r in by_phase(recs, "cpu_decode") + by_phase(recs, "cpu_prefill")
                                   if "host" in r), None)},
        "baselines": {"status": meta.get("baselines", {}),
                      "env": {r["system"]: {k: v for k, v in r.items() if k not in ("phase", "mode")}
                              for r in recs if str(r.get("phase", "")).endswith("_env")}},
        "conditions": {**meta.get("conditions", {}), "preheats": preheats, "steady_state_sm_mhz": steady,
                       "samples": len(samples), "gpu1_busy_samples_during_gpu_rows": len(other)},
        "bandwidth": bw, "decode": decode, "prefill": prefill, "breakdown": breakdown, "drift": drift, "ids": ids,
        "cpu_decode": cpu_decode, "cpu_prefill": cpu_prefill, "profilers": meta.get("profilers", {}),
    }


# ---------------------------------------------------------------- summary.md

def fmt_range(s: dict | None, digits: int = 2) -> str:
    if not s:
        return "–"
    return f"{s['median']:.{digits}f} ({s['min']:.{digits}f}–{s['max']:.{digits}f})"


def fmt(v, digits: int = 1, none: str = "–") -> str:
    return none if v is None else f"{v:.{digits}f}"


def label(system: str) -> str:
    return SYSTEMS.get(system, system)


def clock_cells(r: dict) -> str:
    c = r.get("clock") or {}
    if not c.get("busy_samples"):
        return "– | – | 0"
    return f"{c['sm_median_mhz']:.0f} | {fmt(c.get('power_mean_w'))} | {c['busy_samples']}"


def clock_text(r: dict) -> str:
    c = r.get("clock") or {}
    if not c.get("busy_samples"):
        return "no busy samples"
    return f"SM {c['sm_median_mhz']:.0f} MHz, {fmt(c.get('power_mean_w'))} W, {c['busy_samples']} busy samples"


def flag_cell(r: dict) -> str:
    return "**FLAGGED**" if r.get("flagged") else "ok"


def summary_md(S: dict) -> str:
    m, cond = S["meta"], S["conditions"]
    gpu_name = (m.get("gpu") or {}).get("name") or m["device"]["name"]
    L = [f"# Benchmark summary: {m['model']} fp32 on {gpu_name}", "",
         f"- commit `{m['commit']}`, {m['date']}; generated by `bench/run_bench.py` from the programs' records",
         f"- GPU: {m.get('gpu', {})}; peak bandwidth from specs {m['peak_gbs']:.1f} GB/s; nvcc {m['nvcc']}",
         f"- compulsory weight bytes per token {m['weight_bytes'] / 1e9:.4f} GB (model.bin data "
         f"{m['file_data_bytes'] / 1e9:.4f} GB); KV {m['kv_bytes_per_position']} bytes per position; "
         f"our device footprint {m['footprint_mib']:.1f} MiB",
         "- statistics: median of per-repetition medians (min–max of those medians); CV over repetitions",
         "", "## Measurement conditions (D28)", ""]
    ss = cond.get("steady_state_sm_mhz")
    L.append(f"- steady-state SM clock (median of every busy sample in every GPU row's windows): "
             f"{fmt(ss, 0)} MHz; a row is flagged when its own median is more than 10% from it")
    L.append(f"- GPU 1 busy samples during the GPU rows: {cond.get('gpu1_busy_samples_during_gpu_rows')} "
             f"(must be 0); environment {cond.get('env', {})}")
    for name, p in cond.get("preheats", {}).items():
        L.append(f"- pre-heat before {name}: {p.get('status')}"
                 + (f" after {p['seconds']} s (SM median last 10 s {fmt(p.get('sm_last_10s_mhz'), 0)} MHz, "
                    f"previous 10 s {fmt(p.get('sm_prev_10s_mhz'), 0)} MHz)" if "seconds" in p else ""))
    L += ["- clock columns: median SM MHz and mean power (W) of GPU 0's busy samples (utilization ≥ 50%) inside the "
          "row's timed windows; energy = mean power × median wall time, an estimate from sampled power", ""]
    bl = S.get("baselines", {})
    if bl.get("status"):
        L += ["## Baselines", ""]
        for name, st in bl["status"].items():
            e = bl.get("env", {}).get(name, {})
            extra = {k: v for k, v in e.items() if k not in ("system", "preheat")}
            L.append(f"- {label(name)}: {st}" + (f"; {extra}" if extra else ""))
        L.append("")
    if S["bandwidth"]:
        L += ["## Bandwidth ceiling", "",
              "| When | Read-only kernel GB/s | % of peak | Copy (read + write) GB/s | % of peak | SM MHz | W | Samples | Flag |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, b in S["bandwidth"].items():
            L.append(f"| {k} ({b['bytes'] / 2**20:.0f} MiB × {b['reps']}) | {fmt_range(b['read_gbs'], 1)} | "
                     f"{b['read_pct_of_peak']:.1f} | {fmt_range(b['copy_gbs'], 1)} | {b['copy_pct_of_peak']:.1f} | "
                     f"{clock_cells(b)} | {flag_cell(b)} |")
        L.append("")
    if S["decode"]:
        L += ["## Decode on the GPU (one sequence, greedy)", "",
              "GB/s from GPU time where the system has it, and from wall time for every system; "
              "% of peak and of the read ceiling use the first of the two.", "",
              "| L | System | GPU ms/token | Wall ms/token | Tokens/s | GB/s (GPU) | GB/s (wall) | % of peak | "
              "% of ceiling | CV | SM MHz | W | Samples | J/token | Flag |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(S["decode"], key=lambda r: r["context"]):
            if r.get("skipped"):
                L.append(f"| {r['context']} | {label(r['system'])} | skipped: {r['skipped']} |" + " |" * 12)
                continue
            cv = (r["gpu_ms"] or r["wall_ms"])["cv"]
            L.append(f"| {r['context']} | {label(r['system'])} | {fmt_range(r['gpu_ms'])} | {fmt_range(r['wall_ms'])} | "
                     f"{fmt(r['tokens_per_s'], 2)} | {fmt(r['achieved_gbs_gpu'])} | {fmt(r['achieved_gbs_wall'])} | "
                     f"{fmt(r['pct_of_peak'])} | {fmt(r['pct_of_read_ceiling'])} | {cv:.4f} | {clock_cells(r)} | "
                     f"{fmt(r.get('j_per_token'), 3)} | {flag_cell(r)} |")
        L.append("")
    if S["drift"]:
        L.append("Control at the end of the session against the first measurement (GPU ms/token): " + "; ".join(
            f"L = {d['context']}: {d['first_gpu_ms']:.2f} → {d['control_gpu_ms']:.2f} ({d['change_pct']:+.2f}%)"
            for d in S["drift"]) + ".")
        L.append("")
    if S["ids"]:
        L.append("Generated ids against ours (pseudo-random prompts, so near-ties can differ legitimately): " + "; ".join(
            f"{label(i['system'])} L = {i['context']}: "
            + ("all equal" if i["first_difference"] is None else f"first difference at id {i['first_difference']}")
            + f" of {i['n']}" for i in S["ids"]) + ".")
        L.append("")
    if S["prefill"]:
        L += ["## Time to first token on the GPU (prefill)", "",
              "| T | System | TTFT ms (wall) | GPU ms | Prompt tokens/s | CV | SM MHz | W | Samples | J/prompt | Flag |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(S["prefill"], key=lambda r: r["length"]):
            if r.get("skipped"):
                L.append(f"| {r['length']} | {label(r['system'])} | skipped: {r['skipped']} |" + " |" * 8)
                continue
            L.append(f"| {r['length']} | {label(r['system'])} | {fmt_range(r['ttft_ms'], 1)} | {fmt_range(r['gpu_ms'], 1)} | "
                     f"{fmt(r['prompt_tokens_per_s'])} | {r['ttft_ms']['cv']:.4f} | {clock_cells(r)} | "
                     f"{fmt(r.get('j_per_prompt'), 2)} | {flag_cell(r)} |")
        L.append("")
    host = m.get("cpu_host") or {}
    if S["cpu_decode"] or S["cpu_prefill"]:
        L += ["## Our CPU engine (reference engine: double accumulation, no SIMD work)", "",
              f"OpenMP threads {host.get('omp_max_threads')} (OMP_NUM_THREADS={host.get('omp_num_threads_env')!r}, "
              f"{host.get('logical_cpus')} logical CPUs); matmul and attention use them, the other ops are serial. "
              "Decode: one prefill, the KV cache restored before each repetition (D28).", "",
              "| Measure | Wall ms (median, min–max) | Tokens/s | GB/s (wall) | Repetitions |", "|---|---|---|---|---|"]
        for r in S["cpu_decode"]:
            if r.get("skipped"):
                L.append(f"| decode L = {r['context']} | skipped: {r['skipped']} | | | |")
                continue
            L.append(f"| decode L = {r['context']}, per token | {fmt_range(r['wall_ms'], 1)} | {fmt(r['tokens_per_s'], 3)} | "
                     f"{fmt(r['achieved_gbs_wall'], 2)} | {r['reps']} of {r['reps_requested']}"
                     + (" (time budget)" if r["budget_hit"] else "") + " |")
        for r in S["cpu_prefill"]:
            if r.get("skipped"):
                L.append(f"| TTFT T = {r['length']} | skipped: {r['skipped']} | | | |")
                continue
            L.append(f"| TTFT T = {r['length']} | {fmt_range(r['ttft_ms'], 0)} | {fmt(r['prompt_tokens_per_s'], 3)} (prompt) | – | "
                     f"{r['reps']} of {r['reps_requested']}" + (" (time budget)" if r["budget_hit"] else "") + " |")
        L.append("")
    for b in S["breakdown"]:
        mm = sum(o["median_ms"] for o in b["ops"] if o["op"] in MATMUL_OPS)
        nr = b.get("no_recorder_step_gpu_ms")
        L += [f"## Per-op breakdown, decode at L = {b['context']} (event recorder)", "",
              f"Step GPU time with the recorder {b['step_gpu_ms']:.3f} ms; sum of per-op medians "
              f"{b['sum_of_op_medians_ms']:.3f} ms; without the recorder "
              + (f"{nr:.3f} ms (decode table, same session; recorder overhead {100 * (b['step_gpu_ms'] / nr - 1):+.2f}%)"
                 if nr else "not measured at this context")
              + f"; matmuls (q, k, v, o_proj, gate, up, down, lm_head) {mm:.3f} ms = "
              f"{100 * mm / b['step_gpu_ms']:.1f}% of the step. Clock: {clock_text(b)}, {flag_cell(b)}.",
              "", "| Op | Calls/step | ms/step (median) | % of step |", "|---|---|---|---|"]
        for o in b["ops"]:
            L.append(f"| `{o['op']}` | {o['calls_per_step']} | {o['median_ms']:.3f} | {o['pct_of_step']:.1f} |")
        L.append("")
    pr = S.get("profilers", {})
    if pr:
        L += ["## Cross-checks (one decode step of ours)", ""]
        for tool in ("nsys", "ncu"):
            if tool in pr:
                L.append(f"- {tool}: {pr[tool]['status']}")
        n = pr.get("ncu", {})
        if n.get("total"):
            t = n["total"]
            L += [f"- ncu totals: {t['launches']:.0f} kernel launches, kernel time {t['time_ns'] / 1e6:.3f} ms, "
                  f"DRAM read {t['dram_read_bytes'] / 1e9:.4f} GB, write {t['dram_write_bytes'] / 1e9:.4f} GB", "",
                  "| Kernel | Launches | Time ms | DRAM read GB | DRAM write GB |", "|---|---|---|---|---|"]
            for name, k in sorted(n["kernels"].items(), key=lambda kv: -kv[1]["time_ns"]):
                L.append(f"| `{name}` | {k['launches']} | {k['time_ns'] / 1e6:.3f} | {k['dram_read_bytes'] / 1e9:.4f} | "
                         f"{k['dram_write_bytes'] / 1e9:.4f} |")
        L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- running

class Log:
    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def find_tool(name: str) -> str | None:
    p = shutil.which(name)
    if p:
        return p
    for d in (Path(os.environ.get("CUDACXX", "/usr/local/cuda/bin/nvcc")).parent, Path("/usr/local/cuda/bin")):
        if (d / name).is_file():
            return str(d / name)
    return None


def exe(build: Path, name: str) -> Path:
    for n in (name, name + ".exe"):
        if (build / n).is_file():
            return build / n
    raise FileNotFoundError(f"{name} is not built in {build}")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.is_file() else []


def run_phase(phase: str, cmd: list, raw: Path, log: Log, env: dict | None = None) -> list[dict]:
    """One program run whose records go to raw/<phase>.jsonl; returns them tagged with the phase.
    cmd must not contain --out: it is added here."""
    out = raw / f"{phase}.jsonl"
    out.unlink(missing_ok=True)
    cmd = [str(c) for c in cmd] + ["--out", str(out)]
    log(f"$ {' '.join(cmd)}")
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    log(r.stdout.rstrip())
    if r.returncode != 0:
        log(r.stderr.rstrip())
        raise RuntimeError(f"{phase} failed with exit {r.returncode}")
    log(f"  [{time.monotonic() - t0:.1f} s] {phase}")
    recs = load_jsonl(out)
    for rec in recs:
        rec["phase"] = phase
    return recs


def run_baseline(name: str, cmd: list, raw: Path, log: Log, status: dict) -> list[dict]:
    """A baseline's program: its decode and prefill records become baseline_decode and
    baseline_prefill rows; other records (its environment) keep the phase <name>_env.
    A failure is logged and recorded in status, never fatal (D28)."""
    try:
        recs = run_phase(name, cmd, raw, log)
    except Exception as e:  # noqa: BLE001 - any failure of a baseline is reported, not raised
        log(f"{name}: failed: {e}")
        status[name] = f"failed: {e}"
        return []
    for r in recs:
        r["phase"] = {"decode": "baseline_decode", "prefill": "baseline_prefill"}.get(r.get("mode"), f"{name}_env")
    status[name] = "ok"
    return recs


def run_profilers(bench: Path, model_bin: Path, context: int, raw: Path, log: Log) -> dict:
    """nsys and ncu on one decode step (llm_bench profile). Missing tools or a counter
    permission error are logged and recorded, never fatal (D27)."""
    out = {}
    args = [str(bench), "profile", "--model", str(model_bin), "--context", str(context),
            "--out", str(raw / "profile.jsonl")]
    nsys = find_tool("nsys")
    if not nsys:
        out["nsys"] = {"status": "not found"}
        log("nsys: not found")
    else:
        rep = raw / f"nsys_decode_L{context}"
        cmd = [nsys, "profile", "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "--force-overwrite=true",
               "-o", str(rep), *args]
        log(f"$ {' '.join(cmd)}")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            out["nsys"] = {"status": f"failed (exit {r.returncode})", "stderr": r.stderr[-2000:]}
            log(f"nsys failed (exit {r.returncode}): {r.stderr[-2000:]}")
        else:
            st = subprocess.run([nsys, "stats", "--report", "cuda_gpu_kern_sum", "--report", "cuda_gpu_mem_time_sum",
                                 str(rep) + ".nsys-rep"], capture_output=True, text=True)
            (raw / f"nsys_stats_decode_L{context}.txt").write_text(st.stdout + st.stderr)
            out["nsys"] = {"status": "ok" if st.returncode == 0 else f"stats failed (exit {st.returncode})",
                           "version": subprocess.run([nsys, "--version"], capture_output=True, text=True).stdout.strip()}
            log(f"nsys: {out['nsys']['status']}; stats in nsys_stats_decode_L{context}.txt")
    ncu = find_tool("ncu")
    if not ncu:
        out["ncu"] = {"status": "not found"}
        log("ncu: not found")
    else:
        cmd = [ncu, "--profile-from-start", "off", "--csv", "--print-units", "base", "--metrics",
               "gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum", *args]
        log(f"$ {' '.join(cmd)}")
        r = subprocess.run(cmd, capture_output=True, text=True)
        (raw / f"ncu_decode_L{context}.csv").write_text(r.stdout + "\n# stderr\n" + r.stderr)
        text = r.stdout + r.stderr
        if "ERR_NVGPUCTRPERM" in text:
            out["ncu"] = {"status": "blocked: no permission for GPU performance counters (ERR_NVGPUCTRPERM)"}
        elif r.returncode != 0:
            out["ncu"] = {"status": f"failed (exit {r.returncode})"}
        else:
            parsed = parse_ncu_csv(r.stdout)
            out["ncu"] = {"status": "ok" if parsed else "no kernels parsed", **parsed}
        log(f"ncu: {out['ncu']['status']}")
    return out


def smi_query() -> dict:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {}
    q = "name,driver_version,power.limit,clocks.max.sm,clocks.max.mem,memory.total,pstate"
    r = subprocess.run([smi, "-i", "0", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True)
    return dict(zip(q.split(","), [c.strip() for c in r.stdout.strip().split(",")])) if r.returncode == 0 else {}


def git_commit() -> str:
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", type=Path, default=REPO / "build")
    ap.add_argument("--repo", default="meta-llama/Llama-3.2-1B", help="HF repo to convert (pinned revision)")
    ap.add_argument("--model-bin", type=Path, help="an existing model.bin instead of converting --repo")
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--summary-dir", type=Path)
    ap.add_argument("--contexts", default="128,512,1024,2016")
    ap.add_argument("--breakdown-contexts", default="128,2016")
    ap.add_argument("--lengths", default="16,128,512,1024,2048")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--breakdown-steps", type=int, default=8)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--mib", type=int, default=1024)
    ap.add_argument("--bandwidth-reps", type=int, default=300)
    ap.add_argument("--profile-context", type=int, default=128)
    ap.add_argument("--preheat-min-s", type=float, default=90.0)
    ap.add_argument("--preheat-max-s", type=float, default=300.0)
    ap.add_argument("--cpu-contexts", default="128,512")
    ap.add_argument("--cpu-lengths", default="16,128")
    ap.add_argument("--cpu-budget-s", type=float, default=2700.0)
    ap.add_argument("--cpu-threads", type=int, default=os.cpu_count() or 1, help="OMP_NUM_THREADS (default: nproc)")
    ap.add_argument("--no-cpu", action="store_true")
    ap.add_argument("--hf-python", type=Path, help="the HF venv's python; without it, no HF rows")
    ap.add_argument("--hf-env-label", default="", help="which torch the HF venv has (run.sh says)")
    ap.add_argument("--hf-snapshot", type=Path, help="HF snapshot directory (default: the pinned --repo)")
    ap.add_argument("--llamacpp-bench", type=Path, help="llama-bench; with --llamacpp-gguf, the llama.cpp rows")
    ap.add_argument("--llamacpp-gguf", type=Path, help="the F32 GGUF of --repo")
    ap.add_argument("--no-profilers", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # a console without UTF-8 (Windows) must not end the run
        sys.stdout.reconfigure(errors="replace")
    commit = git_commit()
    date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    summary_dir = args.summary_dir or REPO / "bench" / "results" / f"{date}_{commit[:7]}"
    raw = args.raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    log = Log(raw / "run_bench.log")
    bench = exe(args.build, "llm_bench")
    # One GPU, and CUDA's device 0 is nvidia-smi's index 0 (D28).
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env_seen = {k: os.environ.get(k) for k in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES")}
    log(f"environment: {env_seen}")

    converted = None
    model_bin, model_name = args.model_bin, args.repo
    if model_bin is None:
        import convert
        from helpers import hf_snapshot
        converted = raw / "model.bin"
        log(f"converting {args.repo} to {converted}")
        convert.convert(hf_snapshot(args.repo), converted, log=None)
        model_bin = converted
    else:
        model_name = model_bin.name

    smi_csv = raw / "smi.csv"
    sampler = clocks.Sampler(smi_csv).start()
    log("clock sampler: " + ("nvidia-smi every 200 ms, all GPUs" if sampler.active else "nvidia-smi not found"))
    heat = [bench, "heat", "--model", model_bin, "--seconds", int(args.preheat_max_s) + 30,
            "--out", raw / "heat.jsonl"]
    preheat = lambda: clocks.preheat(heat, smi_csv, args.preheat_min_s, args.preheat_max_s, log)  # noqa: E731
    decode_args = ["--contexts", args.contexts, "--steps", args.steps, "--reps", args.reps, "--warmup", args.warmup]
    recs, preheats, profilers, baselines = [], {}, {}, {}
    try:
        preheats["ours"] = preheat()
        recs += run_phase("bandwidth_start", [bench, "bandwidth", "--mib", args.mib, "--reps", args.bandwidth_reps],
                          raw, log)
        recs += run_phase("ours_decode", [bench, "decode", "--model", model_bin, *decode_args], raw, log)
        recs += run_phase("ours_prefill", [bench, "prefill", "--model", model_bin, "--lengths", args.lengths,
                                           "--reps", args.reps], raw, log)
        recs += run_phase("ours_breakdown", [bench, "breakdown", "--model", model_bin, "--contexts",
                                             args.breakdown_contexts, "--steps", args.breakdown_steps, "--reps",
                                             args.reps, "--warmup", args.warmup], raw, log)
        if args.hf_python:
            snap = args.hf_snapshot
            if snap is None:
                from helpers import hf_snapshot
                snap = hf_snapshot(args.repo)
            recs += run_baseline("hf", [args.hf_python, REPO / "bench" / "hf_bench.py", "--snapshot", snap,
                                        "--contexts", args.contexts, "--lengths", args.lengths, "--steps", args.steps,
                                        "--reps", args.reps, "--warmup", args.warmup, "--heat-cmd",
                                        json.dumps([str(c) for c in heat]), "--smi-csv", smi_csv,
                                        "--preheat-min-s", args.preheat_min_s, "--preheat-max-s", args.preheat_max_s,
                                        "--env-label", args.hf_env_label], raw, log, baselines)
        else:
            baselines["hf"] = "not run (no --hf-python)"
        if args.llamacpp_bench and args.llamacpp_gguf:
            preheats[label("llamacpp")] = preheat()
            recs += run_baseline("llamacpp", [sys.executable, REPO / "bench" / "llamacpp.py", "--bench",
                                              args.llamacpp_bench, "--gguf", args.llamacpp_gguf, "--raw-dir", raw,
                                              "--contexts", args.contexts, "--lengths", args.lengths, "--steps",
                                              args.steps, "--reps", args.reps], raw, log, baselines)
        else:
            baselines["llamacpp"] = "not run (no --llamacpp-bench / --llamacpp-gguf)"
        preheats["the control"] = preheat()
        recs += run_phase("ours_control", [bench, "decode", "--model", model_bin, *decode_args], raw, log)
        recs += run_phase("bandwidth_end", [bench, "bandwidth", "--mib", args.mib, "--reps", args.bandwidth_reps],
                          raw, log)
        if not args.no_cpu:
            cpu_env = {**os.environ, "OMP_NUM_THREADS": str(args.cpu_threads)}
            t0 = time.monotonic()
            recs += run_phase("cpu_decode", [bench, "decode", "--backend", "cpu", "--model", model_bin, "--contexts",
                                             args.cpu_contexts, "--steps", args.steps, "--reps", args.reps,
                                             "--warmup", args.warmup, "--budget-s", args.cpu_budget_s],
                              raw, log, env=cpu_env)
            left = max(args.cpu_budget_s - (time.monotonic() - t0), 1e-6)
            recs += run_phase("cpu_prefill", [bench, "prefill", "--backend", "cpu", "--model", model_bin,
                                              "--lengths", args.cpu_lengths, "--reps", args.reps, "--budget-s",
                                              f"{left:.3f}"], raw, log, env=cpu_env)
        if not args.no_profilers:
            profilers = run_profilers(bench, model_bin, args.profile_context, raw, log)
    finally:
        sampler.stop()
        if converted is not None:
            converted.unlink(missing_ok=True)

    with open(raw / "records.jsonl", "w") as f:  # every record, tagged with its phase
        for r in recs:
            f.write(json.dumps(r) + "\n")
    meta = {"commit": commit, "date": date, "model": model_name, "gpu": smi_query(), "profilers": profilers,
            "conditions": {"env": env_seen, "preheats": preheats}, "baselines": baselines,
            "settings": {k: str(v) for k, v in vars(args).items() if k not in ("build", "raw_dir", "summary_dir")}}
    S = build_summary(recs, sampler.samples() if smi_csv.is_file() else [], meta)
    (summary_dir / "summary.json").write_text(json.dumps(S, indent=1) + "\n", encoding="utf-8")
    md = summary_md(S)
    (summary_dir / "summary.md").write_text(md, encoding="utf-8")
    log(md)
    try:
        import plot
        for path in plot.plot_all(summary_dir / "summary.json"):
            log(f"plot: {path}")
    except Exception as e:  # noqa: BLE001 - the tables stand without the plots
        log(f"plots failed: {e!r}")
    log(f"summary written to {summary_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
