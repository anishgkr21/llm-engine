"""Phase 2 benchmarks of the GPU engine (DESIGN.md D27): runs llm_bench, samples the GPU's
clocks, runs the nsys/ncu cross-checks when they exist, and writes the summary tables.

  python bench/run_bench.py --repo meta-llama/Llama-3.2-1B --raw-dir OUT/bench_raw
                            [--summary-dir bench/results/<date>_<commit>] [--build build]
  (one command line)

Outputs:
  raw-dir/      llm_bench JSON lines (every raw timing), nvidia-smi samples per call (CSV),
                nsys/ncu reports, run_bench.log. Kept with the run (kaggle_runs/), not committed.
  summary-dir/  summary.json and summary.md: the tables docs/RESULTS.md quotes. Committed.

Method (D27): decode at each context L is `steps` greedy steps after an untimed prefill,
R repetitions; per repetition the median step, then the median of those medians, min-max
and the coefficient of variation. Tokens/s = 1000 / median wall ms per step. Achieved
bandwidth = compulsory bytes / median GPU time. A call is flagged when the SM clock's
minimum over busy samples (utilization >= 50%) is below 0.9 x its median.
Statistics come only from the records; nothing here is estimated.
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
sys.path[:0] = [str(REPO / "tools"), str(REPO / "tests" / "python")]

SMI_FIELDS = ("timestamp,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.draw,"
              "clocks_throttle_reasons.active")
CLOCK_FLAG = 0.9   # flag when min busy SM clock < 0.9 x median (D27)
BUSY_UTIL = 50     # percent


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


def compulsory_bytes(model: dict, context: int, steps: int) -> float:
    """Mean compulsory bytes over the steps at positions context .. context+steps-1: the
    weights once, plus (position + 1) cached positions of K and V (D27)."""
    mean_positions = context + (steps - 1) / 2 + 1
    return model["weight_bytes"] + model["kv_bytes_per_position"] * mean_positions


def decode_row(rec: dict, read_ceiling_gbs: float | None) -> dict:
    gpu, wall = rep_stats(rec["gpu_ms"]), rep_stats(rec["wall_ms"])
    b = compulsory_bytes(rec["model"], rec["context"], rec["steps"])
    gbs = b / gpu["median"] / 1e6
    peak = rec["device"]["peak_bandwidth_gbs"]
    return {"context": rec["context"], "steps": rec["steps"], "reps": rec["reps"], "gpu_ms": gpu, "wall_ms": wall,
            "tokens_per_s": 1000.0 / wall["median"], "compulsory_gb": b / 1e9, "achieved_gbs": gbs,
            "pct_of_peak": 100 * gbs / peak,
            "pct_of_read_ceiling": 100 * gbs / read_ceiling_gbs if read_ceiling_gbs else None}


def prefill_row(rec: dict) -> dict:
    gpu, wall = flat_stats(rec["gpu_ms"]), flat_stats(rec["wall_ms"])
    return {"length": rec["length"], "reps": rec["reps"], "gpu_ms": gpu, "ttft_ms": wall,
            "prompt_tokens_per_s": rec["length"] * 1000.0 / wall["median"]}


def bandwidth_row(rec: dict) -> dict:
    read = [rec["bytes"] / ms / 1e6 for ms in rec["read_ms"]]
    copy = [2 * rec["bytes"] / ms / 1e6 for ms in rec["copy_ms"]]
    peak = rec["device"]["peak_bandwidth_gbs"]
    r, c = flat_stats(read), flat_stats(copy)
    return {"bytes": rec["bytes"], "reps": rec["reps"], "read_gbs": r, "copy_gbs": c, "peak_gbs": peak,
            "read_pct_of_peak": 100 * r["median"] / peak, "copy_pct_of_peak": 100 * c["median"] / peak}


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
            "sum_of_op_medians_ms": total, "wall_ms": rep_stats(rec["wall_ms"])["median"], "ops": ops}


MATMUL_OPS = ("q", "k", "v", "o_proj", "gate", "up", "down", "lm_head")


def is_zero_mask(x: str) -> bool:
    """nvidia-smi's throttle-reasons bitmask: 0x0 means not throttled."""
    try:
        return int(x, 16) == 0
    except ValueError:
        return False


def clock_summary(samples: list[dict]) -> dict:
    """SM clock over busy samples; flagged if its min < CLOCK_FLAG x its median."""
    busy = [s for s in samples if s.get("util") is not None and s["util"] >= BUSY_UTIL and s.get("sm") is not None]
    if not busy:
        return {"busy_samples": 0, "flagged": False, "note": "no busy samples"}
    sm = [s["sm"] for s in busy]
    med, lo = median(sm), min(sm)
    reasons = sorted({s["throttle"] for s in busy if s.get("throttle") and not is_zero_mask(s["throttle"])})
    return {"busy_samples": len(busy), "sm_median_mhz": med, "sm_min_mhz": lo, "sm_max_mhz": max(sm),
            "mem_median_mhz": median([s["mem"] for s in busy if s.get("mem") is not None] or [0]),
            "temp_max_c": max((s["temp"] for s in busy if s.get("temp") is not None), default=None),
            "power_max_w": max((s["power"] for s in busy if s.get("power") is not None), default=None),
            "throttle_reasons": reasons, "flagged": lo < CLOCK_FLAG * med}


def parse_smi_csv(text: str) -> list[dict]:
    def f(x):
        try:
            return float(x)
        except ValueError:
            return None
    out = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 7:
            continue
        row = [c.strip() for c in row]
        out.append({"t": row[0], "util": f(row[1]), "sm": f(row[2]), "mem": f(row[3]), "temp": f(row[4]),
                    "power": f(row[5]), "throttle": row[6]})
    return out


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


# ---------------------------------------------------------------- running

class Log:
    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *parts):
        line = " ".join(str(p) for p in parts)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


class ClockSampler:
    """nvidia-smi every 200 ms while a call runs; samples() parses them afterwards."""

    def __init__(self, path: Path, log: Log):
        self.path, self.log, self.proc = path, log, None

    def __enter__(self):
        smi = shutil.which("nvidia-smi")
        if smi:
            self.out = open(self.path, "w")
            self.proc = subprocess.Popen([smi, "-i", "0", f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits",
                                          "-lms", "200"], stdout=self.out, stderr=subprocess.DEVNULL)
        else:
            self.log("nvidia-smi not found: clocks not sampled")
        return self

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            self.proc.wait()
            self.out.close()

    def samples(self) -> list[dict]:
        return parse_smi_csv(self.path.read_text()) if self.proc else []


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


def run_call(name: str, cmd: list[str], raw: Path, log: Log) -> list[dict]:
    """One llm_bench call under the clock sampler. Returns the clock summary in a list of
    one dict (with the call's name)."""
    log(f"$ {' '.join(cmd)}")
    t0 = time.monotonic()
    with ClockSampler(raw / f"smi_{name}.csv", log) as s:
        r = subprocess.run(cmd, capture_output=True, text=True)
    log(r.stdout.rstrip())
    if r.returncode != 0:
        log(r.stderr.rstrip())
        raise RuntimeError(f"llm_bench {name} failed with exit {r.returncode}")
    clocks = clock_summary(s.samples())
    clocks.update(call=name, seconds=round(time.monotonic() - t0, 1))
    log(f"  [{clocks['seconds']} s] clocks: {json.dumps({k: v for k, v in clocks.items() if k != 'call'})}")
    return clocks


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


# ---------------------------------------------------------------- summary.md

def fmt_range(s: dict, digits: int = 2) -> str:
    return f"{s['median']:.{digits}f} ({s['min']:.{digits}f}–{s['max']:.{digits}f})"


def summary_md(S: dict) -> str:
    m = S["meta"]
    L = [f"# Benchmark summary: {m['model']} fp32 on {m['gpu'].get('name') or m['device']['name']}", "",
         f"- commit `{m['commit']}`, {m['date']}; generated by `bench/run_bench.py` from `llm_bench` records",
         f"- GPU: {m['gpu']}; peak bandwidth from specs {m['peak_gbs']:.1f} GB/s; nvcc {m['nvcc']}",
         f"- compulsory weight bytes per token {m['weight_bytes'] / 1e9:.4f} GB (model.bin data "
         f"{m['file_data_bytes'] / 1e9:.4f} GB); KV {m['kv_bytes_per_position']} bytes per position; "
         f"device footprint {m['footprint_mib']:.1f} MiB",
         f"- statistics: median of per-repetition medians (min–max of those medians); CV over repetitions", ""]
    bw = S.get("bandwidth")
    if bw:
        L += ["## Bandwidth ceiling", "",
              "| Measure | GB/s median (min–max) | % of peak |", "|---|---|---|",
              f"| read-only float4 kernel, {bw['bytes'] / 2**20:.0f} MiB | {fmt_range(bw['read_gbs'], 1)} | "
              f"{bw['read_pct_of_peak']:.1f} |",
              f"| device-to-device cudaMemcpy (read + write) | {fmt_range(bw['copy_gbs'], 1)} | {bw['copy_pct_of_peak']:.1f} |",
              ""]
    if S.get("decode"):
        L += ["## Decode (one sequence, greedy)", "",
              "| Context L | GPU ms/token | Wall ms/token | Tokens/s (wall) | Compulsory GB | Achieved GB/s | "
              "% of peak | % of read ceiling | CV (GPU) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in S["decode"]:
            ceil = f"{r['pct_of_read_ceiling']:.1f}" if r["pct_of_read_ceiling"] is not None else "–"
            L.append(f"| {r['context']} | {fmt_range(r['gpu_ms'])} | {fmt_range(r['wall_ms'])} | {r['tokens_per_s']:.2f} | "
                     f"{r['compulsory_gb']:.4f} | {r['achieved_gbs']:.1f} | {r['pct_of_peak']:.1f} | {ceil} | "
                     f"{r['gpu_ms']['cv']:.4f} |")
        L.append("")
    if S.get("prefill"):
        L += ["## Time to first token (prefill)", "",
              "| Prompt T | TTFT ms (wall) | GPU ms | Prompt tokens/s | CV (wall) |", "|---|---|---|---|---|"]
        for r in S["prefill"]:
            L.append(f"| {r['length']} | {fmt_range(r['ttft_ms'], 1)} | {fmt_range(r['gpu_ms'], 1)} | "
                     f"{r['prompt_tokens_per_s']:.1f} | {r['ttft_ms']['cv']:.4f} |")
        L.append("")
    for b in S.get("breakdown", []):
        nr = (f"{b['no_recorder_step_gpu_ms']:.3f} ms (decode table)" if b.get("no_recorder_step_gpu_ms")
              else "not measured at this context")
        mm = sum(o["median_ms"] for o in b["ops"] if o["op"] in MATMUL_OPS)
        L += [f"## Per-op breakdown, decode at L = {b['context']} (event recorder)", "",
              f"Step GPU time with the recorder {b['step_gpu_ms']:.3f} ms; sum of per-op medians "
              f"{b['sum_of_op_medians_ms']:.3f} ms; without the recorder {nr}; matmuls (q, k, v, o_proj, gate, up, down, lm_head) "
              f"{mm:.3f} ms = {100 * mm / b['step_gpu_ms']:.1f}% of the step.", "",
              "| Op | Calls/step | ms/step (median) | % of step |", "|---|---|---|---|"]
        for o in b["ops"]:
            L.append(f"| `{o['op']}` | {o['calls_per_step']} | {o['median_ms']:.3f} | {o['pct_of_step']:.1f} |")
        L.append("")
    pr = S.get("profilers", {})
    if pr:
        L += ["## Cross-checks (one decode step)", ""]
        for tool in ("nsys", "ncu"):
            if tool in pr:
                L.append(f"- {tool}: {pr[tool]['status']}")
        n = pr.get("ncu", {})
        if n.get("total"):
            t = n["total"]
            L += [f"- ncu totals: {t['launches']:.0f} kernel launches, kernel time {t['time_ns'] / 1e6:.3f} ms, "
                  f"DRAM read {t['dram_read_bytes'] / 1e9:.4f} GB, write {t['dram_write_bytes'] / 1e9:.4f} GB "
                  f"(compulsory {S['meta']['profile_compulsory_gb']:.4f} GB)", "",
                  "| Kernel | Launches | Time ms | DRAM read GB | DRAM write GB |", "|---|---|---|---|---|"]
            for name, k in sorted(n["kernels"].items(), key=lambda kv: -kv[1]["time_ns"]):
                L.append(f"| `{name}` | {k['launches']} | {k['time_ns'] / 1e6:.3f} | {k['dram_read_bytes'] / 1e9:.4f} | "
                         f"{k['dram_write_bytes'] / 1e9:.4f} |")
        L.append("")
    L += ["## Clocks per call (nvidia-smi every 200 ms, busy samples)", "",
          "| Call | Seconds | Busy samples | SM MHz median (min–max) | Mem MHz | Max °C | Max W | Throttle reasons | Flag |",
          "|---|---|---|---|---|---|---|---|---|"]
    for c in S["clocks"]:
        if c["busy_samples"]:
            L.append(f"| {c['call']} | {c['seconds']} | {c['busy_samples']} | {c['sm_median_mhz']:.0f} "
                     f"({c['sm_min_mhz']:.0f}–{c['sm_max_mhz']:.0f}) | {c['mem_median_mhz']:.0f} | {c['temp_max_c']} | "
                     f"{c['power_max_w']} | {', '.join(c['throttle_reasons']) or '–'} | "
                     f"{'**FLAGGED**' if c['flagged'] else 'ok'} |")
        else:
            L.append(f"| {c['call']} | {c['seconds']} | 0 | – | – | – | – | – | {c.get('note', '')} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- main

def main(argv: list[str]) -> int:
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
    ap.add_argument("--bandwidth-reps", type=int, default=20)
    ap.add_argument("--profile-context", type=int, default=128)
    ap.add_argument("--no-profilers", action="store_true")
    args = ap.parse_args(argv)

    commit = git_commit()
    date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    summary_dir = args.summary_dir or REPO / "bench" / "results" / f"{date}_{commit[:7]}"
    raw = args.raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    summary_dir.mkdir(parents=True, exist_ok=True)
    log = Log(raw / "run_bench.log")
    bench = exe(args.build, "llm_bench")
    jsonl = raw / "llm_bench.jsonl"
    jsonl.unlink(missing_ok=True)  # one run per raw directory: the summary reads every record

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
    try:
        clocks = []
        common = ["--model", str(model_bin), "--out", str(jsonl)]
        clocks.append(run_call("bandwidth", [str(bench), "bandwidth", "--mib", str(args.mib), "--reps",
                                             str(args.bandwidth_reps), "--out", str(jsonl)], raw, log))
        clocks.append(run_call("decode", [str(bench), "decode", *common, "--contexts", args.contexts, "--steps",
                                          str(args.steps), "--reps", str(args.reps), "--warmup", str(args.warmup)],
                               raw, log))
        clocks.append(run_call("prefill", [str(bench), "prefill", *common, "--lengths", args.lengths, "--reps",
                                           str(args.reps)], raw, log))
        clocks.append(run_call("breakdown", [str(bench), "breakdown", *common, "--contexts", args.breakdown_contexts,
                                             "--steps", str(args.breakdown_steps), "--reps", str(args.reps),
                                             "--warmup", str(args.warmup)], raw, log))
        profilers = {} if args.no_profilers else run_profilers(bench, model_bin, args.profile_context, raw, log)
        # A short decode run at the end, to detect drift over the session (D27).
        clocks.append(run_call("decode_again", [str(bench), "decode", *common, "--contexts",
                                                args.contexts.split(",")[0], "--steps", str(args.steps), "--reps",
                                                str(args.reps), "--warmup", str(args.warmup)], raw, log))
    finally:
        if converted is not None:
            converted.unlink(missing_ok=True)

    recs = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    bw = [bandwidth_row(r) for r in recs if r["mode"] == "bandwidth"][-1]
    read_ceiling = bw["read_gbs"]["median"]
    decodes = [r for r in recs if r["mode"] == "decode"]
    n_main = len(args.contexts.split(","))
    model_rec = decodes[0]
    S = {
        "meta": {"commit": commit, "date": date, "model": model_name, "gpu": smi_query(),
                 "device": model_rec["device"], "peak_gbs": model_rec["device"]["peak_bandwidth_gbs"],
                 "nvcc": model_rec["device"]["nvcc"], "weight_bytes": model_rec["model"]["weight_bytes"],
                 "file_data_bytes": model_rec["model"]["file_data_bytes"],
                 "kv_bytes_per_position": model_rec["model"]["kv_bytes_per_position"],
                 "footprint_mib": model_rec["device_footprint_bytes"] / 2**20,
                 "profile_compulsory_gb": compulsory_bytes(model_rec["model"], args.profile_context, 1) / 1e9,
                 "settings": {k: v for k, v in vars(args).items() if k not in ("build", "raw_dir", "summary_dir")}},
        "bandwidth": bw,
        "decode": [decode_row(r, read_ceiling) for r in decodes[-(n_main + 1):-1]],
        "decode_again": decode_row(decodes[-1], read_ceiling),
        "prefill": [prefill_row(r) for r in recs if r["mode"] == "prefill"],
        "breakdown": [breakdown_rows(r) for r in recs if r["mode"] == "breakdown"],
        "profilers": profilers,
        "clocks": clocks,
    }
    plain = {r["context"]: r["gpu_ms"]["median"] for r in S["decode"]}
    for b in S["breakdown"]:  # the recorder's own cost: step time with it vs without it
        b["no_recorder_step_gpu_ms"] = plain.get(b["context"])
    S["meta"]["settings"] = {k: str(v) for k, v in S["meta"]["settings"].items()}
    (summary_dir / "summary.json").write_text(json.dumps(S, indent=1) + "\n", encoding="utf-8")
    md = summary_md(S)
    again = S["decode_again"]
    md += (f"\nDrift check: decode at L = {again['context']} repeated at the end: GPU {fmt_range(again['gpu_ms'])} ms/token "
           f"(first: {fmt_range(S['decode'][0]['gpu_ms'])}).\n")
    (summary_dir / "summary.md").write_text(md, encoding="utf-8")
    log(md)
    log(f"summary written to {summary_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
