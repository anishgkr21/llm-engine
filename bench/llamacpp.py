"""The llama.cpp baseline (DESIGN.md D28): llama-bench on an F32 GGUF with an f32 KV cache, one
invocation per row so each row has its own clock window, turned into llm_bench-shaped records
so run_bench.py summarizes it with the same code. tools/kaggle/run.sh builds llama-bench at
the pinned tag and converts the GGUF.

What llama-bench times (tools/llama-bench/llama-bench.cpp at the tag): the depth prefill is
untimed and cached between repetitions; generation feeds random ids and synchronizes after
every token, with no host sampling; one warmup run by default; samples_ns has one time per
repetition. Per-token ms = samples_ns / n_gen; TTFT = the prompt run's time.

Settings, every row: -ngl 99 (all layers on the GPU), -sm none -mg 0 (one GPU; run_bench also
sets CUDA_VISIBLE_DEVICES=0), -ctk f32 -ctv f32 (the default KV cache is f16, which would halve
its KV bytes), -fa 0 for the main rows. The flash-attention row (-fa 1) is kept only if
llama-bench exits 0, labelled with the log lines that mention flash attention or device
assignment; otherwise it is recorded as not supported with an f32 KV cache.
"""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

PIN_TAG = "b13665"
PIN_COMMIT = "868803eb50d0c014f8c68a6ab94a877e90920416"
CONFIG_FIELDS = ("build_commit", "build_number", "gpu_info", "backends", "model_type", "model_size", "n_batch",
                 "n_ubatch", "n_threads", "type_k", "type_v", "n_gpu_layers", "split_mode", "main_gpu", "flash_attn")
FA_LOG = re.compile(r"flash|fattn|assigned to device|\bFA\b", re.IGNORECASE)


def bench_cmd(exe, gguf, *, n_prompt: int = 0, n_gen: int = 0, depth: int = 0, fa: int = 0, reps: int = 5) -> list[str]:
    return [str(exe), "-m", str(gguf), "-o", "json", "-ngl", "99", "-sm", "none", "-mg", "0", "-ctk", "f32",
            "-ctv", "f32", "-fa", str(fa), "-r", str(reps), "-p", str(n_prompt), "-n", str(n_gen), "-d", str(depth)]


def parse_json(text: str) -> list[dict]:
    """llama-bench -o json prints one JSON array of tests on stdout."""
    start = text.find("[")
    if start < 0:
        raise ValueError("no JSON array in llama-bench output")
    return json.loads(text[start:text.rindex("]") + 1])


def to_record(t: dict, window: list[float], system: str) -> dict:
    """One llama-bench test as an llm_bench-shaped record."""
    cfg = {k: t[k] for k in CONFIG_FIELDS if k in t}
    ns = t["samples_ns"]
    if t["n_gen"] > 0:
        return {"mode": "decode", "system": system, "context": t["n_depth"], "steps": t["n_gen"], "reps": len(ns),
                "wall_ms": [[x / t["n_gen"] / 1e6] for x in ns], "windows": [window], "llamacpp": cfg}
    return {"mode": "prefill", "system": system, "length": t["n_prompt"], "reps": len(ns),
            "wall_ms": [x / 1e6 for x in ns], "windows": [window], "llamacpp": cfg}


def run_one(cmd: list[str], log, raw: Path, name: str) -> tuple[int, list[dict], list[float], str]:
    log(f"$ {' '.join(cmd)}")
    w0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    window = [w0, time.time()]
    (raw / f"llamacpp_{name}.log").write_text(r.stdout + "\n# stderr\n" + r.stderr)
    tests = []
    if r.returncode == 0:
        tests = parse_json(r.stdout)
    log(f"  [{window[1] - w0:.1f} s] llama-bench {name}: exit {r.returncode}")
    return r.returncode, tests, window, r.stderr


def run_rows(exe, gguf, contexts: list[int], lengths: list[int], steps: int, reps: int, raw: Path, log,
             out: Path) -> None:
    """Every llama.cpp row, appended to `out` as JSON lines (the format run_bench reads).
    A failing main row raises; the flash-attention row never does."""
    recs, fa_lines = [], []
    for T in lengths:
        rc, tests, window, err = run_one(bench_cmd(exe, gguf, n_prompt=T, reps=reps), log, raw, f"prompt{T}")
        if rc != 0:
            raise RuntimeError(f"llama-bench -p {T} failed (exit {rc}): {err[-500:]}")
        recs += [to_record(t, window, "llamacpp") for t in tests]
    for L in contexts:
        rc, tests, window, err = run_one(bench_cmd(exe, gguf, n_gen=steps, depth=L, reps=reps), log, raw, f"gen_d{L}")
        if rc != 0:
            raise RuntimeError(f"llama-bench -n {steps} -d {L} failed (exit {rc}): {err[-500:]}")
        recs += [to_record(t, window, "llamacpp") for t in tests]
    fa_status = "ok"
    for L in contexts:
        rc, tests, window, err = run_one(bench_cmd(exe, gguf, n_gen=steps, depth=L, reps=reps, fa=1), log, raw,
                                         f"gen_d{L}_fa")
        fa_lines += [l.strip() for l in err.splitlines() if FA_LOG.search(l)]
        if rc != 0:
            last = err.strip().splitlines()[-1] if err.strip() else ""
            fa_status = f"not supported with an f32 KV cache (exit {rc}: {last[:300]})"
            log(f"llama.cpp flash attention: {fa_status}")
            break
        recs += [to_record(t, window, "llamacpp-fa") for t in tests]
    if fa_status != "ok":
        recs = [r for r in recs if r["system"] != "llamacpp-fa"]
    first = next((r["llamacpp"] for r in recs if r["system"] == "llamacpp"), {})
    env = {"mode": "llamacpp_env", "system": "llamacpp", "tag": PIN_TAG, "commit": PIN_COMMIT,
           "build_commit": first.get("build_commit"), "build_number": first.get("build_number"),
           "gpu_info": first.get("gpu_info"), "backends": first.get("backends"), "n_ubatch": first.get("n_ubatch"),
           "n_batch": first.get("n_batch"), "flash_attention_row": fa_status,
           "flash_attention_log": sorted(set(fa_lines))[:20]}
    with open(out, "a") as f:
        for r in [env, *recs]:
            f.write(json.dumps(r) + "\n")


def main(argv: list[str]) -> int:
    """python bench/llamacpp.py --bench EXE --gguf F --out FILE --raw-dir DIR [--contexts ..] [--lengths ..]
    [--steps 32] [--reps 5]: what run_bench.py calls (one command line)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--contexts", default="128,512,1024,2016")
    ap.add_argument("--lengths", default="16,128,512,1024,2048")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args(argv)
    run_rows(a.bench, a.gguf, [int(x) for x in a.contexts.split(",")], [int(x) for x in a.lengths.split(",")],
             a.steps, a.reps, a.raw_dir, lambda *p: print(*p, flush=True), a.out)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv[1:]))
