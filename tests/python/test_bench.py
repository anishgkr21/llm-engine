"""The Phase 2 benchmark harness (DESIGN.md D27): bench/run_bench.py's statistics on synthetic
records (fast, no GPU), and llm_bench in every mode plus run_bench end to end on a tiny
checkpoint (cuda). The tests check that the harness measures what it says; they do not
check any speed.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

import convert
from cops import BUILD, Model, cuda_exe
from helpers import make_checkpoint

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "bench"))
import run_bench as rb  # noqa: E402

LLAMA_MODEL = {"weight_bytes": 4_943_265_792, "kv_bytes_per_position": 65_536}
DEVICE = {"peak_bandwidth_gbs": 320.064, "nvcc": "13.0"}


# ---------------------------------------------------------------- statistics (fast)

def test_rep_stats_is_the_median_of_per_rep_medians():
    reps = [[1.0, 9.0, 2.0], [4.0, 3.0, 100.0], [5.0, 6.0, 7.0]]  # medians 2, 4, 6
    s = rb.rep_stats(reps)
    assert s["rep_medians"] == [2.0, 4.0, 6.0]
    assert (s["median"], s["min"], s["max"]) == (4.0, 2.0, 6.0)
    assert s["cv"] == pytest.approx(statistics.pstdev([2, 4, 6]) / 4)
    assert rb.rep_stats([[3.0, 1.0]])["cv"] == 0.0  # one repetition: no spread to report


def test_compulsory_bytes_hand_count():
    # Llama 3.2 1B (D27): 16 layers x (q 2048x2048 + k, v 512x2048 + o 2048x2048 + gate, up,
    # down 8192x2048 + two norms 2048) + final norm 2048 + lm_head 128256x2048 + one
    # embedding row 2048, all fp32.
    per_layer = 2048 * 2048 + 2 * 512 * 2048 + 2048 * 2048 + 3 * 8192 * 2048 + 2 * 2048
    assert 4 * (16 * per_layer + 2048 + 128256 * 2048 + 2048) == LLAMA_MODEL["weight_bytes"]
    assert 4 * 16 * 2 * 512 == LLAMA_MODEL["kv_bytes_per_position"]
    # One step at position p reads p + 1 cached positions; steps at L .. L+S-1 average L + (S+1)/2.
    assert rb.compulsory_bytes(LLAMA_MODEL, 128, 1) == 4_943_265_792 + 65_536 * 129
    assert rb.compulsory_bytes(LLAMA_MODEL, 128, 32) == pytest.approx(
        statistics.fmean(4_943_265_792 + 65_536 * (p + 1) for p in range(128, 160)))


def test_decode_row_bandwidth_and_tokens_per_second():
    rec = {"context": 128, "steps": 1, "reps": 2, "model": LLAMA_MODEL, "device": DEVICE,
           "gpu_ms": [[20.0], [22.0]], "wall_ms": [[25.0], [25.0]]}
    r = rb.decode_row(rec, read_ceiling_gbs=250.0)
    b = 4_943_265_792 + 65_536 * 129
    assert r["compulsory_gb"] == pytest.approx(b / 1e9)
    assert r["achieved_gbs"] == pytest.approx(b / 21.0e-3 / 1e9)  # median of 20 and 22
    assert r["tokens_per_s"] == pytest.approx(40.0)
    assert r["pct_of_peak"] == pytest.approx(100 * r["achieved_gbs"] / 320.064)
    assert r["pct_of_read_ceiling"] == pytest.approx(100 * r["achieved_gbs"] / 250.0)


def test_bandwidth_row_counts_a_copy_as_read_plus_write():
    rec = {"bytes": 2**30, "reps": 2, "device": DEVICE, "read_ms": [4.0, 4.0], "copy_ms": [10.0, 10.0]}
    r = rb.bandwidth_row(rec)
    assert r["read_gbs"]["median"] == pytest.approx(2**30 / 4e-3 / 1e9)
    assert r["copy_gbs"]["median"] == pytest.approx(2 * 2**30 / 10e-3 / 1e9)


def test_breakdown_sums_layers_and_ranks_ops():
    step = {"tokens_h2d": [0.01, 1], "q": [0.5, 16], "down": [2.0, 16], "logits_d2h": [0.1, 1]}
    rec = {"context": 128, "steps": 2, "reps": 1, "gpu_ms": [[3.0, 3.0]], "wall_ms": [[3.2, 3.2]],
           "ops": [[step, step]]}
    b = rb.breakdown_rows(rec)
    assert [o["op"] for o in b["ops"]] == ["down", "q", "logits_d2h", "tokens_h2d"]
    assert b["ops"][0]["calls_per_step"] == 16
    assert b["ops"][0]["pct_of_step"] == pytest.approx(100 * 2.0 / 3.0)
    assert b["sum_of_op_medians_ms"] == pytest.approx(2.61)


def smi_row(util, sm, throttle="0x0000000000000000"):
    return f"2026/12/22 10:00:00.000, {util}, {sm}, 5000, 60, 50.0, {throttle}"


def test_clock_flag_uses_busy_samples_only():
    idle = [smi_row(0, 300)] * 5  # idle samples at a low clock must not raise the flag
    steady = rb.parse_smi_csv("\n".join(idle + [smi_row(100, 1590)] * 10))
    s = rb.clock_summary(steady)
    assert s["busy_samples"] == 10 and not s["flagged"] and s["sm_median_mhz"] == 1590
    dropped = rb.parse_smi_csv("\n".join([smi_row(100, 1590)] * 10 + [smi_row(100, 1400, "0x20")]))
    s = rb.clock_summary(dropped)
    assert s["flagged"] and s["sm_min_mhz"] == 1400 and s["throttle_reasons"] == ["0x20"]
    s = rb.clock_summary(rb.parse_smi_csv("\n".join([smi_row(100, 1590)] * 10 + [smi_row(100, 1440)])))
    assert not s["flagged"]  # 1440 >= 0.9 x 1590: within the 10% D27 allows
    assert rb.clock_summary(rb.parse_smi_csv("[Not Supported], [N/A]"))["busy_samples"] == 0


def test_parse_ncu_csv_counts_launches_and_bytes():
    head = '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Section Name",' \
           '"Metric Name","Metric Unit","Metric Value"'

    def row(i, k, m, v):
        return f'"{i}","1","llm_bench","h","{k}","1","7","Command line profiler metrics","{m}","",' + f'"{v}"'

    lines = ["==PROF== Connected to process 1", head]
    for i, k in [(0, "matmul_kernel(const float *, ...)"), (1, "matmul_kernel(const float *, ...)"), (2, "rmsnorm")]:
        lines += [row(i, k, "gpu__time_duration.sum", "1,000"), row(i, k, "dram__bytes_read.sum", "4096"),
                  row(i, k, "dram__bytes_write.sum", "64")]
    p = rb.parse_ncu_csv("\n".join(lines))
    assert p["kernels"]["matmul_kernel"]["launches"] == 2
    assert p["kernels"]["matmul_kernel"]["dram_read_bytes"] == 8192
    assert p["total"] == {"launches": 3, "time_ns": 3000.0, "dram_read_bytes": 12288.0, "dram_write_bytes": 192.0}
    assert rb.parse_ncu_csv("==ERROR== ERR_NVGPUCTRPERM") == {}


def test_summary_md_renders_every_table():
    S = {"meta": {"model": "m", "gpu": {"name": "Tesla T4"}, "device": DEVICE, "commit": "abc", "date": "2026-12-22",
                  "peak_gbs": 320.064, "nvcc": "13.0", "weight_bytes": 4_943_265_792, "file_data_bytes": 4_943_000_000,
                  "kv_bytes_per_position": 65_536, "footprint_mib": 5000.0, "profile_compulsory_gb": 4.95},
         "bandwidth": rb.bandwidth_row({"bytes": 2**30, "reps": 1, "device": DEVICE, "read_ms": [4.0],
                                        "copy_ms": [10.0]}),
         "decode": [rb.decode_row({"context": 128, "steps": 1, "reps": 1, "model": LLAMA_MODEL, "device": DEVICE,
                                   "gpu_ms": [[20.0]], "wall_ms": [[25.0]]}, 250.0)],
         "prefill": [rb.prefill_row({"length": 16, "reps": 1, "gpu_ms": [300.0], "wall_ms": [310.0]})],
         "breakdown": [{**rb.breakdown_rows({"context": 128, "steps": 1, "reps": 1, "gpu_ms": [[3.0]],
                                             "wall_ms": [[3.1]], "ops": [[{"q": [0.5, 16]}]]}),
                        "no_recorder_step_gpu_ms": 2.9}],
         "profilers": {"nsys": {"status": "not found"}, "ncu": {"status": "blocked"}},
         "clocks": [{"call": "decode", "seconds": 1.0, "busy_samples": 0, "note": "no busy samples"}]}
    md = rb.summary_md(S)
    for heading in ("Bandwidth ceiling", "Decode", "Time to first token", "Per-op breakdown", "Cross-checks", "Clocks"):
        assert f"## {heading}" in md
    assert "| 128 | 20.00 (20.00–20.00) | 25.00 (25.00–25.00) | 40.00 |" in md


# ---------------------------------------------------------------- llm_bench on the GPU (cuda)

@pytest.fixture(scope="module")
def tiny_bin(tmp_path_factory):
    d = tmp_path_factory.mktemp("bench_tiny")
    out = d / "model.bin"
    convert.convert(make_checkpoint(d / "hf"), out, log=None)
    return out


def llm_bench(*args, env=None) -> subprocess.CompletedProcess:
    r = subprocess.run([str(gpu_bench_exe()), *map(str, args)], capture_output=True, text=True, timeout=600,
                       env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    return r


def gpu_bench_exe() -> Path:
    """llm_bench of a CUDA build: llm_device_info is built only with CUDA, so its absence
    skips (or, with LLM_CUDA=1, fails) the GPU tests even though llm_bench exists."""
    cuda_exe("llm_device_info")
    return cuda_exe("llm_bench")


def bench_exe() -> Path:
    """llm_bench is built without CUDA too (the CPU backend only, D28)."""
    for n in ("llm_bench.exe", "llm_bench"):
        if (BUILD / n).is_file():
            return BUILD / n
    pytest.skip(f"llm_bench is not built in {BUILD}")


def run_cpu_bench(*args, threads: int = 2):
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    return subprocess.run([str(bench_exe()), *map(str, args), "--backend", "cpu"], capture_output=True, text=True,
                          timeout=600, env=env)


def prompt_ids(T: int, vocab: int) -> list[int]:
    return [(7919 * t + 17) % vocab for t in range(T)]


# ---------------------------------------------------------------- the CPU backend (fast)

def test_cpu_backend_decode_and_prefill_records(tiny_bin, tmp_path, ops):
    out = tmp_path / "c.jsonl"
    r = run_cpu_bench("decode", "--model", tiny_bin, "--contexts", "4,16", "--steps", 3, "--reps", 2, "--warmup", 1,
                      "--out", out, threads=2)
    assert r.returncode == 0, r.stdout + r.stderr
    r = run_cpu_bench("prefill", "--model", tiny_bin, "--lengths", "1,5", "--reps", 2, "--out", out, threads=2)
    assert r.returncode == 0, r.stdout + r.stderr
    d4, d16, p1, p5 = records(out)
    for d, ctx in ((d4, 4), (d16, 16)):
        assert (d["mode"], d["backend"], d["context"], d["reps"], d["budget_hit"]) == ("decode", "cpu", ctx, 2, False)
        assert "gpu_ms" not in d and [len(w) for w in d["wall_ms"]] == [3, 3]
        assert all(t >= 0 for rep in d["wall_ms"] for t in rep)  # MinGW's clock can read 0 on this tiny model
        assert len(d["windows"]) == 2 and all(a <= b for a, b in d["windows"])
        assert d["windows"][0][1] <= d["windows"][1][0]
        # The threads the run used (D28): OMP_NUM_THREADS and the OpenMP runtime agree.
        assert d["host"]["omp_num_threads_env"] == "2" and d["host"]["omp_max_threads"] in (1, 2)
        assert d["host"]["logical_cpus"] >= 1
        # The ids are the greedy continuation of the prompt: the prefill's token, then each step's.
        # The first repetition decodes from the restored cache, so this also checks the restore.
        assert d["model"]["max_seq"] == 16 + 3
        with Model(ops, tiny_bin, max_seq=64) as m:
            want, _, _ = m.generate_greedy(prompt_ids(ctx, m.config.vocab_size), 4)
        assert d["tokens"] == want
    assert (p1["length"], p5["length"], p5["reps"], len(p5["windows"])) == (1, 5, 2, 2)
    assert "gpu_ms" not in p5 and len(p5["wall_ms"]) == 2


def test_cpu_backend_time_budget(tiny_bin, tmp_path):
    # A budget spent at once: every configuration is either cut (at least one repetition
    # kept, budget_hit set) or skipped, and the later ones are skipped.
    out = tmp_path / "b.jsonl"
    r = run_cpu_bench("decode", "--model", tiny_bin, "--contexts", "4,8,16,20", "--steps", 3, "--reps", 50,
                      "--budget-s", "0.000001", "--out", out)
    assert r.returncode == 0, r.stdout + r.stderr
    recs = records(out)
    assert [x["context"] for x in recs] == [4, 8, 16, 20]
    assert recs[-1].get("skipped") == "time budget"
    for x in recs:
        assert x.get("skipped") == "time budget" or (x["budget_hit"] and 1 <= x["reps"] < 50)


def test_cpu_backend_refuses_gpu_only_modes(tiny_bin, tmp_path):
    for mode in ("breakdown", "profile", "heat"):
        r = run_cpu_bench(mode, "--model", tiny_bin, "--out", tmp_path / "x.jsonl")
        assert r.returncode == 2 and "needs --backend gpu" in r.stderr


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.cuda
def test_llm_bench_modes_write_well_formed_records(tiny_bin, tmp_path):
    out = tmp_path / "b.jsonl"
    llm_bench("bandwidth", "--mib", 8, "--reps", 3, "--out", out)
    llm_bench("decode", "--model", tiny_bin, "--contexts", "4,16", "--steps", 3, "--reps", 2, "--warmup", 1,
              "--out", out)
    llm_bench("prefill", "--model", tiny_bin, "--lengths", "1,5", "--reps", 2, "--out", out)
    llm_bench("profile", "--model", tiny_bin, "--context", 4, "--out", out)
    bw, d4, d16, p1, p5, prof = records(out)
    assert bw["mode"] == "bandwidth" and bw["bytes"] == 8 << 20
    assert len(bw["read_ms"]) == len(bw["copy_ms"]) == 3 and min(bw["read_ms"] + bw["copy_ms"]) > 0
    for d, ctx in ((d4, 4), (d16, 16)):
        assert (d["mode"], d["context"], d["steps"], d["reps"]) == ("decode", ctx, 3, 2)
        assert [len(r) for r in d["gpu_ms"]] == [len(r) for r in d["wall_ms"]] == [3, 3]
        assert all(g > 0 for r in d["gpu_ms"] for g in r)
    # The tiny model (D27's per-token counts): dim 8, 2 layers, q_dim 8, kv_dim 4, hidden 16, vocab 10.
    per_layer = 8 * 8 + 2 * 4 * 8 + 8 * 8 + 3 * 16 * 8 + 2 * 8
    assert d4["model"]["weight_bytes"] == 4 * (2 * per_layer + 8 + 10 * 8 + 8)
    assert d4["model"]["kv_bytes_per_position"] == 4 * 2 * 2 * 4
    assert d4["model"]["file_data_bytes"] > 0 and d4["device_footprint_bytes"] > 0
    assert d4["device"]["peak_bandwidth_gbs"] > 0
    assert (p1["length"], p5["length"], len(p5["gpu_ms"])) == (1, 5, 2)
    assert prof == {**prof, "mode": "profile", "context": 4}
    assert d4["backend"] == "gpu" and len(d4["windows"]) == 2 and len(d4["tokens"]) == 3 + 1
    assert len(bw["windows"]) == 1 and bw["windows"][0][0] < bw["windows"][0][1]
    assert len(p5["windows"]) == 2


@pytest.mark.cuda
def test_llm_bench_heat_stops_at_its_limit(tiny_bin, tmp_path):
    out = tmp_path / "h.jsonl"
    llm_bench("heat", "--model", tiny_bin, "--seconds", 2, "--out", out)
    (rec,) = records(out)
    assert rec["mode"] == "heat" and rec["steps"] > 0
    (a, b), = rec["windows"]
    assert 1.9 <= b - a <= 10


@pytest.mark.cuda
def test_gpu_and_cpu_backends_give_the_same_ids(tiny_bin, tmp_path):
    # The same greedy continuation from both backends (tiny model, fp32; D26's top-1 rule).
    out = tmp_path / "g.jsonl"
    llm_bench("decode", "--model", tiny_bin, "--contexts", "4,16", "--steps", 3, "--reps", 1, "--warmup", 0,
              "--out", out)
    llm_bench("decode", "--backend", "cpu", "--model", tiny_bin, "--contexts", "4,16", "--steps", 3, "--reps", 1,
              "--warmup", 0, "--out", out)
    g4, g16, c4, c16 = records(out)
    assert g4["tokens"] == c4["tokens"] and g16["tokens"] == c16["tokens"]


@pytest.mark.cuda
def test_llm_bench_breakdown_ops_add_up_to_the_step(tiny_bin, tmp_path):
    out = tmp_path / "b.jsonl"
    llm_bench("breakdown", "--model", tiny_bin, "--contexts", "8", "--steps", 4, "--reps", 2, "--warmup", 1,
              "--out", out)
    (rec,) = records(out)
    n_layers = rec["model"]["n_layers"]
    assert len(rec["ops"]) == 2 and all(len(rep) == 4 for rep in rec["ops"])
    for rep_ops, rep_gpu in zip(rec["ops"], rec["gpu_ms"]):
        for ops, gpu in zip(rep_ops, rep_gpu):
            assert list(ops)[0] == "tokens_h2d" and list(ops)[-1] == "logits_d2h"
            assert ops["q"][1] == ops["down"][1] == n_layers and ops["lm_head"][1] == 1
            assert sum(c for _, c in ops.values()) == 2 + 16 * n_layers + 3
            total = sum(ms for ms, _ in ops.values())
            # The recorder's events lie inside the step's own pair, so the op times add up
            # to at most the step; the host's gaps outside them are small.
            assert 0.5 * gpu <= total <= gpu * 1.001 + 1e-3, (total, gpu)


@pytest.mark.cuda
def test_run_bench_end_to_end(tiny_bin, tmp_path):
    raw, summary = tmp_path / "raw", tmp_path / "summary"
    r = subprocess.run([sys.executable, str(REPO / "bench" / "run_bench.py"), "--build", str(gpu_bench_exe().parent),
                        "--model-bin", str(tiny_bin), "--raw-dir", str(raw), "--summary-dir", str(summary),
                        "--contexts", "4,16", "--breakdown-contexts", "4", "--lengths", "1,5", "--steps", "3",
                        "--breakdown-steps", "2", "--reps", "2", "--warmup", "1", "--mib", "8", "--bandwidth-reps", "2",
                        "--profile-context", "4"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    S = json.loads((summary / "summary.json").read_text())
    assert [d["context"] for d in S["decode"]] == [4, 16] and S["decode_again"]["context"] == 4
    assert [p["length"] for p in S["prefill"]] == [1, 5]
    assert S["breakdown"][0]["no_recorder_step_gpu_ms"] == S["decode"][0]["gpu_ms"]["median"]
    assert [c["call"] for c in S["clocks"]] == ["bandwidth", "decode", "prefill", "breakdown", "decode_again"]
    assert set(S["profilers"]) == {"nsys", "ncu"}  # each ran, failed or was not found: logged either way
    md = (summary / "summary.md").read_text(encoding="utf-8")
    assert "## Decode" in md and "Drift check" in md
    assert tiny_bin.is_file()  # a model passed in is never deleted
