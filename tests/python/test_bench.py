"""The Phase 2 benchmark harness (DESIGN.md D27): bench/run_bench.py's statistics on synthetic
records (fast, no GPU), and llm_bench in every mode plus run_bench end to end on a tiny
checkpoint (cuda). The tests check that the harness measures what it says; they do not
check any speed.
"""

from __future__ import annotations

import datetime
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
import clocks  # noqa: E402
import llamacpp  # noqa: E402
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
    rec = {"context": 128, "steps": 1, "reps": 2, "gpu_ms": [[20.0], [22.0]], "wall_ms": [[25.0], [25.0]],
           "windows": [[0, 1], [1, 2]], "tokens": [1, 2]}
    r = rb.decode_row(rec, LLAMA_MODEL, 320.064, 250.0, "ours")
    b = 4_943_265_792 + 65_536 * 129
    assert r["compulsory_gb"] == pytest.approx(b / 1e9)
    assert r["achieved_gbs_gpu"] == pytest.approx(b / 21.0e-3 / 1e9)  # median of 20 and 22
    assert r["achieved_gbs_wall"] == pytest.approx(b / 25.0e-3 / 1e9)
    assert r["tokens_per_s"] == pytest.approx(40.0)
    assert r["pct_of_peak"] == pytest.approx(100 * r["achieved_gbs_gpu"] / 320.064)
    assert r["pct_of_read_ceiling"] == pytest.approx(100 * r["achieved_gbs_gpu"] / 250.0)
    # Without GPU time (llama.cpp, the CPU), the percentages use wall time.
    r = rb.decode_row({**rec, "gpu_ms": None}, LLAMA_MODEL, 320.064, None, "llamacpp")
    assert r["gpu_ms"] is None and r["pct_of_peak"] == pytest.approx(100 * r["achieved_gbs_wall"] / 320.064)
    assert r["pct_of_read_ceiling"] is None
    assert rb.decode_row({"context": 512, "skipped": "time budget"}, LLAMA_MODEL, None, None, "cpu") == {
        "system": "cpu", "context": 512, "skipped": "time budget"}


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


def test_first_difference():
    assert rb.first_difference([1, 2, 3], [1, 2, 3]) is None
    assert rb.first_difference([1, 2, 3], [1, 5, 3]) == 1
    assert rb.first_difference(None, [1]) is None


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


# ---------------------------------------------------------------- clocks (fast)

T0 = 1_798_000_000.0  # an epoch second; samples below are placed relative to it


def stamp(t: float) -> str:
    """nvidia-smi's local-time timestamp for epoch second t."""
    d = datetime.datetime.fromtimestamp(t)
    return d.strftime("%Y/%m/%d %H:%M:%S.") + f"{d.microsecond // 1000:03d}"


def smi_line(t, sm, util=100, gpu=0, power=68.0, throttle="0x0000000000000004"):
    return f"{gpu}, {stamp(t)}, {util}, {sm}, 5000, 70, {power}, {throttle}"


def samples(lines):
    return clocks.parse_csv("\n".join(lines))


def test_parse_csv_reads_index_and_local_timestamps():
    (s,) = samples([smi_line(T0 + 1.25, 1185, gpu=1)])
    assert s["gpu"] == 1 and s["t"] == pytest.approx(T0 + 1.25, abs=1e-3) and s["sm"] == 1185
    assert samples(["[Not Supported], x", "0, not a time, 1, 2, 3, 4, 5, 0x0"]) == []


def test_window_stats_use_busy_samples_of_gpu0_inside_padded_windows():
    lines = [smi_line(T0 + 0.05, 1590, util=0),          # idle: not busy
             smi_line(T0 + 0.5, 1200), smi_line(T0 + 1.08, 1170, power=70.0),  # inside (1.08: in the 0.1 s pad)
             smi_line(T0 + 0.6, 900, gpu=1),               # the other GPU
             smi_line(T0 + 3.0, 800)]                      # outside
    st = clocks.window_stats(samples(lines), [[T0 + 0.1, T0 + 1.0]])
    assert st["busy_samples"] == 2 and st["sm_median_mhz"] == 1185 and st["power_mean_w"] == pytest.approx(69.0)
    assert st["throttle_reasons"] == ["0x0000000000000004"]
    assert clocks.window_stats(samples(lines), [[T0 + 10, T0 + 11]]) == {"busy_samples": 0}


def test_flag_against_the_steady_state_not_dips():
    s = samples([smi_line(T0 + i * 0.2, 800 if i == 3 else 1185) for i in range(50)])  # one dip
    steady = clocks.steady_state_mhz(s, [[T0, T0 + 10]])
    assert steady == 1185
    row = clocks.window_stats(s, [[T0, T0 + 2]])
    assert not clocks.flagged(row, steady)  # the dip moves the median not at all
    boost = clocks.window_stats(samples([smi_line(T0 + i * 0.2, 1365) for i in range(10)]), [[T0, T0 + 2]])
    assert clocks.flagged(boost, steady)  # 1365 is 15% above 1185
    assert not clocks.flagged({"busy_samples": 0}, steady)


def test_joules_is_mean_power_times_time():
    assert clocks.joules({"busy_samples": 3, "power_mean_w": 68.0}, 0.022) == pytest.approx(1.496)
    assert clocks.joules({"busy_samples": 0}, 1.0) is None


def test_is_steady_compares_the_last_two_10s_windows():
    rising = samples([smi_line(T0 + i * 0.2, 1590 - 3 * i) for i in range(100)])  # still falling
    assert clocks.is_steady(rising)[0] is False
    flat = samples([smi_line(T0 + i * 0.2, 1185 if i % 2 else 1170) for i in range(100)])
    ok, last, prev = clocks.is_steady(flat)
    assert ok and abs(last - prev) <= 15
    assert clocks.is_steady(flat[:20])[0] is False  # not two full windows yet


# ---------------------------------------------------------------- the summary (fast)

def synthetic_session():
    """Records of every phase run_bench makes, and samples that put each row at a known clock."""
    win = lambda a: [[T0 + a, T0 + a + 1]]  # noqa: E731
    model, dev = {**LLAMA_MODEL, "file_data_bytes": 4_943_265_792}, {**DEVICE, "name": "Tesla T4"}
    common = {"model": model, "device": dev, "device_footprint_bytes": 5.4e9}
    bw = lambda a: {"bytes": 2**30, "reps": 2, "device": dev, "read_ms": [4.0, 4.0], "copy_ms": [9.0, 9.0],  # noqa: E731
                    "windows": win(a)}
    dec = lambda ctx, ms, a, toks: {"context": ctx, "steps": 2, "reps": 1, **common, "gpu_ms": [[ms, ms]],  # noqa: E731
                                    "wall_ms": [[ms + 0.5, ms + 0.5]], "windows": win(a), "tokens": toks}
    step = {"q": [1.0, 16], "down": [4.0, 16]}
    recs = [{**bw(0), "phase": "bandwidth_start"},
            {**dec(128, 21.9, 10, [5, 6, 7]), "phase": "ours_decode"},
            {"length": 16, "reps": 1, **common, "gpu_ms": [230.0], "wall_ms": [231.0], "windows": win(20),
             "phase": "ours_prefill"},
            {**dec(128, 22.2, 30, None), "ops": [[step, step]], "phase": "ours_breakdown"},
            {**dec(128, 22.0, 40, [5, 6, 7]), "phase": "ours_control"},
            {**bw(50), "phase": "bandwidth_end"},
            {"context": 128, "steps": 2, "reps": 1, "reps_requested": 5, "budget_hit": True, "model": model,
             "host": {"omp_max_threads": 4, "logical_cpus": 4, "omp_num_threads_env": "4"},
             "wall_ms": [[900.0, 910.0]], "windows": win(60), "tokens": [5, 6, 7], "phase": "cpu_decode"},
            {"context": 512, "skipped": "time budget", "phase": "cpu_decode"},
            {"length": 16, "skipped": "time budget", "phase": "cpu_prefill"}]
    lines = [smi_line(T0 + a + 0.5, 1365 if a == 10 else 1185) for a in (0, 10, 20, 30, 40, 50) for _ in range(3)]
    lines += [smi_line(T0 + 60.5, 300, util=0)]
    return recs, samples(lines)


def test_build_summary_clocks_flags_drift_and_cpu_rows():
    recs, smp = synthetic_session()
    S = rb.build_summary(recs, smp, {"commit": "c", "date": "d", "model": "m", "gpu": {},
                                     "conditions": {"env": {"CUDA_VISIBLE_DEVICES": "0"}, "preheats": {}}})
    assert S["conditions"]["steady_state_sm_mhz"] == 1185 and S["conditions"]["gpu1_busy_samples_during_gpu_rows"] == 0
    ours, control = S["decode"]
    assert (ours["system"], control["system"]) == ("ours", "ours-control")
    assert ours["flagged"] and not control["flagged"]  # ours ran at 1365 MHz: 15% from the steady state
    assert ours["j_per_token"] == pytest.approx(68.0 * 22.4e-3)
    assert S["drift"] == [{"context": 128, "first_gpu_ms": 21.9, "control_gpu_ms": 22.0,
                           "change_pct": pytest.approx(100 * (22.0 / 21.9 - 1))}]
    assert S["breakdown"][0]["no_recorder_step_gpu_ms"] == 21.9
    assert S["bandwidth"]["start"]["clock"]["busy_samples"] == 3
    cpu, skipped = S["cpu_decode"]
    assert cpu["budget_hit"] and cpu["reps"] == 1 and cpu["reps_requested"] == 5 and "clock" not in cpu
    assert skipped == {"system": "cpu", "context": 512, "skipped": "time budget"}
    assert S["meta"]["cpu_host"]["omp_max_threads"] == 4
    json.dumps(S)  # summary.json must serialize


def test_summary_md_renders_every_table():
    recs, smp = synthetic_session()
    S = rb.build_summary(recs, smp, {"commit": "c", "date": "d", "model": "m", "gpu": {"name": "Tesla T4"},
                                     "conditions": {"env": {}, "preheats": {"ours": {"status": "steady", "seconds": 95.0,
                                                    "sm_last_10s_mhz": 1185, "sm_prev_10s_mhz": 1180}}},
                                     "profilers": {"nsys": {"status": "ok"}, "ncu": {"status": "blocked"}}})
    md = rb.summary_md(S)
    for heading in ("Measurement conditions", "Bandwidth ceiling", "Decode on the GPU", "Time to first token",
                    "Our CPU engine", "Per-op breakdown", "Cross-checks"):
        assert f"## {heading}" in md, heading
    assert "**FLAGGED**" in md and "pre-heat before ours: steady after 95.0 s" in md
    assert "| decode L = 512 | skipped: time budget |" in md and "1 of 5 (time budget)" in md
    assert "L = 128: 21.90 → 22.00 (+0.46%)" in md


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


def test_plots_from_a_summary(tmp_path):
    import plot
    recs, smp = synthetic_session()
    hf = {"mode": "decode", "system": "hf", "context": 128, "steps": 2, "reps": 1, "gpu_ms": [[30.0, 30.0]],
          "wall_ms": [[31.0, 31.0]], "windows": [[T0 + 40.2, T0 + 40.8]], "tokens": [5, 9, 7],
          "phase": "baseline_decode"}
    S = rb.build_summary(recs + [hf], smp, {"commit": "c" * 40, "date": "d", "model": "m", "gpu": {},
                                            "conditions": {"env": {}, "preheats": {}}})
    (tmp_path / "summary.json").write_text(json.dumps(S))
    made = plot.plot_all(tmp_path / "summary.json")
    assert [p.name for p in made] == ["decode_tokens_per_s.png", "decode_bandwidth.png", "ttft.png", "breakdown.png"]
    assert all(p.stat().st_size > 10_000 for p in made)


# ---------------------------------------------------------------- llama.cpp (fast)

def llama_bench_json(tests: list[dict]) -> str:
    """Output in llama-bench's json_printer format (tag b13665): an array, 4-space fields."""
    blocks = []
    for t in tests:
        fields = "".join(f'    "{k}": {json.dumps(v)},\n' for k, v in t.items() if k != "samples_ns")
        ts = [t["n_gen"] or t["n_prompt"]] * len(t["samples_ns"])
        blocks.append("  {\n" + fields + f'    "samples_ns": [ {", ".join(map(str, t["samples_ns"]))} ],\n'
                      f'    "samples_ts": [ {", ".join(map(str, ts))} ]\n  }}')
    return "[\n" + ",\n".join(blocks) + "\n]\n"


def lb_test(n_prompt=0, n_gen=0, n_depth=0, samples=(1, 2), fa="false"):
    return {"build_commit": "868803e", "build_number": 13665, "gpu_info": "Tesla T4", "backends": "CUDA",
            "type_k": "f32", "type_v": "f32", "n_gpu_layers": 99, "split_mode": "none", "flash_attn": fa,
            "n_batch": 2048, "n_ubatch": 512, "n_prompt": n_prompt, "n_gen": n_gen, "n_depth": n_depth,
            "avg_ns": 1, "samples_ns": list(samples)}


def test_llamacpp_parse_and_records():
    tests = llamacpp.parse_json("warmup noise\n" + llama_bench_json([lb_test(n_gen=32, n_depth=128,
                                                                               samples=(704_000_000, 640_000_000))]))
    rec = llamacpp.to_record(tests[0], [T0, T0 + 5], "llamacpp")
    assert (rec["mode"], rec["context"], rec["steps"], rec["reps"]) == ("decode", 128, 32, 2)
    assert rec["wall_ms"] == [[22.0], [20.0]] and rec["windows"] == [[T0, T0 + 5]]
    assert rec["llamacpp"]["type_k"] == "f32" and "gpu_ms" not in rec
    p = llamacpp.to_record(lb_test(n_prompt=16, samples=(230_000_000,)), [T0, T0 + 1], "llamacpp")
    assert (p["mode"], p["length"], p["wall_ms"]) == ("prefill", 16, [230.0])
    cmd = llamacpp.bench_cmd("lb", "m.gguf", n_gen=32, depth=512, fa=1)
    for flag, v in (("-ngl", "99"), ("-sm", "none"), ("-mg", "0"), ("-ctk", "f32"), ("-ctv", "f32"), ("-fa", "1"),
                    ("-d", "512"), ("-n", "32"), ("-p", "0"), ("-o", "json")):
        assert cmd[cmd.index(flag) + 1] == v, flag


def fake_llama_bench(fa_ok: bool):
    def run(cmd, **kw):
        a = dict(zip(cmd[1::2], cmd[2::2]))
        if a["-fa"] == "1" and not fa_ok:
            return subprocess.CompletedProcess(cmd, 1, "", "llama_context: flash_attn requires f16 K/V\nerror: failed")
        t = lb_test(n_prompt=int(a["-p"]), n_gen=int(a["-n"]), n_depth=int(a["-d"]), samples=(64_000_000,) * 5,
                    fa="true" if a["-fa"] == "1" else "false")
        return subprocess.CompletedProcess(cmd, 0, llama_bench_json([t]), "flash_attn = " + a["-fa"])
    return run


@pytest.mark.parametrize("fa_ok", [False, True])
def test_llamacpp_run_rows(tmp_path, monkeypatch, fa_ok):
    monkeypatch.setattr(llamacpp.subprocess, "run", fake_llama_bench(fa_ok))
    out = tmp_path / "l.jsonl"
    llamacpp.run_rows("lb", "m.gguf", [128, 512], [16], 32, 5, tmp_path, lambda *p: None, out)
    env, *rows = records(out)
    assert env["mode"] == "llamacpp_env" and env["tag"] == llamacpp.PIN_TAG
    assert [(r["system"], r["mode"], r.get("context", r.get("length"))) for r in rows] == \
        [("llamacpp", "prefill", 16), ("llamacpp", "decode", 128), ("llamacpp", "decode", 512)] + \
        ([("llamacpp-fa", "decode", 128), ("llamacpp-fa", "decode", 512)] if fa_ok else [])
    if fa_ok:
        assert env["flash_attention_row"] == "ok"
    else:
        assert env["flash_attention_row"].startswith("not supported with an f32 KV cache (exit 1: error: failed")
        assert "llama_context: flash_attn requires f16 K/V" in env["flash_attention_log"]
    assert (tmp_path / "llamacpp_gen_d128.log").is_file()


@pytest.fixture(scope="module")
def tiny_hf(tmp_path_factory):
    """The tiny checkpoint as HF files, and its model.bin, from the same random weights."""
    d = tmp_path_factory.mktemp("bench_tiny_hf")
    snap = make_checkpoint(d / "hf")
    # One shard and no index: from_pretrained looks for model.safetensors (convert reads any name).
    (snap / "model-00000-of-00001.safetensors").rename(snap / "model.safetensors")
    convert.convert(snap, d / "model.bin", log=None)
    return snap, d / "model.bin"


def test_hf_bench_records_on_the_cpu(tiny_hf, tmp_path, ops):
    # The whole hf_bench path except CUDA events, with the main venv's CPU torch (D28).
    snap, model_bin = tiny_hf
    out = tmp_path / "hf.jsonl"
    r = subprocess.run([sys.executable, str(REPO / "bench" / "hf_bench.py"), "--device", "cpu", "--snapshot", str(snap),
                        "--out", str(out), "--contexts", "4,16", "--lengths", "1,5", "--steps", "3", "--reps", "2",
                        "--warmup", "1", "--env-label", "test"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    env, d4, d16, p1, p5 = records(out)
    assert (env["mode"], env["system"], env["env_label"], env["preheat"]) == ("hf_env", "hf", "test", None)
    assert env["allow_tf32_matmul"] is False and env["transformers"]
    for d, ctx in ((d4, 4), (d16, 16)):
        assert (d["mode"], d["system"], d["context"], d["reps"]) == ("decode", "hf", ctx, 2)
        assert "gpu_ms" not in d and [len(w) for w in d["wall_ms"]] == [3, 3] and len(d["windows"]) == 2
        # HF's greedy ids equal our CPU engine's on the same weights and prompt.
        with Model(ops, model_bin, max_seq=64) as m:
            want, _, _ = m.generate_greedy(prompt_ids(ctx, m.config.vocab_size), 4)
        assert d["tokens"] == want
    assert (p1["length"], p5["length"], len(p5["wall_ms"]), len(p5["windows"])) == (1, 5, 2, 2)


def test_summary_with_an_hf_baseline():
    recs, smp = synthetic_session()
    hf = {"mode": "decode", "system": "hf", "context": 128, "steps": 2, "reps": 1, "gpu_ms": [[30.0, 30.0]],
          "wall_ms": [[31.0, 31.0]], "windows": [[T0 + 40.2, T0 + 40.8]], "tokens": [5, 9, 7],
          "phase": "baseline_decode"}
    env = {"mode": "hf_env", "system": "hf", "torch": "2.15.0+cu132", "env_label": "cu132 venv",
           "preheat": {"status": "steady", "seconds": 91.0}, "phase": "hf_env"}
    S = rb.build_summary(recs + [hf, env], smp, {"commit": "c", "date": "d", "model": "m", "gpu": {},
                                                 "baselines": {"hf": "ok"}, "conditions": {"env": {}, "preheats": {}}})
    row = next(r for r in S["decode"] if r["system"] == "hf")
    assert row["achieved_gbs_gpu"] == pytest.approx(rb.compulsory_bytes(LLAMA_MODEL, 128, 2) / 30.0e-3 / 1e9)
    assert S["ids"] == [{"system": "hf", "context": 128, "n": 3, "first_difference": 1}]
    assert S["baselines"]["env"]["hf"]["torch"] == "2.15.0+cu132"
    assert S["conditions"]["preheats"]["HF transformers (sdpa, DynamicCache)"]["seconds"] == 91.0
    md = rb.summary_md(S)
    assert "## Baselines" in md and "HF transformers (sdpa, DynamicCache): ok" in md
    assert "first difference at id 1 of 3" in md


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
                        "--breakdown-steps", "2", "--reps", "2", "--warmup", "1", "--mib", "8", "--bandwidth-reps", "20",
                        "--profile-context", "4", "--preheat-min-s", "4", "--preheat-max-s", "8",
                        "--cpu-contexts", "4", "--cpu-lengths", "3"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    S = json.loads((summary / "summary.json").read_text())
    assert [(d["system"], d["context"]) for d in S["decode"]] == [("ours", 4), ("ours", 16), ("ours-control", 4),
                                                                  ("ours-control", 16)]
    assert [p["length"] for p in S["prefill"]] == [1, 5] and set(S["bandwidth"]) == {"start", "end"}
    assert S["breakdown"][0]["no_recorder_step_gpu_ms"] == S["decode"][0]["gpu_ms"]["median"]
    assert [d["context"] for d in S["drift"]] == [4, 16]
    assert set(S["conditions"]["preheats"]) == {"ours", "the control"}
    assert S["conditions"]["env"] == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0"} or \
        S["conditions"]["env"]["CUDA_VISIBLE_DEVICES"] is not None
    assert [c["context"] for c in S["cpu_decode"]] == [4] and [c["length"] for c in S["cpu_prefill"]] == [3]
    assert S["meta"]["cpu_host"]["omp_max_threads"] >= 1
    assert set(S["profilers"]) == {"nsys", "ncu"}  # each ran, failed or was not found: logged either way
    assert (raw / "smi.csv").is_file() and (raw / "records.jsonl").is_file()
    md = (summary / "summary.md").read_text(encoding="utf-8")
    assert "## Decode on the GPU" in md and "Control at the end" in md
    assert tiny_bin.is_file()  # a model passed in is never deleted
