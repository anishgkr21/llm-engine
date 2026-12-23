"""GPU clocks for the benchmarks (DESIGN.md D28): one nvidia-smi sampler for the whole
session, the pre-heat to a steady SM clock, and the clocks, power and energy of each row,
from the samples inside that row's timed windows. Standard library only, so the HF venv
(bench/hf_bench.py) can import it as well as run_bench.py.

Definitions (D28):
- a sample is busy when GPU utilization >= 50%;
- a row's clock is the median SM clock of the busy samples of GPU 0 inside its windows,
  each window widened by PAD_S on both sides so a short window still catches a sample;
- the session's steady-state clock is the median over every busy sample in every row's
  windows; a row is flagged when its clock is more than FLAG_FRACTION away from it;
- energy per token = mean power of the row's busy samples x median wall seconds per token.
"""

from __future__ import annotations

import csv
import datetime
import io
import shutil
import statistics
import subprocess
import time
from pathlib import Path

FIELDS = ("index,timestamp,utilization.gpu,clocks.sm,clocks.mem,temperature.gpu,power.draw,"
          "clocks_throttle_reasons.active")
BUSY_UTIL = 50.0
PAD_S = 0.1
FLAG_FRACTION = 0.10
STEADY_WINDOW_S = 10.0
STEADY_TOL_MHZ = 15.0  # one T4 clock step
MIN_WINDOW_SAMPLES = 10


def _f(x: str):
    try:
        return float(x)
    except ValueError:
        return None


def parse_time(ts: str) -> float | None:
    """nvidia-smi's timestamp ("2026/12/22 18:48:34.364", local time) as epoch seconds."""
    try:
        return datetime.datetime.strptime(ts.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
    except ValueError:
        return None


def parse_csv(text: str) -> list[dict]:
    out = []
    for row in csv.reader(io.StringIO(text)):
        if len(row) < 8:
            continue
        row = [c.strip() for c in row]
        t = parse_time(row[1])
        gpu = _f(row[0])
        if t is None or gpu is None:
            continue
        out.append({"gpu": int(gpu), "t": t, "util": _f(row[2]), "sm": _f(row[3]), "mem": _f(row[4]),
                    "temp": _f(row[5]), "power": _f(row[6]), "throttle": row[7]})
    return out


def busy(samples: list[dict], gpu: int = 0) -> list[dict]:
    return [s for s in samples if s["gpu"] == gpu and s["util"] is not None and s["util"] >= BUSY_UTIL
            and s["sm"] is not None]


def is_zero_mask(x: str) -> bool:
    try:
        return int(x, 16) == 0
    except ValueError:
        return False


def in_windows(samples: list[dict], windows, pad: float = PAD_S) -> list[dict]:
    return [s for s in samples if any(a - pad <= s["t"] <= b + pad for a, b in windows)]


def window_stats(samples: list[dict], windows, gpu: int = 0) -> dict:
    """Clock, power and temperature of GPU `gpu`'s busy samples inside the windows."""
    b = in_windows(busy(samples, gpu), windows)
    if not b:
        return {"busy_samples": 0}
    power = [s["power"] for s in b if s["power"] is not None]
    return {"busy_samples": len(b), "sm_median_mhz": statistics.median(s["sm"] for s in b),
            "sm_min_mhz": min(s["sm"] for s in b), "sm_max_mhz": max(s["sm"] for s in b),
            "mem_median_mhz": statistics.median([s["mem"] for s in b if s["mem"] is not None] or [0.0]),
            "power_mean_w": statistics.fmean(power) if power else None,
            "power_median_w": statistics.median(power) if power else None,
            "temp_max_c": max((s["temp"] for s in b if s["temp"] is not None), default=None),
            "throttle_reasons": sorted({s["throttle"] for s in b if s["throttle"] and not is_zero_mask(s["throttle"])})}


def steady_state_mhz(samples: list[dict], all_windows, gpu: int = 0) -> float | None:
    b = in_windows(busy(samples, gpu), all_windows)
    return statistics.median(s["sm"] for s in b) if b else None


def flagged(row_clock: dict, steady_mhz: float | None) -> bool:
    if not steady_mhz or not row_clock.get("busy_samples"):
        return False
    return abs(row_clock["sm_median_mhz"] - steady_mhz) > FLAG_FRACTION * steady_mhz


def joules(row_clock: dict, wall_s: float) -> float | None:
    """Energy estimate for wall_s seconds of the row's work: mean busy power x time."""
    p = row_clock.get("power_mean_w")
    return p * wall_s if p is not None else None


def is_steady(samples: list[dict], gpu: int = 0) -> tuple[bool, float | None, float | None]:
    """Median SM clock of the last STEADY_WINDOW_S of busy samples against the window
    before it, both with at least MIN_WINDOW_SAMPLES: (steady, last, previous)."""
    b = busy(samples, gpu)
    if not b:
        return False, None, None
    end = b[-1]["t"]
    last = [s["sm"] for s in b if end - STEADY_WINDOW_S < s["t"] <= end]
    prev = [s["sm"] for s in b if end - 2 * STEADY_WINDOW_S < s["t"] <= end - STEADY_WINDOW_S]
    if len(last) < MIN_WINDOW_SAMPLES or len(prev) < MIN_WINDOW_SAMPLES:
        return False, None, None
    a, p = statistics.median(last), statistics.median(prev)
    return abs(a - p) <= STEADY_TOL_MHZ, a, p


class Sampler:
    """nvidia-smi every 200 ms, all GPUs, for the whole session, into one CSV file."""

    def __init__(self, path: Path):
        self.path, self.proc, self.out = Path(path), None, None
        self.smi = shutil.which("nvidia-smi")

    def start(self) -> "Sampler":
        if self.smi:
            self.out = open(self.path, "w")
            self.proc = subprocess.Popen([self.smi, f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits",
                                          "-lms", "200"], stdout=self.out, stderr=subprocess.DEVNULL)
        return self

    def stop(self) -> None:
        if self.proc:
            self.proc.terminate()
            self.proc.wait()
            self.out.close()
            self.proc, self.out = None, None

    @property
    def active(self) -> bool:
        return self.proc is not None

    def samples(self) -> list[dict]:
        if self.out:
            self.out.flush()
        return parse_csv(self.path.read_text()) if self.path.is_file() else []


def read_samples(path: Path) -> list[dict]:
    return parse_csv(Path(path).read_text()) if Path(path).is_file() else []


def preheat(cmd: list[str], smi_csv: Path, min_s: float = 90.0, max_s: float = 300.0, log=print) -> dict:
    """Run the heat command until the SM clock is steady (at least min_s; at most max_s),
    reading the session sampler's CSV. Without samples (no nvidia-smi) it does nothing."""
    if not Path(smi_csv).is_file():
        log("pre-heat: no clock samples (nvidia-smi not running); skipped")
        return {"status": "skipped: no clock samples"}
    log(f"pre-heat: $ {' '.join(map(str, cmd))}")
    t0 = time.monotonic()
    proc = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    steady, last, prev = False, None, None
    try:
        while True:
            time.sleep(2.0)
            elapsed = time.monotonic() - t0
            samples = [s for s in read_samples(smi_csv) if s["t"] >= time.time() - elapsed]
            steady, last, prev = is_steady(samples)
            if proc.poll() is not None:
                break
            if (steady and elapsed >= min_s) or elapsed >= max_s:
                break
    finally:
        if proc.poll() is None:
            proc.terminate()
        err = proc.communicate(timeout=60)[1]
    elapsed = round(time.monotonic() - t0, 1)
    if proc.returncode not in (0, -15, 143, None) and not (steady and elapsed >= min_s):
        log(f"pre-heat: heat command failed (exit {proc.returncode}): {err[-1000:]}")
    status = "steady" if steady and elapsed >= min_s else ("cap reached, not steady" if elapsed >= max_s else
                                                           "heat command ended before steady")
    info = {"status": status, "seconds": elapsed, "sm_last_10s_mhz": last, "sm_prev_10s_mhz": prev}
    log(f"pre-heat: {status} after {elapsed} s (SM median last 10 s {last}, previous 10 s {prev})")
    return info
