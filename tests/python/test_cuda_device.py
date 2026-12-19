"""llm_device_info (src/cli/device_info.cpp) against nvidia-smi, an independent source
(DESIGN.md D21).

Devices are matched by PCI bus id, not index: CUDA numbers devices fastest first by
default, nvidia-smi in PCI order. Name and compute capability must be equal. Memory is
only bounded: nvidia-smi's memory.total is the board's full memory, while CUDA's total
excludes memory the driver reserves, so CUDA's must be positive and no larger. Both
values go into the report, with the memory clock from each source.

Without the CUDA build (LLM_CUDA unset, as on Windows and CPU runs) the test skips.
With LLM_CUDA=1, as run.sh sets it for GPU runs, a missing binary or nvidia-smi fails.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from helpers import write_report

REPO = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("LLM_BUILD_DIR", REPO / "build"))
CUDA_REQUESTED = os.environ.get("LLM_CUDA") == "1"


def unavailable(why: str):
    if CUDA_REQUESTED:
        pytest.fail(f"LLM_CUDA=1 but {why}")
    pytest.skip(f"{why} (CUDA build not requested: LLM_CUDA is not 1)")


def device_info_exe() -> Path:
    for name in ("llm_device_info.exe", "llm_device_info"):
        if (BUILD / name).is_file():
            return BUILD / name
    unavailable(f"llm_device_info is not built in {BUILD}")


PEAK_KEY = "peak dram bandwidth (computed as 2 x clock x bus width, not measured)"
LAUNCH_KEY = "launch check (100000 threads, blocks of 256)"


def parse_device_info(text: str) -> list[dict[str, str]]:
    """The "device N:" sections of llm_device_info's output, as key -> value. Each device
    line must hold exactly one ": " (device_info.cpp keeps keys and values free of it);
    anything else is an error here, not a missing key later."""
    devices: list[dict[str, str]] = []
    for line in text.splitlines():
        if re.fullmatch(r"device \d+:", line):
            devices.append({})
        elif line.startswith("  ") and devices:
            assert line.count(": ") == 1, f"device line must hold exactly one ': ': {line!r}"
            key, value = line.strip().split(": ")
            devices[-1][key] = value
    return devices


def bus_key(bus_id: str) -> tuple[int, int, int, int]:
    """'0000:00:04.0' (CUDA) and '00000000:00:04.0' (nvidia-smi) -> (0, 0, 4, 0)."""
    m = re.fullmatch(r"([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-9a-fA-F]+)", bus_id.strip())
    assert m, f"unexpected PCI bus id {bus_id!r}"
    return tuple(int(g, 16) for g in m.groups())


# Output of llm_device_info on a Kaggle T4 at 2408645 (2026-12-19), with the two lines this
# commit changed updated to the new format: the peak label (it held a second ": ", which
# broke the parser on that run) and shared memory in KiB.
T4_OUTPUT = """build: nvcc 13.0.88, CMAKE_CUDA_ARCHITECTURES 75
devices: 1
device 0:
  name: Tesla T4
  pci bus id: 0000:00:04.0
  compute capability: 7.5
  sm count: 40
  warp size: 32
  max threads per block: 1024
  total global memory: 15636037632 bytes (14911.7 MiB)
  cudaMemGetInfo free: 15526068224 bytes (14806.8 MiB)
  cudaMemGetInfo total: 15636037632 bytes (14911.7 MiB)
  l2 cache: 4194304 bytes (4.0 MiB)
  shared memory per block: 49152 bytes (48.0 KiB)
  shared memory per block (opt-in max): 65536 bytes (64.0 KiB)
  shared memory per sm: 65536 bytes (64.0 KiB)
  memory clock: 5001000 kHz
  memory bus width: 256 bits
  peak dram bandwidth (computed as 2 x clock x bus width, not measured): 320.1 GB/s
  cuda driver supports: 13.0
  cuda runtime: 13.0
  launch check (100000 threads, blocks of 256): passed
result: ok
"""


def test_parse_device_info_and_bus_key():
    # Machine-independent: the parser on real output, and the bus id normalisation.
    [d] = parse_device_info(T4_OUTPUT)
    assert len(d) == 19
    assert d["pci bus id"] == "0000:00:04.0"
    assert d[PEAK_KEY] == "320.1 GB/s"
    assert d[LAUNCH_KEY] == "passed"
    assert d["shared memory per block"] == "49152 bytes (48.0 KiB)"
    with pytest.raises(AssertionError, match="exactly one"):
        parse_device_info("device 0:\n  label (note: x): 1\n")
    assert bus_key("0000:00:04.0") == bus_key("00000000:00:04.0") == (0, 0, 4, 0)


def test_device_info_matches_nvidia_smi():
    exe = device_info_exe()
    smi = shutil.which("nvidia-smi")
    if smi is None:
        unavailable("nvidia-smi is not on PATH")

    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, f"llm_device_info failed:\n{r.stdout}\n{r.stderr}"
    assert "result: ok" in r.stdout
    devices = parse_device_info(r.stdout)
    assert devices, r.stdout

    q = subprocess.run([smi, "--query-gpu=pci.bus_id,name,compute_cap,memory.total,clocks.max.memory",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    assert q.returncode == 0, q.stderr
    smi_rows = {}
    for row in q.stdout.strip().splitlines():
        bus, name, cc, mem_mib, mem_clock_mhz = [c.strip() for c in row.split(",")]
        smi_rows[bus_key(bus)] = dict(name=name, cc=cc, mem_mib=float(mem_mib), mem_clock_mhz=mem_clock_mhz)
    # CUDA_VISIBLE_DEVICES can hide devices from CUDA; nvidia-smi always lists all.
    assert len(devices) <= len(smi_rows)

    rows = []
    for i, d in enumerate(devices):
        s = smi_rows.get(bus_key(d["pci bus id"]))
        assert s is not None, f"device {i} ({d['pci bus id']}) not listed by nvidia-smi: {q.stdout}"
        cuda_mib = int(d["total global memory"].split()[0]) / 2**20
        assert d["name"] == s["name"], (d["name"], s["name"])
        assert d["compute capability"] == s["cc"], (d["compute capability"], s["cc"])
        assert 0 < cuda_mib <= s["mem_mib"], (cuda_mib, s["mem_mib"])
        assert d[LAUNCH_KEY] == "passed"
        rows.append(f"device {i}  {d['name']}  bus {d['pci bus id']}  cc {d['compute capability']} (smi {s['cc']})  "
                    f"memory: CUDA {cuda_mib:.1f} MiB, nvidia-smi {s['mem_mib']:.0f} MiB  "
                    f"memory clock: CUDA {d['memory clock']}, nvidia-smi max {s['mem_clock_mhz']} MHz  "
                    f"peak (computed) {d[PEAK_KEY]}")
    write_report("cuda_device_vs_nvidia_smi", "llm_device_info vs nvidia-smi (D21)", rows)
