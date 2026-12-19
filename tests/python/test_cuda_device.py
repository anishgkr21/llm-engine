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


def parse_device_info(text: str) -> list[dict[str, str]]:
    """The "device N:" sections of llm_device_info's output, as key -> value."""
    devices: list[dict[str, str]] = []
    for line in text.splitlines():
        if re.fullmatch(r"device \d+:", line):
            devices.append({})
        elif line.startswith("  ") and devices and ": " in line:
            key, value = line.strip().split(": ", 1)
            devices[-1][key] = value
    return devices


def bus_key(bus_id: str) -> tuple[int, int, int, int]:
    """'0000:00:04.0' (CUDA) and '00000000:00:04.0' (nvidia-smi) -> (0, 0, 4, 0)."""
    m = re.fullmatch(r"([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-9a-fA-F]+)", bus_id.strip())
    assert m, f"unexpected PCI bus id {bus_id!r}"
    return tuple(int(g, 16) for g in m.groups())


def test_parse_device_info_and_bus_key():
    # Machine-independent: the parser and the bus id normalisation.
    text = "build: nvcc 12.4\ndevices: 1\ndevice 0:\n  name: Tesla T4\n  pci bus id: 0000:00:04.0\nresult: ok\n"
    assert parse_device_info(text) == [{"name": "Tesla T4", "pci bus id": "0000:00:04.0"}]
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
        assert d["launch check (100000 threads, blocks of 256)"] == "passed"
        rows.append(f"device {i}  {d['name']}  bus {d['pci bus id']}  cc {d['compute capability']} (smi {s['cc']})  "
                    f"memory: CUDA {cuda_mib:.1f} MiB, nvidia-smi {s['mem_mib']:.0f} MiB  "
                    f"memory clock: CUDA {d['memory clock']}, nvidia-smi max {s['mem_clock_mhz']} MHz  "
                    f"peak (computed) {d['peak dram bandwidth (computed: 2 x clock x bus width; not measured)']}")
    write_report("cuda_device_vs_nvidia_smi", "llm_device_info vs nvidia-smi (D21)", rows)
