"""Record the machine a run happens on (DESIGN.md D20).

Writes a plain-text report: commit, OS, CPU, RAM, free disk, compiler and build tools,
CUDA toolkit and GPU (if any), and the Python packages the tests depend on. Every
value is read from the machine at run time; a tool that is missing is reported as
"not found", never guessed. Standard library only, so it runs before any setup.

    python tools/kaggle/env_report.py [--out build/reports/environment.txt]
"""

from __future__ import annotations

import argparse
import ctypes
import datetime
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGES = ["numpy", "torch", "transformers", "scipy", "huggingface_hub", "safetensors", "pytest",
            "cmake", "ninja"]


def run(cmd: list[str]) -> str | None:
    """Output of cmd (stdout, else stderr), stripped; None if it cannot run."""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (r.stdout.strip() or r.stderr.strip()) if r.returncode == 0 else None


def first_line(s: str | None) -> str:
    return s.splitlines()[0] if s else "not found"


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def ram_gib() -> tuple[float | None, float | None]:
    """(total, available) in GiB."""
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            info[key] = int(value.split()[0]) * 1024  # kB
        return info["MemTotal"] / 2**30, info["MemAvailable"] / 2**30
    except (OSError, KeyError, ValueError):
        pass
    if sys.platform == "win32":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                        ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                        ("avail_ext", ctypes.c_ulonglong)]
        m = MemoryStatus()
        m.length = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return m.total_phys / 2**30, m.avail_phys / 2**30
    return None, None


def disk_lines() -> list[str]:
    paths = {"repo": REPO, "temp": Path(tempfile.gettempdir())}
    for name, env in [("HF_HOME", "HF_HOME"), ("LLM_WORK", "LLM_WORK")]:
        if os.environ.get(env):
            paths[name] = Path(os.environ[env])
    if Path("/kaggle/working").is_dir():
        paths["/kaggle/working"] = Path("/kaggle/working")
    out = []
    for name, p in paths.items():
        q = p
        while not q.exists() and q != q.parent:  # nearest existing parent
            q = q.parent
        try:
            u = shutil.disk_usage(q)
            out.append(f"disk free ({name}, {p}): {u.free / 2**30:.1f} GiB of {u.total / 2**30:.1f} GiB")
        except OSError:
            out.append(f"disk free ({name}, {p}): unknown")
    return out


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def report() -> list[str]:
    commit = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]) or "unknown"
    dirty = run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"])
    total, avail = ram_gib()
    cxx = os.environ.get("CXX", "g++")
    nvcc = run(["nvcc", "--version"])
    gpus = run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader"])
    lines = [
        f"time (UTC): {datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}",
        f"commit: {commit}{' (uncommitted changes to tracked files)' if dirty else ''}",
        f"os: {platform.platform()}",
        f"kaggle: {os.environ.get('KAGGLE_KERNEL_RUN_TYPE', 'no (KAGGLE_KERNEL_RUN_TYPE not set)')}",
        f"cpu: {cpu_model()}; logical cpus: {os.cpu_count()}",
        f"OMP_NUM_THREADS: {os.environ.get('OMP_NUM_THREADS', 'not set')}",
        f"ram: {total:.1f} GiB total, {avail:.1f} GiB available" if total else "ram: unknown",
        *disk_lines(),
        f"c++ compiler ({cxx}): {first_line(run([cxx, '--version']))}",
        f"cmake: {first_line(run(['cmake', '--version']))}",
        f"ninja: {first_line(run(['ninja', '--version']))}",
        f"nvcc: {nvcc.splitlines()[-1] if nvcc else 'not found'}",
        f"nvcc path: {shutil.which('nvcc') or 'not found'}",
        f"CUDACXX: {os.environ.get('CUDACXX', 'not set')}",
        f"nvidia-smi driver/CUDA: {first_line(run(['nvidia-smi', '--version']))}",
    ]
    if gpus:
        lines += [f"gpu: {g.strip()}  (index, name, driver, memory, compute capability)" for g in gpus.splitlines()]
    else:
        lines.append("gpu: none found (nvidia-smi missing or failed)")
    lines.append(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
    lines.append(f"python: {platform.python_version()} ({sys.executable})")
    lines += [f"package {p}: {package_version(p)}" for p in PACKAGES]
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "build" / "reports" / "environment.txt")
    args = ap.parse_args(argv)
    text = "\n".join(report()) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
