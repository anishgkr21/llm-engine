"""The Linux / Kaggle run tooling in tools/kaggle (DESIGN.md D20). The scripts' real test
is a run on Kaggle; these only catch breakage that shows up on any machine."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "kaggle"
KEYS = ["time (UTC)", "commit", "os", "kaggle", "cpu", "ram", "disk free (repo", "c++ compiler",
        "cmake", "ninja", "nvcc", "gpu", "python", "package torch", "package transformers"]


def test_env_report_records_every_field(tmp_path):
    out = tmp_path / "environment.txt"
    r = subprocess.run([sys.executable, str(TOOLS / "env_report.py"), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = out.read_text(encoding="utf-8").splitlines()
    for key in KEYS:
        assert any(line.startswith(key) for line in lines), key
    head = subprocess.run(["git", "-C", str(TOOLS), "rev-parse", "HEAD"], capture_output=True, text=True)
    commit = next(line for line in lines if line.startswith("commit:"))
    assert head.stdout.strip() in commit


def test_run_script_parses():
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    r = subprocess.run([bash, "-n", str(TOOLS / "run.sh")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
