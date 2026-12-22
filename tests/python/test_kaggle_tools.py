"""The Linux / Kaggle run tooling in tools/kaggle (DESIGN.md D20). The scripts' real test
is a run on Kaggle; these only catch breakage that shows up on any machine."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools" / "kaggle"
KEYS = ["time (UTC)", "commit", "os", "kaggle", "cpu", "ram", "disk free (repo", "c++ compiler",
        "cmake", "ninja", "nvcc", "CUDACXX", "gpu", "python", "package torch", "package transformers"]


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


def run_script(tmp_path, **env):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    full_env = {**os.environ, "LLM_WORK": (tmp_path / "work").as_posix(),
                "LLM_OUT": (tmp_path / "out").as_posix(), **env}
    return subprocess.run([bash, str(TOOLS / "run.sh"), "fast"], capture_output=True, text=True,
                          env=full_env, timeout=120)


def test_run_script_rejects_bad_llm_cuda(tmp_path):
    # Only 0 and 1: a value like "ON" or "true" must not quietly mean a CPU-only run (D21).
    r = run_script(tmp_path, LLM_CUDA="ON")
    assert r.returncode == 2, r.stdout + r.stderr
    assert "LLM_CUDA must be 0 or 1" in r.stderr


def test_run_script_cuda_without_nvcc_fails_before_setup(tmp_path):
    # LLM_CUDA=1 with an nvcc that does not exist stops before any venv is created.
    r = run_script(tmp_path, LLM_CUDA="1", CUDACXX=(tmp_path / "no-such-nvcc").as_posix())
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert "is not an executable file" in out
    assert not (tmp_path / "work" / "venv").exists()


def test_run_script_bench_mode_needs_cuda(tmp_path):
    # bench measures the GPU engine (D27): without LLM_CUDA=1 it stops before any setup.
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("no bash on PATH")
    env = {**os.environ, "LLM_WORK": (tmp_path / "work").as_posix(), "LLM_OUT": (tmp_path / "out").as_posix(),
           "LLM_CUDA": "0"}
    r = subprocess.run([bash, str(TOOLS / "run.sh"), "bench"], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "set LLM_CUDA=1" in r.stderr
    assert not (tmp_path / "work" / "venv").exists()
