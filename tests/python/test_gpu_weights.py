"""GPU weight upload (src/model/gpu_weights.h, DESIGN.md D22), through the test helper
build/gpu_weights_check (tests/gpu_weights_check.cpp).

The helper uploads a model.bin, then checks the device copy without running any kernel
of ours: base alignment, every tensor pointer's offset, and a byte-for-byte readback.
It also runs the embedding kernel on the uploaded table (D22's 11b) and requires the
CPU lookup's exact bits, for ids at both ends of the vocabulary and in the middle.
--corrupt-byte flips one device byte after the upload, to show the readback check can
fail and names the exact byte.

Synthetic checkpoints run in the fast suite; the real models are slow (and selected on
GPU runs by the cuda marker). Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

import convert
import llmbin
from cops import cuda_exe
from helpers import LLAMA3_SCALING, REAL_MODELS, make_checkpoint, write_report

pytestmark = pytest.mark.cuda

# Flags for compute-sanitizer (D22). CUDA API errors are left out: CUDA_CHECK already
# turns them into exceptions, and some tests cause them on purpose.
SANITIZER_ARGS = ["--tool", "memcheck", "--leak-check", "full", "--report-api-errors", "no",
                  "--error-exitcode", "1"]


def run_check(model: Path, *args: str, prefix: list[str] | None = None) -> subprocess.CompletedProcess:
    cmd = [*(prefix or []), str(cuda_exe("gpu_weights_check")), str(model), *args]
    return subprocess.run(cmd, capture_output=True, text=True)


def data_size(model: Path) -> int:
    """Independent of the C++ loader: file size minus the header's data_offset."""
    return model.stat().st_size - llmbin.read(model).data_offset


def assert_ok(r: subprocess.CompletedProcess, model: Path):
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert "result: ok" in r.stdout, out
    size = data_size(model)
    assert f"data bytes: {size}\n" in r.stdout
    assert "device base aligned to 256 bytes: yes" in r.stdout
    assert re.search(r"^pointer offsets: ok \(\d+ pointers\)$", r.stdout, re.M), out
    assert f"readback: identical ({size} bytes)" in r.stdout
    assert re.search(r"^embed check: 7 tokens x \d+ floats, bit-identical to the CPU lookup$", r.stdout, re.M), out


@pytest.fixture(scope="module")
def tiny_models(tmp_path_factory):
    """Synthetic model.bin files: untied/unscaled and tied/Llama 3-scaled."""
    out = {}
    for name, kw in {"untied": dict(tie_word_embeddings=False, rope_scaling=None),
                     "tied": dict(tie_word_embeddings=True, rope_scaling=LLAMA3_SCALING)}.items():
        d = tmp_path_factory.mktemp(f"tiny_{name}")
        out[name] = d / "model.bin"
        convert.convert(make_checkpoint(d / "hf", **kw), out[name], log=None)
    return out


@pytest.mark.parametrize("name", ["untied", "tied"])
def test_upload_synthetic(tiny_models, name):
    assert_ok(run_check(tiny_models[name]), tiny_models[name])


def test_readback_finds_a_corrupted_byte(tiny_models):
    model = tiny_models["untied"]
    size = data_size(model)
    for pos in (0, size // 2 + 3, size - 1):  # first, middle, last byte of the data section
        r = run_check(model, "--corrupt-byte", str(pos))
        out = r.stdout + r.stderr
        assert r.returncode == 1, out
        assert "result: FAILED" in r.stdout, out
        assert re.search(rf"^readback: 1 byte\(s\) differ, first at byte {pos} ", r.stdout, re.M), out
        # The host and device values it reports are a byte and its complement.
        m = re.search(r"\(host 0x([0-9a-f]{2}), device 0x([0-9a-f]{2})\)", r.stdout)
        assert m and int(m[1], 16) ^ int(m[2], 16) == 0xFF, out


def test_corrupt_byte_past_the_end_is_rejected(tiny_models):
    model = tiny_models["untied"]
    r = run_check(model, "--corrupt-byte", str(data_size(model)))
    assert r.returncode == 2, r.stdout + r.stderr


def test_upload_under_compute_sanitizer(tiny_models):
    sanitizer = os.environ.get("LLM_SANITIZER")
    if not sanitizer:
        pytest.skip("LLM_SANITIZER not set (run.sh sets it when it finds compute-sanitizer)")
    model = tiny_models["tied"]
    r = run_check(model, prefix=[sanitizer, *SANITIZER_ARGS])
    assert_ok(r, model)
    assert "ERROR SUMMARY: 0 errors" in r.stdout + r.stderr, r.stdout + r.stderr


@pytest.mark.parametrize("repo", list(REAL_MODELS))
def test_upload_real_model(converted_model, repo):
    _, model = converted_model(repo)
    r = run_check(model)
    assert_ok(r, model)
    assert re.search(r"^upload: \d+ bytes in [\d.]+ s \([\d.]+ GB/s\)", r.stdout, re.M), r.stdout
    # The upload time and GB/s go into the report; they are recorded, not asserted.
    write_report(f"gpu_weights_{repo.split('/')[1]}", f"gpu_weights_check {repo} (D22)",
                 [line for line in r.stdout.splitlines() if not line.startswith("file: ")])
