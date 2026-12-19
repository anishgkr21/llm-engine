# Running on Kaggle (DESIGN.md D20)

The notebook stays thin: it clones this repository at an exact commit and runs
`tools/kaggle/run.sh`, which does everything else. The script sets up a venv with the
pinned packages, writes an environment report, builds, runs the C++ tests, downloads the
pinned checkpoints, runs pytest, and copies the log and reports into the notebook's output.

## One-time setup

1. Kaggle account with phone verification (needed for internet access and GPUs).
2. **Add-ons → Secrets:** add `HF_TOKEN`, a Hugging Face token whose account has access to
   `meta-llama/Llama-3.2-1B`. Attach it to the notebook.

## Each run

Notebook settings: **Internet on**. Accelerator: **None** for CPU-only runs, to save GPU
quota; **GPU T4** for CUDA runs (the 2026-12-19 session had two T4s; the engine uses device 0) (`LLM_CUDA` set to `"1"` in the cell below, DESIGN.md D21). With
`LLM_CUDA=1` the script builds with `-DLLM_CUDA=ON`, writes `reports/cuda_device.txt`
(`llm_device_info`), and runs the CUDA tests; it stops at once if it finds no nvcc. It
also runs the CUDA tests under `compute-sanitizer` when it finds it, requires every real
checkpoint, and in `fast` mode selects `-m "not slow or cuda"` so the slow GPU tests run
too (DESIGN.md D22).

One cell (set `COMMIT` to the commit to test):

```python
import os, sys
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
os.environ["LLM_PYTHON"] = sys.executable  # the kernel's Python: it has a working pip
COMMIT = "<commit hash>"
MODE = "full"  # or "fast"
os.environ["LLM_CUDA"] = "0"  # "1" for a CUDA run (accelerator: GPU T4)
!rm -rf /tmp/llm-engine && git clone -q https://github.com/anishgkr21/llm-engine.git /tmp/llm-engine
!git -C /tmp/llm-engine checkout -q {COMMIT}
!bash /tmp/llm-engine/tools/kaggle/run.sh {MODE}
```

The venv is built from `LLM_PYTHON`. If that interpreter has no working `ensurepip` (as
on Kaggle), `run.sh` creates the venv without pip and installs a pinned pip into it with
the interpreter's own pip.

The repository and the large files (venv, Hugging Face cache, converted checkpoints) live in
`/tmp`. Only the log and `reports/` go to `/kaggle/working/llm-engine-out`, which Kaggle keeps.

## Bringing results back

Download `llm-engine-out` from the notebook's Output tab into `kaggle_runs/<date>_<commit>/`
in this repository (git-ignored). `reports/environment.txt` records the machine; the log
holds the build output, test results, skip reasons and timings.
