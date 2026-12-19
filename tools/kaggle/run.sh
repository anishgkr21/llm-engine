#!/usr/bin/env bash
# Set up, build and test on Linux, then collect the reports (DESIGN.md D20).
# Written for a Kaggle notebook; works on any Linux machine with python3, git and g++.
#
#   bash tools/kaggle/run.sh [fast|full]      (default: fast)
#
#   fast  C++ tests and `pytest -m "not slow"`.
#   full  C++ tests and the whole pytest suite; every real checkpoint must download.
#
# Environment:
#   HF_TOKEN   Hugging Face token, needed for the gated Llama 3.2 (Kaggle: a Secret).
#   LLM_PYTHON base interpreter for the venv (default python3; the Kaggle cell passes the
#              notebook kernel's own Python, which has a working pip).
#   LLM_WORK   scratch space for the venv, HF cache and pytest temp (default /tmp/llm-work).
#   LLM_OUT    where the log and reports are copied (default /kaggle/working/llm-engine-out,
#              which Kaggle keeps as notebook output; ./llm-engine-out elsewhere).
#   LLM_CUDA   1 to build and test the CUDA code (DESIGN.md D21; needs nvcc 12+ and a GPU),
#              0 or unset for the CPU-only build. nvcc is taken from CUDACXX if set, else
#              PATH, else /usr/local/cuda/bin/nvcc; with LLM_CUDA=1 not finding it is an error.
set -euo pipefail

MODE="${1:-fast}"
case "$MODE" in fast|full) ;; *) echo "usage: $0 [fast|full]" >&2; exit 2 ;; esac
LLM_CUDA="${LLM_CUDA:-0}"
case "$LLM_CUDA" in 0|1) ;; *) echo "error: LLM_CUDA must be 0 or 1, got '$LLM_CUDA'" >&2; exit 2 ;; esac
export LLM_CUDA  # test_cuda_device.py fails instead of skipping when it is 1

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="${LLM_WORK:-/tmp/llm-work}"
if [ -z "${LLM_OUT:-}" ]; then
  if [ -d /kaggle/working ]; then LLM_OUT=/kaggle/working/llm-engine-out; else LLM_OUT="$PWD/llm-engine-out"; fi
fi
VENV="$WORK/venv"
PYTHON="${LLM_PYTHON:-python3}"
PIP_VERSION=26.3.1  # pip inside the venv, pinned like everything else
export LLM_WORK="$WORK"
export HF_HOME="${HF_HOME:-$WORK/hf}"
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$WORK" "$LLM_OUT"
LOG="$LLM_OUT/run_$(date -u +%Y%m%dT%H%M%SZ)_${MODE}.log"
exec > >(tee -a "$LOG") 2>&1

step() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }

step "llm-engine $(git -C "$REPO" rev-parse HEAD), mode $MODE, LLM_CUDA=$LLM_CUDA"

# Checked before the slow setup, so a GPU run without nvcc fails in seconds.
if [ "$LLM_CUDA" = 1 ]; then
  step "CUDA compiler"
  if [ -n "${CUDACXX:-}" ]; then
    NVCC="$CUDACXX"; FROM="CUDACXX"
  elif command -v nvcc >/dev/null 2>&1; then
    NVCC="$(command -v nvcc)"; FROM="PATH"
  elif [ -x /usr/local/cuda/bin/nvcc ]; then
    NVCC=/usr/local/cuda/bin/nvcc; FROM="/usr/local/cuda/bin"
  else
    echo "error: LLM_CUDA=1 but no nvcc: CUDACXX is unset, nvcc is not on PATH and" \
         "/usr/local/cuda/bin/nvcc does not exist. Is the notebook's accelerator a GPU?" >&2
    exit 1
  fi
  if [ ! -x "$NVCC" ]; then
    echo "error: LLM_CUDA=1 but nvcc '$NVCC' (from $FROM) is not an executable file" >&2
    exit 1
  fi
  echo "nvcc: $NVCC (from $FROM)"
  "$NVCC" --version
  export CUDACXX="$NVCC"                  # CMake's CUDA compiler
  export PATH="$(dirname "$NVCC"):$PATH"  # so the environment report finds it too
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi || echo "nvidia-smi failed (exit $?)"
  else
    echo "nvidia-smi: not found"
  fi
fi

# A venv with a working pip. Plain `python -m venv` needs ensurepip, which some Python
# builds lack (Debian/Ubuntu without python3-venv; Kaggle's). Then: create the venv
# without pip and install pip into it with the base interpreter's own pip
# (`pip --python`, pip >= 22.3), so no bootstrap script is downloaded.
make_venv() {
  if "$VENV/bin/python" -m pip --version >/dev/null 2>&1; then
    echo "reusing $VENV"
    return
  fi
  rm -rf "$VENV"  # absent, or left without pip by an earlier failed attempt
  echo "base interpreter: $(command -v "$PYTHON") ($("$PYTHON" --version 2>&1))"
  if "$PYTHON" -m venv "$VENV"; then
    return
  fi
  echo "venv with pip failed (no working ensurepip); creating it without pip"
  rm -rf "$VENV"
  "$PYTHON" -m venv --without-pip "$VENV"
  if ! "$PYTHON" -m pip --python "$VENV/bin/python" install -q "pip==$PIP_VERSION"; then
    echo "error: could not install pip into $VENV with $PYTHON's pip (needs pip >= 22.3)." >&2
    echo "Set LLM_PYTHON to an interpreter with a working pip." >&2
    exit 1
  fi
}

step "Python venv with the pinned packages ($VENV)"
make_venv
# Kaggle's sitecustomize.py imports wrapt, which the venv does not have, so every Python
# start printed an error. Clearing PYTHONPATH (94ef485) did not help: the file is found on
# the base interpreter's own path, which a venv still searches. An empty sitecustomize.py
# in a directory placed first on PYTHONPATH shadows it. Nothing else here uses PYTHONPATH
# (tests set their paths in conftest.py). The original's location is logged first.
echo "PYTHONPATH was '${PYTHONPATH:-}'"
echo "sitecustomize found at: $(PYTHONPATH= "$VENV/bin/python" -c 'import importlib.util as u; s = u.find_spec("sitecustomize"); print(s.origin if s else None)' 2>/dev/null)"
SHADOW="$LLM_WORK/no-sitecustomize"
mkdir -p "$SHADOW"
: > "$SHADOW/sitecustomize.py"
export PYTHONPATH="$SHADOW"
PY="$VENV/bin/python"
"$PY" -m pip install -q "pip==$PIP_VERSION"
"$PY" -m pip --version
"$PY" -m pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip install -q -r "$REPO/requirements.txt"
export PATH="$VENV/bin:$PATH"  # cmake and ninja from the venv

step "Environment report"
"$PY" "$REPO/tools/kaggle/env_report.py" --out "$REPO/build/reports/environment.txt"

step "Configure and build (Release)"
CUDA_FLAG=OFF
[ "$LLM_CUDA" = 1 ] && CUDA_FLAG=ON
cmake -S "$REPO" -B "$REPO/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLM_CUDA="$CUDA_FLAG"
cmake --build "$REPO/build"

if [ "$LLM_CUDA" = 1 ]; then
  step "CUDA device report"
  "$REPO/build/llm_device_info" --out "$REPO/build/reports/cuda_device.txt"
fi

step "C++ unit tests"
ctest --test-dir "$REPO/build" --output-on-failure

step "Real checkpoints at their pinned revisions"
if [ "$MODE" = full ]; then
  "$PY" "$REPO/tools/kaggle/download_models.py" --require-all
else
  "$PY" "$REPO/tools/kaggle/download_models.py"
fi

step "pytest ($MODE)"
cd "$REPO/tests/python"
PYTEST_ARGS=(-p no:cacheprovider --basetemp="$WORK/pytest" --durations=20 -rs)
[ "$MODE" = fast ] && PYTEST_ARGS+=(-m "not slow")
set +e
"$PY" -m pytest "${PYTEST_ARGS[@]}"
STATUS=$?
set -e

step "Collect reports into $LLM_OUT"
rm -rf "$LLM_OUT/reports"
cp -r "$REPO/build/reports" "$LLM_OUT/reports"
df -h "$WORK" | tail -1
echo "pytest exit status: $STATUS"
echo "log: $LOG"
exit "$STATUS"
