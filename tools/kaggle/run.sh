#!/usr/bin/env bash
# Set up, build and test on Linux, then collect the reports (DESIGN.md D20).
# Written for a Kaggle notebook; works on any Linux machine with python3, git and g++.
#
#   bash tools/kaggle/run.sh [fast|full|bench]      (default: fast)
#
#   fast  C++ tests and `pytest -m "not slow"`; with LLM_CUDA=1, `-m "not slow or cuda"`,
#         which adds the slow CUDA tests (real-model GPU upload, D22).
#   full  C++ tests and the whole pytest suite.
#   bench Phase 2 benchmarks (D27, D28): needs LLM_CUDA=1. C++ tests, the HF baseline's venv
#         (torch with CUDA), llama.cpp's llama-bench and an F32 GGUF, then bench/run_bench.py on Llama 3.2 1B instead of pytest. Raw
#         records go to $LLM_OUT/bench_raw, the summary to $LLM_OUT/bench_results/<date>_<commit>
#         (commit it as bench/results/...).
#   Every real checkpoint must download in full mode and whenever LLM_CUDA=1.
#
# Environment:
#   HF_TOKEN   Hugging Face token, needed for the gated Llama 3.2 (Kaggle: a Secret).
#   LLM_PYTHON base interpreter for the venv (default python3; the Kaggle cell passes the
#              notebook kernel's own Python, which has a working pip).
#   LLM_WORK   scratch space for the venv, HF cache and pytest temp (default /tmp/llm-work).
#   LLM_OUT    where the log and reports are copied (default /kaggle/working/llm-engine-out,
#              which Kaggle keeps as notebook output; ./llm-engine-out elsewhere).
#   LLM_CUDA   1 to build and test the CUDA code (DESIGN.md D21; needs nvcc 12+ and a GPU)
#              and, after pytest, run llm_generate --gpu once on Llama 3.2 1B (D26);
#              0 or unset for the CPU-only build. nvcc is taken from CUDACXX if set, else
#              PATH, else /usr/local/cuda/bin/nvcc; with LLM_CUDA=1 not finding it is an error.
#              compute-sanitizer is looked for on PATH, then next to nvcc; if found, the
#              CUDA tests also run under its memcheck tool (D22), else "not found" is logged.
set -euo pipefail

MODE="${1:-fast}"
case "$MODE" in fast|full|bench) ;; *) echo "usage: $0 [fast|full|bench]" >&2; exit 2 ;; esac
LLM_CUDA="${LLM_CUDA:-0}"
case "$LLM_CUDA" in 0|1) ;; *) echo "error: LLM_CUDA must be 0 or 1, got '$LLM_CUDA'" >&2; exit 2 ;; esac
if [ "$MODE" = bench ] && [ "$LLM_CUDA" != 1 ]; then
  echo "error: bench mode measures the GPU engine; set LLM_CUDA=1" >&2; exit 2
fi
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
# Runs a command and logs its wall time, so a slow setup step can be attributed.
# Keeps the command's exit status, so `if timed ...` and set -e still see failures.
timed() {
  local t0=$SECONDS rc=0
  "$@" || rc=$?
  echo "    [$((SECONDS - t0)) s] ${*:1:6}"
  return $rc
}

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
  # compute-sanitizer (memcheck: out-of-bounds and misaligned accesses, leaks). Exported
  # so test_gpu_weights.py can run gpu_weights_check under it too.
  if command -v compute-sanitizer >/dev/null 2>&1; then
    export LLM_SANITIZER="$(command -v compute-sanitizer)"
  elif [ -x "$(dirname "$NVCC")/compute-sanitizer" ]; then
    export LLM_SANITIZER="$(dirname "$NVCC")/compute-sanitizer"
  else
    unset LLM_SANITIZER
  fi
  echo "compute-sanitizer: ${LLM_SANITIZER:-not found}"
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
timed make_venv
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
timed "$PY" -m pip install -q "pip==$PIP_VERSION"
"$PY" -m pip --version
timed "$PY" -m pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
timed "$PY" -m pip install -q -r "$REPO/requirements.txt"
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

# Memory errors in kernels (out-of-bounds reads or writes) often pass a test silently;
# memcheck reports them. CUDA API errors are not reported here: CUDA_CHECK already
# turns them into exceptions, and some tests cause them on purpose (D22).
if [ "$LLM_CUDA" = 1 ] && [ -n "${LLM_SANITIZER:-}" ]; then
  step "CUDA tests under compute-sanitizer memcheck"
  "$LLM_SANITIZER" --tool memcheck --leak-check full --report-api-errors no --error-exitcode 1 \
    "$REPO/build/run_cuda_tests"
fi

step "Real checkpoints at their pinned revisions"
if [ "$MODE" = bench ]; then
  "$PY" "$REPO/tools/kaggle/download_models.py" --require-all
elif [ "$MODE" = full ] || [ "$LLM_CUDA" = 1 ]; then
  "$PY" "$REPO/tools/kaggle/download_models.py" --require-all
else
  "$PY" "$REPO/tools/kaggle/download_models.py"
fi

if [ "$MODE" = bench ]; then
  # One GPU for every benchmarked program, and CUDA's device 0 is nvidia-smi's index 0 (D28).
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0

  # The HF baseline's venv (D28): torch 2.15.0+cu132 under a 15-minute install limit, then
  # bench/hf_bench.py --check (CUDA visible, built for sm_75, a matmul matches the CPU).
  # Fallback: a venv on the notebook's own interpreter with its preinstalled torch.
  venv_with_pip() {  # venv_with_pip DIR [python -m venv flags]
    local dir="$1"; shift
    rm -rf "$dir"
    if "$PYTHON" -m venv "$@" "$dir" && "$dir/bin/python" -m pip --version >/dev/null 2>&1; then return 0; fi
    rm -rf "$dir"
    "$PYTHON" -m venv --without-pip "$@" "$dir" &&
      "$PYTHON" -m pip --python "$dir/bin/python" install -q "pip==$PIP_VERSION"
  }
  HF_PY="" HF_LABEL=""
  setup_hf_venv() {
    local dir="$WORK/venv-hf"
    if [ -x "$dir/bin/python" ] && "$dir/bin/python" "$REPO/bench/hf_bench.py" --check; then
      echo "reusing $dir"
    elif ! { venv_with_pip "$dir" &&
             timed timeout 900 "$dir/bin/python" -m pip install -q torch==2.15.0 \
               --index-url https://download.pytorch.org/whl/cu132 &&
             timed "$dir/bin/python" -m pip install -q transformers==5.27.1 safetensors==0.8.0 \
               huggingface_hub==2.7.0 numpy==2.5.5 &&
             "$dir/bin/python" "$REPO/bench/hf_bench.py" --check; }; then
      echo "torch 2.15.0+cu132 failed, timed out or did not pass the check; falling back to the" \
           "notebook's preinstalled torch"
      dir="$WORK/venv-hf-kaggle"
      if venv_with_pip "$dir" --system-site-packages &&
         timed "$dir/bin/python" -m pip install -q transformers==5.27.1 &&
         "$dir/bin/python" "$REPO/bench/hf_bench.py" --check; then
        HF_PY="$dir/bin/python"
        HF_LABEL="the notebook's preinstalled torch (fallback)"
      else
        echo "no working CUDA torch: the HF baseline is skipped"
      fi
      return 0
    fi
    HF_PY="$dir/bin/python"
    HF_LABEL="torch 2.15.0+cu132 in its own venv"
  }
  # The llama.cpp baseline (D28): llama-bench at the pinned tag, built for sm_75 only, and an
  # F32 GGUF of the pinned Llama snapshot, converted in a venv from the tag's own requirements
  # (they pin transformers 4.57.6, ours is 5.27.1). A failure skips the llama.cpp rows.
  LLAMACPP_TAG=b13665 LLAMACPP_COMMIT=868803eb50d0c014f8c68a6ab94a877e90920416  # bench/llamacpp.py too
  LLAMA_BENCH="" LLAMA_GGUF=""
  setup_llamacpp() {
    local src="$WORK/llama.cpp" gv="$WORK/venv-gguf" gguf="$WORK/llama-3.2-1b-f32.gguf" snap head
    if [ ! -d "$src/.git" ]; then
      timed git clone -q --depth 1 --branch "$LLAMACPP_TAG" https://github.com/ggml-org/llama.cpp "$src" || return 1
    fi
    head="$(git -C "$src" rev-parse HEAD)"
    if [ "$head" != "$LLAMACPP_COMMIT" ]; then
      echo "llama.cpp is at $head, not the pinned $LLAMACPP_COMMIT"; return 1
    fi
    timed cmake -S "$src" -B "$src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF > "$WORK/llamacpp_configure.log" 2>&1 ||
      { tail -30 "$WORK/llamacpp_configure.log"; return 1; }
    timed cmake --build "$src/build" --target llama-bench > "$WORK/llamacpp_build.log" 2>&1 ||
      { tail -30 "$WORK/llamacpp_build.log"; return 1; }
    "$src/build/bin/llama-bench" --help > /dev/null 2>&1 || { echo "llama-bench does not run"; return 1; }
    if ! [ -x "$gv/bin/python" ] || ! "$gv/bin/python" -c "import gguf, transformers" 2>/dev/null; then
      venv_with_pip "$gv" &&
        timed "$gv/bin/python" -m pip install -q -r "$src/requirements/requirements-convert_hf_to_gguf.txt" &&
        timed "$gv/bin/python" -m pip install -q "$src/gguf-py" || return 1
    fi
    snap="$("$PY" -c 'import sys; sys.path.insert(0, sys.argv[1]); from helpers import hf_snapshot; print(hf_snapshot("meta-llama/Llama-3.2-1B"))' "$REPO/tests/python")" || return 1
    if [ ! -f "$gguf" ]; then
      timed "$gv/bin/python" "$src/convert_hf_to_gguf.py" "$snap" --outtype f32 --outfile "$gguf" \
        > "$WORK/llamacpp_convert.log" 2>&1 || { tail -30 "$WORK/llamacpp_convert.log"; rm -f "$gguf"; return 1; }
    fi
    ls -l "$gguf"
    LLAMA_BENCH="$src/build/bin/llama-bench" LLAMA_GGUF="$gguf"
  }

  step "HF baseline venv (D28)"
  setup_hf_venv
  step "llama.cpp $LLAMACPP_TAG: build llama-bench and convert an F32 GGUF (D28)"
  setup_llamacpp || echo "llama.cpp setup failed: the llama.cpp baseline is skipped"
  BASELINE_ARGS=()
  [ -n "$HF_PY" ] && BASELINE_ARGS+=(--hf-python "$HF_PY" --hf-env-label "$HF_LABEL")
  [ -n "$LLAMA_BENCH" ] && BASELINE_ARGS+=(--llamacpp-bench "$LLAMA_BENCH" --llamacpp-gguf "$LLAMA_GGUF")

  step "Benchmarks (D27, D28): bench/run_bench.py on Llama 3.2 1B"
  RESULTS="$LLM_OUT/bench_results/$(date -u +%Y-%m-%d)_$(git -C "$REPO" rev-parse --short=7 HEAD)"
  rm -rf "$LLM_OUT/bench_raw" "$RESULTS"
  set +e
  "$PY" "$REPO/bench/run_bench.py" --build "$REPO/build" --repo meta-llama/Llama-3.2-1B \
    --raw-dir "$LLM_OUT/bench_raw" --summary-dir "$RESULTS" ${BASELINE_ARGS[@]+"${BASELINE_ARGS[@]}"}
  STATUS=$?
  set -e
  rm -f "$WORK/llama-3.2-1b-f32.gguf"
  mkdir -p "$LLM_OUT/bench_raw"
  for f in "$WORK"/llamacpp_*.log; do
    if [ -f "$f" ]; then cp "$f" "$LLM_OUT/bench_raw/" || true; fi
  done
  step "Collect reports into $LLM_OUT"
  rm -rf "$LLM_OUT/reports"
  cp -r "$REPO/build/reports" "$LLM_OUT/reports"
  df -h "$WORK" | tail -1
  echo "run_bench exit status: $STATUS"
  echo "summary: $RESULTS"
  echo "log: $LOG"
  exit "$STATUS"
fi

step "pytest ($MODE)"
cd "$REPO/tests/python"
PYTEST_ARGS=(-p no:cacheprovider --basetemp="$WORK/pytest" --durations=20 -rs)
if [ "$MODE" = fast ] && [ "$LLM_CUDA" = 1 ]; then
  PYTEST_ARGS+=(-m "not slow or cuda")
elif [ "$MODE" = fast ]; then
  PYTEST_ARGS+=(-m "not slow")
fi
set +e
"$PY" -m pytest "${PYTEST_ARGS[@]}"
STATUS=$?
set -e

# One greedy generation on the GPU, so the text is in the log (D26). Run even if pytest
# failed; it decides the exit status only when pytest passed.
DEMO=0
if [ "$LLM_CUDA" = 1 ]; then
  step "llm_generate --gpu on Llama 3.2 1B (D26)"
  set +e
  "$PY" "$REPO/tools/kaggle/gpu_generate_demo.py" --build "$REPO/build" --work "$WORK"
  DEMO=$?
  set -e
  echo "llm_generate --gpu exit status: $DEMO"
fi

step "Collect reports into $LLM_OUT"
rm -rf "$LLM_OUT/reports"
cp -r "$REPO/build/reports" "$LLM_OUT/reports"
df -h "$WORK" | tail -1
echo "pytest exit status: $STATUS"
echo "log: $LOG"
[ "$STATUS" = 0 ] && STATUS=$DEMO
exit "$STATUS"
