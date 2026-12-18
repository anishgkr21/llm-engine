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
#   LLM_WORK   scratch space for the venv, HF cache and pytest temp (default /tmp/llm-work).
#   LLM_OUT    where the log and reports are copied (default /kaggle/working/llm-engine-out,
#              which Kaggle keeps as notebook output; ./llm-engine-out elsewhere).
set -euo pipefail

MODE="${1:-fast}"
case "$MODE" in fast|full) ;; *) echo "usage: $0 [fast|full]" >&2; exit 2 ;; esac

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="${LLM_WORK:-/tmp/llm-work}"
if [ -z "${LLM_OUT:-}" ]; then
  if [ -d /kaggle/working ]; then LLM_OUT=/kaggle/working/llm-engine-out; else LLM_OUT="$PWD/llm-engine-out"; fi
fi
VENV="$WORK/venv"
export LLM_WORK="$WORK"
export HF_HOME="${HF_HOME:-$WORK/hf}"
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$WORK" "$LLM_OUT"
LOG="$LLM_OUT/run_$(date -u +%Y%m%dT%H%M%SZ)_${MODE}.log"
exec > >(tee -a "$LOG") 2>&1

step() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }

step "llm-engine $(git -C "$REPO" rev-parse HEAD), mode $MODE"

step "Python venv with the pinned packages ($VENV)"
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
PY="$VENV/bin/python"
"$PY" -m pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip install -q -r "$REPO/requirements.txt"
export PATH="$VENV/bin:$PATH"  # cmake and ninja from the venv

step "Environment report"
"$PY" "$REPO/tools/kaggle/env_report.py" --out "$REPO/build/reports/environment.txt"

step "Configure and build (Release)"
cmake -S "$REPO" -B "$REPO/build" -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build "$REPO/build"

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
