"""Run llm_generate --gpu once so the generated text appears in the Kaggle log (DESIGN.md D26).

Converts Llama 3.2 1B (the pinned revision, already in the HF cache from the test run) and
its tokenizer into --work, encodes the D17 milestone prompt "The capital of France is",
and runs build/llm_generate --gpu greedily for 32 tokens. Its stdout and stderr go straight
to this process's, so run.sh's log has them. The converted files are deleted afterwards.
The pass/fail check of the same call is test_gpu_generate.py::test_cli_gpu_streams_the_same_text.

  python tools/kaggle/gpu_generate_demo.py --build build --work /tmp/llm-work
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "tools"), str(REPO / "tests" / "python")]

REPO_ID = "meta-llama/Llama-3.2-1B"
PROMPT = "short"  # "The capital of France is" (test_generate.MILESTONE)


def main(argv: list[str]) -> int:
    import convert
    import convert_tokenizer
    from helpers import PROMPTS, encode, hf_snapshot

    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=Path, default=REPO / "build")
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args(argv)
    exe = next((args.build / n for n in ("llm_generate.exe", "llm_generate") if (args.build / n).is_file()),
               args.build / "llm_generate")
    out = args.work / "gpu_demo"
    out.mkdir(parents=True, exist_ok=True)
    try:
        snap = hf_snapshot(REPO_ID)
        convert.convert(snap, out / "model.bin", log=None)
        convert_tokenizer.convert(snap, out / "tokenizer.bin")
        ids = encode(snap, PROMPTS[PROMPT])
        cmd = [str(exe), "--model", str(out / "model.bin"), "--tokenizer", str(out / "tokenizer.bin"),
               "--tokens", ",".join(map(str, ids)), "--max-new", "32", "--gpu"]
        print(f"model: {REPO_ID}; prompt {PROMPTS[PROMPT]!r} = {ids}", flush=True)
        print("$ " + " ".join(cmd), flush=True)
        return subprocess.run(cmd).returncode
    finally:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
