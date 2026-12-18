"""Download the real checkpoints the tests use, at their pinned revisions (DESIGN.md D1,
D20), into the Hugging Face cache (HF_HOME). Llama 3.2 is gated: set HF_TOKEN.

    python tools/kaggle/download_models.py [--require-all]

Exit status 1 if any download fails and --require-all is given.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "tests" / "python"), str(REPO / "tools")]

from helpers import REAL_MODELS, hf_snapshot  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--require-all", action="store_true", help="fail if any checkpoint cannot be downloaded")
    args = ap.parse_args(argv)
    failed = []
    for repo, info in REAL_MODELS.items():
        try:
            path = hf_snapshot(repo, local_files_only=False)
            print(f"ok      {repo} @ {info['revision']}: {path}")
        except Exception as e:  # report every failure, then decide
            failed.append(repo)
            print(f"FAILED  {repo} @ {info['revision']}: {type(e).__name__}: {e}")
    if failed:
        print(f"{len(failed)} checkpoint(s) missing; tests that need them will be skipped.")
    return 1 if failed and args.require_all else 0


if __name__ == "__main__":
    sys.exit(main())
