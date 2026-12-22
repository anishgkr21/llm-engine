"""GPU against CPU forward pass, replayed on the dev PC (DESIGN.md D26). Reported, not gated.

test_gpu_forward.py saves each prompt's all-positions GPU logits and token ids to
build/reports/gpu_logits/<model>_<prompt>.npz on the T4. This runs the CPU model
(llm::CpuModel through llm_ops) on the same ids and reports, per prompt, the max abs
difference, err/ref against the CPU logits, and top-1 agreement. No CPU forward pass runs
on Kaggle (D26: another 5 GB and minutes per prompt).

  python tools/gpu_cpu_drift.py kaggle_runs/<run>/reports/gpu_logits [--work DIR] [--out FILE]

Needs the HF checkpoints in the local cache (the pinned revisions) and a CPU build
(build/libllm_ops). Converted model.bin files are kept in --work (default
build/drift_models, ~5 GB each) and reused.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "tools"), str(REPO / "tests" / "python")]

MODELS = {"Llama-3.2-1B": "meta-llama/Llama-3.2-1B", "TinyLlama-1.1B-Chat-v1.0": "TinyLlama/TinyLlama-1.1B-Chat-v1.0"}


def main(argv: list[str]) -> int:
    import convert
    import cops
    from helpers import hf_snapshot

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logits_dir", type=Path)
    ap.add_argument("--work", type=Path, default=REPO / "build" / "drift_models")
    ap.add_argument("--out", type=Path, default=None, help="report file (default: <logits_dir>/../gpu_cpu_drift.txt)")
    args = ap.parse_args(argv)
    out = args.out or args.logits_dir.parent / "gpu_cpu_drift.txt"
    ops = cops.Ops(cops.find_library())

    files = sorted(args.logits_dir.glob("*.npz"))
    if not files:
        print(f"no .npz files in {args.logits_dir}", file=sys.stderr)
        return 1
    lines = [f"{'model':26} {'prompt':10} {'T':>4} {'max_abs_diff':>12} {'max_abs_cpu':>11} {'err/ref':>10} "
             f"{'bits_equal':>10} {'top1_agree':>10}"]
    for short, repo in MODELS.items():
        mine = [f for f in files if f.stem.startswith(short + "_")]
        if not mine:
            continue
        model_bin = args.work / f"{short}.bin"
        if not model_bin.is_file():
            args.work.mkdir(parents=True, exist_ok=True)
            convert.convert(hf_snapshot(repo), model_bin, log=None)
        with cops.Model(ops, model_bin, max_seq=2048) as m:
            for f in mine:
                d = np.load(f)
                ids, gpu = d["ids"], d["logits"]
                m.reset()
                cpu = m.forward(ids, 0, all_positions=True)
                diff = np.abs(gpu.astype(np.float64) - cpu)
                scale = float(np.abs(cpu).max())
                same = int(np.count_nonzero(gpu.view(np.uint32) == cpu.view(np.uint32)))
                agree = int(np.count_nonzero(gpu.argmax(-1) == cpu.argmax(-1)))
                prompt = f.stem[len(short) + 1:]
                lines.append(f"{short:26} {prompt:10} {len(ids):4d} {diff.max():12.3e} {scale:11.3e} "
                             f"{diff.max() / scale:10.3e} {same / gpu.size:10.4f} {agree:>5d}/{len(ids):<4d}")
        gc.collect()
    text = "\n".join(lines) + "\n"
    out.write_text(text, encoding="utf-8")
    print(text, end="")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
