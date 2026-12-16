"""Hugging Face greedy generation reference (DESIGN.md D15, D17).

Runs model.generate(do_sample=False) in fp32 eager mode and writes JSON with the
generated ids and, for every step, HF's top-2 logit gap. Run it as a separate process
(tests do this through test_generate.py): the fp32 model needs ~5 GB of RAM.

    python tests/python/hf_generate.py --model <hf snapshot dir> --tokens 128000,791 --max-new 32 --out out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def run(model_dir: Path, token_ids: list[int], max_new: int) -> dict:
    import transformers
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    eos = model.generation_config.eos_token_id
    ids = torch.tensor([token_ids])
    with torch.inference_mode():
        out = model.generate(
            ids, attention_mask=torch.ones_like(ids),
            do_sample=False,  # explicit: the base model's generation_config samples by default
            temperature=None, top_p=None, top_k=None,  # unused when greedy; silences warnings
            max_new_tokens=max_new, min_new_tokens=0,
            pad_token_id=eos if isinstance(eos, int) else eos[0],
            output_logits=True, return_dict_in_generate=True)
    generated = out.sequences[0, len(token_ids):].tolist()
    gaps = []
    for step_logits in out.logits:  # raw logits, one [1, vocab] tensor per step
        top2 = torch.topk(step_logits[0].float(), 2).values
        gaps.append(float(top2[0] - top2[1]))
    return dict(prompt=token_ids, generated=generated, top2_gaps=gaps,
                eos_token_id=eos, transformers=transformers.__version__, torch=torch.__version__,
                revision=Path(model_dir).name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    result = run(args.model, [int(t) for t in args.tokens.split(",")], args.max_new)
    args.out.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
