"""The Hugging Face baseline on the GPU (DESIGN.md D28): Llama in fp32 with sdpa attention and
HF's default DynamicCache, timed with the same protocol as llm_bench, written as llm_bench-
shaped JSON lines so run_bench.py summarizes it with the same code.

Runs in its own venv (torch with CUDA; tools/kaggle/run.sh builds it), not the pinned CPU venv.

  python bench/hf_bench.py --check
  python bench/hf_bench.py --snapshot DIR --out FILE [--contexts 128,512,1024,2016] [--lengths ...]
         [--steps 32] [--reps 5] [--warmup 5] [--heat-cmd JSON --smi-csv FILE] [--env-label TEXT]
  (one command line each)

--check: exit 0 only if torch sees a CUDA GPU, was built for sm_75 (the T4), and a 64 x 64
matmul on cuda:0 matches the CPU; run.sh falls back to Kaggle's own torch otherwise.

Decode, per context L: per repetition a prefill of the L prompt ids (untimed), then `steps`
greedy steps; each step feeds the previous token with past_key_values. GPU time: CUDA events
around the forward. Wall time: perf_counter around forward, argmax and .item(), after a
synchronize. Warmup per context: one prefill plus `warmup` steps. TTFT: forward of T ids with
logits_to_keep=1, argmax, .item(); one warmup, `reps` repetitions. Prompt ids: (7919 t + 17)
mod vocab, as llm_bench. With --heat-cmd, the pre-heat (bench/clocks.py) runs after the model
is loaded and warmed up, so no idle gap follows it (D28).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

BENCH = Path(__file__).resolve().parent


def prompt_ids(T: int, vocab: int) -> list[int]:
    return [(7919 * t + 17) % vocab for t in range(T)]


def check(device: str = "cuda") -> tuple[bool, str]:
    if not torch.cuda.is_available():
        return False, "torch.cuda.is_available() is False"
    arch = torch.cuda.get_arch_list()
    if "sm_75" not in arch:
        return False, f"torch was not built for sm_75: {arch}"
    a = torch.randn(64, 64, generator=torch.Generator().manual_seed(0))
    torch.backends.cuda.matmul.allow_tf32 = False
    got = (a.to(device) @ a.to(device)).cpu()
    if not torch.allclose(got, a @ a, rtol=1e-5, atol=1e-5):
        return False, "a 64 x 64 matmul on the GPU does not match the CPU"
    return True, f"ok: {torch.cuda.get_device_name(0)}, arch list {arch}"


def env_info(label: str, device: str) -> dict:
    import transformers
    info = {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "transformers": transformers.__version__,
            "env_label": label, "device": device,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32}
    if device == "cuda":
        info.update(gpu=torch.cuda.get_device_name(0), arch_list=torch.cuda.get_arch_list())
    return info


class Timer:
    """GPU time from CUDA events (None on the CPU) and wall time from perf_counter."""

    def __init__(self, device: str):
        self.cuda = device == "cuda"
        if self.cuda:
            self.a, self.b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--contexts", default="128,512,1024,2016")
    ap.add_argument("--lengths", default="16,128,512,1024,2048")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--heat-cmd", help="JSON list: the pre-heat command (llm_bench heat ...)")
    ap.add_argument("--smi-csv", type=Path)
    ap.add_argument("--preheat-min-s", type=float, default=90.0)
    ap.add_argument("--preheat-max-s", type=float, default=300.0)
    ap.add_argument("--env-label", default="")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu: only for the tests")
    args = ap.parse_args(argv)

    torch.backends.cuda.matmul.allow_tf32 = False  # Turing has no TF32; stated explicitly (D28)
    torch.backends.cudnn.allow_tf32 = False
    if args.check:
        ok, msg = check()
        print(f"hf_bench check: {msg}; torch {torch.__version__} (CUDA {torch.version.cuda})", flush=True)
        return 0 if ok else 3
    if args.snapshot is None or args.out is None:
        ap.error("--snapshot and --out are required")

    from transformers import AutoModelForCausalLM
    dev = args.device
    t_load = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(args.snapshot, dtype=torch.float32, attn_implementation="sdpa")
    model.to(dev).eval()
    assert model.config._attn_implementation == "sdpa", model.config._attn_implementation
    assert all(p.dtype == torch.float32 for p in model.parameters())
    vocab = model.config.vocab_size
    print(f"hf: loaded {args.snapshot} on {dev} in {time.monotonic() - t_load:.1f} s; torch {torch.__version__}",
          flush=True)
    timer = Timer(dev)
    contexts = [int(x) for x in args.contexts.split(",") if x]
    lengths = [int(x) for x in args.lengths.split(",") if x]
    recs = []

    def ids_tensor(T):
        return torch.tensor([prompt_ids(T, vocab)], dtype=torch.long, device=dev)

    def step(cur, past):
        """One timed decode step: (next token tensor, past, gpu ms or None, wall ms)."""
        timer.sync()
        t0 = time.perf_counter()
        if timer.cuda:
            timer.a.record()
        out = model(input_ids=cur, past_key_values=past, use_cache=True)
        if timer.cuda:
            timer.b.record()
        nxt = out.logits[0, -1].argmax()
        tok = int(nxt.item())
        wall = (time.perf_counter() - t0) * 1000
        gpu = timer.a.elapsed_time(timer.b) if timer.cuda else None
        return nxt.view(1, 1), tok, out.past_key_values, gpu, wall

    def prefill(T):
        out = model(input_ids=ids_tensor(T), use_cache=True, logits_to_keep=1)
        nxt = out.logits[0, -1].argmax()
        return nxt.view(1, 1), int(nxt.item()), out.past_key_values

    with torch.inference_mode():
        # Warm up every shape once before the pre-heat, so the timed runs see no first-call costs.
        cur, _, past = prefill(min(contexts + lengths))
        for _ in range(2):
            cur, _, past, _, _ = step(cur, past)
        preheat = None
        if args.heat_cmd:
            sys.path.insert(0, str(BENCH))
            import clocks
            preheat = clocks.preheat(json.loads(args.heat_cmd), args.smi_csv, args.preheat_min_s, args.preheat_max_s)

        for L in contexts:
            cur, tok, past = prefill(L)
            for _ in range(args.warmup):
                cur, tok, past, _, _ = step(cur, past)
            gpu_ms, wall_ms, windows, tokens = [], [], [], []
            for r in range(args.reps):
                cur, tok, past = prefill(L)
                if r == 0:
                    tokens.append(tok)
                g_rep, w_rep = [], []
                timer.sync()
                w0 = time.time()
                for _ in range(args.steps):
                    cur, tok, past, g, w = step(cur, past)
                    if r == 0:
                        tokens.append(tok)
                    g_rep.append(g)
                    w_rep.append(w)
                windows.append([w0, time.time()])
                gpu_ms.append(g_rep)
                wall_ms.append(w_rep)
            rec = {"mode": "decode", "system": "hf", "context": L, "steps": args.steps, "reps": args.reps,
                   "warmup_steps": args.warmup, "wall_ms": wall_ms, "windows": windows, "tokens": tokens}
            if timer.cuda:
                rec["gpu_ms"] = gpu_ms
            recs.append(rec)
            med = sorted(sorted(w)[len(w) // 2] for w in wall_ms)[len(wall_ms) // 2]
            print(f"hf decode L={L}: median wall time per step {med:.3f} ms", flush=True)
            del past

        for T in lengths:
            ids = ids_tensor(T)
            gpu_ms, wall_ms, windows = [], [], []
            for r in range(-1, args.reps):
                timer.sync()
                w0, t0 = time.time(), time.perf_counter()
                if timer.cuda:
                    timer.a.record()
                out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
                if timer.cuda:
                    timer.b.record()
                int(out.logits[0, -1].argmax().item())
                wall = (time.perf_counter() - t0) * 1000
                if r >= 0:
                    wall_ms.append(wall)
                    windows.append([w0, time.time()])
                    if timer.cuda:
                        gpu_ms.append(timer.a.elapsed_time(timer.b))
                del out
            rec = {"mode": "prefill", "system": "hf", "length": T, "reps": args.reps, "wall_ms": wall_ms,
                   "windows": windows}
            if timer.cuda:
                rec["gpu_ms"] = gpu_ms
            recs.append(rec)
            print(f"hf prefill T={T}: median TTFT {sorted(wall_ms)[len(wall_ms) // 2]:.2f} ms", flush=True)

    env = {"mode": "hf_env", "system": "hf", **env_info(args.env_label, dev), "preheat": preheat}
    if timer.cuda:
        env.update(max_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
                   memory_reserved_bytes=torch.cuda.memory_reserved())
    with open(args.out, "a") as f:
        for r in [env, *recs]:
            f.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
