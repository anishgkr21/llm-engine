"""Hugging Face reference dumper for the CPU forward pass (DESIGN.md D13).

Runs a Llama checkpoint in fp32 with eager attention on a fixed list of token IDs,
records every intermediate value with forward hooks, and saves each one as
<out>/<name>.npy, plus meta.json. Batch dimension is dropped: shapes are [T, ...].

Run it as a separate process (tests do this through helpers.run_hf_reference):
the fp32 model needs ~5 GB of RAM, and so does the C++ engine, so they must not
be loaded at the same time.

    python tests/python/hf_reference.py --model <hf snapshot dir> --tokens 128000,791,6864 --out DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Per-layer checkpoint names, in forward order. C++ trace_forward uses the same names.
LAYER_CHECKPOINTS = [
    "in", "attn_norm", "q", "k", "v", "q_rope", "k_rope", "k_cache", "v_cache",
    "attn_out", "o_proj", "resid_mid", "ffn_norm", "gate", "up", "mlp_act", "down", "out",
]
GLOBAL_CHECKPOINTS = ["embed", "rope_cos", "rope_sin", "inv_freq", "final_norm", "logits"]


def layer_name(i: int, what: str) -> str:
    return f"layer{i:02d}.{what}"


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    # Same as transformers.models.llama.modeling_llama.rotate_half.
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def run(model_dir: Path, token_ids: list[int], out_dir: Path) -> None:
    import transformers
    from transformers import AutoModelForCausalLM, DynamicCache

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager")
    model.eval()
    cfg = model.config
    assert cfg._attn_implementation == "eager", cfg._attn_implementation
    assert all(p.dtype == torch.float32 for p in model.parameters())

    n_heads, n_kv = cfg.num_attention_heads, cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
    T = len(token_ids)

    captured: dict[str, torch.Tensor] = {}

    def save(name: str, t: torch.Tensor) -> None:
        assert name not in captured, f"{name} captured twice"
        captured[name] = t.detach().clone()

    def out_hook(name):
        def hook(_module, _args, output):
            save(name, output[0] if isinstance(output, tuple) else output)
        return hook

    def in_hook(name):
        def hook(_module, args, kwargs):
            save(name, args[0] if args else kwargs["hidden_states"])
        return hook

    hooks = []
    m = model.model
    hooks.append(m.embed_tokens.register_forward_hook(out_hook("embed")))
    hooks.append(m.norm.register_forward_hook(out_hook("final_norm")))

    def rope_hook(_module, _args, output):
        cos, sin = output
        save("rope_cos", cos)
        save("rope_sin", sin)
    hooks.append(m.rotary_emb.register_forward_hook(rope_hook))

    for i, layer in enumerate(m.layers):
        n = lambda what, i=i: layer_name(i, what)
        attn, mlp = layer.self_attn, layer.mlp
        hooks += [
            layer.register_forward_pre_hook(in_hook(n("in")), with_kwargs=True),
            layer.register_forward_hook(out_hook(n("out"))),
            layer.input_layernorm.register_forward_hook(out_hook(n("attn_norm"))),
            attn.q_proj.register_forward_hook(out_hook(n("q"))),
            attn.k_proj.register_forward_hook(out_hook(n("k"))),
            attn.v_proj.register_forward_hook(out_hook(n("v"))),
            attn.o_proj.register_forward_pre_hook(in_hook(n("attn_out")), with_kwargs=True),
            attn.o_proj.register_forward_hook(out_hook(n("o_proj"))),
            layer.post_attention_layernorm.register_forward_pre_hook(in_hook(n("resid_mid")), with_kwargs=True),
            layer.post_attention_layernorm.register_forward_hook(out_hook(n("ffn_norm"))),
            mlp.gate_proj.register_forward_hook(out_hook(n("gate"))),
            mlp.up_proj.register_forward_hook(out_hook(n("up"))),
            mlp.down_proj.register_forward_pre_hook(in_hook(n("mlp_act")), with_kwargs=True),
            mlp.down_proj.register_forward_hook(out_hook(n("down"))),
        ]

    cache = DynamicCache(config=cfg)
    with torch.inference_mode():
        output = model(input_ids=torch.tensor([token_ids]), cache=cache, use_cache=True)
    for h in hooks:
        h.remove()

    arrays: dict[str, np.ndarray] = {}

    def put(name: str, t: torch.Tensor) -> None:
        a = t.to(torch.float32).numpy()
        if a.shape[0] == 1 and name != "inv_freq":
            a = a[0]  # drop the batch dimension
        arrays[name] = np.ascontiguousarray(a)

    for name, t in captured.items():
        put(name, t)
    put("logits", output.logits)
    put("inv_freq", m.rotary_emb.inv_freq)

    # Post-RoPE q/k, with the same arithmetic as HF's apply_rotary_pos_emb, and the
    # K/V HF actually stored in its cache. Tests require k_rope == k_cache bit for bit,
    # which proves this is the math the model ran (not a swapped-in kernel).
    cos, sin = captured["rope_cos"], captured["rope_sin"]  # [1, T, head_dim]
    for i in range(cfg.num_hidden_layers):
        q = captured[layer_name(i, "q")].view(1, T, n_heads, head_dim).transpose(1, 2)
        k = captured[layer_name(i, "k")].view(1, T, n_kv, head_dim).transpose(1, 2)
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        q_rope = (q * c) + (rotate_half(q) * s)
        k_rope = (k * c) + (rotate_half(k) * s)
        put(layer_name(i, "q_rope"), q_rope.transpose(1, 2).reshape(1, T, n_heads * head_dim))
        put(layer_name(i, "k_rope"), k_rope.transpose(1, 2).reshape(1, T, n_kv * head_dim))
        cache_layer = cache.layers[i]
        # Cache tensors are [batch, n_kv, T, head_dim]; ours are [T, n_kv, head_dim].
        put(layer_name(i, "k_cache"), cache_layer.keys.permute(0, 2, 1, 3))
        put(layer_name(i, "v_cache"), cache_layer.values.permute(0, 2, 1, 3))

    expected = set(GLOBAL_CHECKPOINTS) | {layer_name(i, w) for i in range(cfg.num_hidden_layers)
                                          for w in LAYER_CHECKPOINTS}
    assert set(arrays) == expected, sorted(set(arrays) ^ expected)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, a in arrays.items():
        np.save(out_dir / f"{name}.npy", a)
    meta = dict(
        model_dir=str(model_dir),
        revision=Path(model_dir).name,  # HF snapshot dirs are named by commit hash
        token_ids=token_ids,
        n_layers=cfg.num_hidden_layers,
        transformers=transformers.__version__,
        torch=torch.__version__,
        shapes={name: list(a.shape) for name, a in sorted(arrays.items())},
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path, help="local HF model directory (snapshot)")
    ap.add_argument("--tokens", required=True, help="comma-separated token IDs")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    run(args.model, [int(t) for t in args.tokens.split(",")], args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
