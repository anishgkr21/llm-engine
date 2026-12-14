"""Self-consistency tests for the HF reference dumper (tests/python/hf_reference.py, DESIGN.md D13).

These do not test Hugging Face. They test that each hook captured what its name says,
so later C++-vs-HF comparisons compare the right things. Most checks are bit-exact:
they redo one HF operation with the same torch op on the captured inputs.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from safetensors import safe_open

from helpers import hf_snapshot
from hf_reference import GLOBAL_CHECKPOINTS, LAYER_CHECKPOINTS, layer_name

MODELS = ["meta-llama/Llama-3.2-1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"]
CASES = [(m, p) for m in MODELS for p in ["short", "paragraph"]]


def hf_tensor(repo: str, name: str) -> torch.Tensor:
    """A weight straight from the checkpoint's safetensors, upcast to f32 (exact)."""
    for path in sorted(hf_snapshot(repo).glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            if name in f.keys():
                return f.get_tensor(name).to(torch.float32)
    raise KeyError(name)


def assert_bits_equal(a: np.ndarray, b: np.ndarray, what: str):
    assert a.shape == b.shape, (what, a.shape, b.shape)
    assert np.array_equal(a.view(np.uint32), b.astype(np.float32).view(np.uint32)), what


@pytest.fixture(params=CASES, ids=[f"{m.split('/')[1]}-{p}" for m, p in CASES])
def case(request, hf_reference):
    repo, prompt = request.param
    return repo, hf_reference(repo, prompt)


def test_all_checkpoints_present_with_expected_shapes(case):
    repo, ref = case
    cfg = json.loads((hf_snapshot(repo) / "config.json").read_text())
    T, D, H = len(ref.token_ids), cfg["hidden_size"], cfg["intermediate_size"]
    hd = cfg.get("head_dim") or D // cfg["num_attention_heads"]
    q_dim, kv = cfg["num_attention_heads"] * hd, cfg["num_key_value_heads"]
    per_layer = {
        "in": [T, D], "attn_norm": [T, D], "q": [T, q_dim], "k": [T, kv * hd], "v": [T, kv * hd],
        "q_rope": [T, q_dim], "k_rope": [T, kv * hd], "k_cache": [T, kv, hd], "v_cache": [T, kv, hd],
        "attn_out": [T, q_dim], "o_proj": [T, D], "resid_mid": [T, D], "ffn_norm": [T, D],
        "gate": [T, H], "up": [T, H], "mlp_act": [T, H], "down": [T, D], "out": [T, D],
    }
    assert set(per_layer) == set(LAYER_CHECKPOINTS)
    expected = {"embed": [T, D], "rope_cos": [T, hd], "rope_sin": [T, hd], "inv_freq": [hd // 2],
                "final_norm": [T, D], "logits": [T, cfg["vocab_size"]]}
    assert set(expected) == set(GLOBAL_CHECKPOINTS)
    for i in range(cfg["num_hidden_layers"]):
        expected.update({layer_name(i, k): v for k, v in per_layer.items()})
    assert ref.meta["shapes"] == dict(sorted(expected.items()))
    assert ref.token_ids[0] == (128000 if "Llama-3" in repo else 1)  # BOS was added


def test_embedding_rows_are_the_checkpoint_weights(case):
    repo, ref = case
    embed = hf_tensor(repo, "model.embed_tokens.weight").numpy()
    assert_bits_equal(ref["embed"], embed[ref.token_ids], "embed")


def test_residual_stream_is_continuous(case):
    _, ref = case
    assert_bits_equal(ref[layer_name(0, "in")], ref["embed"], "layer00.in == embed")
    for i in range(1, ref.n_layers):
        assert_bits_equal(ref[layer_name(i, "in")], ref[layer_name(i - 1, "out")], f"layer{i}.in")


def test_residual_adds(case):
    _, ref = case
    for i in range(ref.n_layers):
        n = lambda w: ref[layer_name(i, w)]
        assert_bits_equal(n("resid_mid"), n("in") + n("o_proj"), f"layer{i} resid_mid = in + o_proj")
        assert_bits_equal(n("out"), n("resid_mid") + n("down"), f"layer{i} out = resid_mid + down")


def test_rmsnorm_checkpoints(case):
    """attn_norm / ffn_norm are RMSNorm of the captured inputs, with the same torch ops as LlamaRMSNorm."""
    repo, ref = case
    eps = json.loads((hf_snapshot(repo) / "config.json").read_text())["rms_norm_eps"]

    def rmsnorm(x: np.ndarray, w: torch.Tensor) -> np.ndarray:
        x = torch.from_numpy(x)
        var = x.pow(2).mean(-1, keepdim=True)
        return (w * (x * torch.rsqrt(var + eps))).numpy()

    for i in (0, ref.n_layers - 1):
        p = f"model.layers.{i}."
        assert_bits_equal(ref[layer_name(i, "attn_norm")],
                          rmsnorm(ref[layer_name(i, "in")], hf_tensor(repo, p + "input_layernorm.weight")),
                          f"layer{i}.attn_norm")
        assert_bits_equal(ref[layer_name(i, "ffn_norm")],
                          rmsnorm(ref[layer_name(i, "resid_mid")], hf_tensor(repo, p + "post_attention_layernorm.weight")),
                          f"layer{i}.ffn_norm")


def test_swiglu_activation(case):
    _, ref = case
    for i in range(ref.n_layers):
        gate, up = torch.from_numpy(ref[layer_name(i, "gate")]), torch.from_numpy(ref[layer_name(i, "up")])
        assert_bits_equal(ref[layer_name(i, "mlp_act")], (torch.nn.functional.silu(gate) * up).numpy(),
                          f"layer{i}.mlp_act")


def test_rope_outputs_match_hf_cache(case):
    """k_rope (recomputed with HF's rotate_half formula) is bit-identical to the K HF stored,
    so q_rope/k_rope are what the model really used. V is stored without RoPE."""
    repo, ref = case
    for i in range(ref.n_layers):
        k_cache, v_cache = ref[layer_name(i, "k_cache")], ref[layer_name(i, "v_cache")]
        assert_bits_equal(ref[layer_name(i, "k_rope")].reshape(k_cache.shape), k_cache, f"layer{i}.k_rope")
        assert_bits_equal(ref[layer_name(i, "v")].reshape(v_cache.shape), v_cache, f"layer{i}.v_cache")
    # Position 0 is not rotated.
    assert np.all(ref["rope_cos"][0] == 1.0) and np.all(ref["rope_sin"][0] == 0.0)
    assert_bits_equal(ref[layer_name(0, "q_rope")][0], ref[layer_name(0, "q")][0], "q_rope at pos 0")


def test_logits_are_final_norm_times_lm_head(case):
    repo, ref = case
    name = "lm_head.weight" if "TinyLlama" in repo else "model.embed_tokens.weight"  # Llama 3.2 is tied
    logits = torch.nn.functional.linear(torch.from_numpy(ref["final_norm"]), hf_tensor(repo, name)).numpy()
    err = np.abs(logits - ref["logits"]).max()
    assert err <= 1e-5 * np.abs(ref["logits"]).max(), err


def test_inv_freq_bands_llama32(hf_reference):
    """The reference's Llama 3 inv_freq has the band structure stated in DESIGN.md D12."""
    ref = hf_reference("meta-llama/Llama-3.2-1B", "short")
    scaled = ref["inv_freq"]
    assert scaled.dtype == np.float32
    # Bands are defined on the ORIGINAL (unscaled) wavelengths, computed with HF's formula.
    original = (1.0 / (500000.0 ** (torch.arange(0, 64, 2, dtype=torch.int64).float() / 64))).numpy()
    wavelen = 2 * np.pi / original.astype(np.float64)
    high = np.nonzero(wavelen < 2048)[0]
    medium = np.nonzero((wavelen >= 2048) & (wavelen <= 8192))[0]
    low = np.nonzero(wavelen > 8192)[0]
    assert list(high) == list(range(0, 15))
    assert list(medium) == [15, 16, 17]
    assert list(low) == list(range(18, 32))
    # What scaling did to each band.
    assert_bits_equal(scaled[high], original[high], "high band unchanged")
    assert_bits_equal(scaled[low], (torch.from_numpy(original[low]) / 32.0).numpy(), "low band / 32")
    assert np.all((scaled[medium] > original[medium] / 32) & (scaled[medium] < original[medium])), "medium band"
