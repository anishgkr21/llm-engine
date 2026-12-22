"""Shared test helpers: tiny synthetic checkpoints, the independent reference reader,
and byte-level file corruption."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

import convert
import llmbin

TINY_HF_CONFIG = dict(
    model_type="llama", hidden_act="silu",
    hidden_size=8, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
    intermediate_size=16, vocab_size=10, max_position_embeddings=64,
    rms_norm_eps=1e-5, rope_theta=10000.0, rope_scaling=None, tie_word_embeddings=False,
)
LLAMA3_SCALING = dict(rope_type="llama3", factor=32.0, low_freq_factor=1.0,
                      high_freq_factor=4.0, original_max_position_embeddings=8192)

# Real checkpoints we test against. Expected values were computed by hand from each
# model's published config (DESIGN.md D6), so tests also check that arithmetic.
# "header" is the raw header fields at the byte offsets documented in D6:
# (rope_theta@60, rope_scaling_type@64, rope_factor@68, low_freq@72, high_freq@76,
#  orig_max_pos@80, tied_embeddings@84).
# "revision" is the exact Hugging Face commit every result was measured on (DESIGN.md D1);
# tests load that revision only, never whatever "main" points to today.
REAL_MODELS = {
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": dict(
        revision="fe8a4ea1ffedaf415f4da2f062534de366a451e6",
        n_tensors=201, params=1_100_048_384,
        header=(10000.0, 0, 0.0, 0.0, 0.0, 0, 0)),
    "meta-llama/Llama-3.2-1B": dict(
        revision="4e20de362430cd3b72f300e6b0f18e50e7166e08",
        n_tensors=146, params=1_235_814_400,
        header=(500000.0, 1, 32.0, 1.0, 4.0, 8192, 1)),
}


# Fixed test prompts (DESIGN.md D13). Encoded in Python with the model's HF tokenizer,
# BOS included; the same IDs go to HF and to the C++ engine.
PROMPTS = {
    "short": "The capital of France is",
    "paragraph": (
        "The history of the printing press begins in the fifteenth century, when Johannes "
        "Gutenberg combined movable metal type, oil-based ink, and a wooden screw press into a "
        "system that could produce books far faster than hand copying. Within fifty years, "
        "presses were operating in more than two hundred European cities, and the price of books "
        "fell sharply. Historians still debate how much this changed literacy, religion, and "
        "science, but few doubt that it changed how ideas spread."
    ),
    "unicode": "Café naïve résumé — 東京 は 美しい. Привет, мир! 🦙🚀 x² ≤ ∞",
}

HF_REFERENCE_SCRIPT = Path(__file__).with_name("hf_reference.py")


HF_SNAPSHOT_PATTERNS = [*convert.HF_PATTERNS, "tokenizer*", "generation_config.json"]


def hf_snapshot(repo: str, local_files_only: bool = True) -> Path:
    """HF snapshot directory for repo at its pinned revision (REAL_MODELS). Raises if it
    is not in the local cache, unless local_files_only is False (then it downloads)."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, revision=REAL_MODELS[repo]["revision"],
                                  local_files_only=local_files_only, allow_patterns=HF_SNAPSHOT_PATTERNS))


def hf_tensor(repo: str, name: str) -> torch.Tensor:
    """A weight straight from the checkpoint's safetensors, upcast to f32 (exact)."""
    for path in sorted(hf_snapshot(repo).glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            if name in f.keys():
                return f.get_tensor(name).to(torch.float32)
    raise KeyError(name)


def ulp_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance between f32 values in units in the last place (0 = identical bits)."""
    def ordered(x):
        i = np.ascontiguousarray(x, dtype=np.float32).view(np.int32).astype(np.int64)
        return np.where(i < 0, -(i & 0x7FFFFFFF), i)  # monotonic map; -0.0 and +0.0 both -> 0
    return np.abs(ordered(a) - ordered(b))


def max_errors(actual: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    """(max abs error, max |ref|, error / max |ref|)."""
    err = float(np.abs(actual.astype(np.float64) - ref.astype(np.float64)).max())
    scale = float(np.abs(ref).max())
    return err, scale, err / scale if scale > 0 else err


REPORTS_DIR = Path(__file__).resolve().parents[2] / "build" / "reports"

# A fp32 CUDA kernel vs its CPU op (which sums in double, D11): approved bound (D23).
# GPU_MAX_REL: RMSNorm's err/ref limit against the CPU op (D23), next to its bitwise check
# against tools/rmsnorm_fp32_model.py and worst_case_ulp(dim). The 4-ULP GPU_MAX_ULP of D23
# was retired when SiLU moved to exp_rn and its own derived bound (D26 16a).
GPU_MAX_REL = 1e-6


def write_report(name: str, header: str, rows: list[str]) -> Path:
    """Print an error table and save it to build/reports/<name>.txt (DESIGN.md D13)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n".join([header, *rows]) + "\n"
    path = REPORTS_DIR / f"{name}.txt"
    path.write_text(text, encoding="utf-8")
    print(f"\n{name}:\n{text}")
    return path


def encode(snapshot: Path, text: str) -> list[int]:
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snapshot).encode(text)  # adds BOS


def run_hf_reference(snapshot: Path, token_ids: list[int], out_dir: Path) -> Path:
    """Run tests/python/hf_reference.py in a separate process (RAM: see DESIGN.md D13)."""
    import subprocess
    import sys
    r = subprocess.run(
        [sys.executable, str(HF_REFERENCE_SCRIPT), "--model", str(snapshot),
         "--tokens", ",".join(map(str, token_ids)), "--out", str(out_dir)],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"hf_reference.py failed:\n{r.stderr[-4000:]}")
    return out_dir


class Reference:
    """Lazy view of a hf_reference.py output directory."""

    def __init__(self, path: Path):
        self.path = path
        self.meta = json.loads((path / "meta.json").read_text())
        self.token_ids: list[int] = self.meta["token_ids"]
        self.n_layers: int = self.meta["n_layers"]

    def __getitem__(self, name: str) -> np.ndarray:
        return np.load(self.path / f"{name}.npy")

    def names(self) -> list[str]:
        return list(self.meta["shapes"])


def make_checkpoint(d: Path, *, shards=1, dtype=torch.bfloat16, edit_tensors=None, **config_overrides) -> Path:
    """Write a tiny random Llama checkpoint (config.json + safetensors shards) into d."""
    hf = {**TINY_HF_CONFIG, **config_overrides}
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(hf))
    gen = torch.Generator().manual_seed(0)
    tensors = {name: torch.randn(shape, generator=gen).to(dtype)
               for name, shape in llmbin.expected_tensors(convert.config_from_hf(hf))}
    if edit_tensors:
        edit_tensors(tensors)
    names = list(tensors)
    for s in range(shards):
        part = {n: tensors[n] for n in names[s::shards]}
        save_file(part, str(d / f"model-{s:05d}-of-{shards:05d}.safetensors"))
    return d


def reference_tensors(model_dir: Path):
    """Yield (name, f32 numpy array) using the official safetensors library."""
    for path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            for name in f.keys():
                yield name, f.get_tensor(name).to(torch.float32).numpy()


def assert_bitwise_equal(actual: np.ndarray, expected: np.ndarray, name: str):
    assert actual.shape == expected.shape, name
    # Compare bit patterns, so -0.0 vs 0.0 and NaN payloads count as differences.
    assert np.array_equal(np.asarray(actual).view("<u4"), expected.astype("<f4").view("<u4")), name


def field_pos(buf: bytes, tensor_name: str, field: str) -> int:
    """Byte position of a tensor table entry's 'dtype', 'offset' or 'nbytes' field."""
    name = tensor_name.encode()
    start = buf.index(struct.pack("<H", len(name)) + name) + 2 + len(name)
    if field == "dtype":
        return start
    (ndim,) = struct.unpack_from("<I", buf, start + 4)
    pos = start + 8 + 8 * ndim
    return pos if field == "offset" else pos + 8


def corrupt(path: Path, pos: int, data: bytes):
    b = bytearray(path.read_bytes())
    b[pos:pos + len(data)] = data
    path.write_bytes(bytes(b))


def raw_rope_and_tied_fields(path: Path) -> tuple:
    with path.open("rb") as f:
        b = f.read(llmbin.HEADER_SIZE)
    return (struct.unpack_from("<f", b, 60)[0], struct.unpack_from("<i", b, 64)[0],
            *struct.unpack_from("<3f", b, 68), *struct.unpack_from("<2i", b, 80))
