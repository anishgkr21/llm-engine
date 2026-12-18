"""Convert a Hugging Face Llama checkpoint (safetensors) to model.bin (DESIGN.md D6, D9).

    python tools/convert.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --out weights/tinyllama-1.1b-chat-f32.bin
    python tools/convert.py --model path/to/local/hf/dir --out model.bin

--model is a local directory or a Hugging Face repo id (downloaded into the HF cache).
Output is always f32 for now (DESIGN.md D2). bf16 -> f32 is exact.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

import llmbin
from llmbin import ModelConfig, TensorInfo

# Files the converter needs from a Hugging Face repo.
HF_PATTERNS = ["config.json", "*.safetensors", "*.safetensors.index.json"]


class ConvertError(Exception):
    pass


# ---------------------------------------------------------------- safetensors reading
#
# safetensors layout: u64 little-endian N, then N bytes of JSON, then raw tensor bytes.
# JSON maps name -> {"dtype": "BF16", "shape": [...], "data_offsets": [begin, end]},
# with offsets relative to the first byte after the JSON. We parse it ourselves because
# numpy has no bf16 type (so the safetensors numpy loader can't read Llama weights) and
# because we want to stream one tensor at a time. Tests check this parser against the
# official safetensors library.

SAFETENSORS_ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2}


class SourceTensor:
    def __init__(self, path: Path, data_start: int, info: dict):
        self.path = path
        self.dtype = info["dtype"]
        self.shape = tuple(info["shape"])
        begin, end = info["data_offsets"]
        self.file_offset = data_start + begin
        self.nbytes = end - begin

    def read_raw(self) -> bytes:
        with open(self.path, "rb") as f:
            f.seek(self.file_offset)
            raw = f.read(self.nbytes)
        if len(raw) != self.nbytes:
            raise ConvertError(f"{self.path}: truncated tensor data")
        return raw


def read_safetensors_index(path: Path) -> dict[str, SourceTensor]:
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    data_start = 8 + header_len
    header.pop("__metadata__", None)
    return {name: SourceTensor(path, data_start, info) for name, info in header.items()}


def collect_source_tensors(model_dir: Path) -> dict[str, SourceTensor]:
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise ConvertError(f"no *.safetensors files in {model_dir}")
    tensors: dict[str, SourceTensor] = {}
    for path in files:
        for name, t in read_safetensors_index(path).items():
            if name in tensors:
                raise ConvertError(f"tensor {name} appears in more than one shard")
            tensors[name] = t
    return tensors


def f16_bits_to_f32(h: np.ndarray) -> np.ndarray:
    """IEEE half -> single from the bit patterns, with integer arithmetic only. Every f16
    value is exactly representable in f32. NaN payloads, including the signaling bit, are
    kept as they are, like the bf16 path; numpy's and torch's own conversions can differ
    from that (and from each other) on NaNs, depending on the CPU (DESIGN.md D20)."""
    h = h.astype(np.uint32)
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1F
    man = h & 0x3FF
    normal = sign | ((exp + 112) << 23) | (man << 13)        # 2^(e-15) -> f32 exponent e - 15 + 127
    special = sign | np.uint32(0x7F800000) | (man << 13)      # inf, NaN (payload kept)
    # Subnormal: man * 2^-24 with man in 1..1023. Its top set bit p gives 2^(p-24), so the
    # f32 exponent field is p + 103 and the bits below the top one become the mantissa.
    p = sum((man >> k) > 0 for k in range(1, 10)).astype(np.uint32)  # floor(log2(man)), exact
    subnormal = sign | ((p + 103) << 23) | ((man << (23 - p)) & 0x7FFFFF)
    out = np.where(exp == 31, special, np.where(exp > 0, normal, np.where(man > 0, subnormal, sign)))
    return out.astype("<u4").view("<f4")


def to_f32(raw: bytes, st_dtype: str) -> np.ndarray:
    """Convert raw little-endian safetensors bytes to f32. Exact for all supported inputs."""
    if st_dtype == "BF16":
        # bf16 is the top 16 bits of an f32: put the bits back and zero the low half.
        return (np.frombuffer(raw, dtype="<u2").astype("<u4") << 16).view("<f4")
    if st_dtype == "F16":
        return f16_bits_to_f32(np.frombuffer(raw, dtype="<u2"))
    if st_dtype == "F32":
        return np.frombuffer(raw, dtype="<f4")
    raise ConvertError(f"unsupported source dtype {st_dtype}")


# ---------------------------------------------------------------- config mapping

def config_from_hf(hf: dict) -> ModelConfig:
    """Map a Hugging Face Llama config.json to our header. Rejects anything we don't implement."""
    if hf.get("model_type") != "llama":
        raise ConvertError(f"model_type={hf.get('model_type')!r}; only 'llama' is supported")
    if hf.get("hidden_act", "silu") != "silu":
        raise ConvertError(f"hidden_act={hf['hidden_act']!r}; only 'silu' is supported")
    if hf.get("attention_bias") or hf.get("mlp_bias"):
        raise ConvertError("checkpoints with attention/MLP biases are not supported")

    dim = hf["hidden_size"]
    n_heads = hf["num_attention_heads"]
    head_dim = hf.get("head_dim") or dim // n_heads

    # Older configs keep rope_theta / rope_scaling at top level; newer ones nest them in
    # rope_parameters. Never fall back to a default theta: a wrong one breaks every position.
    rope_params = hf.get("rope_parameters") or {}
    rope_theta = hf.get("rope_theta", rope_params.get("rope_theta"))
    if rope_theta is None:
        raise ConvertError("config.json has no rope_theta")
    scaling = hf.get("rope_scaling")
    if scaling is None and rope_params.get("rope_type", "default") != "default":
        scaling = rope_params
    if scaling is None or scaling.get("rope_type", scaling.get("type")) == "default":
        rope = (llmbin.ROPE_SCALING_NONE, 0.0, 0.0, 0.0, 0)
    else:
        kind = scaling.get("rope_type", scaling.get("type"))
        if kind != "llama3":
            raise ConvertError(f"rope_scaling type {kind!r}; only 'llama3' is supported")
        rope = (llmbin.ROPE_SCALING_LLAMA3, float(scaling["factor"]),
                float(scaling["low_freq_factor"]), float(scaling["high_freq_factor"]),
                int(scaling["original_max_position_embeddings"]))

    # Float fields are stored as f32. Round them now so this config equals what a reader
    # gets back from the file (e.g. 1e-5 becomes 9.99999975e-06).
    f32 = lambda x: float(np.float32(x))
    rope = (rope[0], f32(rope[1]), f32(rope[2]), f32(rope[3]), rope[4])

    cfg = ModelConfig(
        dim=dim,
        n_layers=hf["num_hidden_layers"],
        n_heads=n_heads,
        n_kv_heads=hf.get("num_key_value_heads", n_heads),
        head_dim=head_dim,
        hidden_dim=hf["intermediate_size"],
        vocab_size=hf["vocab_size"],
        max_seq_len=hf["max_position_embeddings"],
        norm_eps=f32(hf["rms_norm_eps"]),
        rope_theta=f32(rope_theta),
        rope_scaling_type=rope[0],
        rope_factor=rope[1],
        rope_low_freq_factor=rope[2],
        rope_high_freq_factor=rope[3],
        rope_orig_max_pos=rope[4],
        tied_embeddings=int(bool(hf.get("tie_word_embeddings", False))),
    )
    llmbin.validate_config(cfg)
    return cfg


# ---------------------------------------------------------------- conversion

def plan_layout(cfg: ModelConfig, sources: dict[str, SourceTensor]) -> tuple[int, list[TensorInfo]]:
    """Check sources against the expected tensors and assign aligned offsets."""
    expected = llmbin.expected_tensors(cfg)
    expected_names = {name for name, _ in expected}

    extra = set(sources) - expected_names
    if cfg.tied_embeddings and "lm_head.weight" in extra:
        # Some tied checkpoints store a copy anyway. It must really be a copy; then we drop it.
        if sources["lm_head.weight"].read_raw() != sources["model.embed_tokens.weight"].read_raw():
            raise ConvertError("tie_word_embeddings is true but lm_head differs from embed_tokens")
        extra.discard("lm_head.weight")
    if extra:
        raise ConvertError(f"unexpected tensors in checkpoint: {sorted(extra)[:5]} ({len(extra)} total)")

    layout: list[TensorInfo] = []
    offset = 0
    for name, shape in expected:
        src = sources.get(name)
        if src is None:
            raise ConvertError(f"missing tensor {name}")
        if src.shape != shape:
            raise ConvertError(f"{name}: shape {src.shape}, expected {shape} from config.json")
        if src.dtype not in SAFETENSORS_ITEMSIZE:
            raise ConvertError(f"{name}: unsupported source dtype {src.dtype}")
        numel = int(np.prod(shape, dtype=np.int64))
        if src.nbytes != numel * SAFETENSORS_ITEMSIZE[src.dtype]:
            raise ConvertError(f"{name}: {src.nbytes} bytes in file, expected {numel * SAFETENSORS_ITEMSIZE[src.dtype]}")
        offset = llmbin.align_up(offset, llmbin.TENSOR_ALIGN)
        nbytes = numel * llmbin.DTYPE_SIZE[llmbin.DTYPE_F32]
        layout.append(TensorInfo(name, llmbin.DTYPE_F32, shape, offset, nbytes))
        offset += nbytes

    table_size = sum(len(llmbin.pack_tensor_entry(t)) for t in layout)
    data_offset = llmbin.align_up(llmbin.HEADER_SIZE + table_size, llmbin.DATA_ALIGN)
    return data_offset, layout


def convert(model_dir: Path, out_path: Path, log=print) -> None:
    cfg = config_from_hf(json.loads((model_dir / "config.json").read_text()))
    sources = collect_source_tensors(model_dir)
    data_offset, layout = plan_layout(cfg, sources)

    header = (llmbin.PREFIX_STRUCT.pack(llmbin.MAGIC, llmbin.VERSION, 0, data_offset)
              + cfg.pack()
              + struct.pack("<I", len(layout))
              + b"".join(llmbin.pack_tensor_entry(t) for t in layout))
    header += b"\0" * (data_offset - len(header))

    # Write to a temp name and rename at the end, so an interrupted run never leaves
    # a file that looks complete.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(header)
        for i, t in enumerate(layout):
            pad = data_offset + t.offset - f.tell()
            assert pad >= 0
            f.write(b"\0" * pad)
            src = sources[t.name]
            data = to_f32(src.read_raw(), src.dtype)
            assert data.nbytes == t.nbytes
            f.write(data.tobytes())
            if log and (i % 20 == 0 or i == len(layout) - 1):
                log(f"  [{i + 1:>3}/{len(layout)}] {t.name}")
    os.replace(tmp_path, out_path)


def resolve_model_dir(model: str) -> Path:
    p = Path(model)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model, allow_patterns=HF_PATTERNS))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local HF model directory or Hugging Face repo id")
    ap.add_argument("--out", required=True, type=Path, help="output model.bin path")
    args = ap.parse_args(argv)

    model_dir = resolve_model_dir(args.model)
    print(f"source: {model_dir}")  # for HF repos the last path component is the exact revision
    try:
        convert(model_dir, args.out)
    except ConvertError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    m = llmbin.read(args.out)  # re-read and validate what we just wrote
    params = sum(t.numel for t in m.tensors.values())
    print(f"wrote {args.out}: {len(m.tensors)} tensors, {params:,} parameters, "
          f"{os.path.getsize(args.out):,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
