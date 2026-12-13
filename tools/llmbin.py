"""The model.bin weight format (DESIGN.md D6): constants, a validating reader, and an inspector.

This is the single Python definition of the format. convert.py writes with it; tests read with it.

Inspect a file:
    python tools/llmbin.py weights/model.bin
"""

from __future__ import annotations

import os
import struct
import sys
from dataclasses import astuple, dataclass, fields

import numpy as np

MAGIC = b"LLMENG\0\0"
VERSION = 1
TENSOR_ALIGN = 256  # every tensor offset is a multiple of this
DATA_ALIGN = 4096   # data_offset is a multiple of this (page size, for mmap)

DTYPE_F32, DTYPE_F16, DTYPE_BF16 = 0, 1, 2
DTYPE_SIZE = {DTYPE_F32: 4, DTYPE_F16: 2, DTYPE_BF16: 2}
DTYPE_NAME = {DTYPE_F32: "f32", DTYPE_F16: "f16", DTYPE_BF16: "bf16"}
DTYPE_NUMPY = {DTYPE_F32: "<f4", DTYPE_F16: "<f2"}  # numpy has no bf16

ROPE_SCALING_NONE, ROPE_SCALING_LLAMA3 = 0, 1

# magic, version, reserved, data_offset
PREFIX_STRUCT = struct.Struct("<8sIIQ")
# Field order and types must match the ModelConfig dataclass below.
CONFIG_STRUCT = struct.Struct("<8i2fi3f2i")
HEADER_SIZE = PREFIX_STRUCT.size + CONFIG_STRUCT.size + 4  # + u32 n_tensors
assert PREFIX_STRUCT.size == 24 and CONFIG_STRUCT.size == 64 and HEADER_SIZE == 92


class FormatError(ValueError):
    """The file is not a valid model.bin."""


@dataclass(frozen=True)
class ModelConfig:
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    hidden_dim: int
    vocab_size: int
    max_seq_len: int
    norm_eps: float
    rope_theta: float
    rope_scaling_type: int
    # The four rope_* fields below are 0 when rope_scaling_type == ROPE_SCALING_NONE.
    rope_factor: float
    rope_low_freq_factor: float
    rope_high_freq_factor: float
    rope_orig_max_pos: int
    tied_embeddings: int

    def pack(self) -> bytes:
        return CONFIG_STRUCT.pack(*astuple(self))

    @staticmethod
    def unpack(buf: bytes) -> "ModelConfig":
        return ModelConfig(*CONFIG_STRUCT.unpack(buf))


assert len(fields(ModelConfig)) == 16


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: int
    shape: tuple[int, ...]
    offset: int  # bytes from data_offset
    nbytes: int

    @property
    def numel(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def expected_tensors(cfg: ModelConfig) -> list[tuple[str, tuple[int, ...]]]:
    """Every tensor a Llama model.bin must contain, in file order, with its shape."""
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    out = [("model.embed_tokens.weight", (cfg.vocab_size, cfg.dim))]
    for i in range(cfg.n_layers):
        p = f"model.layers.{i}."
        out += [
            (p + "input_layernorm.weight", (cfg.dim,)),
            (p + "self_attn.q_proj.weight", (q_dim, cfg.dim)),
            (p + "self_attn.k_proj.weight", (kv_dim, cfg.dim)),
            (p + "self_attn.v_proj.weight", (kv_dim, cfg.dim)),
            (p + "self_attn.o_proj.weight", (cfg.dim, q_dim)),
            (p + "post_attention_layernorm.weight", (cfg.dim,)),
            (p + "mlp.gate_proj.weight", (cfg.hidden_dim, cfg.dim)),
            (p + "mlp.up_proj.weight", (cfg.hidden_dim, cfg.dim)),
            (p + "mlp.down_proj.weight", (cfg.dim, cfg.hidden_dim)),
        ]
    out.append(("model.norm.weight", (cfg.dim,)))
    if not cfg.tied_embeddings:
        out.append(("lm_head.weight", (cfg.vocab_size, cfg.dim)))
    return out


def pack_tensor_entry(t: TensorInfo) -> bytes:
    name = t.name.encode("utf-8")
    return (
        struct.pack("<H", len(name))
        + name
        + struct.pack("<II", t.dtype, len(t.shape))
        + struct.pack(f"<{len(t.shape)}Q", *t.shape)
        + struct.pack("<QQ", t.offset, t.nbytes)
    )


def validate_config(cfg: ModelConfig) -> None:
    ints = [cfg.dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim,
            cfg.hidden_dim, cfg.vocab_size, cfg.max_seq_len]
    if any(v <= 0 for v in ints):
        raise FormatError(f"config has a non-positive dimension: {cfg}")
    if cfg.n_heads % cfg.n_kv_heads != 0:
        raise FormatError(f"n_heads={cfg.n_heads} is not a multiple of n_kv_heads={cfg.n_kv_heads}")
    if cfg.rope_scaling_type not in (ROPE_SCALING_NONE, ROPE_SCALING_LLAMA3):
        raise FormatError(f"unknown rope_scaling_type={cfg.rope_scaling_type}")
    if cfg.tied_embeddings not in (0, 1):
        raise FormatError(f"tied_embeddings must be 0 or 1, got {cfg.tied_embeddings}")
    if not (cfg.norm_eps > 0 and cfg.rope_theta > 0):
        raise FormatError(f"norm_eps and rope_theta must be positive: {cfg}")


@dataclass
class LlmBin:
    path: str
    config: ModelConfig
    data_offset: int
    tensors: dict[str, TensorInfo]  # in file (table) order

    def array(self, name: str) -> np.ndarray:
        """Read-only memory-mapped view of a tensor with its real shape (f32/f16 only)."""
        t = self.tensors[name]
        if t.dtype not in DTYPE_NUMPY:
            raise TypeError(f"{name}: numpy cannot represent {DTYPE_NAME[t.dtype]}")
        return np.memmap(self.path, dtype=DTYPE_NUMPY[t.dtype], mode="r",
                         offset=self.data_offset + t.offset, shape=t.shape)


def read(path: str | os.PathLike) -> LlmBin:
    """Parse and fully validate a model.bin. Raises FormatError on any problem."""
    path = os.fspath(path)
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        prefix = f.read(PREFIX_STRUCT.size)
        if len(prefix) < PREFIX_STRUCT.size:
            raise FormatError(f"file too small ({file_size} bytes)")
        magic, version, reserved, data_offset = PREFIX_STRUCT.unpack(prefix)
        if magic != MAGIC:
            raise FormatError(f"bad magic {magic!r}; not a model.bin")
        if version != VERSION:
            raise FormatError(f"unsupported version {version} (this reader knows {VERSION})")
        if reserved != 0:
            raise FormatError(f"reserved field is {reserved}, expected 0")
        if data_offset % DATA_ALIGN != 0 or not (HEADER_SIZE <= data_offset <= file_size):
            raise FormatError(f"bad data_offset {data_offset} (file is {file_size} bytes)")
        f.seek(0)
        header = f.read(data_offset)

    cfg = ModelConfig.unpack(header[PREFIX_STRUCT.size:PREFIX_STRUCT.size + CONFIG_STRUCT.size])
    validate_config(cfg)
    (n_tensors,) = struct.unpack_from("<I", header, HEADER_SIZE - 4)

    # Walk the variable-length tensor table.
    tensors: dict[str, TensorInfo] = {}
    pos = HEADER_SIZE
    try:
        for _ in range(n_tensors):
            (name_len,) = struct.unpack_from("<H", header, pos); pos += 2
            name = header[pos:pos + name_len].decode("utf-8"); pos += name_len
            dtype, ndim = struct.unpack_from("<II", header, pos); pos += 8
            shape = struct.unpack_from(f"<{ndim}Q", header, pos); pos += 8 * ndim
            offset, nbytes = struct.unpack_from("<QQ", header, pos); pos += 16
            if name in tensors:
                raise FormatError(f"duplicate tensor {name}")
            tensors[name] = TensorInfo(name, dtype, tuple(shape), offset, nbytes)
    except struct.error as e:
        raise FormatError(f"tensor table runs past data_offset={data_offset}: {e}") from None

    data_size = file_size - data_offset
    for t in tensors.values():
        if t.dtype not in DTYPE_SIZE:
            raise FormatError(f"{t.name}: unknown dtype {t.dtype}")
        if t.nbytes != t.numel * DTYPE_SIZE[t.dtype]:
            raise FormatError(f"{t.name}: nbytes={t.nbytes}, expected {t.numel * DTYPE_SIZE[t.dtype]}")
        if t.offset % TENSOR_ALIGN != 0:
            raise FormatError(f"{t.name}: offset {t.offset} is not a multiple of {TENSOR_ALIGN}")
        if t.offset + t.nbytes > data_size:
            raise FormatError(f"{t.name}: ends at {t.offset + t.nbytes}, data section is {data_size} bytes")

    by_offset = sorted(tensors.values(), key=lambda t: t.offset)
    for a, b in zip(by_offset, by_offset[1:]):
        if a.offset + a.nbytes > b.offset:
            raise FormatError(f"{a.name} overlaps {b.name}")

    expected = dict(expected_tensors(cfg))
    missing = expected.keys() - tensors.keys()
    unexpected = tensors.keys() - expected.keys()
    if missing:
        raise FormatError(f"missing tensors: {sorted(missing)[:5]} ({len(missing)} total)")
    if unexpected:
        raise FormatError(f"unexpected tensors: {sorted(unexpected)[:5]} ({len(unexpected)} total)")
    for name, shape in expected.items():
        if tensors[name].shape != shape:
            raise FormatError(f"{name}: shape {tensors[name].shape}, expected {shape}")

    return LlmBin(path, cfg, data_offset, tensors)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    m = read(argv[1])
    print(f"{m.path}: version {VERSION}, data_offset {m.data_offset}, {len(m.tensors)} tensors")
    for f in fields(m.config):
        print(f"  {f.name:22} {getattr(m.config, f.name)}")
    total_params = sum(t.numel for t in m.tensors.values())
    total_bytes = sum(t.nbytes for t in m.tensors.values())
    print(f"  parameters: {total_params:,}   tensor bytes: {total_bytes:,}")
    for t in m.tensors.values():
        print(f"  {t.offset:>14,}  {DTYPE_NAME[t.dtype]:4} {str(list(t.shape)):16} {t.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
