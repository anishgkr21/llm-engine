"""Convert a Hugging Face byte-level BPE tokenizer (Llama 3) to tokenizer.bin (DESIGN.md D16).

    python tools/convert_tokenizer.py --model meta-llama/Llama-3.2-1B --out weights/llama-3.2-1b.tokenizer.bin

tokenizer.bin holds what the C++ engine needs to *decode*: for every token id, its
raw bytes and whether it is a special token, plus the BOS and EOS ids. Encoding stays
in Python for Phase 1 (D3). Only the standard library is used.

Format, version 1, little-endian:
    magic     8 bytes  b"LLMTOK\\0\\0"
    version   u32      1
    n_tokens  u32      ids are 0 .. n_tokens-1, every one present
    bos_id    i32      -1 if none
    n_eos     u32
    eos_ids   i32[n_eos]
    then, for id = 0 .. n_tokens-1:
        flags u8       bit 0: special token (e.g. <|begin_of_text|>)
        len   u16      number of bytes
        bytes u8[len]  the token's raw bytes; may be part of a multi-byte UTF-8 character
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

MAGIC = b"LLMTOK\0\0"
VERSION = 1
FLAG_SPECIAL = 1
HEADER = struct.Struct("<8sIIiI")  # magic, version, n_tokens, bos_id, n_eos
HF_PATTERNS = ["config.json", "generation_config.json", "tokenizer.json"]


class TokenizerError(Exception):
    pass


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte <-> printable-character table, which byte-level BPE vocabularies are
    written in: printable bytes map to themselves, the other 68 to chr(256 + k)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


UNICODE_TO_BYTE = {c: b for b, c in bytes_to_unicode().items()}


def token_bytes(token: str) -> bytes:
    """A byte-level BPE vocabulary entry -> its raw bytes."""
    try:
        return bytes(UNICODE_TO_BYTE[ch] for ch in token)
    except KeyError as e:
        raise TokenizerError(f"token {token!r}: character {e.args[0]!r} is not in the byte-level alphabet")


@dataclass
class Tokenizer:
    tokens: list[bytes]
    special: list[bool]
    bos_id: int = -1
    eos_ids: list[int] = field(default_factory=list)


def _ids(v) -> list[int]:
    if v is None:
        return []
    return [int(x) for x in (v if isinstance(v, list) else [v])]


def from_hf(model_dir: Path) -> Tokenizer:
    tj = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    model, decoder = tj.get("model") or {}, tj.get("decoder") or {}
    if model.get("type") != "BPE" or decoder.get("type") != "ByteLevel":
        raise TokenizerError(
            f"only byte-level BPE tokenizers (Llama 3) are supported; this one has model "
            f"{model.get('type')!r} and decoder {decoder.get('type')!r}")
    by_id: dict[int, tuple[bytes, bool]] = {}
    for tok, i in model["vocab"].items():
        if i in by_id:
            raise TokenizerError(f"id {i} appears twice in the vocabulary")
        by_id[i] = (token_bytes(tok), False)
    for a in tj.get("added_tokens", []):
        # Added tokens are literal text (not in the byte alphabet); they replace any
        # vocabulary entry with the same id, as in the HF tokenizer.
        by_id[int(a["id"])] = (a["content"].encode("utf-8"), bool(a.get("special")))
    n = max(by_id) + 1
    missing = [i for i in range(n) if i not in by_id]
    if missing:
        raise TokenizerError(f"{len(missing)} ids have no token, first {missing[:5]}")
    for i, (b, _) in by_id.items():
        if len(b) > 0xFFFF:
            raise TokenizerError(f"token {i} is {len(b)} bytes")

    config = json.loads((model_dir / "config.json").read_text())
    if config.get("vocab_size") not in (None, n):
        raise TokenizerError(f"tokenizer has {n} ids but config.json vocab_size is {config['vocab_size']}")
    gen_path = model_dir / "generation_config.json"
    gen = json.loads(gen_path.read_text()) if gen_path.exists() else {}
    bos = _ids(gen.get("bos_token_id", config.get("bos_token_id")))
    eos = _ids(gen.get("eos_token_id", config.get("eos_token_id")))
    for i in bos + eos:
        if not 0 <= i < n:
            raise TokenizerError(f"BOS/EOS id {i} outside the vocabulary")
    return Tokenizer([by_id[i][0] for i in range(n)], [by_id[i][1] for i in range(n)],
                     bos[0] if bos else -1, eos)


def write(tok: Tokenizer, out: Path) -> None:
    tmp = Path(str(out) + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "wb") as f:
        f.write(HEADER.pack(MAGIC, VERSION, len(tok.tokens), tok.bos_id, len(tok.eos_ids)))
        f.write(struct.pack(f"<{len(tok.eos_ids)}i", *tok.eos_ids))
        for b, special in zip(tok.tokens, tok.special):
            f.write(struct.pack("<BH", FLAG_SPECIAL if special else 0, len(b)))
            f.write(b)
    os.replace(tmp, out)


def read(path: Path) -> Tokenizer:
    """Independent reader, used to check files after writing and in tests."""
    data = Path(path).read_bytes()
    if len(data) < HEADER.size:
        raise TokenizerError("file too small")
    magic, version, n, bos, n_eos = HEADER.unpack_from(data, 0)
    if magic != MAGIC:
        raise TokenizerError("bad magic; not a tokenizer.bin")
    if version != VERSION:
        raise TokenizerError(f"unsupported version {version}")
    pos = HEADER.size
    eos = list(struct.unpack_from(f"<{n_eos}i", data, pos))
    pos += 4 * n_eos
    tokens, special = [], []
    for _ in range(n):
        flags, length = struct.unpack_from("<BH", data, pos)
        pos += 3
        tokens.append(data[pos:pos + length])
        special.append(bool(flags & FLAG_SPECIAL))
        pos += length
    if pos != len(data):
        raise TokenizerError(f"{len(data) - pos} trailing bytes")
    return Tokenizer(tokens, special, bos, eos)


def convert(model_dir: Path, out: Path) -> Tokenizer:
    tok = from_hf(model_dir)
    write(tok, out)
    if read(out) != tok:
        raise TokenizerError("re-read of the written file does not match")
    return tok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="local HF model directory or Hugging Face repo id")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    model_dir = Path(args.model)
    if not model_dir.is_dir():
        from huggingface_hub import snapshot_download
        model_dir = Path(snapshot_download(args.model, allow_patterns=HF_PATTERNS))
    try:
        tok = convert(model_dir, args.out)
    except TokenizerError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    n_special = sum(tok.special)
    print(f"wrote {args.out}: {len(tok.tokens)} tokens ({n_special} special), bos {tok.bos_id}, "
          f"eos {tok.eos_ids}, {args.out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
