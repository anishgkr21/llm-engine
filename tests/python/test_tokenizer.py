"""tokenizer.bin (tools/convert_tokenizer.py) and the C++ decoder (src/model/tokenizer.cpp)
vs Hugging Face's tokenizer (DESIGN.md D16).

The real-tokenizer tests need only tokenizer.json from the local HF cache (no weights),
so they are fast and not marked slow.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import convert_tokenizer as ct
import cops
from helpers import PROMPTS, hf_snapshot

LLAMA = "meta-llama/Llama-3.2-1B"
TINYLLAMA = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
B2U = ct.bytes_to_unicode()


def _bl(b: bytes) -> str:
    """bytes -> how a byte-level BPE vocabulary writes them."""
    return "".join(B2U[x] for x in b)


def write_hf_dir(d, vocab: dict[str, int], added=(), vocab_size=None, gen=None, decoder="ByteLevel"):
    d.mkdir(parents=True, exist_ok=True)
    tj = {"model": {"type": "BPE", "vocab": vocab, "merges": []}, "decoder": {"type": decoder},
          "added_tokens": [dict(id=i, content=c, special=s) for i, c, s in added]}
    (d / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
    cfg = {} if vocab_size is None else {"vocab_size": vocab_size}
    (d / "config.json").write_text(json.dumps(cfg))
    if gen is not None:
        (d / "generation_config.json").write_text(json.dumps(gen))
    return d


# ---------------------------------------------------------------- synthetic tokenizers

def test_byte_alphabet_is_a_bijection_and_matches_gpt2():
    assert len(B2U) == 256 and len(set(B2U.values())) == 256
    assert B2U[ord("a")] == "a" and B2U[ord(" ")] == "Ġ" and B2U[ord("\n")] == "Ċ"
    from tokenizers.pre_tokenizers import ByteLevel  # HF's Rust implementation
    assert set(B2U.values()) == set(ByteLevel.alphabet())


def test_convert_synthetic_tokenizer_and_decode_in_cpp(ops, tmp_path):
    vocab = {_bl(b"Caf"): 0, _bl(b"\xc3"): 1, _bl(b"\xa9"): 2, _bl(b" world"): 3, _bl(b"\n"): 4}
    src = write_hf_dir(tmp_path / "hf", vocab, added=[(5, "<|bos|>", True), (6, "<x>", False)],
                       vocab_size=7, gen={"bos_token_id": 5, "eos_token_id": [5, 6]})
    tok = ct.convert(src, tmp_path / "tok.bin")
    assert tok.tokens == [b"Caf", b"\xc3", b"\xa9", b" world", b"\n", b"<|bos|>", b"<x>"]
    assert tok.special == [False] * 5 + [True, False]
    assert tok.bos_id == 5 and tok.eos_ids == [5, 6]
    with cops.Tokenizer(ops, tmp_path / "tok.bin") as t:
        assert t.n_tokens == 7
        assert t.decode([5, 0, 1, 2, 3, 4]) == b"<|bos|>Caf\xc3\xa9 world\n"
        assert t.decode([5, 0, 1, 2, 6], skip_special=True) == "Café<x>".encode()
        assert t.stream_decode([0, 1, 2, 3]) == [b"Caf", b"", "é".encode(), b" world", b""]


@pytest.mark.parametrize("case, match", [
    ("gap", "1 ids have no token"),
    ("sentencepiece", "only byte-level BPE"),
    ("vocab_size", "config.json vocab_size is 9"),
    ("eos_range", "outside the vocabulary"),
    ("not_byte_level", "not in the byte-level alphabet"),
])
def test_converter_rejects(tmp_path, case, match):
    vocab = {"a": 0, "b": 2} if case == "gap" else {"a": 0, "b": 1}
    if case == "not_byte_level":
        vocab = {"a": 0, "▁b": 1}  # SentencePiece's word marker is not a byte-level char
    src = write_hf_dir(tmp_path / "hf", vocab,
                       vocab_size=9 if case == "vocab_size" else None,
                       gen={"eos_token_id": 7} if case == "eos_range" else None,
                       decoder="Sequence" if case == "sentencepiece" else "ByteLevel")
    with pytest.raises(ct.TokenizerError, match=match):
        ct.convert(src, tmp_path / "tok.bin")


def test_cpp_rejects_bad_tokenizer_file(ops, tmp_path):
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"LLMENG\0\0" + b"\0" * 40)  # a model.bin magic
    with pytest.raises(cops.OpError, match="bad magic"):
        cops.Tokenizer(ops, bad)


# ---------------------------------------------------------------- the real Llama 3 tokenizer

@pytest.fixture(scope="module")
def llama(ops, tmp_path_factory):
    """(HF tokenizer, our C++ tokenizer, converted Tokenizer data, snapshot dir)."""
    try:
        snap = hf_snapshot(LLAMA)
    except Exception:
        pytest.skip(f"{LLAMA} is not in the local Hugging Face cache")
    from transformers import AutoTokenizer
    out = tmp_path_factory.mktemp("tok") / "tokenizer.bin"
    data = ct.convert(snap, out)
    hf = AutoTokenizer.from_pretrained(snap)
    with cops.Tokenizer(ops, out) as ours:
        yield hf, ours, data, snap


def test_llama_header_matches_hf(llama):
    hf, ours, data, snap = llama
    gen = json.loads((snap / "generation_config.json").read_text())
    assert ours.n_tokens == len(data.tokens) == 128256 == len(hf)
    assert data.bos_id == hf.bos_token_id == 128000
    assert data.eos_ids == [gen["eos_token_id"]] == [128001]
    special = {i for i, s in enumerate(data.special) if s}
    assert special == set(hf.all_special_ids) | {i for i, t in hf.added_tokens_decoder.items() if t.special}
    assert len(special) == 256


def test_every_token_decodes_like_hf(llama):
    """For each of the 128256 ids: where the token's bytes are valid UTF-8 on their own,
    our bytes equal HF's decoded text exactly; where they are not (part of a multi-byte
    character), HF shows a replacement character."""
    hf, _, data, _ = llama
    texts = hf.batch_decode([[i] for i in range(len(data.tokens))], clean_up_tokenization_spaces=False)
    partial, bad = 0, []
    for i, (b, text) in enumerate(zip(data.tokens, texts)):
        try:
            if b.decode("utf-8") != text:
                bad.append((i, b, text))
        except UnicodeDecodeError:
            partial += 1
            if "�" not in text:
                bad.append((i, b, text))
    assert not bad, bad[:5]
    assert partial > 0  # the vocabulary really does contain partial characters
    print(f"\n{len(data.tokens) - partial} tokens decode exactly; {partial} are partial UTF-8")


@pytest.mark.parametrize("prompt", list(PROMPTS))
def test_prompts_round_trip(llama, prompt):
    hf, ours, _, _ = llama
    text = PROMPTS[prompt]
    ids = hf.encode(text)
    assert ids[0] == 128000
    assert ours.decode(ids, skip_special=True).decode("utf-8") == text
    assert ours.decode(ids, skip_special=True).decode("utf-8") == hf.decode(
        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    assert ours.decode(ids).decode("utf-8") == hf.decode(ids, clean_up_tokenization_spaces=False)
    assert ours.decode(ids).startswith(b"<|begin_of_text|>")


def test_streaming_never_splits_a_character(llama):
    hf, ours, data, _ = llama
    ids = hf.encode(PROMPTS["unicode"])
    chunks = ours.stream_decode(ids, skip_special=True)
    assert b"".join(chunks) == ours.decode(ids, skip_special=True)
    for c in chunks:
        c.decode("utf-8")  # every chunk is complete UTF-8 on its own
    held = [i for i, t in zip(ids, chunks) if data.tokens[i] and not data.special[i] and t == b""]
    assert held, "the prompt should contain a token that ends mid-character"


def test_streaming_equals_decode_on_random_sequences(llama):
    """Random ids, biased towards partial-character tokens, including orders that are
    not valid UTF-8: the stream output always concatenates to decode()."""
    _, ours, data, _ = llama
    partial = [i for i, b in enumerate(data.tokens) if not data.special[i] and _is_partial(b)]
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(1, 25))
        ids = np.where(rng.random(n) < 0.5, rng.choice(partial, n), rng.integers(0, len(data.tokens), n))
        chunks = ours.stream_decode(ids)
        full = b"".join(chunks)
        assert full == ours.decode(ids)
        # A chunk may end mid-sequence only if the next byte cannot continue it (the
        # sequence is already broken, so waiting would gain nothing); only the final
        # flush may end in a sequence that more bytes could still have completed.
        pos = 0
        for c in chunks[:-1]:
            pos += len(c)
            if _ends_incomplete(c):
                assert pos < len(full) and full[pos] & 0xC0 != 0x80, (ids.tolist(), c)


def _is_partial(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


def _ends_incomplete(b: bytes) -> bool:
    """True if b ends with a lead byte still waiting for continuation bytes."""
    for back in range(1, min(3, len(b)) + 1):
        c = b[-back]
        if c & 0xC0 == 0x80:
            continue
        need = 2 if c & 0xE0 == 0xC0 else 3 if c & 0xF0 == 0xE0 else 4 if c & 0xF8 == 0xF0 else 0
        return need > back
    return False


def test_tinyllama_tokenizer_is_rejected_clearly(tmp_path):
    try:
        snap = hf_snapshot(TINYLLAMA)
    except Exception:
        pytest.skip(f"{TINYLLAMA} is not in the local Hugging Face cache")
    with pytest.raises(ct.TokenizerError, match="only byte-level BPE tokenizers"):
        ct.convert(snap, tmp_path / "tok.bin")
