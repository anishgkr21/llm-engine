"""Phase 1 milestone: greedy generation token-for-token equal to Hugging Face
(DESIGN.md D15, D17).

HF reference: model.generate(do_sample=False, max_new_tokens=32) in fp32 eager mode,
run in a subprocess (tests/python/hf_generate.py). Ours: llm::generate_greedy through
the C bridge, and the llm_generate command-line program. Both stop at EOS.

Each case's table (our id, HF id, both top-2 logit gaps, the token text) and the
generated text are written to build/reports/generate_*.txt. Order matters for RAM:
all HF runs and the CLI run happen before this process loads the ~5 GB model.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
from pathlib import Path

import pytest

import convert_tokenizer as ct
import cops
from helpers import PROMPTS, encode, hf_snapshot, write_report

MAX_NEW = 32
MILESTONE = "short"  # "The capital of France is"
CASES = {
    "meta-llama/Llama-3.2-1B": ["short", "paragraph", "unicode"],
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": ["short"],
}
HF_GENERATE = Path(__file__).with_name("hf_generate.py")


def run_hf_generate(snap: Path, ids: list[int], out: Path) -> dict:
    r = subprocess.run([sys.executable, str(HF_GENERATE), "--model", str(snap), "--tokens",
                        ",".join(map(str, ids)), "--max-new", str(MAX_NEW), "--out", str(out)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"hf_generate.py failed:\n{r.stderr[-4000:]}")
    return json.loads(out.read_text())


def cli_exe() -> Path | None:
    build = cops.find_library().parent
    for name in ("llm_generate.exe", "llm_generate"):
        if (build / name).is_file():
            return build / name
    return None


class Generation:
    def __init__(self, repo, prompts, hf, model, tokenizer, hf_tok, cli):
        self.repo, self.prompts, self.hf, self.model = repo, prompts, hf, model
        self.tokenizer, self.hf_tok, self.cli = tokenizer, hf_tok, cli
        self.short_name = repo.split("/")[1]


@pytest.fixture(scope="module", params=list(CASES), ids=[r.split("/")[1] for r in CASES])
def generation(request, ops, converted_model, tmp_path_factory):
    repo = request.param
    try:
        snap = hf_snapshot(repo)
    except Exception:
        pytest.skip(f"{repo} is not in the local Hugging Face cache")
    from transformers import AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(snap)
    tmp = tmp_path_factory.mktemp("gen")
    prompts = {p: encode(snap, PROMPTS[p]) for p in CASES[repo]}
    hf = {p: run_hf_generate(snap, ids, tmp / f"hf_{p}.json") for p, ids in prompts.items()}
    _, model_bin = converted_model(repo)

    tok_path, cli = None, None
    try:
        ct.convert(snap, tmp / "tokenizer.bin")
        tok_path = tmp / "tokenizer.bin"
    except ct.TokenizerError:
        pass  # TinyLlama: not byte-level BPE (D16); compared by ids only
    if tok_path and cli_exe():
        ids = prompts[MILESTONE]
        r = subprocess.run([str(cli_exe()), "--model", str(model_bin), "--tokenizer", str(tok_path),
                            "--tokens", ",".join(map(str, ids)), "--max-new", str(MAX_NEW)],
                           capture_output=True)
        cli = (r.returncode, r.stdout, r.stderr.decode("utf-8", "replace"))

    gc.collect()
    model = cops.Model(ops, model_bin, max_seq=2048)
    tokenizer = cops.Tokenizer(ops, tok_path) if tok_path else None
    yield Generation(repo, prompts, hf, model, tokenizer, hf_tok, cli)
    model.close()
    if tokenizer:
        tokenizer.close()
    gc.collect()


@pytest.mark.parametrize("prompt", sorted({p for ps in CASES.values() for p in ps}))
def test_greedy_tokens_match_hf_generate(generation, prompt):
    g = generation
    if prompt not in g.prompts:
        pytest.skip(f"{prompt} is not a generation case for {g.short_name}")
    ids, hf = g.prompts[prompt], g.hf[prompt]
    stop = [hf["eos_token_id"]] if isinstance(hf["eos_token_id"], int) else hf["eos_token_id"]
    ours, gaps, stopped = g.model.generate_greedy(ids, MAX_NEW, stop)

    want = hf["generated"]
    rows = []
    for i in range(max(len(ours), len(want))):
        o = ours[i] if i < len(ours) else None
        w = want[i] if i < len(want) else None
        text = g.hf_tok.decode([w if w is not None else o], clean_up_tokenization_spaces=False)
        og = f"{gaps[i]:9.4f}" if i < len(gaps) else f"{'-':>9}"
        hg = f"{hf['top2_gaps'][i]:9.4f}" if i < len(hf["top2_gaps"]) else f"{'-':>9}"
        rows.append(f"{i:4d} {str(o):>7} {str(w):>7} {og} {hg}  {'' if o == w else 'MISMATCH  '}{text!r}")
    first_bad = next((i for i, (o, w) in enumerate(zip(ours, want)) if o != w), None)
    if first_bad is None and len(ours) != len(want):
        first_bad = min(len(ours), len(want))
    hf_text = g.hf_tok.decode(want, clean_up_tokenization_spaces=False)
    summary = [f"prompt ({len(ids)} tokens): {PROMPTS[prompt]!r}",
               f"result: {'MATCH' if first_bad is None else f'first mismatch at step {first_bad}'}; "
               f"{len(ours)} tokens ours, {len(want)} HF; stopped at EOS: {bool(stopped)}",
               f"smallest top-2 gap: ours {min(gaps):.4f}, HF {min(hf['top2_gaps']):.4f}",
               f"HF text: {hf_text!r}"]
    if g.tokenizer is not None:
        chunks = g.tokenizer.stream_decode(ours, skip_special=True)
        ours_text = b"".join(chunks).decode("utf-8", "replace")
        summary.append(f"our text (C++ StreamDecoder): {ours_text!r}")
    write_report(f"generate_{g.short_name}_{prompt}",
                 "\n".join(summary) + f"\n\n{'step':>4} {'ours':>7} {'HF':>7} {'gap_ours':>9} {'gap_HF':>9}  token",
                 rows)
    assert first_bad is None, f"first mismatch at step {first_bad}: ours {ours[first_bad:first_bad + 3]}, " \
                              f"HF {want[first_bad:first_bad + 3]}"
    if g.tokenizer is not None:
        assert ours_text == g.hf_tok.decode(want, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def test_cli_streams_the_same_text(generation):
    g = generation
    if g.cli is None:
        pytest.skip("no tokenizer.bin for this model, or llm_generate is not built")
    code, out, err = g.cli
    assert code == 0, err
    want = g.hf[MILESTONE]["generated"]
    ids_line = [l for l in err.splitlines() if l.startswith("generated ")][-1]
    assert [int(x) for x in ids_line.split(":")[1].split()] == want
    prompt_text = PROMPTS[MILESTONE]
    gen_text = g.hf_tok.decode(want, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    assert out.decode("utf-8").replace("\r\n", "\n") == prompt_text + gen_text + "\n"


def test_generate_errors_reach_python(generation):
    m = generation.model
    with pytest.raises(cops.OpError, match="exceed max_seq 2048"):
        m.generate_greedy([1] * 2000, 100, [])
    with pytest.raises(cops.OpError, match="need a prompt"):
        m.generate_greedy([], 4, [])
