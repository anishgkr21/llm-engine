"""Greedy generation on the GPU model (DESIGN.md D26 16d): rule 4 of D26's accuracy rule.

llm::generate_greedy runs the same loop for CpuModel and GpuModel (llm::LanguageModel);
on the GPU the forward pass runs on the device and the argmax on the host. Rule 4: on
test_generate.py's cases (Llama: short, paragraph, unicode; TinyLlama: short), 32 greedy
tokens equal HF generate token for token, including where it stops, and llm_generate --gpu
streams the same text for Llama short. Any divergence fails; D26 says we then stop and
analyze before changing anything.

Each case's table (our id, HF id, both top-2 gaps, the token text) and both texts go to
build/reports/generate_gpu_*.txt. All HF runs and the CLI run happen before this process
uploads the model. A fast test on a tiny checkpoint checks the shared loop itself.

Tests are parametrized only over cases that exist, so a GPU run has no skips here:
the CLI test runs for Llama only (TinyLlama has no byte-level tokenizer.bin, D16), and
there a missing tokenizer or llm_generate fails the test on LLM_CUDA=1 runs.
Without the CUDA build these skip; with LLM_CUDA=1 they fail.
"""

from __future__ import annotations

import gc
import subprocess

import numpy as np
import pytest

import convert
import convert_tokenizer as ct
from cops import cuda_unavailable
from helpers import PROMPTS, encode, hf_snapshot, make_checkpoint, write_report
from test_generate import CASES, MAX_NEW, MILESTONE, cli_exe, run_hf_generate

pytestmark = pytest.mark.cuda

CLI_MODELS = ["meta-llama/Llama-3.2-1B"]  # byte-level BPE: tokenizer.bin exists (D16)
GEN_CASES = [(repo, p) for repo, ps in CASES.items() for p in ps]
short = lambda repo: repo.split("/")[1]


def test_tiny_gpu_greedy_is_the_forward_argmax_loop(cuda_ops, tmp_path):
    """The shared loop on the GPU model: prefill, then one token at a time, each the argmax
    of the last logits (lowest index on ties, as torch.argmax and numpy)."""
    src = make_checkpoint(tmp_path / "hf")
    (src / "model-00000-of-00001.safetensors").rename(src / "model.safetensors")
    convert.convert(src, tmp_path / "model.bin", log=None)
    prompt, n = [1, 4, 7, 2], 10
    with cuda_ops.model(tmp_path / "model.bin", max_seq=64) as m:
        toks, gaps, stopped = m.generate_greedy(prompt, n, [])
        m.reset()
        want, logits = [], m.forward(prompt, 0)[0]
        for step in range(n):
            want.append(int(np.argmax(logits)))
            if step + 1 < n:
                logits = m.forward([want[-1]], len(prompt) + step)[0]
        assert toks == want and not stopped and len(gaps) == n
        assert m.cache_length == len(prompt) + n - 1  # the last token is never fed back
        # A stop id ends generation after it is emitted.
        toks2, _, stopped2 = m.generate_greedy(prompt, n, [want[2]])
        assert toks2 == want[:want.index(want[2]) + 1] and stopped2


class GpuGeneration:
    def __init__(self, repo, prompts, hf, model, hf_tok, cli):
        self.repo, self.prompts, self.hf, self.model, self.hf_tok, self.cli = repo, prompts, hf, model, hf_tok, cli
        self.short_name = repo.split("/")[1]


@pytest.fixture(scope="module")
def gpu_generation(request, cuda_ops, converted_model, tmp_path_factory):
    """Parametrized indirectly with the repo, so each test lists only its real cases."""
    repo = request.param
    try:
        snap = hf_snapshot(repo)
    except Exception:
        pytest.skip(f"{repo} is not in the local Hugging Face cache")
    from transformers import AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(snap)
    tmp = tmp_path_factory.mktemp("gpugen")
    prompts = {p: encode(snap, PROMPTS[p]) for p in CASES[repo]}
    hf = {p: run_hf_generate(snap, ids, tmp / f"hf_{p}.json") for p, ids in prompts.items()}
    _, model_bin = converted_model(repo)

    cli = None
    if repo in CLI_MODELS:  # a TokenizerError here is an error, not a skip
        ct.convert(snap, tmp / "tokenizer.bin")
        exe = cli_exe()
        if exe is not None:
            r = subprocess.run([str(exe), "--model", str(model_bin), "--tokenizer", str(tmp / "tokenizer.bin"),
                                "--tokens", ",".join(map(str, prompts[MILESTONE])), "--max-new", str(MAX_NEW),
                                "--gpu"], capture_output=True)
            cli = (r.returncode, r.stdout, r.stderr.decode("utf-8", "replace"))

    gc.collect()
    model = cuda_ops.model(model_bin, max_seq=2048)
    yield GpuGeneration(repo, prompts, hf, model, hf_tok, cli)
    model.close()
    gc.collect()


@pytest.mark.parametrize("gpu_generation,prompt", GEN_CASES, indirect=["gpu_generation"], scope="module",
                         ids=[f"{short(r)}-{p}" for r, p in GEN_CASES])
def test_gpu_greedy_tokens_match_hf_generate(gpu_generation, prompt):
    g = gpu_generation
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
    summary = [f"prompt ({len(ids)} tokens): {PROMPTS[prompt]!r}",
               f"result: {'MATCH' if first_bad is None else f'first mismatch at step {first_bad}'}; "
               f"{len(ours)} tokens ours (GPU), {len(want)} HF; stopped at EOS: {bool(stopped)}",
               f"smallest top-2 gap: ours {min(gaps):.4f}, HF {min(hf['top2_gaps']):.4f}",
               f"HF text:  {g.hf_tok.decode(want, clean_up_tokenization_spaces=False)!r}",
               f"GPU text: {g.hf_tok.decode(ours, clean_up_tokenization_spaces=False)!r}"]
    write_report(f"generate_gpu_{g.short_name}_{prompt}",
                 "\n".join(summary) + f"\n\n{'step':>4} {'ours':>7} {'HF':>7} {'gap_ours':>9} {'gap_HF':>9}  token",
                 rows)
    assert first_bad is None, f"first mismatch at step {first_bad}: ours {ours[first_bad:first_bad + 3]}, " \
                              f"HF {want[first_bad:first_bad + 3]}"


@pytest.mark.parametrize("gpu_generation", CLI_MODELS, indirect=True, scope="module", ids=[short(r) for r in CLI_MODELS])
def test_cli_gpu_streams_the_same_text(gpu_generation):
    g = gpu_generation
    if g.cli is None:
        cuda_unavailable("llm_generate is not built")  # fails on LLM_CUDA=1 runs
    code, out, err = g.cli
    write_report(f"generate_gpu_cli_{g.short_name}_{MILESTONE}", "llm_generate --gpu stdout:",
                 [out.decode("utf-8", "replace"), "stderr:", err])
    assert code == 0, err
    assert "device: GPU" in err.splitlines()
    want = g.hf[MILESTONE]["generated"]
    ids_line = [line for line in err.splitlines() if line.startswith("generated ")][-1]
    assert [int(x) for x in ids_line.split(":")[1].split()] == want
    gen_text = g.hf_tok.decode(want, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    assert out.decode("utf-8").replace("\r\n", "\n") == PROMPTS[MILESTONE] + gen_text + "\n"


@pytest.mark.parametrize("gpu_generation", list(CASES), indirect=True, scope="module", ids=[short(r) for r in CASES])
def test_gpu_generate_errors_reach_python(gpu_generation):
    from cops import OpError
    m = gpu_generation.model
    with pytest.raises(OpError, match="exceed max_seq 2048"):
        m.generate_greedy([1] * 2000, 100, [])
    with pytest.raises(OpError, match="need a prompt"):
        m.generate_greedy([], 4, [])
