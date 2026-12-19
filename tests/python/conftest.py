import gc
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
# Make tools/ importable (convert.py, llmbin.py) without packaging it.
sys.path.insert(0, str(REPO / "tools"))

# Fixtures that convert a real 1B checkpoint, run HF on it, or load it into the
# engine. Any test using one is marked slow, so `pytest -m "not slow"` stays fast.
SLOW_FIXTURES = {"converted_model", "hf_reference", "engine", "generation"}


def pytest_collection_modifyitems(config, items):
    for item in items:
        if SLOW_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.slow)


@pytest.fixture(scope="session")
def converted_model(tmp_path_factory):
    """converted_model(repo) -> (hf_snapshot_dir, model.bin path).

    Converts each real checkpoint at most once per test session, and deletes the
    multi-GB outputs at the end. Skips if the checkpoint is not in the local HF cache.
    """
    import convert
    from helpers import hf_snapshot

    cache: dict = {}

    def get(repo: str):
        if repo not in cache:
            try:
                src = hf_snapshot(repo)  # the pinned revision (D1)
            except Exception:
                pytest.skip(f"{repo} is not in the local Hugging Face cache")
            out = tmp_path_factory.mktemp("real") / "model.bin"
            convert.convert(src, out, log=None)
            cache[repo] = (src, out)
        return cache[repo]

    yield get
    gc.collect()  # release numpy memory maps so Windows can delete the files
    for _, out in cache.values():
        out.unlink(missing_ok=True)


@pytest.fixture(scope="session")
def ops():
    """The C ops bridge (build/libllm_ops), through tests/python/cops.py."""
    import cops
    path = cops.find_library()
    if path is None:
        pytest.skip("llm_ops is not built; run cmake --build build first")
    return cops.Ops(path)


@pytest.fixture(scope="session")
def cuda_ops():
    """The CUDA ops bridge (build/libllm_cuda_ops.so, D22). Skips without the CUDA
    build; fails instead when LLM_CUDA=1."""
    import cops
    path = cops.find_cuda_library()
    if path is None:
        cops.cuda_unavailable(f"llm_cuda_ops is not built in {cops.BUILD}")
    return cops.CudaOps(path)


@pytest.fixture(scope="session")
def hf_reference(tmp_path_factory):
    """hf_reference(repo, prompt_name) -> helpers.Reference.

    Runs the HF reference dumper once per (model, prompt) per test session, in a
    separate process. Skips if the checkpoint is not in the local HF cache.
    """
    from helpers import PROMPTS, Reference, encode, hf_snapshot, run_hf_reference

    cache: dict = {}

    def get(repo: str, prompt: str):
        key = (repo, prompt)
        if key not in cache:
            try:
                snap = hf_snapshot(repo)
            except Exception:
                pytest.skip(f"{repo} is not in the local Hugging Face cache")
            ids = encode(snap, PROMPTS[prompt])
            out = tmp_path_factory.mktemp("hfref")
            cache[key] = Reference(run_hf_reference(snap, ids, out))
        return cache[key]

    return get
