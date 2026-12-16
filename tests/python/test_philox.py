"""Philox4x64-10 (src/runtime/philox.h, DESIGN.md D18) against numpy.random.Philox.

numpy ships its own implementation of the same algorithm (Philox4x64 with 10 rounds),
written independently of ours, so every block must match bit for bit. numpy increments
the counter *before* producing a block, so a numpy generator started at counter c - 1
produces the block for counter c first.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from helpers import write_report

MASK64 = (1 << 64) - 1
TWO_POW_M53 = 1.0 / 9007199254740992.0

# Fixed before running: a uniformity test fails only if p < 0.001.
KS_ALPHA = 1e-3


def as_int(words) -> int:
    """Little-endian 64-bit words -> int, numpy's convention for counter and key."""
    return sum(int(w) << (64 * i) for i, w in enumerate(words))


def numpy_generator(counter, key) -> np.random.Philox:
    """A numpy Philox whose first block is the one for `counter`."""
    return np.random.Philox(counter=(as_int(counter) - 1) % (1 << 256), key=as_int(key))


def numpy_block(counter, key) -> list[int]:
    return [int(x) for x in numpy_generator(counter, key).random_raw(4)]


def edge_words():
    return [0, 1, 2, (1 << 32) - 1, 1 << 32, 1 << 63, MASK64 - 1, MASK64]


def test_blocks_match_numpy(ops):
    rng = np.random.default_rng(20261216)
    cases = []
    edges = edge_words()
    for i, w in enumerate(edges):  # each edge value in every counter and key position
        cases.append(([w, 0, 0, 0], [0, 0]))
        cases.append(([0, w, 0, 0], [0, 0]))
        cases.append(([0, 0, w, 0], [0, 0]))
        cases.append(([0, 0, 0, w], [0, 0]))
        cases.append(([0, 0, 0, 0], [w, 0]))
        cases.append(([0, 0, 0, 0], [0, w]))
        cases.append(([w] * 4, [edges[-1 - i]] * 2))
    for _ in range(500):
        cases.append(([int(x) for x in rng.integers(0, MASK64, 4, dtype=np.uint64, endpoint=True)],
                      [int(x) for x in rng.integers(0, MASK64, 2, dtype=np.uint64, endpoint=True)]))
    bad = [(c, k) for c, k in cases if ops.philox4x64(c, k) != numpy_block(c, k)]
    assert not bad, f"{len(bad)} of {len(cases)} blocks differ, first: {bad[0]}"


@pytest.mark.parametrize("start", [
    [MASK64 - 2, 0, 0, 0],                  # word 0 carries into word 1
    [MASK64 - 1, MASK64, MASK64, 3],        # carry ripples through three words
    [MASK64 - 1, MASK64, MASK64, MASK64],   # the 256-bit counter wraps to 0
])
def test_consecutive_counters_match_numpy_across_carries(ops, start):
    n = 5
    key = [0x0123456789ABCDEF, 0xFEDCBA9876543210]
    raw = [int(x) for x in numpy_generator(start, key).random_raw(4 * n)]
    mine = []
    for i in range(n):
        c = (as_int(start) + i) % (1 << 256)
        mine += ops.philox4x64([(c >> (64 * j)) & MASK64 for j in range(4)], key)
    assert mine == raw


@pytest.mark.parametrize("seed,stream,step0", [
    (0, 0, 0),
    (42, 7, 1000),
    (MASK64, MASK64, MASK64 - 10_000),  # every input at its largest
])
def test_uniform_matches_numpy(ops, seed, stream, step0):
    """philox_uniform(seed, stream, step) is word 0 of block ({step, stream, 0, 0}, {seed, 0}),
    converted to [0, 1) exactly as numpy's Generator.random() converts a 64-bit word."""
    n = 10_000
    ours = ops.philox_uniform(seed, stream, step0, n)
    gen = np.random.Generator(numpy_generator([step0, stream, 0, 0], [seed, 0]))
    ref = gen.random(4 * n)[::4]  # word 0 of each of n consecutive blocks
    assert np.array_equal(ours, ref)
    assert ours.min() >= 0.0 and ours.max() < 1.0
    # The conversion is (x >> 11) * 2^-53: every value is a multiple of 2^-53.
    assert np.all(ours / TWO_POW_M53 == np.floor(ours / TWO_POW_M53))


def test_uniformity_ks(ops):
    """Kolmogorov-Smirnov test of the sampler's draws against U[0, 1).

    Draws along the step axis (one request generating many tokens), 1M per case, and
    along the stream axis (many requests at the same step), which goes through the
    block function one call at a time and so uses fewer draws. Seeds are fixed, so the
    test is deterministic; the p-values are recorded in build/reports.
    """
    rows = []
    failures = []

    def check(label, u):
        res = stats.kstest(u, "uniform")
        rows.append(f"{label:<66} {u.size:>9} {res.statistic:>12.3e} {res.pvalue:>10.4f}")
        if res.pvalue < KS_ALPHA:
            failures.append((label, res.pvalue))

    for seed, stream in [(0, 0), (12345, 1), (MASK64, MASK64)]:
        u = ops.philox_uniform(seed, stream, 0, 1_000_000)
        check(f"step axis: seed={seed} stream={stream}", u)

    # Negative control: at this n the test must reject a slightly non-uniform
    # distribution (u ** 1.05 moves the CDF by at most ~0.018), or passing means little.
    skewed = stats.kstest(u ** 1.05, "uniform")
    rows.append(f"{'control (must fail): last case, u ** 1.05':<66} {u.size:>9} "
                f"{skewed.statistic:>12.3e} {skewed.pvalue:>10.4f}")
    assert skewed.pvalue < KS_ALPHA

    n_streams = 20_000
    u = np.array([ops.philox4x64([5, s, 0, 0], [99, 0])[0] >> 11 for s in range(n_streams)],
                 dtype=np.float64) * TWO_POW_M53
    check("stream axis: seed=99 step=5", u)

    write_report("philox_uniformity_ks",
                 f"KS test vs U[0,1); fails if p < {KS_ALPHA}\n"
                 f"{'case':<66} {'n':>9} {'D':>12} {'p':>10}", rows)
    assert not failures, failures
