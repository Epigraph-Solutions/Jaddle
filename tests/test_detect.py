"""Tests for the structure detector, jaddle.jaddle_detect."""

import sys

import numpy as np
import pytest

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from test_lagrange import gap, reference  # noqa: E402
from test_mip import disjoint_paths, knapsack  # noqa: E402

from jaddle import jaddle_detect as jd  # noqa: E402
from jaddle import jaddle_lagrange as jlag  # noqa: E402


def check_valid(mip, d):
    """Every column in one block; every block row inside its block; every
    linking row across two or more blocks."""
    n = mip.c.size
    cols = np.concatenate(d.blocks)
    assert np.array_equal(np.sort(cols), np.arange(n))
    block_of = np.empty(n, np.int64)
    for k, c in enumerate(d.blocks):
        block_of[c] = k
    for k, rows in enumerate(d.block_rows):
        for r in rows:
            assert np.all(block_of[mip.A[r].indices] == k)
    for r in d.linking:
        assert np.unique(block_of[mip.A[r].indices]).size > 1


def test_row_kinds():
    mip, _ = gap(agents=3, jobs=5)
    kinds = jd.row_kinds(mip)
    assert all(jd.ROW_KINDS[k] == "partition" for k in kinds[: mip.n_eq])
    assert all(jd.ROW_KINDS[k] == "knapsack" for k in kinds[mip.n_eq:])


def test_detects_the_nets_and_both_gap_forms():
    paths = disjoint_paths()
    best = jd.detect(paths)[0]
    check_valid(paths, best.decomposition)
    assert best.stats["blocks"] == 6 and best.stats["linking_rows"] == 36
    mip, _ = gap(agents=6, jobs=30)
    found = jd.detect(mip)
    for c in found:
        check_valid(mip, c.decomposition)
    shapes = {(c.stats["blocks"], c.stats["linking_rows"]) for c in found}
    assert (30, 6) in shapes and (6, 30) in shapes  # by job and by agent
    # Ranked for a Lagrangian, the agents' knapsacks win.
    assert jd.detect(mip, objective="lagrange")[0].stats["blocks"] == 6


def test_gap_bound_from_detected_structure_beats_lp():
    gains = []
    for seed in range(3):
        mip, _ = gap(agents=6, jobs=30, seed=seed)
        opt, lp = reference(mip)
        res = jlag.lagrange_bound(mip, iterations=200, upper_bound=opt)
        assert lp - 1e-6 <= res.bound <= opt + 1e-6
        gains.append(res.bound - lp)
    assert max(gains) > 1e-3


def test_partition_detector_and_names():
    mip, _ = gap(agents=6, jobs=30)
    for c in jd.detect(mip, detectors=["partition"]):
        check_valid(mip, c.decomposition)
    d = jlag.find_decomposition(mip, "row_class")
    assert d is not None and len(d.blocks) == 6
    with pytest.raises(ValueError, match="unknown detector"):
        jd.detect(mip, detectors=["hmetis"])
    assert jd.detect(knapsack()) == []


def test_merges_to_max_blocks():
    mip, _ = gap(agents=6, jobs=30)
    for c in jd.detect(mip, max_blocks=4):
        check_valid(mip, c.decomposition)
        assert c.stats["blocks"] <= 4
