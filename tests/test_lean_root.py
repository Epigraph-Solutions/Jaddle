"""``root_lp="lean"`` and ``cut_round_lp="lean"``: the native simplex at the
root gives the optima HiGHS does."""

import time

import pytest

from jaddle import jaddle_mip as jm
from test_mip import assert_solved, reference
from test_simplex import facility_location, generalised_assignment

pytest.importorskip("jaddle._native")


@pytest.mark.parametrize("make", [generalised_assignment, facility_location])
@pytest.mark.parametrize(
    "root, rounds", [("lean", "lean"), ("lean", "jaddle"), ("jaddle", "lean")]
)
def test_lean_root_keeps_the_optimum(make, root, rounds, monkeypatch):
    solved = []
    vertex = jm._BranchAndBound.lean_root_vertex

    def spy(self, lower, upper):
        solved.append(vertex(self, lower, upper))
        return solved[-1]

    monkeypatch.setattr(jm._BranchAndBound, "lean_root_vertex", spy)
    mip = make()
    result = jm.solve(mip, root_lp=root, cut_round_lp=rounds, max_seconds=60)
    assert_solved(result, mip, reference(mip))
    assert result["root_lp"]["solver"] == root
    # The native simplex really solved the root LP (it was PDHG once).
    assert len(solved) == (root == "lean")
    assert all(isinstance(point, tuple) for point in solved)


@pytest.mark.parametrize("make", [generalised_assignment, facility_location])
@pytest.mark.parametrize("solver", ["highs", "lean"])
def test_lean_tree_root_runs_no_pdhg(make, solver, monkeypatch):
    """With ``tree="lean"`` the simplex's vertex is the root's result: PDHG
    solves neither the first root LP nor the one after the cut rounds."""

    def pdhg(self, *args, **kwargs):
        raise AssertionError("PDHG solved a root LP")

    monkeypatch.setattr(jm._BranchAndBound, "root_resolve", pdhg)
    roots = []
    root_lp = jm._BranchAndBound.highs_root_lp

    def spy(self, *args):
        with monkeypatch.context() as patch:
            patch.setattr(jm._BranchAndBound, "solve_lp", pdhg)
            roots.append(root_lp(self, *args))
        return roots[-1]

    monkeypatch.setattr(jm._BranchAndBound, "highs_root_lp", spy)
    mip = make()
    result = jm.solve(
        mip, tree="lean", root_lp=solver, cut_round_lp=solver, max_seconds=60
    )
    assert_solved(result, mip, reference(mip))
    assert [root["stop_reason"] for root in roots] == ["exact"] * len(roots) and roots


def test_cold_solve_starts_from_exact_steepest_edge_weights():
    """A cold solve pivots columns into the equality rows before its first
    iteration, so its weights are not all 1. With 1s the simplex rejected
    1,773 of its choices on mzzv11's root LP and never finished it."""
    import numpy as np
    import scipy.sparse as sp
    from jaddle._native import simplex as spx

    rejects = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        m, n = 40, 120
        A = rng.integers(-9, 10, (m, n)) * (rng.random((m, n)) < 0.15)
        x = rng.integers(0, 4, n)
        A = sp.csr_matrix(A.astype(float))
        b = A @ x
        c = rng.integers(1, 20, n).astype(float)
        lp = spx.TreeLp(
            m, n, m, c, b, *(getattr(A.tocsc(), k) for k in ("indptr", "indices", "data"))
        )
        session = spx.SimplexSession(lp)
        result = session.solve_cold(
            np.zeros(n), np.full(n, 5.0), np.zeros(n, bool), 100_000, 30.0
        )
        assert result[0] == "optimal"
        assert np.allclose(A @ result[1], b, atol=1e-6)
        rejects += session.stats()["dse_rejects"]
    assert rejects == 0


def test_lean_root_keeps_the_last_solved_round(monkeypatch):
    """A cut round whose LP is not solved (out of time) leaves the lean root
    at the round before, without a PDHG solve."""
    calls = []
    solve = jm._NativeCutLP.solve

    def stops(self, seconds):
        calls.append(None)
        return None if len(calls) == 2 else solve(self, seconds)

    def pdhg(self, *args, **kwargs):
        raise AssertionError("PDHG solved a root LP")

    monkeypatch.setattr(jm._NativeCutLP, "solve", stops)
    monkeypatch.setattr(jm._BranchAndBound, "root_resolve", pdhg)
    mip = generalised_assignment()
    result = jm.solve(
        mip, tree="lean", root_lp="lean", cut_round_lp="lean", feed_highs=False,
        max_seconds=60,
    )
    assert len(calls) >= 2
    assert_solved(result, mip, reference(mip))


def test_the_lean_tree_reports_its_lock_times():
    """The tree's lock is reentrant and counts an outer hold once; the tree's
    stats have the seconds its threads waited for it and held it."""
    lock = jm._TimedLock()
    with lock:
        with lock:
            time.sleep(0.02)
        assert lock.held == 0.0
    assert 0.02 <= lock.held < 1.0
    assert lock.waited < 0.02


def test_a_plunge_under_way_sees_a_lower_cutoff(monkeypatch):
    """``run_plunge`` reads ``LiveCutoff`` before each node: with one below
    the node's bound it closes the node at once, at the live pair's bound or
    better, where the cutoff it was called with would have it solved."""
    native = jm._native_simplex()
    real, seen = native.SimplexSession, []

    class Session:
        def __init__(self, *args):
            self.inner = real(*args)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def run_plunge(self, *args, **kwargs):
            if not seen:
                low = native.LiveCutoff()
                low.lower(args[2] - 1.0, args[2] - 1.0)  # under its bound
                seen.append(self.inner.run_plunge(*args, **dict(kwargs, live_cutoff=low)))
            return self.inner.run_plunge(*args, **kwargs)

    monkeypatch.setattr(native, "SimplexSession", Session)
    mip = generalised_assignment()
    result = jm.solve(
        mip, device="cpu", tree="lean", lean_threads=1, verbose=False, cuts=False,
        feasibility_jump=False, rens_seconds=0, rins_seconds=0, max_seconds=60,
    )
    assert_solved(result, mip, reference(mip))
    assert seen and seen[0]["lps"] == 0 and len(seen[0]["closed_leaves"]) == 1


@pytest.mark.parametrize("make", [generalised_assignment, facility_location])
def test_short_batches_keep_the_optimum(make, monkeypatch):
    """Two threads whose plunges return after every node."""
    monkeypatch.setattr(jm, "_LEAN_BATCH_SECONDS", 0.0)
    mip = make()
    result = jm.solve(
        mip, device="cpu", tree="lean", lean_threads=2, verbose=False, cuts=False, max_seconds=60
    )
    assert_solved(result, mip, reference(mip))
