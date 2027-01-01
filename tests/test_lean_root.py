"""``root_lp="lean"`` and ``cut_round_lp="lean"``: the native simplex at the
root gives the optima HiGHS does."""

import threading
import time
import types

import numpy as np
import pytest

from jaddle import jaddle_mip as jm
from test_mip import assert_solved, jm_settings, reference
from test_simplex import LEAN_ONLY, _knapsack_mip, facility_location, generalised_assignment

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
    mip = _knapsack_mip(0, n=34, m=4)
    # Nothing but the tree: the rest could solve it before a plunge.
    result = jm.solve(
        mip, device="cpu", lean_threads=1, verbose=False, presolve=False, mip_rel_gap=0.0,
        max_seconds=60, cuts=False, lean_cuts=False, parallel_heuristics=False, feed_highs=False,
        proximity_seconds=0, local_branching_seconds=0, crossover_seconds=0, **LEAN_ONLY,
    )
    assert result["lean_tree"]["plunges"] > 0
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


def test_the_trailing_lean_tree_parks():
    """``park_tree`` with two lean trees: the feed parks while this tree leads,
    goes on when it catches up or this tree stalls, and grows when it leads."""
    mip = generalised_assignment()
    search = jm._BranchAndBound(
        mip, **{**jm_settings(), "tree": "lean", "park_tree": True, "park_tree_seconds": 0.0}
    )
    held = {"bound": -100.0, "own": -50.0}
    feed = jm._LeanFeed(mip, 1e-6, 1e-6, False, options={"threads": 1})
    feed.search = types.SimpleNamespace(jaddle_lb_live=True, lean_grow_to=0)
    feed.bound = lambda: held["bound"]
    search.lean_feed = feed
    search.incumbent = (0.0, None)
    search.frontier_bound = lambda: held["own"]
    search.cutoff = lambda: 0.0
    search.floor_holder = lambda: feed

    def step():
        search.feed_park_checked = 0.0
        search.park_lean_feed()
        assert feed.search.jaddle_lb_live is not feed.parked
        return feed.parked

    assert step()
    held["bound"] = -60.0
    assert not step()
    held["bound"] = -100.0
    assert step()
    search.feed_park_risen -= 1000.0  # no progress for long
    assert not step()
    held["own"] = -40.0
    assert step()
    search.parked = True
    assert not step()
    assert feed.search.lean_grow_to == feed.threads > 1
    search.parked, search.park_tree = False, False
    assert not step()


@pytest.mark.parametrize("make", [generalised_assignment, facility_location])
def test_parking_lean_trees_keep_the_optimum(make, monkeypatch):
    monkeypatch.setattr(jm, "_PARK_CHECK_SECONDS", 0.0)
    mip = make()
    result = jm.solve(
        mip, device="cpu", tree="lean", feed_lean=True, feed_lean_threads=1, lean_threads=1,
        park_tree=True, park_tree_seconds=0.0, verbose=False, max_seconds=60,
    )
    assert_solved(result, mip, reference(mip))


def _tree_alone(**options):
    """``solve`` options that leave a model to one lean thread."""
    return dict(
        device="cpu", lean_threads=1, verbose=False, presolve=False, mip_rel_gap=0.0,
        max_seconds=60, cuts=False, lean_cuts=False, parallel_heuristics=False, feed_highs=False,
        proximity_seconds=0, local_branching_seconds=0, crossover_seconds=0,
        **{**LEAN_ONLY, **options},
    )


def test_native_boxes_match_expand_and_compress(monkeypatch):
    """A plunge told of a node's changes expands them as ``expand`` does, and
    its ``compact`` children's are those ``compress`` gives."""
    native = jm._native_simplex()
    real, checked = native.SimplexSession, []

    class Session:
        def __init__(self, lp):
            self.lp, self.inner = lp, real(lp)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def run_plunge(self, *args, **kwargs):
            basis, hot = args[6:8]
            if basis is not None and not hot and len(checked) < 20:
                root = (np.array(args[0]), np.array(args[1]))
                search = types.SimpleNamespace(
                    root_lower=root[0], root_upper=root[1], is_int=args[8], feas_tol=args[31]
                )
                box = jm._BranchAndBound.expand(search, kwargs["changes"])
                plain = real(self.lp).run_plunge(
                    *box, *args[2:], **dict(kwargs, changes=None, compact=False)
                )
                small = real(self.lp).run_plunge(*args, **kwargs)
                assert small["nodes"] == plain["nodes"]
                assert len(small["siblings"]) == len(plain["siblings"])
                for ours, theirs in zip(small["siblings"], plain["siblings"]):
                    want = jm._BranchAndBound.compress(search, theirs[0], theirs[1])
                    for a, b in zip(ours[0], want):
                        assert a.dtype == b.dtype and np.array_equal(a, b)
                    assert ours[2:6] == theirs[2:6]
                    checked.append(len(want[0]))
            return self.inner.run_plunge(*args, **kwargs)

    monkeypatch.setattr(native, "SimplexSession", Session)
    mip = _knapsack_mip(1, n=34, m=4)
    result = jm.solve(mip, **_tree_alone())
    assert_solved(result, mip, reference(mip))
    assert len(checked) >= 20 and max(checked) > 1


def test_the_nogood_backlog_is_short(monkeypatch):
    """No-good jobs found faster than their thread filters them are skipped,
    so the tree does not end on a wait for hundreds of them."""
    mip = _knapsack_mip(0)
    search = jm._BranchAndBound(mip, **{**jm_settings(), "tree": "lean"})
    search.root_lower, search.root_upper = mip.lower.copy(), mip.upper.copy()
    gate, real = threading.Event(), jm._nogood_job

    def held(*args):
        gate.wait(30)
        return real(*args)

    monkeypatch.setattr(jm, "_nogood_job", held)
    upper = mip.upper.copy()
    upper[:3] = 0.0
    for _ in range(jm._NOGOOD_BACKLOG + 5):
        search.learn_nogood(mip.lower, upper)
    assert len(search._nogood_jobs) == jm._NOGOOD_BACKLOG
    assert search.nogood_stats["skipped"] == 5
    gate.set()
    search.collect_nogoods(wait=True)
    assert not search._nogood_jobs
    search._nogood_thread.shutdown()


def test_lean_stop_ends_native_and_highs_lps():
    """A set ``_LeanStop`` ends an LP in either solver, watched before or
    after it was set."""
    mip = generalised_assignment()
    highs = jm._highs_rows(mip)  # a solve no one stops
    highs.run()
    assert highs.getModelStatus().name == "kOptimal"
    for before in (True, False):
        stop = jm._LeanStop()
        make = [
            lambda: jm._native_simplex().SimplexSession(jm._tree_lp(mip)),
            lambda: jm._highs_rows(mip),
        ]
        if before:
            session, highs = (stop.watch(m()) for m in make)
            stop.set()
        else:
            stop.set()
            session, highs = (stop.watch(m()) for m in make)
        out = session.solve_cold(mip.lower, mip.upper, mip.integrality, 25_000, 60.0)
        assert out[0] == "time_limit"
        highs.run()
        assert highs.getModelStatus().name == "kInterrupt"


@pytest.mark.parametrize("parked", [False, True])
@pytest.mark.parametrize("closes", [False, True])
def test_the_tree_ends_with_its_root_lp_under_way(parked, closes, monkeypatch):
    """Another search closes the gap while this tree, parked or not, is in its
    root's LP: the tree does not wait for the LP, and the root, unsolved, goes
    back to the queue with its bound rather than closing."""
    native = jm._native_simplex()
    real, state = native.SimplexSession, {}
    mip = generalised_assignment()
    search = jm._BranchAndBound(
        mip, **{**jm_settings(), "tree": "lean", "lean_threads": 1, "cuts": False,
                "lean_cuts": False, "park_tree": parked}
    )

    class Slow:
        """A session whose first LP lasts until the tree's stop."""

        def __init__(self, lp):
            self.inner = real(lp)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def solve_cold(self, *args):
            search.parked = parked
            state["floor"] = -np.inf if not closes else 1e30
            if not closes:
                search.deadline = time.time()  # the other way to end
            state["ended"] = search.lean_stop.wait(30)
            return self.inner.solve_cold(*args)

    monkeypatch.setattr(native, "SimplexSession", Slow)
    search.start = time.time()
    search.root_lower, search.root_upper = mip.lower.copy(), mip.upper.copy()
    search.incumbent = (1e6, mip.lower.copy())
    search.tree_parked = lambda: search.parked
    search.highs_floor = lambda: state.get("floor", -np.inf)
    search.tighten_root = lambda: True
    search.push(jm._Node(-1e6, 0, search.compress(mip.lower, mip.upper), None, None))
    started = time.time()
    search._lean_tree()
    assert state["ended"] and time.time() - started < 20
    assert search.unresolved_nodes == 0 and search.lean_stats["failed"] == 0
    assert [node.bound for node in search.open_nodes()] == [-1e6] and not search.lean_active
    assert search.frontier_bound() == -1e6
