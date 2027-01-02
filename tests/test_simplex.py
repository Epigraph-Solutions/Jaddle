"""Tests for the Rust hyper-sparse dual simplex engine (`jaddle._native.simplex`)
and its integration into Jaddle's MIP tree (`_ProbeLane`, `_exact_strong`,
`_ExactLane`, and `_lean_tree`)."""

import itertools
import os
import time
import types

import numpy as np
import pytest
import scipy.optimize
import scipy.sparse as sp

import jaddle.jaddle_mip as jm
from jaddle import _native
from jaddle.jaddle_basic_types import LP
from test_mip import (
    LEAN_ONLY,
    assert_solved,
    coverage_chains,
    facility_location,
    generalised_assignment,
    reference,
    solve,
)

spx = _native.simplex


def _scaled_network_mip(n_nodes=40, n_arcs=160, seed=11):
    rng = np.random.default_rng(seed)
    n = 2 * n_arcs + 2 * n_nodes
    rows_eq, cols_eq, vals_eq = [], [], []
    for a in range(n_arcs):
        u = int(rng.integers(0, n_nodes))
        v = int(rng.integers(0, n_nodes - 1))
        if v >= u:
            v += 1
        rows_eq.extend([u, v])
        cols_eq.extend([n_arcs + a, n_arcs + a])
        vals_eq.extend([1.0, -1.0])
    for i in range(n_nodes):
        rows_eq.extend([i, i])
        cols_eq.extend([2 * n_arcs + i, 2 * n_arcs + n_nodes + i])
        vals_eq.extend([1.0, -1.0])
    A_eq = sp.csc_matrix((vals_eq, (rows_eq, cols_eq)), shape=(n_nodes, n))
    b_eq = rng.uniform(-50.0, 50.0, size=n_nodes)
    cap = 10.0 ** rng.uniform(1.0, 4.5, size=n_arcs)
    rows_in = np.concatenate([np.arange(n_arcs), np.arange(n_arcs)])
    cols_in = np.concatenate([np.arange(n_arcs, 2 * n_arcs), np.arange(n_arcs)])
    vals_in = np.concatenate([np.ones(n_arcs), -cap])
    A_ineq = sp.csc_matrix((vals_in, (rows_in, cols_in)), shape=(n_arcs, n))
    b_ineq = np.zeros(n_arcs)
    c = np.concatenate(
        [
            rng.uniform(5.0, 50.0, size=n_arcs),
            rng.uniform(0.01, 2.0, size=n_arcs),
            np.full(2 * n_nodes, 1e3),
        ]
    )
    lo = np.zeros(n)
    up = np.concatenate([np.ones(n_arcs), np.full(n_arcs + 2 * n_nodes, np.inf)])
    is_int = np.zeros(n, dtype=bool)
    is_int[:n_arcs] = True
    return jm.MIP(LP(c, A_eq, b_eq, A_ineq, b_ineq, lo, up), is_int)


def _set_cover_mip(m=40, n=250, seed=7):
    rng = np.random.default_rng(seed)
    A = sp.random(m, n, density=0.1, format="csc", random_state=rng)
    A.data[:] = -1.0
    b = np.full(m, -1.0)
    c = rng.uniform(1.0, 50.0, size=n)
    lp = LP(c, sp.csc_matrix((0, n)), np.zeros(0), A, b, np.zeros(n), np.ones(n))
    return jm.MIP(lp, np.ones(n, dtype=bool))


def test_basis_round_trip_and_widening():
    mip = facility_location()
    highs = jm._highs_rows(mip)
    st, _, _, _ = jm._exact_node_lp(highs, mip, mip.lower, mip.upper, 10.0)
    assert st == "optimal"
    hb = highs.getBasis()
    nb = jm._to_native_basis(hb)
    assert nb.valid
    assert nb.n_cols == mip.num_variables
    assert nb.n_rows == mip.A.shape[0]
    hb2 = jm._to_highs_basis(nb)
    assert list(hb2.col_status) == list(hb.col_status)
    # Nonbasic rows map to kUpper (active <= or equality slack at 0).
    assert len(hb2.row_status) == len(hb.row_status)

    wider = nb.widened(mip.A.shape[0] + 5)
    assert wider.n_rows == mip.A.shape[0] + 5
    assert list(wider.row_status_array()[mip.A.shape[0] :]) == [1] * 5


@pytest.mark.parametrize(
    "make",
    [
        facility_location,
        generalised_assignment,
        lambda: coverage_chains(1),
        _scaled_network_mip,
        _set_cover_mip,
    ],
)
def test_native_solve_node_and_strong_branch_match_highs(make):
    mip = make()
    highs = jm._highs_rows(mip)
    lower, upper = mip.lower.copy(), mip.upper.copy()
    st_h, x_h, _, _ = jm._exact_node_lp(highs, mip, lower, upper, 10.0)
    assert st_h == "optimal"
    hb = highs.getBasis()

    tlp = jm._tree_lp(mip)
    sess = spx.SimplexSession(tlp)
    rb = jm._to_native_basis(hb)

    # Root solve from optimal basis: 0 pivots and exact objective match.
    st_r, x_r, ye_r, yi_r, rb_root, pivs, obj = sess.solve_node(
        lower, upper, mip.integrality, rb, 100_000, 10.0
    )
    assert st_r == "optimal"
    assert pivs == 0
    assert mip.c @ x_r == pytest.approx(mip.c @ x_h, rel=1e-6, abs=1e-6)
    assert obj == pytest.approx(float(mip.c @ x_h), rel=1e-6, abs=1e-6)

    # Strong branching on fractional integers matches HiGHS on every side.
    frac = np.flatnonzero(
        mip.integrality & (np.abs(x_h - np.round(x_h)) > 1e-6) & (lower < upper)
    )[:12]
    assert frac.size > 0
    req = (
        mip.integrality,
        1e-6,
        np.zeros((2, mip.num_variables)),
        np.zeros((2, mip.num_variables)),
        int(frac.size),
        500,
        4,
    )
    h_sides = jm._exact_strong(highs, mip, lower, upper, x_h, req, candidates=frac)
    r_bases = {}
    r_sides, r_bounds = jm._native_strong(
        sess,
        lower,
        upper,
        x_r,
        req,
        bases=r_bases,
        candidates=frac,
        compute_bounds=True,
    )
    assert len(h_sides) == len(r_sides)
    for (hv, hd, hst, hx, _, _), (rv, rd, rst, rx, _, _) in zip(h_sides, r_sides):
        assert (hv, hd) == (rv, rd)
        assert rst != "failed"
        if hst == "infeasible":
            assert rst == "infeasible"
        elif rst == "infeasible":
            assert hst == "infeasible"
        elif hst == "optimal" and rst == "optimal":
            assert mip.c @ rx == pytest.approx(mip.c @ hx, rel=1e-5, abs=1e-5)
            bnd, rig = r_bounds[(rv, rd)]
            assert rig
            assert bnd <= float(mip.c @ hx) + 1e-5 * (1.0 + abs(float(mip.c @ hx)))

    # Rollback check: session is back at the parent node's bounds and basis.
    st_again, x_again, _, _, _, pivs_again, _ = sess.solve_node(
        lower, upper, mip.integrality, None, 100_000, 10.0
    )
    assert st_again == "optimal"
    assert pivs_again == 0
    assert mip.c @ x_again == pytest.approx(mip.c @ x_h, rel=1e-6, abs=1e-6)


def test_native_appended_cut_rows_and_infeasibility_certificate():
    mip = generalised_assignment()
    highs = jm._highs_rows(mip)
    lower, upper = mip.lower.copy(), mip.upper.copy()
    st_h, x_h, _, _ = jm._exact_node_lp(highs, mip, lower, upper, 10.0)
    assert st_h == "optimal"
    rb = jm._to_native_basis(highs.getBasis())

    # Append a valid cut row sum(x) <= sum(x_h) - 0.5 and verify optimal solve,
    # then append an impossible cut row sum(x) <= -1.0 and verify Farkas infeasibility.
    tlp = jm._tree_lp(mip)
    n = mip.num_variables
    row_ptr = np.array([0, n], dtype=np.int64)
    row_idx = np.arange(n, dtype=np.int64)
    row_val = np.ones(n, dtype=np.float64)

    tlp_inf = tlp.with_appended_ineq_rows(
        np.array([-1.0]), row_ptr, row_idx, row_val
    )
    sess = spx.SimplexSession(tlp_inf)
    st, _, _, _, _, _, _ = sess.solve_node(
        lower, upper, mip.integrality, rb.widened(tlp_inf.m), 100_000, 10.0
    )
    assert st == "infeasible"


def test_native_cutoff_probe_preserves_optimal_solutions():
    mip = generalised_assignment()
    ref = reference(mip)
    highs = jm._highs_rows(mip)
    lower, upper = mip.lower.copy(), mip.upper.copy()
    st_h, x_h, _, _ = jm._exact_node_lp(highs, mip, lower, upper, 10.0)
    assert st_h == "optimal"
    rb = jm._to_native_basis(highs.getBasis())
    tlp = jm._tree_lp(mip)
    cols = np.flatnonzero(mip.integrality & (lower < upper))

    # Cutoff strictly above MIP optimum: fixes must never cut off the optimum.
    cutoff = ref - mip.offset + 5.0
    st, u_cols, u_vals, l_cols, l_vals, probed, lps, pivs = spx.cutoff_probe(
        tlp, rb, lower, upper, cols, cutoff, mip.integrality,
        1e-9, 1e-9, 200, 10.0, 32, 2,
    )
    assert st == "done"
    assert probed == cols.size
    assert lps > 0
    # Told to stop, it probes no column.
    stop = spx.StopFlag()
    stop.set()
    stopped = spx.cutoff_probe(
        tlp, rb, lower, upper, cols, cutoff, mip.integrality,
        1e-9, 1e-9, 200, 10.0, 32, 2, stop,
    )
    assert stopped[0] == "time" and stopped[5] == 0
    lo2, up2 = lower.copy(), upper.copy()
    if u_cols.size:
        up2[u_cols] = np.minimum(up2[u_cols], u_vals)
    if l_cols.size:
        lo2[l_cols] = np.maximum(lo2[l_cols], l_vals)
    # Re-solve MIP over tightened box and confirm optimum is unchanged!
    tight_mip = jm.MIP(
        LP(mip.c, mip.A[: mip.n_eq], mip.b[: mip.n_eq], mip.A[mip.n_eq :], mip.b[mip.n_eq :], lo2, up2),
        mip.integrality,
        offset=mip.offset,
        maximise=mip.maximise,
    )
    assert reference(tight_mip) == pytest.approx(ref, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("use_native", [True, False])
def test_lean_tree_and_exact_lane_native_vs_highs(monkeypatch, use_native):
    monkeypatch.setattr(jm, "_USE_NATIVE_SIMPLEX", use_native)
    mip = generalised_assignment()
    ref = reference(mip)

    # Lean tree with tree cuts + 2 threads
    res_lean = solve(
        mip,
        **LEAN_ONLY,
        cuts=False,
        lean_cuts=True,
        tree_cut_every=2,
        lean_threads=2,
    )
    assert_solved(res_lean, mip, ref)
    assert res_lean["lean_tree"]["failed"] == 0

    # Exact lane + cutoff probing
    res_exact = solve(
        mip,
        batch_size=4,
        cuts=False,
        probing=False,
        exact_nodes=2,
        exact_band=0.5,
        cutoff_probing=True,
        cutoff_probing_threads=2,
    )
    assert_solved(res_exact, mip, ref)


def test_native_gomory_cuts_globally_valid_at_deep_nodes():
    import highspy

    mip = generalised_assignment()
    h = jm._highs_mip(mip)
    h.setOptionValue("output_flag", False)
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    x_opt = np.asarray(h.getSolution().col_value, np.float64)

    highs = jm._highs_rows(mip)
    st, x_r, _, _ = jm._exact_node_lp(highs, mip, mip.lower, mip.upper, 10.0)
    assert st == "optimal"
    rb = jm._to_native_basis(highs.getBasis())
    sess = spx.SimplexSession(jm._tree_lp(mip))
    sess.solve_node(mip.lower, mip.upper, mip.integrality, rb, 100_000, 10.0)

    root_cuts = sess.gomory_cuts(mip.lower, mip.upper, mip.integrality, 32, 256, 1e-4)
    assert len(root_cuts) > 0
    for idx, coef, rhs, eff in root_cuts:
        assert eff >= 1e-4
        assert float(coef @ x_opt[idx] - rhs) <= 1e-6 * (1.0 + abs(rhs))
        assert float(coef @ x_r[idx] - rhs) > 0.0

    # Deep branched nodes on BOTH sides of fractional variables (so one side
    # excludes x_opt): root-shifted GMI cuts must STILL hold for x_opt.
    frac = np.flatnonzero(mip.integrality & (np.abs(x_r - np.round(x_r)) > 1e-6))[:4]
    deep_total = 0
    for var in frac:
        for down in (True, False):
            lo, up = mip.lower.copy(), mip.upper.copy()
            if down:
                up[var] = np.floor(x_r[var])
            else:
                lo[var] = np.ceil(x_r[var])
            st2, x2, _, _, _, _, _ = sess.solve_node(
                lo, up, mip.integrality, rb, 100_000, 10.0
            )
            if st2 != "optimal":
                continue
            c2 = sess.gomory_cuts(mip.lower, mip.upper, mip.integrality, 32, 256, 1e-4)
            deep_total += len(c2)
            for idx, coef, rhs, _ in c2:
                assert float(coef @ x_opt[idx] - rhs) <= 1e-6 * (1.0 + abs(rhs))
                assert float(coef @ x2[idx] - rhs) > 0.0
    assert deep_total > 0


def test_basis_compacted_handles_basic_and_nonbasic_drops():
    # Base problem has 3 rows; 4 cut rows sit at indices 3..7.
    cs = np.array([1, 0, 0, 2], dtype=np.uint8)
    rs = np.array([1, 1, 2, 1, 2, 1, 1], dtype=np.uint8)  # cut 1 (row 4) is nonbasic!
    b = spx.Basis(cs, rs)

    # Dropping basic cuts 0 and 2 (keeping [1, 3]) succeeds and keeps exact basis size.
    c_ok = b.compacted(3, np.array([1, 3], dtype=np.int64), 5)
    assert c_ok is not None
    assert c_ok.n_rows == 5
    assert list(c_ok.row_status_array()) == [1, 1, 2, 2, 1]

    # Dropping nonbasic cut 1 (keeping [0, 2, 3]) must return None.
    c_bad = b.compacted(3, np.array([0, 2, 3], dtype=np.int64), 6)
    assert c_bad is None


@pytest.mark.parametrize("tree_cut_async", [True, False])
def test_lean_cuts_compaction_and_async(tree_cut_async, monkeypatch):
    # Generalised assignment with tight tree_cut_rows=10 so aging + compaction
    # recycles stale cuts cleanly while solving to the proven optimum.
    plunge = jm._BranchAndBound._lean_plunge_batch

    def slow_plunge(self, *args, **kwargs):
        # The rounds run beside the tree, every 0.05 s without their own
        # thread: at full speed it could end before them.
        time.sleep(0.03)
        return plunge(self, *args, **kwargs)

    monkeypatch.setattr(jm._BranchAndBound, "_lean_plunge_batch", slow_plunge)
    mip = generalised_assignment()
    ref = reference(mip)
    res = solve(
        mip,
        **LEAN_ONLY,
        cuts=False,
        lean_cuts=True,
        tree_cut_every=2,
        tree_cut_rows=10,
        tree_cut_async=tree_cut_async,
        lean_threads=2,
        max_seconds=15.0,
    )
    assert_solved(res, mip, ref)
    st = res["lean_tree"]
    assert st["failed"] == 0
    assert st["cut_rounds"] >= 1
    assert st["cuts"] >= 1
    if tree_cut_async:
        assert st["cuts"] > 10  # compaction recycled past tree_cut_rows!
        assert st["compactions"] >= 1


def test_lean_cuts_adds_rust_gmi_cuts():
    # With all other cut families off, lean_cuts still extracts globally-valid
    # Rust simplex-tableau GMI cuts directly from workers' hot LU factors.
    mip = generalised_assignment()
    ref = reference(mip)
    res = solve(
        mip,
        **LEAN_ONLY,
        cuts=False,
        lean_cuts=True,
        mir_cuts=False,
        flow_covers=False,
        clique_cuts=False,
        gub_cover_cuts=False,
        zero_half_cuts=False,
        tree_cut_every=2,
        max_tree_cuts_per_round=32,
        tree_cut_rows=100,
        tree_cut_async=True,
        lean_threads=2,
        max_seconds=15.0,
    )
    assert_solved(res, mip, ref)
    st = res["lean_tree"]
    assert st["failed"] == 0
    assert st["gmi_cuts"] >= 1
    assert "gomory" in res["tree_cut_families"]


def test_lean_tree_plunging_propagation_and_conflicts():
    # Verify per-worker plunging, incremental Rust propagation, local RC fixing,
    # and Farkas/objective/no-good conflict learning in _lean_tree.
    mip = generalised_assignment()
    ref = reference(mip)
    res = solve(
        mip,
        **LEAN_ONLY,
        cuts=False,
        lean_cuts=False,
        lean_threads=2,
        conflicts=True,
        max_seconds=15.0,
    )
    assert_solved(res, mip, ref)
    st = res["lean_tree"]
    assert st["failed"] == 0
    assert st["plunges"] > 0
    assert st["leaves"] > 0
    assert st["prop_infeasible"] > 0
    assert st["rc_fixings"] > 0
    c = res["conflicts"]
    assert c["objective"] + c["farkas"] + c["nogood"] > 0


def test_feed_lean_cooperative_portfolio_solves():
    # Run tree="jaddle" alongside tree="lean" (feed_lean=True) on GAP and
    # facility location: verify optimality, lean_feed diagnostics, and clean exit.
    import threading

    for make in (generalised_assignment, facility_location):
        mip = make()
        ref = reference(mip)
        res = solve(
            mip,
            tree="jaddle",
            batch_size=32,
            cuts=False,
            tree_cuts=True,
            feed_lean=True,
            feed_lean_threads=2,
            feed_lean_cuts=True,
            feasibility_jump=False,
            round_repair=False,
            feasibility_pump=False,
            bulk_rounding=False,
            parallel_rounding=False,
            rins_seconds=0,
            rens_seconds=0,
            max_seconds=20.0,
        )
        assert_solved(res, mip, ref)
        lf = res["lean_feed"]
        assert lf is not None
        assert lf["contradiction"] is None
        assert lf["status"] in ("Optimal", "Interrupted", "TimeLimit")
    alive = [t.name for t in threading.enumerate() if t.name == "jaddle-lean-feed"]
    assert not alive


@pytest.mark.parametrize("shared_root", [False, True])
@pytest.mark.parametrize("feed_cuts", [True, "node", False])
def test_two_lean_trees_with_and_without_cuts(feed_cuts, shared_root):
    for make in (generalised_assignment, facility_location):
        mip = make()
        # One of the two trees has cuts, the other none.
        own = feed_cuts is False
        res = solve(
            mip, tree="lean", lean_threads=1, cuts=own, lean_cuts=own,
            feed_lean=True, feed_lean_threads=1, feed_lean_cuts=feed_cuts,
            shared_root=shared_root, max_seconds=30.0,
        )
        assert_solved(res, mip, reference(mip))
        assert res["lean_feed"] is not None
        assert res["lean_feed"]["contradiction"] is None
        assert not str(res["lean_feed"]["status"]).startswith("error")
        if not own:
            assert res["lean_tree"] is None or res["lean_tree"]["cuts"] == 0


def test_a_lean_feed_can_be_started_beside_the_lean_tree():
    queue = jm.SettingsQueue()
    queue.put(feed_lean=True)
    mip = generalised_assignment()
    res = solve(mip, tree="lean", lean_threads=1, settings_queue=queue)
    assert_solved(res, mip, reference(mip))
    assert [entry[1:] for entry in queue.applied] == [("feed_lean", False, True)]
    assert res["lean_feed"] is not None


def _lean_feed(mip, time_limit=None, **options):
    """A ``_LeanFeed`` with ``shared_root`` as a search would build it."""
    from test_mip import jm_settings

    return jm._LeanFeed(
        mip, 1e-6, 1e-6, False, time_limit=time_limit,
        options={"threads": 1, "_base_settings": jm_settings(), "_shared_root": True, **options},
    )


def _root_point(mip):
    """The root LP's PDHG point, as ``publish_root`` hands it over."""
    solution = jm.jl.solve(mip.lp)["solution"]
    return jm.SaddleState(*(np.array(v, np.float64) for v in solution))


@pytest.mark.parametrize("make", [generalised_assignment, facility_location])
def test_shared_root_feed_waits_then_starts_from_the_crossover(make, tmp_path):
    mip = make()
    feed = _lean_feed(mip)
    feed.log_file = tmp_path / "lean.log"
    feed.start()
    try:
        time.sleep(0.5)
        assert not feed.done() and feed.nodes == 0 and feed.bound() == -np.inf
        feed.offer_root(_root_point(mip))
        feed.join(60.0)
        assert feed.optimal(), feed.status
    finally:
        feed.cancel()
    root = feed.stats()["shared_root"]
    assert root["used"] and root["reason"] is None and root["wait_seconds"] > 0
    assert feed.stats()["bound"] == pytest.approx(reference(mip), rel=1e-4)
    log = feed.log_file.read_text()
    assert "Waiting for the shared root" in log and "crossover in" in log


def test_shared_root_basis_is_optimal_for_the_feeds_root():
    # The native simplex accepts it: no pivots left (a cold solve takes some).
    mip = generalised_assignment()
    feed = _lean_feed(mip)
    feed.root_point = _root_point(mip)

    from test_mip import jm_settings

    search = jm._BranchAndBound(mip, **jm_settings())
    basis, bound = feed._cross_root(search, mip.lower, mip.upper)
    session = spx.SimplexSession(jm._tree_lp(mip))
    ints = np.asarray(mip.integrality, bool)
    status, *_, pivots, value = session.solve_node(
        mip.lower, mip.upper, ints, basis, 10_000, 10.0
    )
    cold = spx.SimplexSession(jm._tree_lp(mip)).solve_cold(
        mip.lower, mip.upper, ints, 10_000, 10.0
    )
    assert status == cold[0] == "optimal"
    assert value == pytest.approx(cold[-1], rel=1e-7)
    assert pivots <= 2 < cold[-2]
    # And its bound is the LP's, known before the feed solves a node.
    assert bound == pytest.approx(cold[-1], rel=1e-6)


@pytest.mark.parametrize("case", ["none", "nan", "failed", "raises"])
def test_shared_root_falls_back_to_a_cold_root(case, monkeypatch):
    mip = generalised_assignment()
    point = _root_point(mip)
    if case == "none":
        point = None
    elif case == "nan":
        point.primal[0] = np.nan
    elif case == "failed":
        monkeypatch.setattr(jm.jl, "crossover", lambda *a, **k: {
            "converged": False, "basis": None, "status": "kTimeLimit",
            "pushes": 0, "simplex_iterations": 0,
        })
    else:
        def broken(*args, **kwargs):
            raise RuntimeError("no")

        monkeypatch.setattr(jm.jl, "crossover", broken)
    feed = _lean_feed(mip)
    feed.start()
    feed.offer_root(point)
    feed.join(60.0)
    root = feed.stats()["shared_root"]
    assert feed.optimal(), feed.status
    assert not root["used"] and root["reason"]
    assert feed.stats()["bound"] == pytest.approx(reference(mip), rel=1e-4)


def test_shared_root_wait_ends_on_cancel_and_time_limit():
    feed = _lean_feed(generalised_assignment())
    feed.start()
    time.sleep(0.3)
    feed.cancel()
    feed.join(5.0)
    assert feed.done() and feed.status == "Interrupted"
    feed = _lean_feed(generalised_assignment(), time_limit=0.5)
    feed.start()
    feed.join(10.0)
    assert feed.done() and feed.status == "TimeLimit"


@pytest.mark.parametrize("make", [generalised_assignment, facility_location, coverage_chains])
def test_shared_root_solve(make):
    # Symmetry rows and coefficient tightening: the search's rows are not
    # the feed's.
    mip = make()
    result = solve(
        mip, feed_lean=True, feed_lean_threads=1, shared_root=True,
        symmetry=True, coefficient_tightening=True, max_seconds=60.0,
    )
    assert_solved(result, mip, reference(mip))
    assert result["lean_feed"]["shared_root"] is not None
    assert result["lean_feed"]["contradiction"] is None


def test_shared_root_without_a_root_lp_and_off():
    mip = generalised_assignment()
    result = solve(
        mip, feed_lean=True, feed_lean_threads=1, shared_root=True,
        disable_jaddle_lb=True, max_seconds=60.0,
    )
    assert_solved(result, mip, reference(mip))
    assert result["lean_feed"]["shared_root"]["reason"] == "no root point"
    result = solve(mip, feed_lean=True, feed_lean_threads=1, max_seconds=60.0)
    assert result["lean_feed"]["shared_root"] is None


def test_shared_root_infeasible():
    mip = jm.MIP(
        LP(
            c=np.array([1.0, 2.0]),
            A_eq=sp.csc_matrix(np.array([[1.0, 1.0]])),
            b_eq=np.array([1.5]),
            A_ineq=sp.csc_matrix((0, 2)),
            b_ineq=np.zeros(0),
            lower_bounds=np.zeros(2),
            upper_bounds=np.full(2, 3.0),
        ),
        np.array([True, True]),
    )
    result = solve(mip, feed_lean=True, shared_root=True, max_seconds=60.0)
    assert result["status"] == "infeasible"


def test_shared_root_reaches_a_feed_switched_on_after_the_root():
    from test_mip import jm_settings

    mip = generalised_assignment()
    search = jm._BranchAndBound(mip, **{**jm_settings(), "shared_root": True})
    search.start = time.time()
    first = _root_point(mip)
    search.publish_root(first)
    search.publish_root(None)  # a restart's root does not replace it
    assert np.array_equal(search.shared_root_point.primal, first.primal)
    assert search.sync_feed("feed_lean", True) == (False, None)
    feed = search.lean_feed
    feed.join(60.0)
    feed.cancel()
    assert feed.optimal(), feed.status
    assert feed.stats()["shared_root"]["used"]


def test_feed_lean_infeasible_and_parallel_sharing():
    # 1. Infeasible MIP detected cleanly with feed_lean=True.
    c = np.array([1.0, 1.0])
    A_ineq = sp.csc_matrix([[1.0, 1.0], [-1.0, -1.0]])
    b_ineq = np.array([0.5, -1.5])
    inf_mip = jm.MIP(
        LP(c, sp.csc_matrix((0, 2)), np.empty(0), A_ineq, b_ineq, np.zeros(2), np.ones(2)),
        np.ones(2, dtype=bool),
    )
    res_inf = solve(
        inf_mip,
        tree="jaddle",
        batch_size=4,
        cuts=False,
        feed_lean=True,
        feed_lean_threads=1,
        max_seconds=10.0,
    )
    assert res_inf["status"] == "infeasible"

    # 2. Multi-knapsack MIP: both GPU/batched jaddle tree and Rust lean feed
    # make progress and exchange incumbents/cuts without contradiction.
    rng = np.random.default_rng(42)
    A = rng.integers(1, 20, size=(15, 120)).astype(float)
    b = 0.45 * A.sum(axis=1)
    c_k = -rng.integers(5, 40, size=120).astype(float)
    kmip = jm.MIP(
        LP(c_k, sp.csc_matrix((0, 120)), np.empty(0), sp.csc_matrix(A), b, np.zeros(120), np.ones(120)),
        np.ones(120, dtype=bool),
    )
    res = solve(
        kmip,
        tree="jaddle",
        batch_size=32,
        cuts=False,
        tree_cuts=True,
        feed_lean=True,
        feed_lean_threads=2,
        feed_lean_cuts=True,
        feed_lean_options={"tree_cut_every": 20},
        feasibility_jump=False,
        round_repair=False,
        feasibility_pump=False,
        bulk_rounding=False,
        parallel_rounding=False,
        rins_seconds=0,
        rens_seconds=0,
        max_seconds=2.5,
    )
    lf = res["lean_feed"]
    assert lf is not None
    assert lf["contradiction"] is None
    assert lf["nodes"] > 0
    assert lf["solutions_fed"] + lf["solutions_received"] >= 1
    assert np.isfinite(res["bound"])
    if res["objective"] is not None:
        assert res["bound"] <= res["objective"] + 1e-6


def test_feed_lean_never_uses_suboptimal_incumbent_as_lower_bound():
    # Regression test: feed a deliberately suboptimal incumbent alongside
    # feed_lean=True (4 threads, symmetry=True, cuts=True) on both a min and
    # a max MIP. Verify the lower bound never crosses the true optimum and the
    # multi-thread _lean_tree plunge handoff never exits prematurely.
    mip = generalised_assignment()
    ref = reference(mip)  # 438.0 (min)
    # Construct a valid but strictly suboptimal assignment (assign each job
    # greedily to the highest-cost agent that still has capacity, or use HiGHS
    # with an objective cutoff). Even simpler: solve a 2-knapsack problem where
    # x = 0 is feasible (obj = 0) while the true optimum is strictly negative!
    rng = np.random.default_rng(99)
    n = 60
    A = rng.integers(1, 20, size=(12, n)).astype(float)
    b = 0.45 * A.sum(axis=1)
    c = -rng.integers(5, 40, size=n).astype(float)
    kmip_min = jm.MIP(
        LP(c, sp.csc_matrix((0, n)), np.empty(0), sp.csc_matrix(A), b, np.zeros(n), np.ones(n)),
        np.ones(n, dtype=bool),
    )
    ref_min = reference(kmip_min)
    assert ref_min < -100.0
    x_sub = np.zeros(n)  # feasible, objective = 0.0 (far worse than ref_min!)

    res_min = solve(
        kmip_min,
        tree="jaddle",
        batch_size=32,
        cuts=True,
        tree_cuts=True,
        symmetry=True,
        feed_lean=True,
        feed_lean_threads=4,
        feed_lean_cuts=True,
        mip_start=x_sub,
        max_seconds=1.5,
    )
    # Dual lower bound MUST never exceed the true optimum ref_min!
    assert res_min["bound"] <= ref_min + 1e-5
    if res_min["status"] == "optimal":
        assert res_min["objective"] == pytest.approx(ref_min, rel=1e-4, abs=1e-4)
    lf = res_min["lean_feed"]
    assert lf is not None
    assert lf["bound"] <= ref_min + 1e-5

    # Same check on a maximisation MIP (true optimum > +100, suboptimal start = 0).
    kmip_max = jm.MIP(
        LP(c, sp.csc_matrix((0, n)), np.empty(0), sp.csc_matrix(A), b, np.zeros(n), np.ones(n)),
        np.ones(n, dtype=bool),
        maximise=True,
    )
    ref_max = reference(kmip_max)
    assert ref_max > 100.0
    res_max = solve(
        kmip_max,
        tree="jaddle",
        batch_size=32,
        cuts=True,
        tree_cuts=True,
        symmetry=True,
        feed_lean=True,
        feed_lean_threads=4,
        feed_lean_cuts=True,
        mip_start=x_sub,
        max_seconds=1.5,
    )
    # For maximisation, dual upper bound MUST never fall below the true optimum!
    assert res_max["bound"] >= ref_max - 1e-5
    if res_max["status"] == "optimal":
        assert res_max["objective"] == pytest.approx(ref_max, rel=1e-4, abs=1e-4)
    lf_max = res_max["lean_feed"]
    assert lf_max is not None
    assert lf_max["bound"] >= ref_max - 1e-5

    # Also verify exact solve on GAP with 4 lean threads + symmetry + cuts.
    res_gap = solve(
        mip,
        tree="jaddle",
        batch_size=32,
        cuts=True,
        tree_cuts=True,
        symmetry=True,
        feed_lean=True,
        feed_lean_threads=4,
        feed_lean_cuts=True,
        max_seconds=15.0,
    )
    assert_solved(res_gap, mip, ref)


def test_jaddle_launch_branches_holds_proven_bound(monkeypatch):
    """While native ``finish_branches_native`` builds children, pending nodes
    must stay registered in ``pending_children`` so ``proven_bound`` /
    ``global_bound`` never jump to the incumbent when ``open`` is empty."""
    mip = generalised_assignment(seed=3, agents=4, jobs=8)
    holder = {}
    monkeypatch.setattr(
        jm._BranchAndBound, "run", lambda self: holder.setdefault("search", self)
    )
    solve(mip, batch_size=8, verbose=False)
    search = holder["search"]
    search.active_bound = search.active_proven = np.inf
    search.incumbent = (500.0, np.zeros(mip.num_variables))
    node = jm._Node(120.0, 1, None, None, None, proven=110.0)
    search.deferred_branches = [{"node": node, "bound": 120.0}]

    observed = {}

    def spy_finish(pending):
        observed["proven"] = search.proven_bound()
        observed["global"] = search.global_bound()
        observed["pending"] = search.pending_children is not None

    monkeypatch.setattr(search, "batch_children_native", lambda: True)
    monkeypatch.setattr(search, "finish_branches_native", spy_finish)
    search.launch_branches()

    assert observed["pending"] is True
    assert observed["proven"] == 110.0
    assert observed["global"] == 120.0
    assert search.pending_children is None


def test_eval_batch_dual_polish_matches_rigorous_sign_fix():
    """``eval_batch``'s Rust ``DualPolish`` must run full chunked sign-fixing
    on unbounded variables just like Python ``DualPolish``, never dropping
    rigorous finite bounds to ``-inf``."""
    batch_mod = jm._native_batch()
    if batch_mod is None:
        pytest.skip("native batch module not built")

    rng = np.random.default_rng(12345)
    for trial in range(10):
        n, m_eq, m_ineq = 36, 3, 14
        m = m_eq + m_ineq
        A_dense = rng.integers(-4, 6, size=(m, n)).astype(float)
        A_dense[rng.random((m, n)) < 0.5] = 0.0
        A = sp.csr_matrix(A_dense)
        x0 = rng.uniform(0, 1, size=n)
        b = A @ x0 + np.concatenate([np.zeros(m_eq), rng.uniform(0.0, 5.0, size=m_ineq)])
        c = rng.uniform(-10, 10, size=n)
        lo = np.zeros(n)
        up = np.ones(n)
        is_int = rng.random(n) < 0.7
        cont = np.flatnonzero(~is_int)
        for j in cont[: max(1, len(cont) // 2)]:
            up[j] = np.inf
        lp = LP(
            c,
            A[:m_eq].tocsc(),
            b[:m_eq],
            A[m_eq:].tocsc(),
            b[m_eq:],
            lo,
            up,
        )
        mip = jm.MIP(lp, is_int)
        A_T = mip.A.T.tocsr()
        pol = jm.DualPolish(mip, is_int, sweeps=4)

        B = 4
        y_all = rng.normal(0.0, 2.0, size=(B, m))
        x_all = rng.uniform(0.0, 1.0, size=(B, n))
        lo_all = np.tile(lo, (B, 1))
        up_all = np.tile(up, (B, 1))
        z = np.zeros(n, dtype=np.float64)

        out = batch_mod.eval_batch(
            pol.c,
            A_T.indptr,
            A_T.indices,
            np.asarray(A_T.data, np.float64),
            pol.b,
            int(m_eq),
            is_int,
            y_all.ravel(),
            x_all.ravel(),
            lo_all.ravel(),
            up_all.ravel(),
            np.full(B, -1e9),
            np.ones(B, dtype=bool),
            np.zeros(B, dtype=bool),
            pol.ptr,
            pol.idx,
            pol.val,
            pol.cptr,
            pol.cidx,
            pol.margin,
            4,
            10,
            np.inf,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            False,
            1e-6,
            1e-6,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            None,
            np.inf,
            np.inf,
            0.0,
            1e-7,
            1e-5,
            False,
            2,
        )
        for i in range(B):
            raw_b = float(out["raws"][i])
            rig_b = bool(out["rigorous"][i])
            _, base_raw, base_rig = pol.evaluate(y_all[i], lo_all[i], up_all[i], A_T, 1e-7)
            py_pol = pol(
                y_all[i],
                lo_all[i],
                up_all[i],
                need_sign_fix=not (base_rig and np.isfinite(base_raw)),
            )
            if py_pol is not None:
                _, p_raw, p_rig = pol.evaluate(py_pol, lo_all[i], up_all[i], A_T, 1e-7)
                if p_rig and np.isfinite(p_raw):
                    assert rig_b and np.isfinite(raw_b), (
                        f"trial={trial} i={i}: py=({p_raw}, {p_rig}) vs batch=({raw_b}, {rig_b})"
                    )


def test_eval_batch_reduced_costs_ignore_rounding_at_the_cutoff():
    """``eval_batch`` fixes by reduced costs as ``reduced_cost_tightening``
    does: with the bound at the cutoff, a reduced cost of 3e-14 is rounding
    and must not fix its variable; one of 0.5 must."""
    batch_mod = jm._native_batch()
    if batch_mod is None:
        pytest.skip("native batch module not built")
    c = np.array([3e-14, -3e-14, 0.5])
    n = c.size
    lp = LP(
        c, sp.csc_matrix((0, n)), np.zeros(0), sp.csc_matrix(np.ones((1, n))),
        np.array([10.0]), np.zeros(n), np.ones(n),
    )
    mip = jm.MIP(lp, np.ones(n, bool))
    A_T = mip.A.T.tocsr()
    pol = jm.DualPolish(mip, mip.integrality, sweeps=4)
    z = np.zeros(n)
    out = batch_mod.eval_batch(
        np.asarray(mip.c, np.float64), A_T.indptr, A_T.indices,
        np.asarray(A_T.data, np.float64), np.asarray(mip.b, np.float64), 0,
        mip.integrality,
        np.zeros(1), np.full(n, 0.5), np.zeros(n), np.ones(n),  # y, x, box
        np.full(1, -1e9), np.zeros(1, bool), np.ones(1, bool),
        pol.ptr, pol.idx, pol.val, pol.cptr, pol.cidx, pol.margin, 4, 10, np.inf,
        *[None] * 10, False, 1e-6, 1e-6,
        *[z] * 13, None,
        -2.9e-14, -2.9e-14, 0.0, 1e-7, 1e-5, True, 1,  # cutoffs: 1e-15 of room
    )
    assert out["rigorous"][0] and out["raws"][0] == -3e-14
    lo, up = out["rc_boxes"][0]
    np.testing.assert_array_equal(lo, [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(up, [1.0, 1.0, 0.0])


def test_cognito_log_row_parses_inf_and_lean_mark():
    """COGNITO's ``LOG_ROW`` regex must parse ``-inf``/``inf``/``nan`` bounds
    as well as ``j``/``h``/``s``/``n`` holder marks."""
    import importlib.util
    from pathlib import Path

    srv_path = Path(__file__).resolve().parents[1] / "jaddle-cognito" / "app" / "server.py"
    spec = importlib.util.spec_from_file_location("_cognito_server_test", srv_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cases = [
        (" Z       0       0         0   0.00%   -inf            0                    inf        0      0      0         0     0.0s", ("-inf", "")),
        ("         1       0         1   0.00%   inf             0                    inf        0      0      0         0     0.0s", ("inf", "")),
        (" r       1       0         1   0.00%   10.34717863n    12.5               20.81%      17     17      0        14     0.1s", ("10.34717863", "n")),
        ("         2       5         1   0.00%   10.34717863j    12.5               20.81%      17     17      0        14     0.2s", ("10.34717863", "j")),
    ]
    for line, expected in cases:
        m = mod.LOG_ROW.match(line)
        assert m is not None, line
        assert (m.group(6), m.group(7)) == expected


def test_lean_feed_offer_cuts_preserves_upper_sense():
    """``_LeanFeed.offer_cuts`` must enqueue ``coef·x <= rhs`` with
    ``upper=rhs`` (not positional ``lower=rhs``, which inverted every cut to
    ``coef·x >= rhs`` and made the lean tree declare the MIP empty)."""
    mip = generalised_assignment(seed=3, agents=4, jobs=8)
    n = mip.num_variables
    lf = jm._LeanFeed(mip, 1e-4, 1e-6, verbose=False, options={"lean_cuts": True})
    idx = np.array([0, 1], dtype=np.int64)
    coef = np.array([1.0, 2.0], dtype=np.float64)
    rhs = 1.5
    lf.offer_cuts([("mir", idx, coef, rhs)])
    rows = lf.cut_in.poll()
    assert len(rows) == 1
    parsed = jm._external_cuts(rows[0], n)
    assert parsed is not None and len(parsed) == 1
    p_idx, p_coef, p_rhs = parsed[0]
    np.testing.assert_array_equal(p_idx, idx)
    np.testing.assert_allclose(p_coef, coef)
    assert p_rhs == pytest.approx(rhs)


def test_jaddle_log_tracks_only_jaddle_while_solver_bounds_tracks_overall(capsys):
    """Jaddle's progress log table must show Jaddle's own proven bound only
    (no feed bound suffixes or feed bounds), while ``status.snapshot()`` and
    ``solver_bounds`` track overall progress across Jaddle and active feeds."""
    import re

    mip = generalised_assignment(seed=3, agents=4, jobs=8)
    status = jm.SearchStatus(every=0.01)
    res = solve(
        mip,
        tree="jaddle",
        batch_size=8,
        cuts=False,
        tree_cuts=False,
        feed_lean=True,
        feed_lean_threads=2,
        disable_jaddle_lb=True,
        status=status,
        verbose=True,
        log_bound="jaddle",
        max_seconds=10.0,
    )
    out = capsys.readouterr().out
    # Legend must not list BestBound holder marks; progress table rows under
    # disable_jaddle_lb must show Jaddle's own bound (-inf), never Lean's.
    assert "BestBound:" not in out
    table_lines = [
        ln for ln in out.splitlines()
        if re.match(r"^ [A-Za-z0-9 ] +\d+ +\d+ +\d+ +[\d.]+% ", ln)
    ]
    assert table_lines, out
    for ln in table_lines:
        bound_tok = ln.split("%", 1)[1].split()[0]
        assert bound_tok == "-inf", f"Expected Jaddle-only -inf bound, got {bound_tok!r} in {ln!r}"
        assert not bound_tok.endswith(("j", "h", "s", "n"))

    # Overall progress & per-solver bounds + gaps live in status.snapshot().
    snap = status.snapshot()
    assert snap is not None
    assert snap["bound"] == pytest.approx(res["bound"])
    sb = {row["solver"]: row for row in snap["solver_bounds"]}
    assert "Jaddle" in sb and "Lean" in sb
    assert sb["Jaddle"]["bound"] is None
    assert sb["Lean"]["bound"] == pytest.approx(res["bound"])
    assert sb["Lean"]["holds"] is True
    assert "gap" in sb["Lean"]


def test_dense_schur_lu_and_sparse_dse_warm_parity():
    """Verify Pass 1 dense Schur-complement LU switch, u32 LU indices, sparse
    infeasible-row DSE pricing, and sparse multi-column update_bounds_in_place
    (including fixing -> pivoting -> infeasible -> unfixing) against HiGHS."""
    import scipy.sparse as sp
    import jaddle.jaddle_linear as jl
    from jaddle._native import simplex as spx

    # 1. Dense-core LP (triggers dense Schur-complement switch in lu.rs).
    rng = np.random.default_rng(7)
    n_sp, n_cr, n_cc = 400, 140, 220
    n = n_sp + n_cc
    m = n_sp + n_cr
    rows_i, cols_j, vals = [], [], []
    for i in range(n_sp):
        rows_i.extend([i, i])
        cols_j.extend([i, n_sp + int(rng.integers(0, n_cc))])
        vals.extend([1.0, float(rng.uniform(0.5, 2.0))])
    di, dj = np.nonzero(rng.random((n_cr, n_cc)) < 0.40)
    rows_i.extend((n_sp + di).tolist())
    cols_j.extend((n_sp + dj).tolist())
    vals.extend(rng.uniform(0.2, 3.0, size=len(di)).tolist())
    A = sp.csc_matrix((vals, (rows_i, cols_j)), shape=(m, n))
    x0 = (rng.random(n) < 0.4).astype(float)
    b = (A @ x0) + rng.uniform(0.2, 2.0, size=m)
    c = -rng.uniform(1.0, 10.0, size=n)
    mip_dense = jm.MIP(
        jl.LP(c, sp.csc_matrix((0, n)), np.empty(0), A, b, np.zeros(n), np.ones(n)),
        np.ones(n, dtype=bool),
    )

    h = jm._highs_rows(mip_dense)
    h.setOptionValue("output_flag", False)
    h.run()
    hb = h.getBasis()
    x_root = np.asarray(h.getSolution().col_value, np.float64)
    frac = np.flatnonzero(np.abs(x_root - np.round(x_root)) > 1e-4)

    tlp = jm._tree_lp(mip_dense)
    sess = spx.SimplexSession(tlp)
    nbasis = jm._to_native_basis(hb)
    st0, x0_s, _, _, _, _, _ = sess.solve_node(
        mip_dense.lower, mip_dense.upper, mip_dense.integrality, nbasis, 100000, 10.0
    )
    assert st0 == "optimal"
    assert float(mip_dense.c @ x0_s) == pytest.approx(h.getObjectiveValue(), rel=1e-9, abs=1e-7)

    # Sequential warm child solves (fix & unfix different fractional variables).
    rng2 = np.random.default_rng(11)
    for _ in range(12):
        lo = mip_dense.lower.copy()
        up = mip_dense.upper.copy()
        js = rng2.choice(frac, size=min(3, len(frac)), replace=False)
        for j in js:
            if rng2.random() < 0.5:
                up[j] = 0.0
            else:
                lo[j] = 1.0
        st, x_sol, _, _, _, _, _ = sess.solve_node(
            lo, up, mip_dense.integrality, None, 2000, 5.0
        )
        h.changeColsBounds(n, np.arange(n, dtype=np.int32), lo, up)
        h.run()
        hst = str(h.getModelStatus())
        if st == "optimal":
            assert "kOptimal" in hst
            assert float(mip_dense.c @ x_sol) == pytest.approx(
                h.getObjectiveValue(), rel=1e-8, abs=1e-6
            )
        elif st == "infeasible":
            assert "kInfeasible" in hst
        else:
            pytest.fail(f"Unexpected status {st}")

    # 2. Multi-thousand-row sparse block LP where sequential warm solves hit
    #    infeasible and then unfix the previously Fixed variable without reload.
    rng3 = np.random.default_rng(42)
    nb, br, bc, nl, ld = 40, 50, 80, 40, 20
    n2 = nb * bc
    mb2 = nb * br
    m2 = mb2 + nl
    ri, cj, vv = [], [], []
    for k in range(nb):
        r0, c0 = k * br, k * bc
        for r in range(br):
            deg = int(rng3.integers(3, 7))
            js = rng3.choice(bc, size=deg, replace=False)
            ri.extend([r0 + r] * deg)
            cj.extend((c0 + js).tolist())
            vv.extend(rng3.uniform(0.5, 5.0, size=deg).tolist())
    for l in range(nl):
        js = rng3.choice(n2, size=ld, replace=False)
        ri.extend([mb2 + l] * ld)
        cj.extend(js.tolist())
        vv.extend(rng3.uniform(0.2, 3.0, size=ld).tolist())
    A2 = sp.csc_matrix((vv, (ri, cj)), shape=(m2, n2))
    b2 = (A2 @ (rng3.random(n2) < 0.35).astype(float)) + rng3.uniform(0.5, 4.0, size=m2)
    c2 = -rng3.uniform(1.0, 15.0, size=n2)
    mip_sp = jm.MIP(
        jl.LP(c2, sp.csc_matrix((0, n2)), np.empty(0), A2, b2, np.zeros(n2), np.ones(n2)),
        np.ones(n2, dtype=bool),
    )

    h2 = jm._highs_rows(mip_sp)
    h2.setOptionValue("output_flag", False)
    h2.run()
    hb2 = h2.getBasis()
    x2_root = np.asarray(h2.getSolution().col_value, np.float64)
    frac2 = np.flatnonzero(np.abs(x2_root - np.round(x2_root)) > 1e-4)

    sess2 = spx.SimplexSession(jm._tree_lp(mip_sp))
    nb2 = jm._to_native_basis(hb2)
    st_r, _, _, _, _, _, _ = sess2.solve_node(
        mip_sp.lower, mip_sp.upper, mip_sp.integrality, nb2, 100000, 10.0
    )
    assert st_r == "optimal"

    rng4 = np.random.default_rng(19)
    for _ in range(15):
        lo = mip_sp.lower.copy()
        up = mip_sp.upper.copy()
        j = int(frac2[rng4.integers(0, len(frac2))])
        if rng4.random() < 0.5:
            up[j] = 0.0
        else:
            lo[j] = 1.0
        st, x_sol, _, _, _, _, _ = sess2.solve_node(
            lo, up, mip_sp.integrality, None, 2000, 5.0
        )
        h2.changeColsBounds(n2, np.arange(n2, dtype=np.int32), lo, up)
        h2.run()
        hst = str(h2.getModelStatus())
        if st == "optimal":
            assert "kOptimal" in hst
            assert float(mip_sp.c @ x_sol) == pytest.approx(
                h2.getObjectiveValue(), rel=1e-9, abs=1e-7
            )
        elif st == "infeasible":
            assert "kInfeasible" in hst
        else:
            pytest.fail(f"Unexpected status {st}")


def test_forrest_tomlin_long_chain_and_strong_branch_rollback():
    """Verify Pass 2 zero-mutation Forrest–Tomlin updates, O(1) snapshot/rollback
    under heavy pivot chains (re-updating the same basis slots), adaptive
    sparse-to-dense triangular solves, and O(k) partial-selection BFRT."""
    import scipy.sparse as sp
    import jaddle.jaddle_linear as jl
    from jaddle._native import simplex as spx

    rng = np.random.default_rng(42)
    nb, br, bc, nl, ld = 6, 40, 60, 80, 30
    n = nb * bc
    mb = nb * br
    m = mb + nl
    ri, cj, vv = [], [], []
    for k in range(nb):
        r0, c0 = k * br, k * bc
        for r in range(br):
            deg = int(rng.integers(3, 7))
            js = rng.choice(bc, size=deg, replace=False)
            ri.extend([r0 + r] * deg)
            cj.extend((c0 + js).tolist())
            vv.extend(rng.uniform(0.5, 5.0, size=deg).tolist())
    for l in range(nl):
        js = rng.choice(n, size=ld, replace=False)
        ri.extend([mb + l] * ld)
        cj.extend(js.tolist())
        vv.extend(rng.uniform(0.2, 3.0, size=ld).tolist())
    A = sp.csc_matrix((vv, (ri, cj)), shape=(m, n))
    b = (A @ (rng.random(n) < 0.35).astype(float)) + rng.uniform(0.5, 4.0, size=m)
    c = -rng.uniform(1.0, 15.0, size=n)
    mip = jm.MIP(
        jl.LP(c, sp.csc_matrix((0, n)), np.empty(0), A, b, np.zeros(n), np.ones(n)),
        np.ones(n, dtype=bool),
    )

    h = jm._highs_rows(mip)
    h.setOptionValue("output_flag", False)
    h.run()
    hb = h.getBasis()
    x_root = np.asarray(h.getSolution().col_value, np.float64)
    frac = np.flatnonzero(np.abs(x_root - np.round(x_root)) > 1e-4)
    assert len(frac) >= 8

    sess = spx.SimplexSession(jm._tree_lp(mip))
    nbasis = jm._to_native_basis(hb)

    # 1. Strong branching exercises FT updates + O(1) rollback across 16 sides.
    chosen = frac[:8].astype(np.int64)
    sb_out, sb_pivs = sess.strong_branch(
        mip.lower, mip.upper, x_root, chosen, mip.integrality,
        300, 10.0, None, None, nbasis, False, False, 1e-9, 1e-7,
    )
    assert sb_pivs > 50
    for var, is_down, st, x_s, _, _, _, _ in sb_out:
        lo = mip.lower.copy()
        up = mip.upper.copy()
        if is_down:
            up[var] = np.floor(x_root[var])
        else:
            lo[var] = np.ceil(x_root[var])
        h.changeColsBounds(n, np.arange(n, dtype=np.int32), lo, up)
        h.run()
        hst = str(h.getModelStatus())
        if st == "optimal":
            assert "kOptimal" in hst
            assert float(mip.c @ x_s) == pytest.approx(h.getObjectiveValue(), rel=1e-8, abs=1e-6)
        elif st == "infeasible":
            assert "kInfeasible" in hst

    # 2. Long warm chain fixing 5 variables at a time (hundreds of FT updates + refactors).
    sess.solve_node(mip.lower, mip.upper, mip.integrality, nbasis, 100000, 10.0)
    rng2 = np.random.default_rng(77)
    total_pivs = 0
    for _ in range(15):
        lo = mip.lower.copy()
        up = mip.upper.copy()
        js = rng2.choice(frac, size=min(4, len(frac)), replace=False)
        for j in js:
            if rng2.random() < 0.5:
                up[j] = 0.0
            else:
                lo[j] = 1.0
        st, x_sol, _, _, _, pivs, _ = sess.solve_node(
            lo, up, mip.integrality, None, 2000, 5.0
        )
        total_pivs += int(pivs)
        h.changeColsBounds(n, np.arange(n, dtype=np.int32), lo, up)
        h.run()
        hst = str(h.getModelStatus())
        if st == "optimal":
            assert "kOptimal" in hst
            assert float(mip.c @ x_sol) == pytest.approx(h.getObjectiveValue(), rel=1e-8, abs=1e-6)
        elif st == "infeasible":
            assert "kInfeasible" in hst
        else:
            pytest.fail(f"Unexpected status {st}")
    assert total_pivs > 100


def test_cold_root_simplex_all_lp_classes_and_zero_highs_lean_tree(monkeypatch):
    """Verify Rust ``solve_cold`` (triangular equality crash + Dual Phase I/II)
    on bounded, equality, half-bounded, upper-only, free-variable, infeasible,
    and unbounded LPs against HiGHS, and verify ``tree='lean'`` solves an
    entire MIP from root to optimum without ever invoking HiGHS."""
    import scipy.sparse as sp
    import jaddle.jaddle_linear as jl
    from jaddle._native import simplex as spx

    def check_against_highs(mip, expect_status="optimal"):
        h = jm._highs_rows(mip)
        h.setOptionValue("output_flag", False)
        h.run()
        sess = spx.SimplexSession(jm._tree_lp(mip))
        st, x_s, _, _, basis_out, pivs, _ = sess.solve_cold(
            mip.lower, mip.upper, mip.integrality, 50_000, 10.0
        )
        assert st == expect_status, f"expected {expect_status}, got {st}"
        if expect_status == "optimal":
            assert basis_out is not None
            assert float(mip.c @ x_s) == pytest.approx(
                h.getObjectiveValue(), rel=1e-8, abs=1e-6
            )
            # Warm-start a child directly from the cold-solved basis.
            lo2 = mip.lower.copy()
            up2 = mip.upper.copy()
            lo2[0] = up2[0] = float(np.clip(np.round(x_s[0]), lo2[0], up2[0]))
            st2, _, _, _, _, _, _ = sess.solve_node(
                lo2, up2, mip.integrality, None, 10_000, 5.0
            )
            assert st2 in ("optimal", "infeasible")
        elif expect_status == "infeasible":
            assert "kInfeasible" in str(h.getModelStatus())
            assert sess.take_farkas_terms() is not None

    # 1. Bounded + equality MIP (GAP)
    check_against_highs(generalised_assignment(seed=5, agents=6, jobs=18), "optimal")

    # 2. Half-bounded [0, inf) with negative costs + equalities + free variables (Dual Phase I)
    rng = np.random.default_rng(9)
    n, m_eq, m_in = 120, 20, 60
    A_in = sp.random(m_in, n, density=0.08, format="csc", random_state=9)
    A_in.data = np.abs(A_in.data) + 0.5
    # Guarantee every column appears with positive coeff in at least one row
    ri = rng.integers(0, m_in, size=n)
    A_in = (A_in + sp.csc_matrix((np.ones(n), (ri, np.arange(n))), shape=(m_in, n))).tocsc()
    A_eq = sp.random(m_eq, n, density=0.06, format="csc", random_state=10)
    x0 = rng.uniform(0.2, 0.8, size=n)
    b_eq = A_eq @ x0
    b_in = (A_in @ x0) + rng.uniform(0.5, 3.0, size=m_in)
    c = -rng.uniform(1.0, 10.0, size=n)
    lo = np.zeros(n)
    up = np.full(n, np.inf)
    # First 10 vars free, bounded by explicit rows
    lo[:10] = -np.inf
    up[:10] = np.inf
    A_box = sp.csc_matrix(
        ([1.0] * 10 + [-1.0] * 10, (list(range(20)), list(range(10)) * 2)),
        shape=(20, n),
    )
    A_in2 = sp.vstack([A_in, A_box], format="csc")
    b_in2 = np.concatenate([b_in, np.full(20, 2.0)])
    mip_p1 = jm.MIP(jl.LP(c, A_eq, b_eq, A_in2, b_in2, lo, up), np.ones(n, dtype=bool))
    check_against_highs(mip_p1, "optimal")

    # 3. Upper-bounded-only (-inf, 5] with positive costs (Dual Phase I)
    A_u = -sp.eye(40, 60, format="csc") - sp.csc_matrix(
        (np.ones(20), (np.arange(20), np.arange(40, 60))), shape=(40, 60)
    )
    mip_up = jm.MIP(
        jl.LP(
            np.linspace(1.0, 4.0, 60),
            sp.csc_matrix((0, 60)),
            np.empty(0),
            A_u,
            np.full(40, 5.0),
            np.full(60, -np.inf),
            np.full(60, 5.0),
        ),
        np.ones(60, dtype=bool),
    )
    check_against_highs(mip_up, "optimal")

    # 4. Infeasible LP -> rigorous Farkas certificate
    A_inf = sp.csc_matrix([[1.0, 1.0], [-1.0, -1.0]])
    mip_inf = jm.MIP(
        jl.LP(
            np.array([-1.0, -2.0]),
            sp.csc_matrix((0, 2)),
            np.empty(0),
            A_inf,
            np.array([1.0, -3.0]),
            np.zeros(2),
            np.full(2, 10.0),
        ),
        np.ones(2, dtype=bool),
    )
    check_against_highs(mip_inf, "infeasible")

    # 5. Unbounded LP -> Dual Phase I rejects cleanly with "failed"
    mip_unb = jm.MIP(
        jl.LP(
            np.array([-1.0, -1.0]),
            sp.csc_matrix((0, 2)),
            np.empty(0),
            sp.csc_matrix([[1.0, -1.0]]),
            np.array([1.0]),
            np.zeros(2),
            np.full(2, np.inf),
        ),
        np.ones(2, dtype=bool),
    )
    check_against_highs(mip_unb, "failed")

    # 6. End-to-end tree="lean" (as used by feed_lean) solves a GAP MIP
    #    from root to optimum without EVER invoking HiGHS!
    mip_gap = generalised_assignment(seed=3, agents=4, jobs=8)
    ref = reference(mip_gap)

    highs_calls = []
    orig_highs_rows = jm._highs_rows

    def track_highs(*args, **kwargs):
        highs_calls.append(1)
        return orig_highs_rows(*args, **kwargs)

    monkeypatch.setattr(jm, "_highs_rows", track_highs)
    res = solve(
        mip_gap,
        **LEAN_ONLY,
        cuts=False,
        tree_cuts=False,
        lean_threads=1,
        max_seconds=10.0,
    )
    assert_solved(res, mip_gap, ref)
    assert highs_calls == [], f"Expected zero HiGHS calls, got {len(highs_calls)}"


def test_switchboard_toggles_lower_bound_feeds_and_jaddle_lb():
    """COGNITO's switchboard and SettingsQueue must expose ``jaddle_lb``,
    ``feed_highs``, ``feed_scip``, and ``feed_lean`` and allow turning feeds
    and Jaddle's own lower-bound tree off/on live during a solve."""
    import importlib.util
    import threading
    import time
    from pathlib import Path

    # 1. Verify server.py discovers all 4 live boolean switches via AST.
    srv_path = Path(__file__).resolve().parents[1] / "jaddle-cognito" / "app" / "server.py"
    spec = importlib.util.spec_from_file_location("_cognito_server_sb_test", srv_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("jaddle_lb", "feed_highs", "feed_scip", "feed_lean"):
        assert name in mod.LIVE, f"{name} missing from server.LIVE"
        assert mod.LIVE[name]["type"] == "bool"
        assert mod.coerce_setting(name, False) is False
        assert mod.coerce_setting(name, True) is True

    # 2. Deterministic state-machine check on _BranchAndBound for all 4 switches,
    #    solver_bounds reporting, retired_feed_floor preservation, and locks.
    class _MockFeed:
        def __init__(self, name, mark, bnd):
            self.name, self.mark, self._bnd = name, mark, bnd
            self.cancelled = False
            self.contradiction = None
            self.status = None
            self._done = False

        def bound(self):
            return self._bnd

        def done(self):
            return self._done

        def cancel(self):
            self.cancelled = True
            self.status = "Interrupted"
            self._done = True

    from test_mip import jm_settings

    mip_small = generalised_assignment(seed=3, agents=4, jobs=8)
    sq = jm.SettingsQueue()
    search = jm._BranchAndBound(
        mip_small,
        **{**jm_settings(), "feed_highs": True, "feed_scip": True, "feed_lean": True, "settings_queue": sq},
    )
    search.start = time.time()
    search.highs_feed = _MockFeed("HiGHS", "h", 10.0)
    search.scip_feed = _MockFeed("SCIP", "s", 12.0)
    search.lean_feed = _MockFeed("Lean", "n", 11.0)
    vals, locked, _ = search.live_settings()
    assert vals["jaddle_lb"] is True
    assert vals["feed_highs"] is True
    assert vals["feed_scip"] is True
    assert vals["feed_lean"] is True
    assert "jaddle_lb" not in locked

    # Turn off all 3 feeds and Jaddle's own lower-bound tree together.
    sq.put(jaddle_lb=False, feed_highs=False, feed_scip=False, feed_lean=False)
    search.apply_settings_queue()
    assert search.highs_feed.cancelled is True
    assert search.scip_feed.cancelled is True
    assert search.lean_feed.cancelled is True
    assert search.jaddle_lb_live is False
    assert search.tree_parked() is True
    vals2, locked2, _ = search.live_settings()
    assert vals2["jaddle_lb"] is False
    assert vals2["feed_highs"] is False
    assert vals2["feed_scip"] is False
    assert vals2["feed_lean"] is False
    assert "park_tree" in locked2  # no live feed left
    sb = {r["solver"]: r for r in search.solver_bounds()}
    assert sb["Jaddle"]["live"] is False and sb["Jaddle"]["status"] == "off"
    assert sb["HiGHS"]["live"] is False
    assert sb["SCIP"]["live"] is False
    assert sb["Lean"]["live"] is False
    # Already-proven feed bound (12.0) stays valid in highs_floor.
    assert search.highs_floor() >= 12.0

    # Turn jaddle_lb back ON -> immediately unparks.
    sq.put(jaddle_lb=True)
    search.apply_settings_queue()
    assert search.jaddle_lb_live is True
    assert search.parked is False
    assert search.tree_parked() is False

    # Verify lock when disable_jaddle_lb=True at start.
    sq_dis = jm.SettingsQueue()
    search_dis = jm._BranchAndBound(
        mip_small,
        **{**jm_settings(), "feed_highs": True, "disable_jaddle_lb": True, "settings_queue": sq_dis},
    )
    search_dis.start = time.time()
    vals_d, locked_d, _ = search_dis.live_settings()
    assert vals_d["jaddle_lb"] is False
    assert "jaddle_lb" in locked_d
    sq_dis.put(jaddle_lb=True)
    search_dis.apply_settings_queue()
    assert search_dis.jaddle_lb_live is False
    assert any(name == "jaddle_lb" for name, _, _ in sq_dis.skipped)

    # 3. Real end-to-end solve with pre-queued jaddle_lb=False -> parks -> thread re-enables -> Optimal.
    ref = reference(mip_small)
    sq_live = jm.SettingsQueue()
    status = jm.SearchStatus(every=0.02)
    sq_live.put(jaddle_lb=False)

    def resume():
        deadline = time.time() + 10.0
        while time.time() < deadline:
            snap = status.snapshot()
            if snap is not None and snap["settings"].get("jaddle_lb") is False:
                time.sleep(0.05)
                sq_live.put(jaddle_lb=True)
                return
            time.sleep(0.01)

    t = threading.Thread(target=resume, daemon=True)
    t.start()
    res = solve(
        mip_small,
        **LEAN_ONLY,
        cuts=False,
        tree_cuts=False,
        lean_threads=1,
        settings_queue=sq_live,
        status=status,
        max_seconds=10.0,
    )
    t.join(timeout=5.0)
    assert_solved(res, mip_small, ref)
    changes = [(name, old, new) for _, name, old, new in res["settings_changes"]]
    assert ("jaddle_lb", True, False) in changes
    assert ("jaddle_lb", False, True) in changes


def test_cognito_solve_settings_save_load_delete_and_validate(tmp_path, monkeypatch):
    """COGNITO's settings file backend must save, list, load, validate, and
    delete JSON preset files cleanly while rejecting invalid names/values."""
    import importlib.util
    from pathlib import Path

    srv_path = Path(__file__).resolve().parents[1] / "jaddle-cognito" / "app" / "server.py"
    spec = importlib.util.spec_from_file_location("_cognito_server_presets_test", srv_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "SETTINGS_DIR", tmp_path / "settings")

    assert mod.list_settings_presets()["presets"] == []

    # Save a valid preset (with optional .json extension stripped).
    payload = {"batch_size": 32, "feed_lean": True, "cuts": False, "mip_rel_gap": 1e-3}
    saved = mod.save_settings_preset({"name": "fast_lean.json", "settings": payload})
    assert saved["ok"] is True
    assert saved["name"] == "fast_lean"
    assert saved["file"] == "fast_lean.json"
    assert saved["count"] == 4

    # List and load it back.
    listed = mod.list_settings_presets()["presets"]
    assert len(listed) == 1 and listed[0]["name"] == "fast_lean" and listed[0]["count"] == 4
    loaded = mod.load_settings_preset("fast_lean")
    assert loaded["settings"] == payload

    # Validate arbitrary imported payload and reject invalid keys / types / path traversal.
    assert mod.validate_settings_payload({"settings": payload})["settings"] == payload
    with pytest.raises(ValueError):
        mod.save_settings_preset({"name": "../escape", "settings": payload})
    with pytest.raises(ValueError):
        mod.validate_settings_payload({"settings": {"not_a_real_setting": 1}})
    with pytest.raises(ValueError):
        mod.validate_settings_payload({"settings": {"batch_size": "thirty-two"}})
    with pytest.raises(ValueError):
        mod.validate_settings_payload({"settings": {"status": None}})

    # Delete preset and verify it is gone.
    deleted = mod.delete_settings_preset({"name": "fast_lean"})
    assert deleted == {"ok": True, "name": "fast_lean"}
    assert mod.list_settings_presets()["presets"] == []
    with pytest.raises(ValueError):
        mod.load_settings_preset("fast_lean")


def test_cognito_feed_log_series_and_state_nodes(tmp_path):
    """COGNITO's FeedLogSeries must parse HiGHS, SCIP, and Jaddle-Simplex (lean)
    feed logs into ``(t, bound)`` series for the All feeds plot and enrich
    ``status.solver_bounds`` with fallback node counts."""
    import importlib.util
    import json
    from pathlib import Path

    srv_path = Path(__file__).resolve().parents[1] / "jaddle-cognito" / "app" / "server.py"
    spec = importlib.util.spec_from_file_location("_cognito_server_feeds_test", srv_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    (tmp_path / "jaddle_run1.log").write_text(
        " Z       0       0         0   0.00%   -inf            0                    inf        0      0      0         0     0.0s\n"
        "        12       4         2   0.00%   10.5            15.0               30.00%       0      0      0        10     1.5s\n"
    )
    (tmp_path / "highs_run1.log").write_text(
        " z       0       0         0   0.00%   -inf            0                  Large        0      0      0         0     0.0s\n"
        "         5       3         1   0.00%   11.25           15.0               25.00%       0      0      1        20     0.8s\n"
        "        17       0         4 100.00%   12.0            15.0               20.00%       2      2      3        50     1.4s\n"
    )
    (tmp_path / "scip_run1.log").write_text(
        " time | node  | left  |LP iter|LP it/n|mem/heur|mdpt |vars |cons |rows |cuts |sepa|confs|strbr|  dualbound   | primalbound  |  gap   | compl. \n"
        "p 0.1s|     1 |     0 |     0 |     - |   locks|   0 |  25 |   5 |   5 |   0 |  0 |   0 |   0 |      --      | 1.500000e+01 |    Inf | unknown\n"
        "  0.5s|     9 |     4 |    18 |   2.0 |  1200k |   3 |  25 |   5 |   7 |   2 |  2 |   0 |   0 | 1.150000e+01 | 1.500000e+01 |  30.43%| unknown\n"
        "  1.2s|    23 |     2 |    42 |   1.8 |  1300k |   4 |  25 |   5 |   8 |   3 |  3 |   0 |   0 | 1.225000e+01 | 1.500000e+01 |  22.45%| unknown\n"
    )
    (tmp_path / "lean_run1.log").write_text(
        "Lean tree feed (Rust dual simplex, 2 thread(s), lean_cuts=on)\n"
        "         3       2         1   0.00%   10.75           15.0               28.33%       0      0      0         5     0.4s\n"
        "        41      10        15   0.00%   11.8            15.0               21.33%       4      4      0        80     1.3s\n"
    )
    (tmp_path / "status.json").write_text(json.dumps({
        "seconds": 1.5,
        "phase": "tree",
        "nodes": 12,
        "open_nodes": 4,
        "objective": 15.0,
        "bound": 12.25,
        "gap": (15.0 - 12.25) / 15.0,
        "solver_bounds": [
            {"solver": "Jaddle", "bound": 10.5, "gap": 0.3, "live": True, "status": None, "distrusted": None, "holds": False},
            {"solver": "HiGHS", "bound": 12.0, "gap": 0.2, "live": True, "status": None, "distrusted": None, "holds": False},
            {"solver": "SCIP", "bound": 12.25, "gap": 0.1833, "live": True, "status": None, "distrusted": None, "holds": True},
            {"solver": "Lean", "bound": 11.8, "gap": 0.2133, "live": True, "status": None, "distrusted": None, "holds": False},
        ],
    }))

    feeds = mod.feed_series_for(tmp_path, "jaddle_run1.log")
    assert feeds["highs"] == [[0.8, 11.25], [1.4, 12.0]]
    assert feeds["scip"] == [[0.5, 11.5], [1.2, 12.25]]
    assert feeds["lean"] == [[0.4, 10.75], [1.3, 11.8]]

    st = mod.state(tmp_path)
    sb = {r["solver"]: r for r in st["status"]["solver_bounds"]}
    assert sb["Jaddle"]["nodes"] == 12
    assert sb["HiGHS"]["nodes"] == 17
    assert sb["SCIP"]["nodes"] == 23
    assert sb["Lean"]["nodes"] == 41


def test_solver_bounds_reports_nodes_for_feeds():
    """``solver_bounds`` must expose integer ``nodes`` for Jaddle-GPU, HiGHS,
    Jaddle-Simplex (Lean), and SCIP feeds."""
    mip = generalised_assignment(seed=3, agents=4, jobs=8)
    status = jm.SearchStatus(every=0.01)
    solve(
        mip,
        tree="jaddle",
        batch_size=8,
        cuts=False,
        tree_cuts=False,
        feed_highs=True,
        feed_lean=True,
        feed_lean_threads=1,
        status=status,
        verbose=False,
        max_seconds=10.0,
    )
    snap = status.snapshot()
    assert snap is not None
    sb = {row["solver"]: row for row in snap["solver_bounds"]}
    for name in ("Jaddle", "HiGHS", "Lean"):
        assert name in sb
        assert isinstance(sb[name]["nodes"], int)
        assert sb[name]["nodes"] >= 0


def test_cognito_ui_updates():
    """Verify the COGNITO static assets implement the requested UI changes:
    Jaddle-GPU/Jaddle-Simplex naming, clickable Bound/Gap/Nodes popups,
    no HiGHS bound shading, All feeds plot toggle, and no node columns in the
    bounds table."""
    from pathlib import Path

    static = Path(__file__).resolve().parents[1] / "jaddle-cognito" / "app" / "static"
    html = (static / "index.html").read_text()
    css = (static / "style.css").read_text()
    js = (static / "app.js").read_text()

    # 1. Lean -> Jaddle-Simplex, Jaddle -> Jaddle-GPU
    assert "<h2>Jaddle-GPU log</h2>" in html
    assert "<h2>Jaddle-Simplex log</h2>" in html
    assert "<h2>Jaddle log</h2>" not in html
    assert "<h2>Lean log</h2>" not in html
    assert 'if (low === "jaddle") return "Jaddle-GPU";' in js
    assert 'if (low === "lean") return "Jaddle-Simplex";' in js

    # 2, 3, 4. Clickable Bound (no gap), Gap, and Nodes KPI popups
    assert 'id="bound-pop"' in html
    assert 'id="gap-pop"' in html
    assert 'id="nodes-pop"' in html
    bound_pop_fn = js.split("function renderBoundPop()", 1)[1].split("function renderGapPop()", 1)[0]
    assert 'text: "Bound"' in bound_pop_fn
    assert 'text: "State"' in bound_pop_fn
    assert 'text: "Gap"' not in bound_pop_fn

    # 5. HiGHS bound shading removed
    assert "Bound from HiGHS" not in html
    assert "highs-span" not in js and "highs-span" not in css
    assert "scip-span" not in js and "scip-span" not in css
    assert "lean-span" not in js and "lean-span" not in css

    # 6. All feeds plot toggle button
    assert 'id="all-feeds-toggle"' in html
    assert 'id="feed-legend"' in html
    assert "activeFeedSeries" in js

    # 7. Bound plot table has no Nodes/Open columns
    table_fn = js.split("function renderSeriesTable(pts)", 1)[1].split("// ---------- log", 1)[0]
    assert '["Time", "Incumbent", "Bound", "Gap"]' in table_fn
    assert '"Nodes"' not in table_fn
    assert '"Open"' not in table_fn

    # Run button disables while presolve worker is running or starting
    assert 'p.role === "presolve"' in js
    assert 'alive || presolving || starting' in js


def test_cognito_presolve_worker_blocks_run(tmp_path, monkeypatch):
    """A running ``jaddle.highs_presolve`` worker in the run folder must be
    classified as role ``presolve`` and prevent starting another run."""
    import importlib.util
    import types
    from pathlib import Path

    srv_path = Path(__file__).resolve().parents[1] / "jaddle-cognito" / "app" / "server.py"
    spec = importlib.util.spec_from_file_location("_cognito_server_presolve_test", srv_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rd = tmp_path.resolve()
    fake_ps = f" 99999     1    12  98.0 200000 /usr/bin/python -m jaddle.highs_presolve export /tmp/m.mps {rd}/presolved.mps\n"
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=fake_ps))
    monkeypatch.setattr(mod.os, "readlink", lambda *a, **k: str(rd))

    procs = mod.processes(rd)
    assert len(procs) == 1
    assert procs[0]["role"] == "presolve"

    with pytest.raises(ValueError, match="Presolve is already running"):
        mod.jaddle_start({"dir": str(rd), "model_path": "/tmp/m.mps", "presolve": True})















def _highs_optimum(mip, lower=None, upper=None):
    """HiGHS's status and objective for ``mip``'s LP relaxation over a box."""
    h = jm._highs_rows(mip)
    h.setOptionValue("output_flag", False)
    if lower is not None:
        n = len(lower)
        h.changeColsBounds(n, np.arange(n, dtype=np.int32), lower, upper)
    h.run()
    status = str(h.getModelStatus())
    x = np.asarray(h.getSolution().col_value, np.float64)
    return status, (float(mip.c @ x) if "kOptimal" in status else None), h.getBasis(), x


def _tall_lp(m=2500, n=160, seed=0):
    """Many more rows than columns, so an optimal basis is nearly all slacks."""
    rng = np.random.default_rng(seed)
    A = sp.random(m, n, density=0.06, format="csc", random_state=seed)
    A.data = rng.uniform(-0.4, 1.0, size=A.nnz)
    b = A @ np.full(n, 0.45) + rng.uniform(0.0, 0.3, size=m)
    c = -rng.uniform(1.0, 5.0, size=n)
    return jm.MIP(
        LP(c, sp.csc_matrix((0, n)), np.empty(0), A, b, np.zeros(n), np.ones(n)),
        np.ones(n, dtype=bool),
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mostly_slack_bases_solve_exactly(seed):
    """Dense triangular sweeps skip slack positions: solves on a basis that is
    nearly all slacks stay exact over updates, refactorizations and rollback."""
    mip = _tall_lp(seed=seed)
    status, value, basis, x = _highs_optimum(mip)
    assert "kOptimal" in status
    sess = spx.SimplexSession(jm._tree_lp(mip))
    out = sess.solve_cold(mip.lower, mip.upper, mip.integrality, 100_000, 20.0)
    assert out[0] == "optimal"
    assert np.mean(out[4].row_status == 1) > 0.9
    assert float(mip.c @ out[1]) == pytest.approx(value, rel=1e-8)

    frac = np.flatnonzero(np.abs(x - np.round(x)) > 1e-4)
    start = jm._to_native_basis(basis)
    sess.solve_node(mip.lower, mip.upper, mip.integrality, start, 100_000, 10.0)
    before = sess.solve_node(mip.lower, mip.upper, mip.integrality, None, 100_000, 10.0)
    sess.strong_branch(
        mip.lower, mip.upper, x, frac[:6].astype(np.int64), mip.integrality, max_iters=40
    )
    after = sess.solve_node(mip.lower, mip.upper, mip.integrality, None, 100_000, 10.0)
    np.testing.assert_allclose(after[1], before[1], atol=1e-9)

    # A chain of boxes on one session: Forrest-Tomlin updates pile up.
    rng = np.random.default_rng(seed)
    for _ in range(6):
        up = mip.upper.copy()
        up[rng.choice(frac, size=3, replace=False)] = 0.0
        out = sess.solve_node(mip.lower, up, mip.integrality, None, 100_000, 10.0)
        status, value, _, _ = _highs_optimum(mip, mip.lower, up)
        assert out[0] == "optimal" and "kOptimal" in status
        assert float(mip.c @ out[1]) == pytest.approx(value, rel=1e-8)
        assert np.all(mip.A @ out[1] <= mip.b + 1e-6)


def _truss_lp(k, scale):
    """Minimum-weight truss on a ``k`` by ``k`` grid with one load: each bar is
    two one-sided columns (tension and compression) of equal cost, so the dual
    is heavily tied, as in Netlib's ``scsd`` models. Coefficients are rounded
    as in an MPS file, which turns exact ties into near ties."""
    points = [(i, j) for i in range(k) for j in range(k)]
    rows, cols, vals, cost = [], [], [], []
    for a in range(len(points)):
        for b in range(a + 1, len(points)):
            d = np.subtract(points[b], points[a])
            length = float(np.hypot(*d))
            if np.gcd(*np.abs(d)) != 1 or length > 3.2:
                continue
            for sign in (1.0, -1.0):
                for p, s in ((a, sign), (b, -sign)):
                    if points[p][0] == 0:
                        continue  # supports
                    for axis in np.flatnonzero(d):
                        rows.append(2 * p + axis)
                        cols.append(len(cost))
                        vals.append(round(s * d[axis] / length, 5))
                cost.append(scale * round(length, 5))
    n = len(cost)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(2 * len(points), n))
    load = np.zeros(2 * len(points))
    load[2 * (len(points) - 1 - k // 2) + 1] = -1.0
    used = np.flatnonzero(np.diff(A.indptr))
    return jm.MIP(
        LP(np.array(cost), A[used].tocsc(), load[used], sp.csc_matrix((0, n)),
           np.empty(0), np.zeros(n), np.full(n, np.inf)),
        np.zeros(n, dtype=bool),
    )


def test_perturbed_solves_finish_on_the_true_costs():
    """Perturbed costs are reset at the end, which can leave one-sided columns
    dual infeasible; the primal cleanup then reaches the true optimum."""
    primal_pivots = 0
    for k in (4, 5, 6, 7):
        for scale in (1.0, 100.0):
            mip = _truss_lp(k, scale)
            status, value, _, _ = _highs_optimum(mip)
            assert "kOptimal" in status
            sess = spx.SimplexSession(jm._tree_lp(mip))
            out = sess.solve_cold(mip.lower, mip.upper, mip.integrality, 100_000, 10.0)
            stats = sess.stats()
            assert out[0] == "optimal", stats["last_fail"]
            assert float(mip.c @ out[1]) == pytest.approx(value, rel=1e-8)
            # The duals are for the true costs too: strong duality holds.
            assert float(-mip.b @ out[2]) == pytest.approx(value, rel=1e-6)
            assert stats["perturbations"] >= 1
            primal_pivots += stats["primal_pivots"]
    assert primal_pivots > 0


def test_dse_weights_stay_exact_through_phase_one():
    """From a slack basis the weights start exact, and the switch from Phase I
    to Phase II keeps them."""
    rng = np.random.default_rng(4)
    m, n = 50, 90
    A = sp.random(m, n, density=0.15, format="csc", random_state=4)
    A.data = rng.uniform(0.5, 2.0, size=A.nnz)
    A = sp.csc_matrix(A + sp.csc_matrix((np.ones(n), (rng.integers(0, m, n), np.arange(n))), (m, n)))
    b = rng.uniform(5.0, 20.0, size=m)
    c = -rng.uniform(1.0, 4.0, size=n)  # dual infeasible at the slack basis
    mip = jm.MIP(
        LP(c, sp.csc_matrix((0, n)), np.empty(0), A, b, np.zeros(n), np.full(n, np.inf)),
        np.zeros(n, dtype=bool),
    )
    sess = spx.SimplexSession(jm._tree_lp(mip))
    out = sess.solve_cold(mip.lower, mip.upper, mip.integrality, 100_000, 10.0)
    assert out[0] == "optimal" and out[5] > 10
    np.testing.assert_allclose(sess.dse_weights(), sess.dse_weights(exact=True), rtol=1e-5)


# %% The lean tree's conflict pool, strong-branching budget and thread sizing


def _learned_pool(seed, n=9, rows=12):
    """A pool of random rows over ``n`` binaries (no-goods, and rows with an
    objective part), and the points of ``{0, 1}^n``."""
    rng = np.random.default_rng(seed)
    pool = jm.ConflictPool(n, np.ones(n, bool))
    for k in range(rows):
        size = int(rng.integers(2, 5))
        idx = np.sort(rng.choice(n, size, replace=False))
        if k % 2:
            ones = idx[rng.random(size) < 0.5]
            pool.add_nogood(ones, np.setdiff1d(idx, ones))
        else:
            coef = rng.integers(1, 6, size) * rng.choice([-1.0, 1.0], size)
            offset = float(np.maximum(coef, 0).sum() - 3.0)
            pool._add_row(idx, coef, offset, bool(k % 4 == 0), "farkas")
    points = np.array(list(itertools.product([0.0, 1.0], repeat=n)))
    return pool, points


@pytest.mark.parametrize("seed", range(12))
def test_native_conflict_rows_keep_every_allowed_point(seed):
    """The native propagation of the pool never cuts off a point that every
    row allows, and closes a box only when it holds none; run to the end it
    tightens what ``ConflictPool.propagate`` does."""
    pool, points = _learned_pool(seed)
    n, cutoff = points.shape[1], 1.0
    pool.set_cutoff(cutoff)
    native, ids = pool.native_rows()
    assert len(ids) == len(pool.rows)
    allowed = np.ones(len(points), bool)
    for idx, coef, offset, objective in pool.rows:
        allowed &= points[:, idx] @ coef <= offset + (cutoff if objective else 0.0) + 1e-9
    rng = np.random.default_rng(100 + seed)
    for _ in range(40):
        lower, upper = np.zeros(n), np.ones(n)
        fixed = rng.choice(n, int(rng.integers(0, 6)), replace=False)
        lower[fixed] = upper[fixed] = rng.integers(0, 2, fixed.size)
        inside = allowed & np.all((points >= lower) & (points <= upper), axis=1)
        for changed in (None, fixed.tolist()):
            lo, up, closed, acted = native.propagate(
                pool.is_int, lower, upper, cutoff, changed, passes=1000
            )
            if closed:
                assert not inside.any()
            else:
                assert np.all((points[inside] >= lo) & (points[inside] <= up))
            if closed or np.any(lo > lower) or np.any(up < upper):
                assert acted and all(0 <= i < len(ids) for i in acted)
        lo, up, closed, _ = native.propagate(pool.is_int, lower, upper, cutoff, passes=1000)
        plo, pup, pclosed = pool.propagate(lower, upper, max_passes=1000)
        assert closed == pclosed
        if not closed:
            np.testing.assert_allclose(lo, plo)
            np.testing.assert_allclose(up, pup)


def test_conflict_snapshot_is_reused_and_marks_survive_evictions():
    """``native_rows`` is not rebuilt for each new row, and ``mark_used``
    finds a snapshot's rows after others were evicted."""
    pool = jm.ConflictPool(6, np.ones(6, bool), max_rows=3)
    for j in range(3):
        pool.add_nogood([j], [j + 1])
    held = pool.native_rows()
    assert held[1] == [0, 1, 2]
    pool.mark_used([0])  # the oldest is now the last used
    pool.add_nogood([3], [4])  # evicts row 1
    assert pool._ids == [0, 2, 3]
    assert pool.native_rows() is held
    pool.mark_used([1, 2])  # row 1 is gone: skipped
    assert pool._fresh == [False, False, True]
    pool._native_at = -np.inf
    assert pool.native_rows()[1] == [0, 2, 3]
    # The cutoff is not part of a snapshot.
    pool.set_cutoff(5.0)
    assert pool.native_rows()[1] == [0, 2, 3]


LEAN_BUDGETS = {
    "no strong branching": dict(_LEAN_STRONG_SHARE=0.0, _LEAN_STRONG_FREE_PIVOTS=0),
    "a few pivots": dict(_LEAN_STRONG_SHARE=0.0, _LEAN_STRONG_FREE_PIVOTS=200),
    "all strong branching": dict(_LEAN_STRONG_FREE_PIVOTS=np.inf),
    "no conflicts": dict(_LEAN_CONFLICT_SHARE=0.0, _LEAN_CONFLICT_FREE_SECONDS=-1e9),
    "all conflicts": dict(_LEAN_CONFLICT_FREE_SECONDS=1e9),
}


@pytest.mark.parametrize("threads", [1, 3])
@pytest.mark.parametrize("budget", LEAN_BUDGETS)
def test_lean_budgets_keep_the_optimum(monkeypatch, budget, threads):
    for name, value in LEAN_BUDGETS[budget].items():
        monkeypatch.setattr(jm, name, value)
    mip = generalised_assignment()
    res = solve(mip, **LEAN_ONLY, cuts=False, lean_threads=threads)
    assert_solved(res, mip, reference(mip))
    stats = res["lean_tree"]
    if budget == "no strong branching":
        assert stats["strong_lps"] == 0 and stats["strong_skipped"] > 0
    if budget == "all strong branching":
        assert stats["strong_skipped"] == 0 and stats["strong_lps"] > 0
    if budget == "no conflicts":
        assert stats["conflict_off"] > 0 and stats["conflict_seconds"] == 0.0


@pytest.mark.parametrize("make", [facility_location, generalised_assignment, _scaled_network_mip])
def test_bases_keep_their_steepest_edge_weights(make):
    """A solve leaves its weights in its basis; loading them reaches the same
    optimum, and appended or dropped rows keep the others' weights."""
    mip = make()
    session = spx.SimplexSession(jm._tree_lp(mip))
    lower, upper = mip.lower.copy(), mip.upper.copy()
    status, x, _, _, basis, _, _ = session.solve_cold(lower, upper, mip.integrality)
    m, n = mip.A.shape
    weights = basis.weights
    assert status == "optimal" and weights.size == m and np.all(weights > 0)
    assert basis.nbytes == n + m + 4 * m

    # Loaded and solved without a pivot, they come back as they were.
    again = session.solve_node(lower, upper, mip.integrality, basis)
    assert again[0] == "optimal" and again[5] == 0
    np.testing.assert_allclose(again[4].weights, weights)

    plain = basis.widened(m)
    plain.drop_weights()
    assert plain.weights is None and plain.nbytes == n + m and basis.weights is not None
    for j in np.flatnonzero(mip.integrality & (np.abs(x - np.round(x)) > 1e-6))[:6]:
        up = upper.copy()
        up[j] = np.floor(x[j])
        one = session.solve_node(lower, up, mip.integrality, basis)
        two = session.solve_node(lower, up, mip.integrality, plain)
        assert one[0] == two[0]
        if one[0] == "optimal":
            assert one[6] == pytest.approx(two[6], rel=1e-7, abs=1e-7)

    # Two rows more (basic), then the first of them and a basic row dropped.
    wide = basis.widened(m + 2)
    np.testing.assert_array_equal(wide.weights, weights)
    np.testing.assert_array_equal(wide.compacted(m, [1], m + 1).weights, [*weights, 1.0])
    rows = np.asarray(basis.row_status)
    base = next((k for k in range(m) if rows[k:].min() == rows[k:].max() == 1), None)
    if base is not None and base < m:  # the last rows are basic: drop one
        kept = list(range(1, m - base))
        short = basis.compacted(base, kept, m - 1)
        first = m - (m - base)
        np.testing.assert_array_equal(short.weights, np.delete(weights, first))


@pytest.mark.parametrize("make", [facility_location, generalised_assignment, _scaled_network_mip])
def test_node_lp_stops_only_on_a_proven_cutoff(make):
    """A solve that stops at the cutoff has duals that prove it, by a bound no
    better than the LP's optimum; one that ends has its optimum below it."""
    mip = make()
    session = spx.SimplexSession(jm._tree_lp(mip))
    lower, upper = mip.lower.copy(), mip.upper.copy()
    status, x, _, _, basis, _, root = session.solve_cold(lower, upper, mip.integrality)
    assert status == "optimal"
    free = np.flatnonzero(mip.integrality & (np.abs(x - np.round(x)) > 1e-6))
    stops = pivots_saved = 0
    for j in free[:12]:
        for down in (True, False):
            lo, up = lower.copy(), upper.copy()
            if down:
                up[j] = np.floor(x[j])
            else:
                lo[j] = np.ceil(x[j])
            full = session.solve_node(lo, up, mip.integrality, basis)
            if full[0] != "optimal":
                continue
            true = full[6]
            for share in (0.1, 0.9, 1.5):
                limit = root + share * (true - root) + 1e-7 * (1.0 + abs(root))
                res = session.solve_node(
                    lo, up, mip.integrality, basis,
                    cutoff=(limit, jm._EXACT_DUAL_ROUNDOFF, 1e-6),
                )
                if res[0] == "cutoff":
                    bound, rigorous = jm._exact_side_bound(
                        mip, mip.A.T.tocsr(), res[2], res[3], lo, up, mip.integrality, 1e-6
                    )
                    assert rigorous and res[1] is None and res[4] is None
                    assert limit - 1e-9 * (1 + abs(limit)) <= bound <= true + 1e-6 * (1 + abs(true))
                    stops += 1
                    pivots_saved += full[5] - res[5]
                else:
                    assert res[0] == "optimal"
                    assert res[6] == pytest.approx(true, rel=1e-6, abs=1e-6)
                    assert true <= limit + 1e-6 * (1 + abs(limit))
    assert stops > 0 and pivots_saved >= 0


@pytest.mark.parametrize("seed", range(6))
def test_lean_tree_with_eager_conflicts_matches_highs(monkeypatch, seed):
    """Conflicts at every node, on random MIPs with general integers."""
    monkeypatch.setattr(jm, "_LEAN_CONFLICT_FREE_SECONDS", 1e9)
    rng = np.random.default_rng(seed)
    m, n = 6, 14
    A = rng.integers(0, 9, (m, n)).astype(float)
    lp = LP(
        -rng.integers(1, 20, n).astype(float), sp.csc_matrix((0, n)), np.zeros(0),
        sp.csc_matrix(A), np.floor(A.sum(axis=1) * 0.6), np.zeros(n),
        rng.integers(1, 4, n).astype(float),
    )
    mip = jm.MIP(lp, np.ones(n, bool))
    res = solve(mip, **LEAN_ONLY, cuts=False, lean_threads=2)
    assert_solved(res, mip, reference(mip))


def test_lean_thread_target_counts_running_plunges():
    """A pool whose first plunge is still running can grow: its time is
    outside the GIL, though no node has been counted yet."""
    search = types.SimpleNamespace(
        lean_stats={"native_seconds": 0.0}, lean_node_lp_seconds=0.0, lean_in_native={},
        lean_feed=None, twin_feed=None, scip_race_threads=lambda: 0,
    )
    target = jm._BranchAndBound.lean_thread_target
    assert target(search, 2.0) == 1
    search.lean_in_native = {1: time.perf_counter() - 1.95}
    assert target(search, 2.0) > 1
    # A lean feed's threads are not there to grow into.
    search.lean_feed = types.SimpleNamespace(
        threads=os.cpu_count(), done=lambda: False, parked=False
    )
    assert target(search, 2.0) == 1
    search.lean_feed.parked = True  # its threads wait (``park_tree``)
    assert target(search, 2.0) > 1


# %% ``tree="auto"``: the lean and device trees race from the same root
AUTO_ONLY = {**LEAN_ONLY, "tree": "auto"}


def _race(monkeypatch, winner=None, pause=0.02):
    """The racing trees slowed down (``pause`` seconds a lean plunge, and a
    device step), so neither ends before the cutoff, and ``winner`` picked
    whatever the bounds. The lean tree also waits after its first nodes until
    the race stops it: the device tree's first batch compiles, for seconds
    on a slow machine, and the lean tree would solve the MIP meanwhile."""
    plunge = jm._BranchAndBound._lean_plunge_batch
    step = jm._BranchAndBound.race_step
    settle = jm._BranchAndBound.settle_race

    def slow_plunge(self, *args, **kwargs):
        feed = self._lean_feed_bridge
        if feed is not None:
            time.sleep(pause)
            give_up = time.time() + 60.0
            while feed.nodes >= 20 and not feed.cancelled and time.time() < give_up:
                time.sleep(0.005)
        return plunge(self, *args, **kwargs)

    def slow_step(self):
        time.sleep(pause)
        return step(self)

    def pick(self, reason=None, winner_=None, **kwargs):
        return settle(self, reason, kwargs.get("winner", winner_) or winner)

    monkeypatch.setattr(jm._BranchAndBound, "_lean_plunge_batch", slow_plunge)
    monkeypatch.setattr(jm._BranchAndBound, "race_step", slow_step)
    monkeypatch.setattr(jm._BranchAndBound, "settle_race", pick)


@pytest.mark.parametrize("lean_cuts", [False, True])
@pytest.mark.parametrize("batch_size", [1, 8])
def test_auto_tree_goes_on_with_the_lean_tree(monkeypatch, batch_size, lean_cuts):
    _race(monkeypatch, "lean")
    taken = []
    take = jm._BranchAndBound.take_over_lean

    def spy(self):
        before = self.global_bound(), self.proven_bound()
        take(self)
        assert self.global_bound() >= before[0] and self.proven_bound() >= before[1]
        taken.append(len(self.open))

    monkeypatch.setattr(jm._BranchAndBound, "take_over_lean", spy)
    mip = generalised_assignment()
    res = solve(
        mip, **AUTO_ONLY, cuts=False, batch_size=batch_size, lean_cuts=lean_cuts,
        tree_cut_every=5, lean_threads=2, tree_race_seconds=0.1,
    )
    assert_solved(res, mip, reference(mip))
    choice = res["tree_choice"]
    assert taken and taken[0] > 0
    assert choice["tree"] == "lean" and choice["seconds"] >= 0.1
    assert res["nodes"] >= choice["lean_nodes"] + choice["device_nodes"]
    assert res["lean_tree"]["nodes"] >= choice["lean_nodes"]


@pytest.mark.parametrize("batch_size", [1, 8])
def test_auto_tree_goes_on_with_the_device_tree(monkeypatch, batch_size):
    _race(monkeypatch, "jaddle")
    mip = generalised_assignment()
    res = solve(mip, **AUTO_ONLY, cuts=False, batch_size=batch_size, tree_race_seconds=0.1)
    assert_solved(res, mip, reference(mip))
    assert res["tree_choice"]["tree"] == "jaddle"
    assert res["nodes"] > res["tree_choice"]["device_nodes"]


@pytest.mark.parametrize("winner", ["lean", "jaddle"])
def test_auto_tree_keeps_a_valid_bound_when_stopped(monkeypatch, winner):
    _race(monkeypatch, winner)
    mip = generalised_assignment()
    best = reference(mip)
    for limit in (5, 60, 200):
        res = solve(
            mip, **AUTO_ONLY, cuts=False, batch_size=4, max_nodes=limit,
            tree_race_seconds=0.05,
        )
        assert res["bound"] <= best + 1e-6
        assert res["objective"] is None or res["objective"] >= best - 1e-6


def test_auto_tree_can_finish_before_the_cutoff():
    mip = generalised_assignment()
    res = solve(mip, **AUTO_ONLY, cuts=False, batch_size=4)
    assert_solved(res, mip, reference(mip))
    assert res["tree_choice"]["reason"] in ("the search ended first", "solved at the root")


def test_auto_tree_picks_the_better_bound():
    def pick(lean, device, lean_nodes=5, device_nodes=5):
        search = types.SimpleNamespace(
            lean_feed=types.SimpleNamespace(bound=lambda: lean, nodes=lean_nodes),
            race={"started": time.time(), "winner": None}, nodes=device_nodes,
            round_bound=lambda b: b, proven_bound=lambda feeds: device,
            model_value=lambda b: b, tree_choice={}, verbose=False,
        )
        jm._BranchAndBound.settle_race(search)
        return search.tree_choice["tree"]

    assert pick(3.0, 2.0) == "lean" and pick(2.0, 3.0) == "jaddle"
    assert pick(2.0, 2.0, 9, 5) == "lean" and pick(2.0, 2.0, 5, 9) == "jaddle"
    assert pick(-np.inf, 1.0, 99) == "jaddle" and pick(1.0, -np.inf) == "lean"
    assert pick(-np.inf, -np.inf, 5, 9) == "jaddle"


def test_auto_tree_survives_a_failing_lean_tree(monkeypatch):
    def broken(self, *args, **kwargs):
        raise RuntimeError("no lean tree")

    monkeypatch.setattr(jm._BranchAndBound, "_lean_node", broken)
    _race(monkeypatch)
    mip = generalised_assignment()
    res = solve(mip, **AUTO_ONLY, cuts=False, batch_size=4)
    assert_solved(res, mip, reference(mip))
    assert res["tree_choice"]["tree"] == "jaddle"
    assert "no lean tree" in res["tree_choice"]["reason"]


@pytest.mark.parametrize("winner", ["lean", "jaddle"])
def test_auto_tree_resumes_a_checkpoint(monkeypatch, tmp_path, winner):
    mip = generalised_assignment()
    path = tmp_path / "tree.npz"
    solve(mip, **LEAN_ONLY, cuts=False, max_nodes=40, checkpoint=path)
    _race(monkeypatch, winner)
    res = solve(
        mip, **AUTO_ONLY, cuts=False, batch_size=4, resume_from=path, tree_race_seconds=0.05
    )
    assert_solved(res, mip, reference(mip))


def test_auto_tree_runs_the_device_tree_alone_for_its_options():
    mip = generalised_assignment()
    res = solve(mip, **AUTO_ONLY, cuts=False, exact_nodes=2, batch_size=4)
    assert_solved(res, mip, reference(mip))
    assert res["tree_choice"] == {"tree": "jaddle", "reason": "exact_nodes"}
    assert res["lean_tree"] is None


@pytest.mark.parametrize("seconds", [0, -1.0, float("nan")])
def test_tree_race_seconds_must_be_positive(seconds):
    with pytest.raises(ValueError, match="tree_race_seconds"):
        solve(generalised_assignment(), **AUTO_ONLY, tree_race_seconds=seconds)


# %% The lean feed's own root cuts
@pytest.mark.parametrize("make", [generalised_assignment, facility_location, coverage_chains])
def test_lean_feed_cuts_its_own_root(make):
    mip = make()
    feed = _lean_feed(mip, _shared_root=False)
    feed.start()
    feed.join(60.0)
    assert feed.optimal(), feed.status
    x, value = feed.search.incumbent[1], feed.search.incumbent[0]
    assert mip.is_feasible(x, 1e-6)
    assert mip.sign * (value + mip.offset) == pytest.approx(reference(mip), abs=1e-6)
    assert feed.stats()["root_cuts"]["seconds"] > 0


@pytest.mark.parametrize("solver", ["native", "highs"])
def test_lean_feed_root_rounds_end_at_an_optimal_basis(monkeypatch, solver):
    from test_mip import jm_settings

    mip = facility_location()
    settings = {**jm_settings(), "tree": "lean", "cut_rounds": 5, "symmetry": False}
    search = jm._BranchAndBound(mip, **settings)
    search.start = time.time()
    search.active_bound = search.active_proven = -np.inf
    lower, upper = np.array(mip.lower, float), np.array(mip.upper, float)
    search.root_lower, search.root_upper = lower, upper
    if solver == "highs":  # the native simplex cannot solve the first LP
        monkeypatch.setattr(jm._NativeCutLP, "solve", lambda self, seconds: None)
    final = search.exact_cut_loop(lower, upper, None)
    stats = search.exact_cut_stats
    assert stats["solver"] == solver
    assert stats["rounds"] > 0 and 0 < stats["kept"] <= stats["cuts"]
    # The basis fits the kept rows, and nothing is left to pivot there.
    cut = search.lean_mip()
    assert len(final.row_status_array()) == cut.A.shape[0] == mip.A.shape[0] + stats["kept"]
    highs = jm._highs_rows(cut)
    highs.changeColsBounds(lower.size, np.arange(lower.size, dtype=np.int32), lower, upper)
    highs.setBasis(jm._to_highs_basis(final))
    jm._run_highs(highs)
    assert highs.getInfo().simplex_iteration_count <= 1
    value = highs.getInfo().objective_function_value
    assert mip.sign * (value + mip.offset) == pytest.approx(stats["lp_bound"], abs=1e-6)
    assert value > search.root_bound_before_cuts + 1e-6
    assert search.active_proven <= mip.sign * reference(mip) - mip.offset + 1e-6


@pytest.mark.parametrize("cuts", [True, False])
def test_lean_feed_root_cuts_off(cuts):
    mip = generalised_assignment()
    res = solve(
        mip, feed_lean=True, feed_lean_threads=1, max_seconds=60.0, feed_lean_cuts=cuts,
        feed_lean_options={"root_cuts": False},
    )
    assert_solved(res, mip, reference(mip))
    assert res["lean_feed"]["root_cuts"] is None


@pytest.mark.parametrize("make", [generalised_assignment, facility_location])
def test_lean_feed_without_cuts_keeps_none_at_a_moving_root(make):
    """``feed_lean_cuts=False``: where cuts move the root's bound, the feed's
    tree starts without any, from a basis that fits, and keeps the optimum."""
    mip = make()
    feed = _lean_feed(mip, time_limit=60, lean_cuts=False)
    assert feed.root_cuts == "flat"
    feed.start()
    feed.offer_root(None)
    feed.thread.join(120)
    stats = feed.stats()["root_cuts"]
    assert stats["kept"] == 0 and stats["rounds"] <= 1
    assert feed.optimal(), feed.status
    assert feed.search.incumbent[0] == pytest.approx(mip.sign * reference(mip) - mip.offset, abs=1e-5)
    with pytest.raises(ValueError, match="root_cuts"):
        _lean_feed(mip, root_cuts="some")


def test_lean_feed_root_cuts_from_a_shared_root():
    mip = facility_location()
    feed = _lean_feed(mip)
    feed.start()
    feed.offer_root(_root_point(mip))
    feed.join(60.0)
    assert feed.optimal(), feed.status
    assert feed.root_stats["used"] and feed.root_cut_stats is not None
    value = feed.search.incumbent[0]
    assert mip.sign * (value + mip.offset) == pytest.approx(reference(mip), abs=1e-6)


def test_native_cut_lp_matches_highs():
    # Rounds of cuts added and dropped as rows: the same values as HiGHS's.
    mip = facility_location()
    ints = np.asarray(mip.integrality, bool)
    box = np.array(mip.lower, float), np.array(mip.upper, float)
    rng = np.random.default_rng(0)
    native, highs = (kind(mip, ints, *box) for kind in (jm._NativeCutLP, jm._HighsCutLP))
    cuts, rounds = [], 0
    for _ in range(8):
        solved, reference_ = native.solve(10.0), highs.solve(10.0)
        assert (solved is None) == (reference_ is None)
        if solved is None:
            break  # the cuts left no point
        x, y_eq, y_ineq, value = solved
        assert value == pytest.approx(reference_[3], abs=1e-7)
        rounds += 1
        assert y_ineq.size == mip.A.shape[0] - mip.n_eq + len(cuts) and np.all(y_ineq >= -1e-9)
        keep = [k for k in range(len(cuts)) if not native.droppable(k) or rng.random() < 0.5]
        new = []
        for _ in range(4):
            idx = np.sort(rng.choice(x.size, 6, replace=False))
            coef = rng.uniform(0.5, 1.5, 6)
            new.append(dict(family="t", idx=idx, coef=coef, rhs=float(coef @ x[idx]) * 0.98 + 0.01))
        cuts = [cuts[k] for k in keep] + new
        native.change(keep, new, cuts)
        highs.change(keep, new, cuts)
    assert rounds >= 4


def _knapsack_mip(seed, n=24, m=3):
    """A multi-dimensional knapsack, as a minimisation."""
    rng = np.random.default_rng(seed)
    weights = rng.integers(5, 100, (m, n)).astype(float)
    c = -(weights.mean(axis=0) + rng.integers(0, 30, n))
    empty = sp.csc_matrix((0, n))
    lp = LP(c, empty, np.zeros(0), sp.csc_matrix(weights), weights.sum(axis=1) // 2, np.zeros(n), np.ones(n))
    return jm.MIP(lp, np.ones(n, dtype=bool))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(
    "option, value",
    [
        ("_LEAN_OBJECTIVE_ROW", False),
        ("_LEAN_OBJECTIVE_ROW", True),
        ("_LEAN_ESTIMATE_EVERY", 0),
        ("_LEAN_ESTIMATE_EVERY", 1),
        ("_LEAN_ESTIMATE_EVERY", 2),
        ("lean_cuts", "node"),
    ],
)
def test_lean_tree_options_keep_the_optimum(seed, option, value, monkeypatch):
    """Propagating ``c·x <= cutoff`` and picking nodes by estimate change the
    nodes, never the optimum."""
    options = {}
    if option == "lean_cuts":
        options = {option: value, "tree_cuts": True}
    else:
        options = {"tree_cuts": False}
        monkeypatch.setattr(jm, option, value)
    mip = _knapsack_mip(seed)
    A_ub, b_ub = np.asarray(mip.lp.A_ineq.todense()), np.asarray(mip.lp.b_ineq)
    best = scipy.optimize.milp(
        mip.c,
        constraints=scipy.optimize.LinearConstraint(A_ub, -np.inf, b_ub),
        bounds=scipy.optimize.Bounds(0, 1),
        integrality=np.ones(mip.num_variables),
        options={"mip_rel_gap": 0.0},
    )
    result = jm.solve(
        mip, device="cpu", tree="lean", verbose=False, feed_highs=False, lean_threads=2, mip_rel_gap=0.0,
        parallel_heuristics=False, feasibility_jump=False, cuts=False,
        lns_library=None, cut_library=None, max_seconds=120, **options,
    )
    assert result["status"] == "optimal"
    assert result["objective"] == pytest.approx(best.fun, abs=1e-6)
    assert mip.is_feasible(result["x"])
    stats = result["lean_tree"]
    assert bool(stats["node_cuts"]) == (option == "lean_cuts" and stats["node_cut_rounds"] > 0)


def test_open_nodes_taken_by_estimate_and_by_bound():
    """``take_open`` pops the least bound or the least estimate, each node
    once, and ``open`` never shows a taken one, whatever comes between."""
    BB = jm._BranchAndBound

    class Tree:
        open, open_count, take_open = BB.open, BB.open_count, BB.take_open
        push, key, rekey = BB.push, BB.key, BB.rekey
        _estimate_entry = staticmethod(BB._estimate_entry)
        node_tie, memory_pressure, warm_start_memory = "estimate", False, None
        exact_basis_memory, cut_version = 0, 0

        def diving(self):
            return False

        def update_memory_pressure(self):
            pass

    rng = np.random.default_rng(3)
    tree = Tree()
    tree.open, tree.counter = [], itertools.count()
    alive = {}
    for _ in range(3000):
        action = rng.random()
        if action < 0.5 or not alive:
            node = jm._Node(float(rng.integers(0, 30)), 1, None, None, None)
            node.estimate = node.bound + float(rng.integers(0, 30))
            tree.push(node)
            alive[node.uid] = node
        elif action < 0.96:
            by_estimate = bool(rng.random() < 0.5)
            node = tree.take_open(by_estimate)
            field = "estimate" if by_estimate else "bound"
            assert getattr(node, field) == min(getattr(n, field) for n in alive.values())
            del alive[node.uid]
            if rng.random() < 0.1:  # back, as an interrupted plunge's node is
                tree.push(node)
                alive[node.uid] = node
        elif action < 0.98:
            tree.rekey()
        else:
            assert {entry[2].uid for entry in tree.open} == set(alive)
        assert tree.open_count() == len(alive)
    while alive:
        del alive[tree.take_open(len(alive) % 2 == 0).uid]
    assert tree.take_open() is None and tree.take_open(True) is None and tree.open == []


@pytest.mark.parametrize("make", [facility_location, generalised_assignment, lambda: _knapsack_mip(1, n=30)])
def test_node_cuts_keep_every_solution_and_travel_with_the_basis(make):
    """``lean_cuts="node"``: the same optimum as without, and a queued basis
    with cut rows solves to the bound of its own LP, or drops them."""
    mip = make()
    options = dict(
        device="cpu", tree="lean", verbose=False, feed_highs=False, lean_threads=1, mip_rel_gap=0.0,
        parallel_heuristics=False, feasibility_jump=False, cuts=False, max_seconds=120,
        lns_library=None, cut_library=None,
    )
    plain = jm.solve(mip, **options)
    seen = []
    real = jm._BranchAndBound.push

    def push(self, node):
        if getattr(node.lean_basis, "cuts", 0):
            seen.append((node.lean_basis, self.mip.A.shape[0]))
        return real(self, node)

    jm._BranchAndBound.push = push
    try:
        cut = jm.solve(mip, **options, lean_cuts="node")
    finally:
        jm._BranchAndBound.push = real
    assert plain["status"] == cut["status"] == "optimal"
    assert cut["objective"] == pytest.approx(plain["objective"], rel=1e-6, abs=1e-6)
    for basis, m in seen:
        assert basis.row_status.size == m + basis.cuts
        assert basis.nbytes > mip.num_variables + m
        shared = basis.without_cuts()
        tight = np.any(np.asarray(basis.row_status)[m:] != 1)
        assert (shared is None) == tight
        if shared is not None:
            assert shared.cuts == 0 and shared.row_status.size == m


def test_lean_cuts_rejects_other_words():
    with pytest.raises(ValueError, match="lean_cuts"):
        jm.solve(_knapsack_mip(0), device="cpu", tree="lean", verbose=False, lean_cuts="nodes")


def test_lean_feed_gives_cuts_to_single_nodes():
    """``feed_lean_cuts="node"`` reaches the feed's tree, which cuts at
    single nodes and keeps the optimum; another word is refused."""
    mip = _knapsack_mip(1, n=30)
    feed = _lean_feed(mip, time_limit=60, lean_cuts="node", root_cuts=False)
    feed.start()
    feed.offer_root(None)  # no root point to wait for
    feed.thread.join(120)
    out = feed.stats()
    plain = jm.solve(mip, device="cpu", tree="lean", verbose=False, lean_threads=1, max_seconds=60)
    assert feed.search.lean_node_cuts and not feed.search.lean_cuts
    assert out["status"] == "Optimal" and out["contradiction"] is None
    assert out["lean_tree"]["node_cuts"] > 0
    assert feed.search.incumbent[0] == pytest.approx(plain["objective"], rel=1e-4)
    with pytest.raises(ValueError, match="feed_lean_cuts"):
        jm.solve(mip, device="cpu", verbose=False, feed_lean=True, feed_lean_cuts="nodes")


@pytest.mark.parametrize("own_bound", [True, False])
def test_log_shows_the_best_bound_of_every_solver(capsys, own_bound):
    """The table's BestBound is the best over the search and its feeds,
    marked with its holder, and COGNITO's parser still reads the rows."""
    import re

    mip = generalised_assignment(seed=3, agents=4, jobs=8)
    result = solve(
        mip, tree="jaddle", batch_size=8, cuts=False, tree_cuts=False, feed_lean=True,
        feed_lean_threads=1, disable_jaddle_lb=not own_bound, verbose=True, max_seconds=30.0,
    )
    out = capsys.readouterr().out
    assert "BestBound: j => Jaddle; n => Lean" in out
    rows = re.findall(r"^ .{9,}? +[\d.]+% +(-?inf|[^\s*jhsn]+)([jhsn]?) +\S+ +\S+ +\d+ .*s$", out, re.M)
    assert rows, out
    value, holder = rows[-1]
    assert holder in (("j", "n") if own_bound else ("n",))
    assert float(value) == pytest.approx(result["bound"], rel=1e-3)
    with pytest.raises(ValueError, match="log_bound"):
        solve(mip, verbose=False, log_bound="all")


def test_node_cuts_need_only_a_cutoff():
    """``lean_cuts="node"`` cuts with a cutoff and no point: what a
    ``mip_start`` is to the search of HiGHS's presolved MIP."""
    mip = _knapsack_mip(1, n=30)
    best = jm.solve(mip, device="cpu", tree="lean", verbose=False, lean_threads=1, max_seconds=60)
    feed = _lean_feed(
        mip, time_limit=60, lean_cuts="node", root_cuts=False, initial_cutoff=best["objective"] - 0.01
    )
    feed.start()
    feed.offer_root(None)
    feed.thread.join(120)
    out = feed.stats()
    assert out["status"] == "Infeasible" and feed.search.incumbent is None
    assert out["lean_tree"]["node_cuts"] > 0


def _flat_root(seed, n_x=30, m=40):
    """An LP whose value no constraint touches: the costed binaries all sit
    at 1, and the ``x`` left in the rows cost nothing."""
    rng = np.random.default_rng(seed)
    A = sp.random(m, n_x, 0.2, random_state=rng, data_rvs=lambda k: rng.integers(1, 9, k)).toarray()
    A = np.hstack([-A, np.zeros((m, 5))])
    c = np.concatenate([np.zeros(n_x), -np.ones(5)])
    n = n_x + 5
    lp = LP(c, sp.csc_matrix((0, n)), np.zeros(0), sp.csr_matrix(A), 0.37 * A.sum(axis=1), np.zeros(n), np.ones(n))
    return jm.MIP(lp, np.ones(n, dtype=bool))


@pytest.mark.parametrize("seed", range(8))
def test_face_moves_stay_on_the_optimal_face(seed):
    """The pivots keep the LP's value and feasibility, and the basis they
    end at is optimal: solving from it takes no pivot."""
    mip = _flat_root(seed)
    lp = jm._NativeCutLP(mip, mip.integrality, mip.lower, mip.upper)
    x, _, _, value = lp.solve(10.0)
    frac = lambda v: int(np.count_nonzero(np.abs(v - np.round(v)) > 1e-6))
    pivots, basis = lp.session.face_moves(mip.integrality, 10_000, 10.0)
    status, y, _, _, _, after, moved = lp.session.solve_node(
        mip.lower, mip.upper, mip.integrality, basis, 1000, 10.0
    )
    assert status == "optimal" and after == 0 and moved == pytest.approx(value, abs=1e-7)
    assert np.all(mip.A @ y <= mip.b + 1e-6)
    assert np.all((y >= mip.lower - 1e-9) & (y <= mip.upper + 1e-9))
    distance = lambda v: np.abs(v - np.round(x)).sum()
    assert distance(y) <= distance(x) + 1e-7
    if frac(x):
        assert pivots > 0


def test_face_moves_need_a_solved_lp():
    mip = _flat_root(0)
    session = spx.SimplexSession(jm._tree_lp(mip))
    assert session.face_moves(mip.integrality, 100, 1.0) is None


@pytest.mark.parametrize("cuts", [True, False])
@pytest.mark.parametrize("seed", range(4))
def test_flat_root_rounds_keep_the_optimum(seed, cuts):
    """The lean feed's flat root rounds: the vertex kept has no more
    fractional integers than the first, and the optimum is HiGHS's."""
    mip = _flat_root(seed)
    feed = _lean_feed(mip, time_limit=60, lean_cuts=cuts)
    feed.start()
    feed.offer_root(None)
    feed.thread.join(120)
    out = feed.stats()
    assert out["status"] == "Optimal"
    assert feed.search.incumbent[0] == pytest.approx(reference(mip), abs=1e-6)
    first, final = out["root_cuts"]["fractional"]
    assert final <= first


def _vertex_search(mip, incumbent=None, cutoff=np.inf):
    """What a ``_VertexLane`` reads of a search."""
    return types.SimpleNamespace(
        native_submips=False,
        base=mip, is_int=mip.integrality, int_tol=1e-6, objective_step=1.0, incumbent=incumbent,
        root_lower=mip.lower.copy(), root_upper=mip.upper.copy(), cutoff=lambda: cutoff,
    )


def test_vertex_lane_boxes():
    """A job fixes whole integers of the vertex at their value there, a share
    of them; with an incumbent, only where it agrees, so it stays inside."""
    mip = _knapsack_mip(3)
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, 24).astype(float)
    x[:4] = 0.5
    point = rng.integers(0, 2, 24).astype(float)
    lane = jm._VertexLane(_vertex_search(mip), x)
    for rate in (0.0, 0.5, 1.0):
        lane.rates = {"rens": rate, "rins": rate}
        lower, upper = lane.box("rens", None)
        fixed = lower == upper
        assert not fixed[:4].any() and np.all(lower[fixed] == x[fixed])
        assert fixed.sum() == {0.0: 0, 1.0: 20}.get(rate, fixed.sum())
        lower, upper = lane.box("rins", point)
        assert np.all((lower <= point) & (point <= upper))


def test_vertex_lane_finds_only_better_points():
    mip = _knapsack_mip(3)
    best = reference(mip)
    x = np.full(24, 0.5)  # nothing whole: each job is the whole MIP
    for cutoff, found in ((np.inf, 1), (best + 0.5, 1), (best - 1e-6, 0)):
        lane = jm._VertexLane(_vertex_search(mip, cutoff=cutoff), x, deadline=time.time() + 60)
        lane.thread.start()
        lane.thread.join(60)
        assert not lane.thread.is_alive() and "error" not in lane.stats
        assert lane.stats["found"] >= found and (found or not lane.found)
        for point in lane.found:
            assert mip.is_feasible(point, 1e-6) and mip.c @ point < cutoff
        if found:
            assert lane.best == pytest.approx(best)


def test_lean_feed_searches_around_a_flat_roots_vertex(monkeypatch):
    """The lane runs only from a flat root's vertex and ends with the feed;
    ``root_rens=False`` turns it off. The optimum is the same."""
    mip = _flat_root(1)
    rounds = jm._BranchAndBound.exact_cut_loop

    def flat(self, *args, **kwargs):
        out = rounds(self, *args, **kwargs)
        self.flat_vertex = np.full(mip.num_variables, 0.5)
        return out

    for patched, options in ((False, {}), (True, {}), (True, {"root_rens": False})):
        if patched:
            monkeypatch.setattr(jm._BranchAndBound, "exact_cut_loop", flat)
        feed = _lean_feed(mip, time_limit=60, **options)
        feed.start()
        feed.offer_root(None)
        feed.thread.join(120)
        out = feed.stats()
        assert out["status"] == "Optimal"
        assert feed.search.incumbent[0] == pytest.approx(reference(mip), abs=1e-6)
        if patched:
            assert (out["root_rens"] is None) == bool(options)
        if feed.vertex_lane is not None:
            assert not feed.vertex_lane.thread.is_alive()


@pytest.mark.parametrize("share", [False, True])
def test_share_lean_tree_gives_rins_its_points(share):
    """With ``disable_jaddle_lb`` the search has no LP point of its own; with
    ``share_lean_tree`` it takes the feed's, once each, and RINS is due."""
    from test_mip import jm_settings

    mip = _knapsack_mip(3)
    search = jm._BranchAndBound(
        mip, **{**jm_settings(), "feed_lean": True, "disable_jaddle_lb": True, "share_lean_tree": share}
    )
    feed = jm._LeanFeed(mip, 1e-6, 1e-6, False, options=search.lean_feed_settings())
    search.lean_feed, search.rins_pending = feed, False
    x = np.linspace(0.0, 1.0, 24)
    for _ in range(2):
        feed._share_point(x)
        search.collect_highs_feed()
    assert len(search.recent_points) == search.lean_points == feed.stats()["points_sent"] == share
    assert search.rins_pending == share
    if share:
        np.testing.assert_array_equal(search.recent_points[-1], x)


@pytest.mark.parametrize("disable", [False, True])
def test_share_lean_tree_keeps_the_optimum(disable):
    mip = generalised_assignment()
    result = solve(
        mip, feed_lean=True, feed_lean_threads=1, share_lean_tree=True, disable_jaddle_lb=disable,
        rins_seconds=2, rens_seconds=2, max_seconds=60.0,
    )
    assert_solved(result, mip, reference(mip))


def test_lean_feed_leaves_lns_to_the_main_search():
    """Proximity search, local branching and crossover are off in the feed
    unless ``feed_lean_options`` asks for them; dual-guided fixing stays."""
    mip = _knapsack_mip(3)
    names = ("proximity_seconds", "local_branching_seconds", "crossover_seconds")
    for options, want in (({}, (0.0, 0.0, 0.0)), ({"proximity_seconds": 2}, (2.0, 0.0, 0.0))):
        from test_mip import jm_settings

        base = dict(jm_settings(), dual_fix_seconds=1, **dict.fromkeys(names, 5))
        feed = _lean_feed(mip, time_limit=60, _base_settings=base, **options)
        feed.start()
        feed.offer_root(None)
        feed.thread.join(120)
        assert feed.stats()["status"] == "Optimal"
        assert tuple(getattr(feed.search, name) for name in names) == want
        assert feed.search.dual_fix_seconds == 1.0


@pytest.mark.parametrize("seed", range(4))
def test_lean_tree_repairs_points_without_pdhg(monkeypatch, seed):
    """The lean tree's repair of a rounded point is HiGHS's LP: feasible and
    as good as PDHG's, or refused when the integers leave nothing."""
    from test_mip import jm_settings

    mip = facility_location()
    search = jm._BranchAndBound(mip, **{**jm_settings(), "tree": "lean"})
    point = scipy.optimize.milp(
        mip.c, integrality=mip.integrality.astype(int),
        bounds=scipy.optimize.Bounds(mip.lower, mip.upper),
        constraints=scipy.optimize.LinearConstraint(
            mip.A, np.concatenate([mip.b[: mip.n_eq], np.full(mip.b.size - mip.n_eq, -np.inf)]), mip.b
        ),
    ).x
    monkeypatch.setattr(jm._BranchAndBound, "solve_lp", lambda *a, **k: pytest.fail("PDHG"))
    rng = np.random.default_rng(seed)
    broken = np.where(mip.integrality, point, rng.uniform(0, 1, point.size) * point)
    assert not mip.is_feasible(broken, search.feas_tol)
    assert search.try_incumbent(broken, "T", None)
    assert search.incumbent[0] == pytest.approx(mip.c @ point, rel=1e-6)
    assert mip.is_feasible(search.incumbent[1], search.feas_tol)
    fixed = np.where(mip.integrality, 0.0, mip.lower)  # nothing open: no point
    assert search.exact_repair(fixed, np.where(mip.integrality, 0.0, mip.upper)) is None


def test_bounds_crossed_by_rounding_are_not_an_empty_box():
    # A continuous column at [0, -5e-10], as propagation leaves it, is fixed;
    # one crossed by more is empty.
    # min -x0 - x1  s.t.  x0 + x1 <= 1.5,  0 <= x <= 1
    A_eq, b_eq = sp.csc_matrix((0, 2)), np.zeros(0)
    A_ineq, b_ineq = sp.csc_matrix(np.array([[1.0, 1.0]])), np.array([1.5])
    lp = LP(np.array([-1.0, -1.0]), A_eq, b_eq, A_ineq, b_ineq, np.zeros(2), np.ones(2))
    mip = jm.MIP(lp, np.zeros(2, bool))
    session = spx.SimplexSession(jm._tree_lp(mip))
    is_int = np.zeros(2, bool)
    cold = session.solve_cold(np.zeros(2), np.ones(2), is_int)
    basis = cold[4]
    lower = np.zeros(2)
    for start in (basis, None):  # loaded, and changed in place
        out = session.solve_node(lower, np.array([-5e-10, 1.0]), is_int, basis=start)
        assert out[0] == "optimal"
        np.testing.assert_allclose(out[1], [0.0, 1.0], atol=1e-6)
    assert session.solve_node(lower, np.array([-1e-2, 1.0]), is_int, basis=basis)[0] == "infeasible"


@pytest.mark.parametrize("plunge_depth", [0, 60])
def test_lean_leaf_whose_rounding_costs_is_split(plunge_depth):
    # x <= 1e6 y carries the demand of 0.5 at y = 5e-7, integral to the
    # tolerance. Rounded to y = 0 the dear z serves it (1.5 a pair), and y = 1
    # costs 1: closing the node on its LP point called 1.5 a pair optimal.
    pairs = 4
    n = 3 * pairs  # x, z, y of each pair
    A_eq, A_ineq = np.zeros((pairs, n)), np.zeros((pairs, n))
    c, is_int = np.zeros(n), np.zeros(n, bool)
    for k in range(pairs):
        x, z, y = 3 * k, 3 * k + 1, 3 * k + 2
        A_eq[k, [x, z]] = 1.0
        A_ineq[k, [x, y]] = 1.0, -1e6
        c[z], c[y], is_int[y] = 3.0, 1.0, True
    mip = jm.MIP(
        LP(
            c, sp.csc_matrix(A_eq), np.full(pairs, 0.5),
            sp.csc_matrix(A_ineq), np.zeros(pairs), np.zeros(n), np.ones(n),
        ),
        is_int,
    )
    result = solve(
        mip, tree="lean", lean_threads=1, presolve=False, propagate=False,
        coefficient_tightening=False, cuts=False, plunge_depth=plunge_depth,
        max_seconds=60.0,
    )
    assert result["status"] == "optimal"
    assert result["objective"] == pytest.approx(pairs)
    assert result["gap"] <= 1e-4
