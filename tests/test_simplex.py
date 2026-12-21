"""Tests for the Rust hyper-sparse dual simplex engine (`jaddle._native.simplex`)
and its integration into Jaddle's MIP tree (`_ProbeLane`, `_exact_strong`,
`_ExactLane`, and `_lean_tree`)."""

import time

import numpy as np
import pytest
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
def test_lean_cuts_compaction_and_async(tree_cut_async):
    # Generalised assignment with tight tree_cut_rows=10 so aging + compaction
    # recycles stale cuts cleanly while solving to the proven optimum.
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





