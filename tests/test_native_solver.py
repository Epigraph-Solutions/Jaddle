"""``engine="native"``: the whole search in Rust gives HiGHS's optima."""

import time

import numpy as np
import pytest
import scipy.sparse as sp

from jaddle import jaddle_linear as jl
from jaddle import jaddle_mip as jm
from test_mip import assert_solved, general_integer, knapsack, reference
from test_simplex import facility_location, generalised_assignment

pytest.importorskip("jaddle._native")


def make(c, A, b, lower, upper, integer, A_eq=None, b_eq=None):
    n = len(c)
    A_eq = np.zeros((0, n)) if A_eq is None else A_eq
    b_eq = np.zeros(0) if b_eq is None else b_eq
    lp = jl.LP(
        c=np.asarray(c, float), A_eq=sp.csc_matrix(A_eq), b_eq=np.asarray(b_eq, float),
        A_ineq=sp.csr_matrix(np.asarray(A, float)), b_ineq=np.asarray(b, float),
        lower_bounds=np.asarray(lower, float), upper_bounds=np.asarray(upper, float),
    )
    return jm.MIP(lp, np.asarray(integer, bool))


def lot_sizing(rng):
    """Fixed charges behind a big M, whose integral LP points round badly."""
    T = int(rng.integers(3, 9))
    demand = rng.integers(0, 30, T).astype(float)
    flow, setup = np.zeros((T, 3 * T)), np.zeros((T, 3 * T))
    for t in range(T):
        flow[t, t], flow[t, T + t] = 1.0, -1.0
        if t:
            flow[t, T + t - 1] = 1.0
        setup[t, t], setup[t, 2 * T + t] = 1.0, -max(demand.sum(), 1.0)
    cost = np.r_[rng.uniform(1, 5, T), rng.uniform(0.1, 2, T), rng.uniform(10, 90, T)]
    return make(
        cost, setup, np.zeros(T), np.zeros(3 * T),
        np.r_[np.full(2 * T, np.inf), np.ones(T)],
        np.r_[np.zeros(2 * T), np.ones(T)], flow, demand,
    )


def mixed(rng):
    """Integer and continuous columns, some unbounded."""
    n, m = int(rng.integers(4, 14)), int(rng.integers(2, 9))
    A = np.where(rng.random((m, n)) < 0.6, rng.integers(-9, 10, (m, n)), 0)
    inside = rng.integers(-3, 4, n)
    lower = np.where(rng.random(n) < 0.15, -np.inf, -4.0)
    upper = np.where(rng.random(n) < 0.15, np.inf, 5.0)
    return make(
        rng.integers(-9, 10, n), A, A @ inside + rng.integers(0, 6, m), lower, upper,
        rng.random(n) < 0.7,
    )


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("presolve", [True, False])
@pytest.mark.parametrize(
    "build", [knapsack, general_integer, generalised_assignment, facility_location]
)
def test_native_engine_finds_the_optimum(build, presolve, threads):
    mip = build()
    result = jm.solve(
        mip, engine="native", presolve=presolve, lean_threads=threads, max_seconds=60
    )
    assert_solved(result, mip, reference(mip))


@pytest.mark.parametrize("family", [lot_sizing, mixed])
def test_native_engine_agrees_with_highs_on_random_models(family):
    for seed in range(40):
        mip = family(np.random.default_rng(seed))
        import highspy

        highs = jm._highs_rows(mip)
        highs.changeColsIntegrality(
            mip.num_variables, np.arange(mip.num_variables, dtype=np.int32),
            np.array([highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous
                      for i in mip.integrality]),
        )
        highs.setOptionValue("mip_rel_gap", 1e-9)
        highs.run()
        status = highs.getModelStatus()
        result = jm.solve(
            mip, engine="native", lean_threads=1 + seed % 3, mip_rel_gap=1e-9, max_seconds=60
        )
        if status == highspy.HighsModelStatus.kOptimal:
            best = highs.getInfo().objective_function_value
            assert result["status"] == "optimal", seed
            assert result["objective"] == pytest.approx(best, rel=1e-6, abs=1e-5), seed
            assert result["bound"] <= best + 1e-5 * (1 + abs(best)), seed
            assert mip.is_feasible(result["x"], 1.01e-6), seed
        else:
            assert result["status"] in ("infeasible", "unbounded_or_infeasible"), seed
            assert result["x"] is None


# A reduced cost of 1e-15, only rounding, gave x3 an upper bound of 1.5e16, and
# the next dual bound was off by more than the gap: -266.11 came out as optimal.
UNBOUNDED_INTEGER = dict(
    c=[-6, -8, -5.63, 7, -9, 0, 6.37, -2, -2, -2, 3.37],
    A=[
        [-4, 0, 6, 0, -8, 1, 2, 6, 7, 4, -7],
        [1, 0, -2, -6, -7, 7, 5, -9, 8, 0, 0],
        [0, 0, 0, 0, 8, 0, 7, 6, 0, -3, 4],
    ],
    b=[-54, -48, 24],
    lower=[-4, -4, -4, -np.inf] + [-4] * 7,
    upper=[5, 5, 5, np.inf, 5, np.inf, np.inf, np.inf, 5, 5, 5],
    integer=[True] * 11,
)


@pytest.mark.parametrize(
    "settings",
    [
        dict(engine="native"),
        # No time limit: 1e30 seconds once panicked in the simplex.
        dict(tree="lean", root_lp="lean", cut_round_lp="lean", feed_highs=False, cuts=False),
    ],
)
def test_rounding_in_a_reduced_cost_keeps_the_optimum(settings):
    result = jm.solve(make(**UNBOUNDED_INTEGER), mip_rel_gap=1e-9, lean_threads=1, **settings)
    assert result["objective"] == pytest.approx(-271.63)


def test_reduced_cost_tightening_sets_no_huge_bound():
    lower, upper, changed = jm.reduced_cost_tightening(
        np.array([1e-15, 1.0]), 0.0, 7.5, np.zeros(2), np.full(2, np.inf), np.ones(2, bool)
    )
    assert changed and upper.tolist() == [np.inf, 7.0]


def test_native_engine_reports_infeasible_and_unbounded():
    empty = make([1, 1], [[2, 2], [-2, -2]], [3, -3], [0, 0], [5, 5], [1, 1])
    result = jm.solve(empty, engine="native")
    assert (result["status"], result["x"], result["bound"]) == ("infeasible", None, None)
    free = make([-1, 0], [[1, -1]], [0], [0, 0], [np.inf, np.inf], [1, 1])
    assert jm.solve(free, engine="native")["status"] == "unbounded_or_infeasible"


def test_native_engine_takes_a_start_and_tells_its_points():
    mip = knapsack()
    best = jm.solve(mip, engine="native", mip_rel_gap=0)
    found = []
    result = jm.solve(
        mip, engine="native", mip_rel_gap=0, mip_start=best["x"], incumbent_callback=found.append
    )
    assert result["mip_start_accepted"]
    assert result["objective"] == pytest.approx(best["objective"])
    assert found and all(mip.is_feasible(entry["x"], 1e-6) for entry in found)
    assert result["nodes"] <= best["nodes"]


def test_native_engine_keeps_a_maximisations_signs():
    mip = knapsack()
    flipped = jm.MIP(mip.lp, mip.integrality, 3.0, maximise=True)
    result = jm.solve(flipped, engine="native")
    assert result["objective"] == pytest.approx(flipped.objective(result["x"]))
    assert result["bound"] >= result["objective"] - 1e-6


def test_native_engine_stops_at_its_node_limit():
    mip = generalised_assignment()
    result = jm.solve(mip, engine="native", max_nodes=1, lean_threads=1, mip_rel_gap=0)
    assert result["status"] in ("node_limit", "optimal")
    if result["x"] is not None:
        assert result["bound"] * mip.sign <= result["objective"] * mip.sign + 1e-6


def test_native_engine_refuses_settings_it_does_not_have():
    with pytest.raises(ValueError, match="does not have cut_rounds, feed_scip"):
        jm.solve(knapsack(), engine="native", cut_rounds=3, feed_scip=True)
    with pytest.raises(ValueError, match="engine must be"):
        jm.solve(knapsack(), engine="rust")


def _conflict_rows(rng):
    """Rows over binaries (and an integer) that put literals in conflict."""
    n = int(rng.integers(5, 14))
    rows = [(rng.random(n) < 0.35).astype(float) for _ in range(rng.integers(3, 12))]
    rhs = [1.0] * len(rows)
    for _ in range(3):
        row = np.where(rng.random(n) < 0.6, rng.integers(-9, 10, n), 0).astype(float)
        rows.append(row)
        rhs.append(float(np.maximum(row, 0).sum() * 0.5 + np.minimum(row, 0).sum() * 0.5))
    upper = np.ones(n)
    upper[-1] = 3.0
    lp = jl.LP(
        c=np.zeros(n), A_eq=sp.csr_matrix(np.array(rows[:1])), b_eq=np.array(rhs[:1]),
        A_ineq=sp.csr_matrix(np.array(rows[1:])), b_ineq=np.array(rhs[1:]),
        lower_bounds=np.zeros(n), upper_bounds=upper,
    )
    return jm.MIP(lp, np.ones(n, bool))


def test_clique_cuts_are_the_python_ones():
    from jaddle._native import solver

    found = 0
    for seed in range(150):
        rng = np.random.default_rng(seed)
        mip = _conflict_rows(rng)
        x = np.round(rng.random(mip.num_variables) * (rng.random(mip.num_variables) < 0.8), 2)
        want = jm.ConflictGraph([mip], mip.lower, mip.upper)._python_cuts(x)
        A = sp.csr_matrix(mip.A)
        idx, coef, rhs = solver.clique_cuts(
            A.indptr, A.indices, A.data, mip.b, mip.n_eq, mip.integrality, mip.lower, mip.upper, x
        )
        assert [(list(i), list(c), r) for _, i, c, r in want] == list(zip(idx, coef, rhs)), seed
        found += len(rhs)
    assert found > 100


@pytest.mark.parametrize("incumbent", [False, True])
def test_cut_selection_is_the_python_one(incumbent):
    from jaddle._native import solver

    for seed in range(60):
        rng = np.random.default_rng(seed)
        n, cuts = 30, []
        for _ in range(40):
            idx = np.sort(rng.choice(n, int(rng.integers(2, 20)), replace=False))
            cuts.append(("c", idx, rng.normal(size=idx.size), float(rng.normal())))
            if rng.random() < 0.5:  # nearly the same again
                family, idx, coef, rhs = cuts[-1]
                cuts.append((family, idx, coef * 2 + 1e-3 * rng.normal(size=idx.size), 2 * rhs))
        x, c, best = rng.random(n), rng.normal(size=n), rng.random(n) if incumbent else None
        ints = rng.random(n) < 0.5
        want = jm.select_cuts(
            cuts, x, n, max_cuts=15, weights=jm._CUT_SCORE_WEIGHTS, objective=c, is_int=ints,
            incumbent=best,
        )
        got = solver.select_cuts(
            [list(cut[1]) for cut in cuts], [list(cut[2]) for cut in cuts],
            [cut[3] for cut in cuts], x, c, ints, best, 15,
        )
        assert [id(cut) for cut in want] == [id(cuts[k]) for k in got], seed


@pytest.mark.parametrize("cutoff", [None, 1.5])
def test_conflict_proofs_match_the_python_pool(cutoff):
    from jaddle._native import solver
    kept = 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        n = 40
        r = np.where(rng.random(n) < 0.7, rng.normal(size=n), 0.0)
        low, up = np.zeros(n), rng.integers(1, 4, n).astype(float)
        up[rng.random(n) < 0.03] = np.inf
        lower, upper = low.copy(), up.copy()
        moved = rng.random(n) < 0.5
        lower[moved & (r > 0)] = 1.0
        upper[moved & (r < 0)] = 0.0
        constant = -float(np.where(r > 0, r * lower, r * np.minimum(upper, 9)).sum())
        constant += float(rng.exponential(2.0)) + (cutoff or 0.0)
        pool = jm.ConflictPool(n, np.ones(n, bool), max_nnz=12)
        if cutoff is not None:
            pool.set_cutoff(cutoff)
        kind = "farkas" if cutoff is None else "objective"
        want = pool.add(constant, r, lower, upper, low, up, kind)
        got = solver.conflict_proof(constant, r, lower, upper, low, up, cutoff, 12)
        assert want == (got is not None), seed
        if want:
            kept += 1
            idx, coef, offset, _ = pool.rows[0]
            assert got[0] == list(idx), seed
            np.testing.assert_allclose(got[1], coef)
            assert got[2] == pytest.approx(offset, abs=1e-9)
    assert kept > 30


@pytest.mark.parametrize("threads", [1, 4])
def test_heuristics_find_a_point_before_the_tree(threads):
    from jaddle import native_mip

    rng = np.random.default_rng(3)
    n, m = 200, 20
    A = rng.integers(1, 40, (m, n)).astype(float)
    mip = jm.MIP(
        jl.LP(
            c=-rng.integers(1, 40, n).astype(float), A_eq=np.zeros((0, n)), b_eq=np.zeros(0),
            A_ineq=A, b_ineq=np.floor(A.sum(1) / 3), lower_bounds=np.zeros(n),
            upper_bounds=np.ones(n),
        ),
        np.ones(n, bool),
    )
    points = []
    result = native_mip.solve(
        mip, lean_threads=threads, max_nodes=200, max_seconds=20,
        incumbent_callback=points.append,
    )
    assert points[0]["source"] == "J" and points[0]["nodes"] == 0
    assert result["heuristics"] > 0 and mip.is_feasible(result["x"], 1e-6)
    off = native_mip.solve(mip, lean_threads=threads, max_nodes=50, heuristics=False)
    assert off["heuristics"] == 0 and all(h["source"] == "T" for h in off["history"])


@pytest.mark.parametrize("presolve", [True, False])
def test_cutoff(presolve):
    from jaddle import native_mip

    mip = mixed(np.random.default_rng(0))
    best = native_mip.solve(mip, mip_rel_gap=0.0)["objective"]
    above = native_mip.solve(mip, cutoff=best + 0.5 * mip.sign, mip_rel_gap=0.0, presolve=presolve)
    assert above["status"] == "optimal"
    assert above["objective"] == pytest.approx(best, abs=1e-6)
    none = native_mip.solve(mip, cutoff=best - 0.01 * mip.sign, presolve=presolve)
    assert none["status"] == "cutoff" and none["x"] is None
    assert none["bound"] == pytest.approx(best - 0.01 * mip.sign, abs=1e-6)


def test_mps_reader_agrees_with_highs(tmp_path):
    from jaddle._native import solver

    for seed in range(20):
        mip = [lot_sizing, mixed][seed % 2](np.random.default_rng(seed))
        highs = jm._highs_rows(mip)
        path = str(tmp_path / f"{seed}.mps")
        highs.writeModel(path)
        got, want = solver.read_mps(path), jm.load(path)
        A = want.A.tocsr()
        A.sort_indices()
        assert got["sign"] == want.sign
        assert got["offset"] == pytest.approx(want.offset)
        np.testing.assert_array_equal(got["indptr"], A.indptr)
        np.testing.assert_array_equal(got["indices"], A.indices)
        for name, value in [
            ("data", A.data), ("row_lower", want.row_lower), ("row_upper", want.row_upper),
            ("lower", want.lower), ("upper", want.upper), ("cost", want.c),
        ]:
            np.testing.assert_allclose(got[name], value, rtol=1e-12, err_msg=name)


def hard_knapsack(seed=5, n=60, m=8):
    rng = np.random.default_rng(seed)
    A = rng.integers(5, 60, (m, n)).astype(float)
    return jm.MIP(
        jl.LP(
            c=-rng.integers(20, 60, n).astype(float), A_eq=np.zeros((0, n)), b_eq=np.zeros(0),
            A_ineq=A, b_ineq=np.floor(A.sum(1) / 2), lower_bounds=np.zeros(n),
            upper_bounds=np.ones(n),
        ),
        np.ones(n, bool),
    )


def native_feed(mip, **options):
    return jm._NativeLeanFeed(mip, 1e-6, 1e-6, False, time_limit=60.0, options=options)


def wait_until(ready, seconds=20.0):
    until = time.time() + seconds
    while not ready() and time.time() < until:
        time.sleep(0.01)
    assert ready()


def test_native_feed_parks_grows_and_stops():
    feed = native_feed(hard_knapsack(n=150, m=20), threads=1)
    feed.start()
    try:
        wait_until(lambda: feed.nodes > 100 and feed.bound() > -np.inf)
        feed.park(True)
        time.sleep(0.6)  # a report in the meantime
        held = feed.nodes
        time.sleep(0.6)
        assert feed.nodes == held and not feed.done()
        feed.grow_to(4)
        feed.park(False)
        wait_until(lambda: feed.nodes > held)
        assert feed.stats()["threads"] == min(4, feed.most_threads)
    finally:
        feed.cancel()
        feed.join(10.0)
    assert feed.done() and feed.status == "Interrupted"


def test_native_feed_checks_what_it_is_offered():
    mip = hard_knapsack(n=25, m=4)
    best = jm.solve(mip, engine="native", mip_rel_gap=0.0)
    feed = native_feed(mip, threads=1)
    feed.offer(np.ones(25), -1e9)  # breaks the rows
    feed.offered_value = np.inf
    feed.offer(best["x"], best["objective"])
    # Shapes that do not fit are left out.
    feed.link.offer(np.zeros(3))
    feed.link.offer_cut([99], [1.0], 1.0)
    feed.start()
    feed.join(60.0)
    assert feed.optimal(), feed.status
    assert feed.bound() == pytest.approx(best["objective"], abs=1e-3)
    assert feed.bound() <= best["objective"] + 1e-6


def test_native_feed_refuses_settings_it_lacks():
    mip = hard_knapsack()
    for settings in (
        dict(feed_lean_options={"root_cuts": False}), dict(share_lean_tree=True),
    ):
        with pytest.raises(ValueError, match="feed_lean_engine='native' does not have"):
            jm.solve(mip, feed_lean=True, feed_lean_engine="native", **settings)
    with pytest.raises(ValueError, match="feed_lean_engine must be"):
        jm.solve(mip, feed_lean=True, feed_lean_engine="rust")


@pytest.mark.parametrize("shared_root", [False, True])
def test_native_feed_beside_the_lean_tree(shared_root):
    mip = hard_knapsack(n=30, m=5)
    best = jm.solve(mip, engine="native", mip_rel_gap=0.0)["objective"]
    result = jm.solve(
        mip, device="cpu", tree="lean", lean_threads=1, feed_highs=False, feed_lean=True,
        feed_lean_threads=1, feed_lean_engine="native", shared_root=shared_root,
        mip_rel_gap=0.0, max_seconds=60.0, verbose=False,
    )
    assert result["objective"] == pytest.approx(best)
    feed = result["lean_feed"]
    assert feed["engine"] == "native" and feed["contradiction"] is None
    assert not str(feed["status"]).startswith("error")


def test_linked_cuts_hold_for_every_point():
    from jaddle._native import solver

    from jaddle import native_mip

    sent = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        mip = hard_knapsack(seed, n=12, m=3)
        every = (np.arange(2**12)[:, None] >> np.arange(12)) & 1
        every = every[np.all(every @ mip.A.toarray().T <= mip.row_upper + 1e-9, axis=1)]
        link, cuts = solver.Link(), []
        link.offer(every[rng.integers(len(every))].astype(float))
        native_mip.run_linked(
            mip, link, threads=1, seconds=10.0, rel_gap=0.0, abs_gap=1e-6, int_tol=1e-5,
            feas_tol=1e-6, cuts=True, heuristics=False, verbose=False, cuts_found=cuts.extend,
        )
        for idx, coef, rhs in cuts:
            assert np.all(every[:, idx] @ coef <= rhs + 1e-6 * (1 + abs(rhs))), seed
        sent += len(cuts)
    assert sent > 20


def twin(mip, **options):
    return jm._TwinFeed(mip, 0.0, 1e-6, False, 60.0, {"threads": 2, **options})


@pytest.mark.parametrize("tree", ["lean", "jaddle"])
def test_twin_feed_beside_a_tree(tree, tmp_path):
    mip = hard_knapsack(n=30, m=5)
    best = jm.solve(mip, engine="native", mip_rel_gap=0.0)["objective"]
    result = jm.solve(
        mip, device="cpu", tree=tree, feed_highs=False, feed_twin=True, feed_twin_threads=3,
        twin_feed_log=str(tmp_path / "twin.log"), mip_rel_gap=0.0, max_seconds=60.0,
        verbose=False,
    )
    assert result["status"] == "optimal"
    assert result["objective"] == pytest.approx(best)
    feed = result["twin_feed"]
    assert feed["contradiction"] is None and not str(feed["status"]).startswith("error")
    assert set(feed["trees"]) == {"cuts", "plain"}
    assert feed["nodes"] == sum(each["nodes"] for each in feed["trees"].values())
    assert (tmp_path / "twin.cuts.log").exists() and (tmp_path / "twin.plain.log").exists()


@pytest.mark.parametrize("first", ["cuts", "plain"])
def test_twin_trees_pass_points_and_stop_together(first):
    mip = hard_knapsack(n=30, m=5)
    best = jm.solve(mip, engine="native", mip_rel_gap=0.0)
    feed = twin(mip)
    other = {"cuts": "plain", "plain": "cuts"}[first]
    # The other only waits: what it knows is what the first tells it.
    feed.trees[other].park(True)
    feed.start()
    feed.join(60.0)
    assert feed.done() and feed.optimal() and feed.trees[first].optimal()
    assert feed.trees[other].cancelled and feed.trees[other].done()
    assert feed.bound() == pytest.approx(best["objective"], abs=1e-3)
    assert min(mip.c @ x for x in feed.trees[first].poll()) == pytest.approx(best["objective"])


def test_twin_links_relay_points():
    from jaddle._native import solver

    from jaddle import native_mip

    mip = hard_knapsack(n=12, m=3)
    first, second = solver.Link(), solver.Link()
    first.tell(second)
    settings = dict(
        threads=1, rel_gap=0.0, abs_gap=1e-6, int_tol=1e-5, feas_tol=1e-6, cuts=False,
        heuristics=False, verbose=False,
    )
    best = native_mip.run_linked(mip, first, seconds=10.0, **settings)
    assert best["status"] == "optimal"
    got = []
    native_mip.run_linked(
        mip, second, seconds=10.0, incumbent=lambda x, *_: got.append(mip.c @ x), **settings
    )
    # Its first point is already the optimum the other one sent.
    assert got and got[0] == pytest.approx(best["bound"], abs=1e-3)


def test_twin_feed_on_an_infeasible_model():
    # 2 x + 2 y = 3 with integers.
    mip = make([1, 1], np.zeros((0, 2)), [], [0, 0], [5, 5], [1, 1], [[2, 2]], [3])
    feed = twin(mip)
    feed.start()
    feed.join(60.0)
    assert feed.done() and feed.infeasible() and not feed.optimal()


def test_twin_feed_respects_relative_gap_with_large_offset():
    # Regression test: when presolve moves large costs into mip.offset (e.g.
    # +1e6 while c @ x is ~-1e6 so true objective is O(100)), run_linked must
    # pass mip.offset so rel_gap is measured against the true objective, not
    # |c @ x| alone.
    base = hard_knapsack(seed=7, n=25, m=4)
    best = jm.solve(base, engine="native", mip_rel_gap=0.0)["objective"]
    shift = 1e6
    # Shift by adding a fixed dummy variable at 1 with cost -shift and offset +shift
    # so c @ x is ~-1e6 while c @ x + offset equals base's exact objective.
    A = sp.hstack([base.A, sp.csc_matrix((base.A.shape[0], 1))], format="csc")
    c = np.append(base.c, -shift)
    lb = np.append(base.lower, 1.0)
    ub = np.append(base.upper, 1.0)
    integrality = np.append(base.integrality, False)
    lp = jl.LP(c, A[:base.n_eq], base.b[:base.n_eq], A[base.n_eq:], base.b[base.n_eq:], lb, ub)
    shifted = jm.MIP(lp, integrality, offset=shift)
    res = jm.solve(
        shifted,
        device="cpu",
        presolve=False,
        tree="lean",
        feed_highs=False,
        feed_twin=True,
        feed_twin_threads=2,
        mip_rel_gap=1e-4,
        max_seconds=30.0,
        verbose=False,
    )
    assert res["status"] == "optimal"
    assert res["objective"] == pytest.approx(best, rel=2e-4)
    assert res["gap"] <= 1.1e-4


def test_twin_feed_refuses_what_it_lacks():
    mip = hard_knapsack()
    with pytest.raises(ValueError, match="feed_twin_options lean_cuts"):
        jm.solve(mip, feed_twin=True, feed_twin_options={"lean_cuts": False})
    with pytest.raises(ValueError, match="at least 2 threads"):
        jm.solve(mip, feed_twin=True, feed_twin_threads=1)
    with pytest.raises(ValueError):
        jm.solve(mip, engine="native", feed_twin=True)


def test_twin_feed_parks_and_grows_both_trees():
    feed = twin(hard_knapsack())
    feed.park(True)
    assert feed.parked and all(tree.parked for tree in feed.trees.values())
    feed.grow_to(4)
    assert feed.threads == 4
    feed.distrust("test")
    assert feed.bound() == -np.inf and not feed.optimal()


def test_twin_feed_started_while_the_search_runs():
    mip = hard_knapsack(seed=3, n=200, m=20)
    queue = jm.SettingsQueue()
    queue.put(feed_twin=True)
    result = jm.solve(
        mip, device="cpu", tree="lean", lean_threads=1, feed_highs=False, feed_twin_threads=2,
        settings_queue=queue, mip_rel_gap=0.0, max_seconds=6.0, verbose=False,
    )
    feed = result["twin_feed"]
    assert feed is not None and feed["nodes"] > 0 and feed["contradiction"] is None


def test_clique_table_follows_the_graph():
    """The compiled table gives ``_python_cuts``'s cuts, also once probing
    has added conflicts to the graph."""
    found = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        mip = _conflict_rows(rng)
        n = mip.num_variables
        graph = jm.ConflictGraph([mip], mip.lower, mip.upper)
        for more in range(2):
            x = np.round(rng.random(n) * (rng.random(n) < 0.8), 2)
            want, got = graph._python_cuts(x), graph.cuts(x)
            assert len(want) == len(got), seed
            for (_, i, c, r), (_, j, d, s) in zip(want, got):
                assert np.array_equal(i, j) and np.array_equal(c, d) and r == s, seed
            found += len(got)
            for a, b in rng.integers(0, 2 * (n - 1), (6, 2)).tolist():
                if a // 2 != b // 2 and b not in graph.extra.get(a, ()):
                    graph.extra.setdefault(a, set()).add(b)
                    graph.extra.setdefault(b, set()).add(a)
                    graph.num_edges += 1
    assert found > 100


def _jobs(mip, native):
    """What each sub-MIP job finds on ``mip``, by either engine."""
    import threading

    stop, is_int = threading.Event(), np.asarray(mip.integrality, bool)
    lower, upper = mip.lower.copy(), mip.upper.copy()
    engine = jm._submip_engine(mip, is_int, stop, native)
    best = jm._submip_job(engine, mip, lower, upper, np.inf, 10.0)
    out = {"best": best}
    if best is None:
        return out
    value = float(mip.c @ best)
    out["none_below"] = jm._submip_job(engine, mip, lower, upper, value - 1e-3, 10.0)
    start = jm._submip_job(engine, mip, lower, upper, np.inf, 10.0)
    out["product"] = jm._product_job(engine, mip, start, lower, upper, 10.0)
    near = engine if native else jm._highs_proximity(mip, is_int)
    zero = np.zeros(lower.size)
    out["proximity"] = jm._proximity_job(near, mip, is_int, zero, lower, upper, value + 1.0, 10.0)
    out["proximity_empty"] = jm._proximity_job(
        near, mip, is_int, zero, lower, upper, value - 1e-3, 10.0
    )
    ball = (
        (engine, jm._local_branching_columns(mip, is_int), None) if native
        else jm._highs_local_branching(mip, is_int)
    )
    for k in (2, 5):
        out[f"local{k}"] = jm._local_branching_job(
            ball, mip, zero, lower, upper, k, np.inf, 10.0
        )
    return out


def test_native_submip_jobs_give_highs_answers():
    balls = 0
    for seed in range(25):
        rng = np.random.default_rng(seed)
        mip = (hard_knapsack(seed, n=14, m=4) if seed % 2 else lot_sizing(rng))
        ours, highs = _jobs(mip, True), _jobs(mip, False)
        assert (ours["best"] is None) == (highs["best"] is None), seed
        if ours["best"] is None:
            continue
        value = mip.c @ highs["best"]
        tol = 2e-4 * (1 + abs(value))
        assert mip.is_feasible(ours["best"], 1e-5)
        assert mip.c @ ours["best"] == pytest.approx(value, abs=tol)
        assert ours["none_below"] is None
        assert ours["product"] == (None, True), seed
        x, empty = ours["proximity"]
        assert not empty and mip.is_feasible(x, 1e-5) and mip.c @ x < value + 1.0 + 1e-6
        assert ours["proximity_empty"][0] is None and ours["proximity_empty"][1]
        for k in (2, 5):
            (x, empty), (y, _) = ours[f"local{k}"], highs[f"local{k}"]
            assert (x is None) == (y is None), seed
            if x is None:
                assert empty
                continue
            balls += 1
            binary = jm._local_branching_columns(mip, mip.integrality)
            assert np.round(x[binary]).sum() <= k
            assert mip.c @ x == pytest.approx(mip.c @ y, abs=2e-4 * (1 + abs(mip.c @ y)))
    assert balls > 20


def test_native_submip_stops_and_times_out():
    import threading

    mip, stop = hard_knapsack(seed=3, n=200, m=20), threading.Event()
    engine = jm._NativeSubMip(mip, mip.integrality, stop)
    started = time.time()
    x = engine.solve(mip.lower, mip.upper, 0.5)
    assert engine.status == "time_limit" and not engine.empty() and time.time() - started < 3
    assert x is not None and mip.is_feasible(x)
    threading.Timer(0.3, stop.set).start()
    started = time.time()
    engine.solve(mip.lower, mip.upper, 30.0)
    assert engine.status == "interrupted" and not engine.empty() and time.time() - started < 3
    assert engine.solve(mip.lower, mip.upper, 30.0) is None


@pytest.mark.parametrize("tree", ["lean", "jaddle"])
def test_a_search_with_native_submips(tree):
    mip = hard_knapsack(n=30, m=5)
    best = jm.solve(mip, engine="native", mip_rel_gap=0.0)["objective"]
    result = jm.solve(
        mip, device="cpu", tree=tree, feed_highs=False, submip_solver="native",
        mip_rel_gap=0.0, max_seconds=60.0, verbose=False,
    )
    assert result["status"] == "optimal" and result["objective"] == pytest.approx(best)
    with pytest.raises(ValueError, match="submip_solver must be"):
        jm.solve(mip, submip_solver="scip")


def test_native_objective_levels():
    # min 5 a + 3 b with a + b covering x's odd needs: a bound by levels.
    rng = np.random.default_rng(1)
    n = 12
    w = rng.integers(3, 20, n).astype(float)
    A = np.zeros((3, n + 2))
    A[0, :n], A[0, n] = w, -30.0
    A[1, :n], A[1, n + 1] = -w, -17.0
    A[1, n + 1] = -17.0
    A[2, :n] = -w
    b = np.array([0.0, -w.sum() * 0.6, -w.sum() * 0.4])
    mip = make(np.r_[np.zeros(n), 5.0, 3.0], A, b, np.zeros(n + 2),
               np.r_[np.ones(n), 9.0, 9.0], np.ones(n + 2))
    want = reference(mip)
    result = jm.solve(
        mip, device="cpu", tree="lean", feed_highs=False, submip_solver="native",
        objective_levels=True, max_seconds=60.0, verbose=False,
    )
    assert_solved(result, mip, want)
    assert result["objective_levels"] is not None


def penalised_cover(rows, n):
    """Covering rows that a cheap continuous column meets in part, and a dear
    one (1e6, as binkar10_1's penalties) in full: a bound over columns widened
    by 1e-7 is 0.1 a row too low."""
    rng = np.random.default_rng(1)
    A = np.where(rng.random((rows, n)) < 0.5, rng.uniform(1, 10, (rows, n)), 0)
    A[:, 0] = 1
    return make(
        np.r_[rng.uniform(20, 60, n), np.full(rows, 1e6), rng.uniform(5, 9, rows)],
        np.c_[-A, -np.eye(rows), -np.eye(rows)], -0.4 * A.sum(1), np.zeros(n + 2 * rows),
        np.r_[np.ones(n), np.full(rows, np.inf), np.ones(rows)],
        np.r_[np.ones(n), np.zeros(2 * rows)],
    )


@pytest.mark.parametrize("rows, n", [(60, 14), (30, 20)])
@pytest.mark.parametrize("settings", [
    dict(engine="native"),
    dict(tree="lean", feed_highs=False, device="cpu", presolve=False),
    dict(
        tree="lean", feed_highs=False, device="cpu", presolve=False,
        feed_twin=True, feed_twin_threads=2,
    ),
])
def test_large_costs_leave_no_gap_when_the_tree_ends(settings, rows, n):
    # The leaves closed on a bound widened by 1e-7 of the costs, and the search
    # was "optimal" with a gap many times the tolerance (binkar10_1: 0.13%).
    mip = penalised_cover(rows, n)
    result = jm.solve(mip, verbose=False, max_seconds=60, **settings)
    ref = reference(mip)
    assert result["status"] == "optimal"
    assert result["objective"] == pytest.approx(ref, rel=1e-4)
    assert result["bound"] <= ref + 1e-6 * abs(ref)
    assert result["gap"] <= 1.01e-4, (result["bound"], ref)
