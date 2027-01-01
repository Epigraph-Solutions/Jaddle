"""``engine="native"``: the whole search in Rust gives HiGHS's optima."""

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
