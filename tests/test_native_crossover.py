import highspy
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import linprog

import jaddle.jaddle_linear as jl
from jaddle.highs_helpers import jaddle_lp_to_highs
from jaddle.jaddle_basic_types import SaddleState

_native = pytest.importorskip("jaddle._native")
spx = _native.simplex


def _random_lp(seed, m_eq=8, m_ineq=20, n=40):
    """A feasible, bounded LP with equalities, inequalities and free columns."""
    rng = np.random.default_rng(seed)
    A = sp.random(m_eq + m_ineq, n, density=0.2, random_state=rng, format="csc")
    A.data = np.round(4 * A.data - 2)
    A.eliminate_zeros()
    lower = np.zeros(n)
    upper = np.where(rng.random(n) < 0.5, 3.0, np.inf)
    free = rng.random(n) < 0.15
    lower[free], upper[free] = -np.inf, np.inf
    x0 = np.clip(rng.random(n), lower, upper)
    b = A @ x0
    b[m_eq:] += rng.random(m_ineq)
    # A cost that is dual feasible by construction, so the LP has an optimum.
    y = np.concatenate([rng.standard_normal(m_eq), rng.random(m_ineq)])
    z = rng.random(n) * (rng.random(n) < 0.5)
    z[free] = 0.0
    c = -(A.T @ y) + z
    return c, A, b, m_eq, lower, upper


@pytest.mark.parametrize("noise", [0.0, 1e-4, 1.0])
@pytest.mark.parametrize("seed", range(6))
def test_crossover_reaches_the_optimum(seed, noise):
    c, A, b, m_eq, lower, upper = _random_lp(seed)
    ref = linprog(
        c,
        A_ub=A[m_eq:],
        b_ub=b[m_eq:],
        A_eq=A[:m_eq],
        b_eq=b[:m_eq],
        bounds=np.column_stack([lower, upper]),
        method="highs",
    )
    assert ref.status == 0
    rng = np.random.default_rng(seed + 100)
    x = ref.x + noise * rng.standard_normal(c.size)
    y_eq = -ref.eqlin.marginals + noise * rng.standard_normal(m_eq)
    y_ineq = np.maximum(
        -ref.ineqlin.marginals + noise * rng.standard_normal(b.size - m_eq), 0
    )

    lp = spx.TreeLp(A.shape[0], A.shape[1], m_eq, c, b, A.indptr, A.indices, A.data)
    session = spx.SimplexSession(lp)
    status, sol, _, _, basis, _, _ = session.crossover(lower, upper, x, y_eq, y_ineq)

    assert status == "optimal", session.stats()["last_fail"]
    assert c @ sol == pytest.approx(ref.fun, abs=1e-6 * (1 + abs(ref.fun)))
    assert np.abs(A[:m_eq] @ sol - b[:m_eq]).max() < 1e-6
    assert (A[m_eq:] @ sol - b[m_eq:]).max() < 1e-6
    assert (sol >= lower - 1e-6).all() and (sol <= upper + 1e-6).all()
    assert (np.asarray(basis.col_status) == 1).sum() + (
        np.asarray(basis.row_status) == 1
    ).sum() == A.shape[0]


def _between_bounds_lp(seed, m_eq=60, m_ineq=60, n=400):
    """An LP and a primal-dual point with far more columns between their bounds
    than a vertex has, so that the primal push does most of the work."""
    rng = np.random.default_rng(seed)
    A = sp.random(m_eq + m_ineq, n, density=0.05, random_state=rng, format="csc")
    A.data = np.round(10 * A.data - 5)
    A.eliminate_zeros()
    lower, upper = np.zeros(n), np.full(n, 2.0)
    x = rng.uniform(0.2, 1.8, n)
    b = A @ x
    y = np.concatenate([rng.standard_normal(m_eq), rng.random(m_ineq)])
    # Zero reduced costs on most columns, so x is optimal but no vertex.
    z = np.where(rng.random(n) < 0.2, rng.standard_normal(n), 0.0)
    x[z > 0], x[z < 0] = 0.0, 2.0
    b = A @ x
    return -(A.T @ y) + z, A, b, m_eq, lower, upper, x, y


def _crossover(c, A, b, m_eq, lower, upper, x, y, **kwargs):
    lp = spx.TreeLp(A.shape[0], A.shape[1], m_eq, c, b, A.indptr, A.indices, A.data)
    session = spx.SimplexSession(lp)
    res = session.crossover(lower, upper, x, y[:m_eq], y[m_eq:], **kwargs)
    return res, session.stats()


@pytest.mark.parametrize("noise", [0.0, 1e-2])
@pytest.mark.parametrize("seed", range(4))
def test_pushes_keep_the_primal_values_exact(seed, noise):
    c, A, b, m_eq, lower, upper, x, y = _between_bounds_lp(seed)
    best = c @ x
    rng = np.random.default_rng(seed)
    x = np.clip(x + noise * rng.standard_normal(x.size), lower, upper)
    y = y + noise * rng.standard_normal(y.size)
    y[m_eq:] = np.maximum(y[m_eq:], 0)
    res, stats = _crossover(c, A, b, m_eq, lower, upper, x, y)
    assert res[0] == "optimal", stats["last_fail"]
    assert stats["push_pivots"] > 0
    assert stats["push_drift"] < 1e-7
    assert c @ res[1] == pytest.approx(best, abs=1e-6 * (1 + abs(best)))


@pytest.mark.parametrize("seed", range(4))
def test_an_all_zero_point_reaches_the_optimum(seed):
    c, A, b, m_eq, lower, upper, x, y = _between_bounds_lp(seed)
    res, stats = _crossover(c, A, b, m_eq, lower, upper, 0 * x, 0 * y)
    assert res[0] == "optimal", stats["last_fail"]
    assert c @ res[1] == pytest.approx(c @ x, abs=1e-6 * (1 + abs(c @ x)))


def test_exhausted_cleanup_budget_solves_from_cold():
    fell_back = 0
    for seed in range(6):
        c, A, b, m_eq, lower, upper, x, y = _between_bounds_lp(seed)
        res, stats = _crossover(
            c, A, b, m_eq, lower, upper, 0 * x, 0 * y, cleanup_budget=0
        )
        assert res[0] == "optimal", stats["last_fail"]
        assert c @ res[1] == pytest.approx(c @ x, abs=1e-6 * (1 + abs(c @ x)))
        fell_back += stats["fallbacks"]
    assert fell_back > 0


def test_pushes_respect_max_iters():
    case = _between_bounds_lp(0)
    res, stats = _crossover(*case, max_iters=5)
    assert res[0] != "optimal" and res[5] == 5 and stats["push_pivots"] == 5


def _jaddle_case(seed=0, **kwargs):
    c, A, b, m_eq, lower, upper = _random_lp(seed, **kwargs)
    lp = jl.LP(c, A[:m_eq], b[:m_eq], A[m_eq:], b[m_eq:], lower, upper)
    lp = jl.to_jaddle_sparse(lp)
    rng = np.random.default_rng(seed)
    point = SaddleState(
        primal=rng.random(c.size),
        dual_ineq=rng.random(b.size - m_eq),
        dual_eq=rng.standard_normal(m_eq),
    )
    return lp, point


@pytest.mark.parametrize("m_eq", [0, 8])
def test_rust_engine_matches_highs(m_eq):
    lp, point = _jaddle_case(m_eq=m_eq)
    rust = jl.crossover(lp, point, engine="rust")
    highs = jl.crossover(lp, point)

    assert rust["converged"] and rust["status"] == "kOptimal"
    assert rust.keys() == highs.keys()
    assert rust["pushes"] > 0
    assert rust["objective"] == pytest.approx(highs["objective"], abs=1e-6)
    assert rust["solution"].dual_eq.shape == (m_eq,)
    # The basis is in HiGHS's form and already optimal there.
    check = highspy.Highs()
    check.setOptionValue("output_flag", False)
    check.passModel(jaddle_lp_to_highs(lp))
    check.setBasis(rust["basis"])
    check.run()
    assert check.getInfo().simplex_iteration_count == 0


def test_rust_engine_time_limit_returns_the_point_unchanged():
    lp, point = _jaddle_case()
    crossed = jl.crossover(
        lp, point, engine="rust", highs_options={"time_limit": 0.0}
    )
    assert crossed["status"] == "kTimeLimit" and not crossed["converged"]
    assert crossed["solution"] is point and crossed["basis"] is None


def test_unknown_engine():
    lp, point = _jaddle_case()
    with pytest.raises(ValueError, match="engine"):
        jl.crossover(lp, point, engine="cplex")


def test_solve_with_presolve_rust_engine():
    lp, _ = _jaddle_case()
    rust = jl.solve_with_presolve(lp, run_crossover=True, crossover_engine="rust")
    highs = jl.solve_with_presolve(lp, run_crossover=True)
    assert rust["converged"]
    assert rust["objective"] == pytest.approx(highs["objective"], abs=1e-6)
