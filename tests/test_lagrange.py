"""Tests for the Lagrangian decomposition bound, jaddle.jaddle_lagrange."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

import jaddle.jaddle_linear as jl
import jaddle.jaddle_mip as jm
from jaddle import jaddle_lagrange as jlag


def gap(agents=4, jobs=12, seed=0, tightness=1.3):
    """A generalized assignment problem: each job goes to exactly one agent
    (equality rows), each agent has a knapsack capacity (<= rows). Agent
    ``i`` owns columns ``i * jobs .. (i + 1) * jobs - 1``. Returns the MIP
    and the agents' column blocks."""
    rng = np.random.default_rng(seed)
    cost = rng.integers(10, 50, size=(agents, jobs)).astype(float)
    weight = rng.integers(5, 25, size=(agents, jobs)).astype(float)
    capacity = np.floor(tightness * weight.sum(axis=1) / agents)
    n = agents * jobs
    col = lambda i, j: i * jobs + j  # noqa: E731
    A_eq = sp.lil_matrix((jobs, n))
    for j in range(jobs):
        for i in range(agents):
            A_eq[j, col(i, j)] = 1.0
    A_ineq = sp.lil_matrix((agents, n))
    for i in range(agents):
        for j in range(jobs):
            A_ineq[i, col(i, j)] = weight[i, j]
    lp = jl.LP(
        c=cost.reshape(-1),
        A_eq=sp.csc_matrix(A_eq),
        b_eq=np.ones(jobs),
        A_ineq=sp.csc_matrix(A_ineq),
        b_ineq=capacity,
        lower_bounds=np.zeros(n),
        upper_bounds=np.ones(n),
    )
    blocks = [np.arange(i * jobs, (i + 1) * jobs) for i in range(agents)]
    return jm.MIP(lp, np.ones(n, bool)), blocks


def reference(mip):
    """The MIP's optimum and LP bound, from scipy (HiGHS)."""
    A = mip.A.toarray()
    cons = LinearConstraint(A, mip.row_lower, mip.row_upper)
    out = milp(mip.c, constraints=cons, integrality=mip.integrality.astype(int),
               bounds=Bounds(mip.lower, mip.upper))
    assert out.success
    lp = linprog(mip.c, A_ub=A[mip.n_eq:], b_ub=mip.b[mip.n_eq:],
                 A_eq=A[: mip.n_eq], b_eq=mip.b[: mip.n_eq],
                 bounds=list(zip(mip.lower, mip.upper)))
    assert lp.status == 0
    return out.fun + mip.offset, lp.fun + mip.offset


def test_partition_finds_the_linking_rows():
    mip, blocks = gap()
    d = jlag.decomposition_from_partition(mip, blocks)
    assert np.array_equal(d.linking, np.arange(mip.n_eq))  # the job rows
    assert len(d.blocks) == 4
    for i, rows in enumerate(d.block_rows):
        assert np.array_equal(rows, [mip.n_eq + i])  # each agent's capacity
    with pytest.raises(ValueError, match="shares"):
        jlag.decomposition_from_partition(mip, [blocks[0], blocks[0]])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gap_bound_is_valid_and_beats_the_lp(seed):
    mip, blocks = gap(seed=seed)
    opt, lp_bound = reference(mip)
    res = jlag.lagrange_bound(mip, blocks, iterations=300, upper_bound=opt,
                              time_limit=60)
    assert res.bound <= opt + 1e-6  # never crosses the optimum
    assert res.bound >= lp_bound - 1e-6 * max(1, abs(lp_bound))
    assert res.history[0] <= res.bound
    assert res.lam.shape == (mip.n_eq,)


def test_gap_bound_strictly_above_lp_somewhere():
    """Knapsack blocks lack the integrality property, so the Dantzig-Wolfe
    bound beats the LP on at least one of these instances."""
    gains = []
    for seed in range(5):
        mip, blocks = gap(seed=seed)
        opt, lp_bound = reference(mip)
        res = jlag.lagrange_bound(mip, blocks, iterations=300, upper_bound=opt,
                                  time_limit=60)
        assert res.bound <= opt + 1e-6
        gains.append(res.bound - lp_bound)
    assert max(gains) > 1e-3


def test_found_decomposition_bound_is_valid():
    """``linking_blocks`` finds the agents when their capacity rows link
    them: transpose the roles, relax the capacities, keep assignment in
    blocks, by giving each job its own block (columns of job j)."""
    mip, _ = gap(agents=3, jobs=8, seed=3)
    jobs = 8
    by_job = [np.arange(j, 3 * jobs, jobs) for j in range(jobs)]
    opt, lp_bound = reference(mip)
    res = jlag.lagrange_bound(mip, by_job, iterations=300, upper_bound=opt)
    # Assignment blocks have integral LPs: L stays at most the LP bound.
    assert res.bound <= lp_bound + 1e-4 * max(1, abs(lp_bound))
    assert res.bound <= opt + 1e-6
    assert res.exact


def test_no_structure_returns_none():
    lp = jl.LP(c=np.array([1.0, 1.0]), A_eq=sp.csc_matrix((0, 2)), b_eq=np.zeros(0),
               A_ineq=sp.csc_matrix(np.array([[1.0, 1.0]])), b_ineq=np.array([1.0]),
               lower_bounds=np.zeros(2), upper_bounds=np.ones(2))
    assert jlag.lagrange_bound(jm.MIP(lp, np.ones(2, bool))) is None


def test_solve_with_lagrange_bound(capsys):
    """``solve(lagrange_bound=True)``: serial, the root ascent runs in the
    foreground; the search ends at the true optimum, and the lane's bound
    stays at or below it."""
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from test_mip import PINNED

    mip, blocks = gap(seed=0)
    opt, lp_bound = reference(mip)
    result = jm.solve(mip, **{**PINNED, "lagrange_bound": True,
                              "lagrange_decomposition": blocks, "verbose": True})
    assert result["status"] == "optimal"
    assert abs(result["objective"] - opt) < 1e-6
    stats = result["lagrange"]
    assert stats["blocks"] == 4 and stats["linking_rows"] == mip.n_eq
    assert stats["iterations"] >= 1
    assert stats["bound"] <= opt + 1e-6
    assert stats["bound"] >= lp_bound - 1e-6
    out = capsys.readouterr().out
    assert "Lagrange bound: 4 blocks joined by 12 linking rows" in out
    # Off by default.
    off = jm.solve(mip, **PINNED)
    assert off["lagrange"] is None
    with pytest.raises(ValueError):
        jm.solve(mip, **{**PINNED, "lagrange_bound": "auto"})


def test_lane_bounds_nodes_and_repairs():
    """The lane on its own: the root floor, a repaired feasible point no
    worse than needed, and node bounds that are at least the root's over a
    smaller box and at most the optimum within that box."""
    mip, blocks = gap(seed=2)
    opt, _ = reference(mip)
    d = jlag.decomposition_from_partition(mip, blocks)
    dual = jlag.LagrangeDual(mip, d, batched=False)
    lane = jlag.LagrangeLane(dual, None, lambda: None, 30.0, foreground=True)
    try:
        floor, points, _ = lane.take()
        assert floor <= opt - mip.offset + 1e-6
        for x in points:
            assert mip.is_feasible(x, 1e-6)
        assert lane.idle()
        # Branch: fix column 0 to 1 and to 0.
        jobs = []
        for side in (0.0, 1.0):
            lo, up = mip.lower.copy(), mip.upper.copy()
            lo[0] = up[0] = side
            jobs.append((side, lo, up, -np.inf))
        lane.submit(jobs)
        for _ in range(200):
            if lane.idle():
                break
            import time
            time.sleep(0.05)
        _, _, results = lane.take()
        got = dict(results)
        for side, value in got.items():
            assert value >= floor - 1e-6
            lo, up = mip.lower.copy(), mip.upper.copy()
            lo[0] = up[0] = side
            out = milp(mip.c, constraints=LinearConstraint(mip.A.toarray(), mip.row_lower,
                       mip.row_upper), integrality=np.ones(mip.c.size),
                       bounds=Bounds(lo, up))
            if out.success:
                assert value <= out.fun + 1e-6
    finally:
        lane.shutdown(5)


def test_repair_finds_a_point():
    mip, blocks = gap(seed=1)
    opt, _ = reference(mip)
    res = jlag.lagrange_bound(mip, blocks, iterations=50)
    d = jlag.decomposition_from_partition(mip, blocks)
    found = jlag.lagrange_repair(mip, d, res.x, seconds=10, max_free_share=1.0)
    assert found is not None
    x, value = found
    assert mip.is_feasible(x, 1e-6)
    assert value + mip.offset >= opt - 1e-6


def test_batched_warmup_bound_is_valid():
    mip, blocks = gap(seed=4)
    opt, lp_bound = reference(mip)
    res = jlag.lagrange_bound(mip, blocks, batched=True, warmup=20, iterations=200,
                              upper_bound=opt)
    assert res.bound <= opt + 1e-6
    assert res.bound >= lp_bound - 1e-3


def test_time_decomposition_splits_by_period():
    """Columns ``x_b_t`` with ``x_b_t <= x_b_t+1`` rows across periods and
    one capacity and some precedence rows a period: ``find_decomposition`` falls back to the
    periods (``linking_blocks`` finds no long linking rows), the period
    links are the linking rows, and the bound stays valid."""
    nb, nt = 8, 4
    rng = np.random.default_rng(0)
    n = nb * nt
    col = lambda b, t: b * nt + t  # noqa: E731
    rows, b_in = [], []
    A = sp.lil_matrix((nb * (nt - 1) + nt + (nb - 1) * nt, n))
    r = 0
    for t in range(nt):  # precedences inside a period
        for b in range(1, nb):
            A[r, col(b, t)] = 1.0
            A[r, col(b - 1, t)] = -1.0
            b_in.append(0.0)
            r += 1
    for b in range(nb):
        for t in range(nt - 1):
            A[r, col(b, t)] = 1.0
            A[r, col(b, t + 1)] = -1.0
            b_in.append(0.0)
            r += 1
    w = rng.integers(1, 9, size=nb).astype(float)
    for t in range(nt):
        for b in range(nb):
            A[r, col(b, t)] = w[b]
        b_in.append(float(np.floor(w.sum() * (t + 1) / (nt + 1))))
        r += 1
    c = -rng.integers(1, 20, size=n).astype(float)
    lp = jl.LP(c=c, A_eq=sp.csc_matrix((0, n)), b_eq=np.zeros(0),
               A_ineq=sp.csc_matrix(A), b_ineq=np.array(b_in),
               lower_bounds=np.zeros(n), upper_bounds=np.ones(n))
    mip = jm.MIP(lp, np.ones(n, bool))
    mip.col_names = [f"x_{b}_{t}" for b in range(nb) for t in range(nt)]
    assert jm.linking_blocks(mip) is None
    d = jlag.find_decomposition(mip)
    assert d is not None and len(d.blocks) == nt
    assert d.linking.size == nb * (nt - 1)
    for t, cols in enumerate(d.blocks):
        assert np.array_equal(cols, [col(b, t) for b in range(nb)])
    opt, lp_bound = reference(mip)
    res = jlag.lagrange_bound(mip, iterations=100, upper_bound=opt)
    assert lp_bound - 1e-6 <= res.bound <= opt + 1e-6
