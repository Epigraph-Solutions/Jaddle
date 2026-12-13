"""The learned cut library (jaddle_cuts_lib): templates are only ever
places to look, so every cut they give must hold at every feasible point.
The validity tests enumerate small binary models."""

import itertools
import os
import tempfile

import numpy as np
import pytest

from jaddle import jaddle_cuts_lib as cl
from jaddle import jaddle_lns as lns


def _model(names, rows, cost, ub=1.0):
    """A binary MIP with named columns: ``rows`` as ``(coefs dict name ->
    a, lo, hi)``. Via MPS, so ``from_highs`` keeps the names."""
    import highspy
    from jaddle import jaddle_mip as jm

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    inf = highspy.kHighsInf
    col = {}
    for j, name in enumerate(names):
        h.addVar(0.0, ub)
        h.changeColCost(j, float(cost[j]))
        h.passColName(j, name)
        h.changeColIntegrality(j, highspy.HighsVarType.kInteger)
        col[name] = j
    for coefs, lo, hi in rows:
        idx = [col[k] for k in coefs]
        h.addRow(-inf if lo is None else lo, inf if hi is None else hi, len(idx), idx,
                 [float(v) for v in coefs.values()])
    path = os.path.join(tempfile.mkdtemp(), "m.mps")
    h.writeModel(path)
    return jm.from_highs(path)


def _feasible_points(mip):
    n = mip.num_variables
    A = mip.A.toarray()
    pts = []
    for bits in itertools.product((0.0, 1.0), repeat=n):
        x = np.array(bits)
        if np.any(x < mip.lower - 1e-9) or np.any(x > mip.upper + 1e-9):
            continue
        ax = A @ x
        if np.all(np.abs(ax[: mip.n_eq] - mip.b[: mip.n_eq]) < 1e-9) and np.all(
            ax[mip.n_eq:] <= mip.b[mip.n_eq:] + 1e-9
        ):
            pts.append(x)
    return np.array(pts)


def _precedence_knapsack(seed=0):
    """Items x_B<b>_t<t> (3 blocks x 4 periods), x_t <= x_{t+1} for each
    block (mined by t stays mined), block precedence x_B1 <= x_B0 at each
    t, and a knapsack per period on the newly-cumulative columns."""
    rng = np.random.default_rng(seed)
    B, T = 3, 4
    names = [f"x_B{b}_t{t}" for b in range(B) for t in range(T)]
    rows = []
    for b in range(B):
        for t in range(T - 1):
            rows.append(({f"x_B{b}_t{t}": 1.0, f"x_B{b}_t{t+1}": -1.0}, None, 0.0))
    for t in range(T):
        rows.append(({f"x_B1_t{t}": 1.0, f"x_B0_t{t}": -1.0}, None, 0.0))
        rows.append(({f"x_B2_t{t}": 1.0, f"x_B1_t{t}": -1.0}, None, 0.0))
    w = rng.integers(2, 7, size=B)
    for t in range(T):
        rows.append(({f"x_B{b}_t{t}": float(w[b]) for b in range(B)}, None, float(w.sum() - 2)))
    cost = -rng.integers(1, 9, size=len(names)).astype(float)
    return _model(names, rows, cost)


def _validate(mip, cuts, pts):
    for family, idx, coef, rhs in cuts:
        lhs = pts[:, idx] @ coef
        assert np.all(lhs <= rhs + 1e-7), (family, idx, coef, rhs, lhs.max())


def _templates(mip, k=5, path=None):
    lib = cl.CutLibrary(path or os.path.join(tempfile.mkdtemp(), "c.json"))
    return cl.CutTemplates(mip, mip.col_names, lib, mip.lower, mip.upper, k=k)


def test_structure_and_arms_bind():
    mip = _precedence_knapsack()
    t = _templates(mip)
    assert t.structure.time  # the period index
    kinds = {a.spec["kind"] for a in t.bandit.arms}
    assert {"window_sum", "induced_cover"} <= kinds


@pytest.mark.parametrize("seed", range(6))
def test_every_template_cut_is_valid(seed):
    mip = _precedence_knapsack(seed)
    pts = _feasible_points(mip)
    assert len(pts) > 1
    t = _templates(mip, k=len(_templates(mip).bandit.arms))
    rng = np.random.default_rng(seed)
    total = 0
    for _ in range(30):
        x = np.clip(rng.random(mip.num_variables) * 1.2, 0, 1)
        cuts = t.separate(x, mip.lower, mip.upper, learn=False)
        _validate(mip, cuts, pts)
        total += len(cuts)
    assert total > 0


def test_induced_cover_validity_and_violation():
    mip = _precedence_knapsack(1)
    pts = _feasible_points(mip)
    prec = cl.Precedence(mip, mip.lower, mip.upper)
    assert prec.usable()
    rng = np.random.default_rng(0)
    found = 0
    for _ in range(200):
        x = rng.random(mip.num_variables)
        cuts = prec.cuts(x, rng, prec.knapsacks, depth=3)
        for idx, coef, rhs in cuts:
            assert np.all(pts[:, idx] @ coef <= rhs + 1e-9)
            assert x[idx] @ coef > rhs  # it cuts off x
        found += len(cuts)
    assert found > 0


def test_aggregate_signs():
    mip = _precedence_knapsack()
    t = _templates(mip)
    ineq = np.arange(mip.n_eq, mip.A.shape[0])[:3]
    idx, a, b = t.index.aggregate(ineq)
    assert b == pytest.approx(mip.b[ineq].sum())
    with pytest.raises(AssertionError):
        t.index.aggregate(ineq, -1.0)


def test_credit_shares_by_dual_and_saves_context(tmp_path):
    mip = _precedence_knapsack()
    path = str(tmp_path / "c.json")
    t = _templates(mip, k=2, path=path)
    x = np.full(mip.num_variables, 0.7)
    cuts = t.separate(x, mip.lower, mip.upper)
    picked = [arm for arm, _, _ in t.round.values()]
    assert picked
    fams = [c[0] for c in cuts] or [next(iter(t.by_family))]
    duals = np.ones(len(fams))
    t.credit(0.01, fams, duals)
    assert all(a.calls == 1 and a.pending == 0 for a in picked)
    if cuts:
        assert sum(a.gain for a in picked) == pytest.approx(0.01)
    t.save()
    lib = cl.CutLibrary(path)
    ctx = t.structure.signature()
    assert any(ctx in e.get("by_context", {}) for e in lib.entries.values())


def test_solve_with_cut_library(tmp_path):
    from jaddle import jaddle_mip as jm

    mip = _precedence_knapsack(2)
    pts = _feasible_points(mip)
    best = min(float(mip.c @ p) for p in pts)
    res = jm.solve(mip, max_seconds=30, verbose=False, presolve=False,
                   cut_library=str(tmp_path / "c.json"))
    assert res["x"] is not None
    assert float(mip.c @ res["x"]) == pytest.approx(best, abs=1e-6)
    stats = res.get("cut_library")
    if stats is None:
        for v in res.values():
            if isinstance(v, dict) and "cut_library" in v:
                stats = v["cut_library"]
    assert stats is None or "arms" in stats
