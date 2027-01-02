"""``jaddle.native_presolve``: the reduced MIP must have the given one's
optimum, and its points must map back to feasible ones."""

import os

import highspy
import numpy as np
import pytest
import scipy.sparse as sp

from jaddle import jaddle_mip as jm
from jaddle import native_presolve as npre
from jaddle.jaddle_linear import LP

pytestmark = pytest.mark.skipif(not npre.available(), reason="no native module")

INF = np.inf
OPTIMAL = highspy.HighsModelStatus.kOptimal
# More seeds for a longer hunt: JADDLE_PRESOLVE_FUZZ=5000 pytest ...
SEEDS = int(os.environ.get("JADDLE_PRESOLVE_FUZZ", 40))


class Rows:
    """A MIP by rows ``lower <= a·x <= upper``."""

    def __init__(self):
        self.c, self.lb, self.ub, self.int, self.rows = [], [], [], [], []

    def col(self, cost, lower=0.0, upper=1.0, integer=True):
        self.c.append(float(cost))
        self.lb.append(float(lower))
        self.ub.append(float(upper))
        self.int.append(integer)
        return len(self.c) - 1

    def row(self, terms, lower=-INF, upper=INF):
        self.rows.append((dict(terms), float(lower), float(upper)))

    def mip(self):
        eq, le = [], []
        for terms, lo, up in self.rows:
            if lo == up:
                eq.append((terms, up))
                continue
            if up < INF:
                le.append((terms, up))
            if lo > -INF:
                le.append(({j: -v for j, v in terms.items()}, -lo))

        def block(rows):
            A = sp.lil_matrix((len(rows), len(self.c)))
            for r, (terms, _) in enumerate(rows):
                for j, v in terms.items():
                    A[r, j] = v
            return A.tocsr(), np.array([b for _, b in rows], float)

        lp = LP(np.array(self.c), *block(eq), *block(le), np.array(self.lb), np.array(self.ub))
        return jm.MIP(lp, np.array(self.int, bool))


def random_mip(seed, spread=False):
    """A small MIP of blocks that the rules look for."""
    rng = np.random.default_rng(seed)
    model = Rows()
    whole = rng.random() < 0.6

    def coef(scale=9):
        v = float(rng.integers(1, scale + 1))
        if not whole:
            v = round(v * rng.uniform(0.3, 1.7), 3)
        if spread:
            v *= 10.0 ** rng.integers(-3, 4)
        return v

    def some(k, pool=None):
        pool = np.arange(len(model.c)) if pool is None else np.asarray(pool)
        return [int(j) for j in rng.choice(pool, min(k, pool.size), replace=False)]

    for _ in range(rng.integers(4, 10)):
        model.col(rng.integers(-9, 10))
    for _ in range(rng.integers(0, 4)):
        model.col(rng.integers(-5, 6), rng.integers(-3, 1), rng.integers(1, 9))
    for _ in range(rng.integers(0, 6)):
        free = rng.random() < 0.3
        model.col(rng.integers(-3, 6), -INF if free else 0.0,
                  INF if rng.random() < 0.6 else rng.integers(1, 20), integer=False)
    binary = [j for j in range(len(model.c)) if model.int[j] and model.ub[j] == 1]
    # A copy or a near copy of a column, before the rows are made.
    twins = [(j, model.col(model.c[j] + (rng.random() < 0.4), model.lb[j], model.ub[j],
                           model.int[j])) for j in some(rng.integers(0, 4))]
    n = len(model.c)
    for _ in range(rng.integers(3, 12)):
        kind = rng.integers(0, 11)
        if kind == 0:
            model.row({j: 1 for j in some(3, binary)}, upper=1)
        elif kind == 1:
            model.row({j: 1 for j in some(3, binary)}, 1, 1)
        elif kind == 2:
            model.row({j: 1 for j in some(3, binary)}, lower=1)
        elif kind == 3:
            terms = {j: coef() for j in some(rng.integers(3, 7))}
            model.row(terms, upper=round(sum(terms.values()) * rng.uniform(0.3, 0.9), 2))
        elif kind == 4:  # big-M
            j, y = some(2)
            if j != y:
                model.row({j: 1, y: -coef(40)}, upper=0)
        elif kind == 5:  # a two-column equation
            j, k = some(2)
            a = float(rng.choice([-2, -1, 1, 2, 3])) if whole else coef()
            model.row({j: a, k: float(rng.choice([-1, 1]))}, *[float(rng.integers(0, 4))] * 2)
        elif kind == 6:  # a slack
            s = model.col(rng.integers(0, 3), 0, INF if rng.random() < 0.5 else 6, integer=False)
            model.row({**{j: coef() for j in some(3)}, s: rng.choice([-1.0, 1.0])},
                      *[float(rng.integers(0, 9))] * 2)
        elif kind == 7:
            model.row({some(1)[0]: coef() * rng.choice([-1, 1])}, upper=rng.integers(0, 9))
        elif kind == 8 and model.rows:  # a multiple of another row
            terms, lo, up = model.rows[rng.integers(len(model.rows))]
            f = float(rng.choice([-2, -1, 0.5, 2, 3]))
            lo, up = sorted((f * lo, f * up))
            model.row({j: f * v for j, v in terms.items()}, lo, up + (rng.random() < 0.5))
        elif kind == 9:  # a definition used elsewhere
            z = model.col(0, -INF, INF, integer=False)
            model.row({**{j: coef() * rng.choice([-1, 1]) for j in some(3, range(n))}, z: -1.0}, 0, 0)
            model.row({z: 1.0, **{j: coef() for j in some(1, range(n))}}, upper=rng.integers(1, 15))
        else:
            terms = {j: coef() * rng.choice([-1, 1]) for j in some(rng.integers(2, 6))}
            model.row(terms, *sorted(rng.integers(-9, 15, 2).astype(float)))
    if rng.random() < 0.4:  # interchangeable items: each does one of the jobs
        k, sign = int(rng.integers(2, 5)), float(rng.choice([-1, 1]))
        costs = rng.integers(-4, 5, 3)
        items = [[model.col(c, 0, rng.integers(1, 2)) for c in costs] for _ in range(k)]
        side = [(1, 1), (0, 1), (1, 2), (-INF, 1)][rng.integers(4)]
        for item in items:
            model.row(dict(zip(item, (1.0, 1.0, sign))), *side)
        for _ in range(2):
            picks = [int(v) for v in rng.choice(3, 2, replace=False)]
            weights = {p: coef() for p in picks}
            model.row({**{item[p]: w for item in items for p, w in weights.items()},
                       **{j: coef() for j in some(2, range(n))}},
                      upper=round(k * rng.uniform(1, 9), 1))
    for terms, _, _ in model.rows:
        for j, twin in twins:
            if j in terms:
                terms[twin] = terms[j]
    return model.mip()


def highs(mip):
    """Status, value (with the offset) and point, by HiGHS without presolve."""
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    for key, value in (("presolve", "off"), ("mip_rel_gap", 0.0), ("mip_abs_gap", 1e-9),
                       ("mip_feasibility_tolerance", 1e-9),
                       ("primal_feasibility_tolerance", 1e-9), ("time_limit", 10.0)):
        h.setOptionValue(key, value)
    h.passModel(jm.to_highs(mip))
    h.run()
    x = np.array(h.getSolution().col_value)
    if mip.A.shape[0] == 0:  # HiGHS leaves a model without rows unsolved
        x = np.where(mip.c > 0, mip.lower, np.where(mip.c < 0, mip.upper, 0.0))
        x = np.clip(x, mip.lower, mip.upper)
        if np.isfinite(x).all():
            return OPTIMAL, float(mip.c @ x) + mip.offset, x
    if h.getModelStatus() != OPTIMAL:
        return h.getModelStatus(), None, None
    return OPTIMAL, float(mip.c @ x) + mip.offset, x


def value_of(mip, x):
    return float(mip.c @ x) + mip.offset


def check(mip, **options):
    """The presolved and the given MIP agree; the presolve, or ``None`` when
    HiGHS does not settle the given one. HiGHS errs on some of these models
    (nearly equal equations, wide coefficients), so what counts is what a
    point proves: the given MIP's optimum must have an equal in the reduced
    one, and the reduced one's must be feasible in the given one."""
    status, value, x = highs(mip)
    if status == OPTIMAL:
        # Nor does a point count that only a tolerance lets through: presolve
        # may round a bound the other way.
        whole = np.where(mip.integrality, np.round(x), x)
        if not mip.is_feasible(x, 1e-6) or not mip.is_feasible(whole, 1e-7):
            return None
    if status not in (OPTIMAL, highspy.HighsModelStatus.kInfeasible):
        return None
    held = npre.NativePresolve(mip, **options)
    if held.status == "not reduced":
        return held
    near = 0.0 if value is None else 1e-4 + 1e-6 * abs(value)
    point, tol = np.zeros(0), 1e-6
    if status == OPTIMAL:
        assert held.status != "infeasible"
        tol += 100 * max(mip.violation(x).values())
    if held.status == "reduced":
        inner, best, point = highs(held.reduced)
        if status == OPTIMAL:
            crushed = held.crush(x, 1e-5)
            if crushed is not None:
                assert value_of(held.reduced, crushed) <= value + near
                assert mip.is_feasible(held.postsolve(crushed), 1e-4)
            # Without an equal of its own there, a point as good must be.
            assert crushed is not None or (inner == OPTIMAL and best <= value + near)
        if inner != OPTIMAL or not held.reduced.is_feasible(point, 1e-6):
            return held
        tol += 100 * max(held.reduced.violation(point).values())
    elif held.status == "infeasible":
        return held
    full = held.postsolve(point)
    if not mip.is_feasible(full, tol) and mip.is_feasible(full, 1e-2):
        # What the point was off by, magnified. The search solves for the
        # continuous columns again (``_BranchAndBound.lift``).
        fixed = jm.MIP(mip.lp, mip.integrality, mip.offset, host=mip, box=(
            np.where(mip.integrality, full, mip.lower), np.where(mip.integrality, full, mip.upper)))
        full = highs(fixed)[2]
        assert full is not None
    assert mip.is_feasible(full, tol), mip.violation(full)
    if held.status == "empty" and value is not None:
        assert value_of(mip, full) <= value + near
    if held.status == "reduced":
        assert value_of(mip, full) <= best + 1e-3 + 1e-6 * abs(best)
    return held


@pytest.mark.parametrize("block", range(4))
def test_random_mips_keep_their_optimum(block):
    reduced = 0
    for seed in range(block, SEEDS, 4):
        held = check(random_mip(seed))
        reduced += held is not None and held.status != "not reduced"
    assert reduced > SEEDS // 16


@pytest.mark.parametrize("block", range(4))
def test_wide_coefficients_keep_the_optimum(block):
    for seed in range(100_000 + block, 100_000 + SEEDS, 4):
        check(random_mip(seed, spread=True))


@pytest.mark.parametrize("rule", npre.ALL_RULES)
def test_each_rule_alone_keeps_the_optimum(rule):
    for seed in range(200_000, 200_000 + SEEDS // 4):
        check(random_mip(seed), rules=(rule,))


def test_presolve_may_stop_anywhere():
    for seed in range(300_000, 300_000 + SEEDS // 8 + 1):
        mip = random_mip(seed)
        for work in range(1, 400, 37):
            check(mip, work=work)


def test_big_m_is_cut_to_what_the_row_needs():
    model = Rows()
    x, z = model.col(-1, 0, 5, integer=False), model.col(1)
    model.row({x: 1, z: -100}, upper=0)
    reduced = npre.NativePresolve(model.mip()).reduced
    assert np.abs(reduced.A.data).max() == pytest.approx(5, rel=1e-6)


def test_an_infeasible_model_is_found():
    model = Rows()
    a, b = model.col(1), model.col(1)
    model.row({a: 2, b: 2}, 1, 1)
    assert npre.NativePresolve(model.mip()).status == "infeasible"


# ---------------------------------------------------------------- in the search
def solve(mip, **options):
    options = {"max_seconds": 60, "verbose": False, "tree": "lean", "root_lp": "lean",
               "gpu_jump": False, "mip_rel_gap": 1e-9, "mip_abs_gap": 1e-7, **options}
    return jm.solve(mip, presolve="native", **options)


def test_solve_with_native_presolve():
    seen = set()
    for seed in (3, 8, 11, 17, 21, 26):
        mip = random_mip(seed)
        status, value, _ = highs(mip)
        if status not in (OPTIMAL, highspy.HighsModelStatus.kInfeasible):
            continue
        result = solve(mip)
        seen.add(result["presolve"])
        if status == OPTIMAL:
            assert result["status"] == "optimal"
            assert result["objective"] == pytest.approx(mip.sign * value, rel=1e-5, abs=1e-4)
            assert mip.is_feasible(result["x"], 1e-6)
            assert result["postsolve_feasible"] is not False
        else:
            assert result["status"] == "infeasible"
        assert result["seconds"] >= result["presolve_seconds"]
    assert "reduced" in seen


def knapsack():
    """Reduces, but not to nothing."""
    model = Rows()
    x = [model.col(-c) for c in (5, 7, 9, 4, 6, 8)]
    fixed = model.col(3, 1, 1)
    model.row({**dict(zip(x, (3, 5, 7, 2, 4, 6))), fixed: 1}, upper=13)
    return model.mip()


def test_a_start_goes_through_presolve():
    mip = knapsack()
    start = np.array([1, 0, 0, 1, 0, 0, 1.0])
    result = solve(mip, mip_start=start)
    assert result["mip_start_accepted"]
    assert result["objective"] == pytest.approx(highs(mip)[1])


def test_a_point_that_fails_on_the_given_model_is_not_the_answer(monkeypatch):
    """A broken postsolve: every point is refused, and the MIP is solved as
    given."""
    mip = knapsack()
    monkeypatch.setattr(npre.NativePresolve, "postsolve", lambda self, x: np.ones(7))
    result = solve(mip)
    assert result["presolve"] == "failed"
    assert result["native_presolve"]["points_refused"]
    assert result["objective"] == pytest.approx(highs(mip)[1])


@pytest.mark.parametrize("worse", [True, False])
def test_a_refused_point_matters_only_if_it_beats_the_answer(monkeypatch, worse):
    """One refusal, recorded as worse or better than the optimum: only the
    better one has the MIP solved again as given."""
    mip = knapsack()
    optimum = highs(mip)[1]
    lift, calls = jm._BranchAndBound.lift, []

    def noted(self, x):
        if not calls:
            calls.append(1)
            reduced = optimum + (1 if worse else -1) - self.original.offset
            self.note_refused(reduced, "M")
        return lift(self, x)

    monkeypatch.setattr(jm._BranchAndBound, "lift", noted)
    result = solve(mip)
    assert calls
    assert result["status"] == "optimal"
    assert result["objective"] == pytest.approx(optimum)
    assert (result["presolve"] == "failed") is not worse
    (refused,) = result["native_presolve"]["refused"]
    assert refused["source"] == "M"
    assert refused["objective"] == pytest.approx(optimum + (1 if worse else -1))


def test_interchangeable_items_become_one():
    model = Rows()
    trucks = [[model.col(c) for c in (3, 5, -4)] for _ in range(6)]
    for truck in trucks:
        model.row({j: 1 for j in truck}, 1, 1)
    model.row({truck[2]: 1 for truck in trucks}, upper=2)
    model.row({**{t[0]: 2 for t in trucks}, **{t[1]: 1 for t in trucks}}, lower=5)
    held = check(model.mip(), rules=("merged_items",))
    assert held.reduced.num_variables == 3


# ---------------------------------------------------------------- probing
def flow_model(seed, tight=False):
    """Demands routed over arcs, each arc's flow an integer column that an
    equation defines and a capacity bounds. ``tight``: one flow's own bound
    says more than its demands do."""
    rng, model = np.random.default_rng(seed), Rows()
    demands = [int(d) for d in rng.integers(150, 900, 5)]
    use = [[model.col(rng.integers(1, 9)) for _ in range(3)] for _ in demands]
    for columns in use:
        model.row({j: 1 for j in columns}, 1, 1)
    for arc in range(3):
        most = sum(demands)
        upper = 1100 if tight and arc == 0 else most
        flow = model.col(rng.integers(0, 2), 0, upper)
        model.row({flow: 1, **{u[arc]: -d for u, d in zip(use, demands)}}, 0, 0)
        sizes = [model.col(c) for c in (20, 35)]
        model.row({flow: 1, sizes[0]: -most // 2, sizes[1]: -most}, upper=0)
    return model.mip()


@pytest.mark.parametrize("tight", [False, True])
def test_integer_flows_go_where_an_equation_defines_them(tight):
    for seed in range(12):
        mip = flow_model(seed, tight)
        held = check(mip, rules=("integer_flows",))
        assert held.stats["reductions"]["integer_flows"] == (2 if tight else 3)
        wide = held.reduced.upper - held.reduced.lower > 1000
        assert wide.sum() == int(tight)
        check(mip)


def test_a_fractional_definition_keeps_its_flow():
    model = Rows()
    flow, a, b = model.col(1, 0, 3000), model.col(1), model.col(1)
    model.row({flow: 2, a: -1001, b: -2000}, 0, 0)
    model.row({a: 1, b: 1}, lower=1)
    held = check(model.mip(), rules=("integer_flows",))
    assert held.status == "not reduced"


def test_probing_takes_out_a_column_that_a_binary_sets():
    """``y = 2 + 3 x``, by two rows for each value, none an equation."""
    model = Rows()
    x, z = model.col(-4), model.col(-3)
    y = model.col(1, 0, 10, False)
    model.row({y: 1, x: -8}, upper=2)  # x = 0: y <= 2
    model.row({y: 1, x: 8}, upper=13)  # x = 1: y <= 5
    model.row({y: 1}, lower=2)
    model.row({y: 1, x: -3}, lower=2)  # x = 1: y >= 5
    model.row({y: 1, z: 2}, upper=6)
    held = check(model.mip(), rules=("probing", "doubleton_equations"))
    assert held.stats["reductions"]["probing_equal_columns"] == 1
    assert y not in held.columns


def test_probing_follows_implications_backwards():
    """``x = 1`` gives ``y = 0`` only by way of a sum of others, so no row
    gives ``y = 1`` that ``x = 0``: probing keeps what ``x`` showed it."""
    model = Rows()
    x, y, a, b = (model.col(c) for c in (-3, -2, 1, 1))
    model.row({x: 2, a: -1, b: -1}, upper=0)  # x: a and b
    model.row({a: 1, b: 1, y: 1}, upper=2)  # not all three
    model.row({x: 1, y: 1}, lower=1)
    held = check(model.mip(), rules=("probing", "doubleton_equations"))
    assert held.stats["reductions"]["probing_equal_columns"] >= 1


# ----------------------------------------------- rows and boxes across presolve
def test_cuts_and_boxes_map_into_the_reduced_mip():
    """A row that holds at every feasible point holds, mapped, at every
    reduced point that postsolves to one; a reduced box's points postsolve
    into the box ``box`` gives."""
    rng = np.random.default_rng(5)
    mapped = boxes = 0
    for seed in range(400):
        mip = random_mip(seed)
        held = npre.NativePresolve(mip)
        if held.reduced is None:
            continue
        status, _, y = highs(held.reduced)
        if status != OPTIMAL:
            continue
        x = held.postsolve(y)
        if not mip.is_feasible(x, 1e-6):
            continue
        # The model's own rows hold everywhere.
        A, n = mip.A.tocsr(), mip.num_variables
        for i in range(A.shape[0]):
            row = A[i]
            for sign, side in ((1, mip.row_upper[i]), (-1, -mip.row_lower[i])):
                if np.isfinite(side) and row.nnz:
                    cut = held.crush_cut(row.indices, sign * row.data, side)
                    if cut is not None:
                        idx, coef, rhs = cut
                        scale = 1 + abs(rhs) + np.abs(coef * y[idx]).sum()
                        assert coef @ y[idx] <= rhs + 1e-5 * scale, seed
                        mapped += 1
        # A box about the point.
        reduced = held.reduced
        whole = rng.random(y.size) < 0.5
        y = np.clip(y, reduced.lower, reduced.upper)  # HiGHS may be just outside
        lower, upper = held.box(
            np.where(whole, reduced.lower, y), np.where(whole, reduced.upper, y)
        )
        slack = 1e-6 * (1 + np.abs(x))
        assert (x >= lower - slack).all() and (x <= upper + slack).all(), seed
        assert (lower >= mip.lower - slack).all() and (upper <= mip.upper + slack).all()
        boxes += 1
    assert mapped > 200 and boxes > 50


def test_a_cut_on_merged_items_weakens_or_goes():
    model = Rows()
    trucks = [[model.col(c) for c in (3, 5, -4)] for _ in range(6)]
    for truck in trucks:
        model.row({j: 1 for j in truck}, 1, 1)
    model.row({**{t[0]: 2 for t in trucks}, **{t[1]: 1 for t in trucks}}, lower=5)
    held = npre.NativePresolve(model.mip(), rules=("merged_items",))
    idx, coef, rhs = held.crush_cut([t[0] for t in trucks], np.ones(6), 4.0)
    assert (idx.size, coef[0], rhs) == (1, 1.0, 4.0)
    # Uneven: the least coefficient on the sum, the rest at the lower bound.
    idx, coef, rhs = held.crush_cut([t[0] for t in trucks], np.arange(1.0, 7), 9.0)
    assert (idx.size, coef[0], rhs) == (1, 1.0, 9.0)


def wide_knapsack(n=30, seed=3):
    """Two knapsacks, with a fixed column and a singleton row to presolve."""
    rng = np.random.default_rng(seed)
    model = Rows()
    x = [model.col(-c) for c in rng.integers(20, 60, n)]
    fixed = model.col(3, 1, 1)
    for _ in range(2):
        w = rng.integers(15, 55, n)
        model.row({**dict(zip(x, w)), fixed: 1}, upper=float(w.sum() // 2))
    model.row({x[0]: 2}, upper=1)
    return model.mip()


def test_the_queues_go_through_presolve():
    mip = wide_knapsack()
    status, best, x = highs(mip)
    assert status == OPTIMAL
    seen = []
    points, cuts = jm.IncumbentQueue(), jm.CutQueue()
    nodes = jm.NodeQueue(size=4, every=0.01)
    points.put(np.round(x))
    A = mip.A.tocsr()
    cuts.put(A[0].indices, A[0].data, upper=mip.row_upper[0])
    result = solve(
        mip, tree="jaddle", root_lp="highs", incumbent_queue=points, cut_queue=cuts,
        node_queue=nodes, incumbent_callback=lambda entry: seen.append(entry["x"]),
    )
    assert result["presolve"] == "reduced"
    assert result["status"] == "optimal"
    assert result["objective"] == pytest.approx(best)
    assert result["cut_queue"]["accepted"] == 1
    assert seen and all(mip.is_feasible(point, 1e-6) for point in seen)
    for node in nodes.nodes():
        assert node["lower"].shape == node["upper"].shape == (mip.num_variables,)
