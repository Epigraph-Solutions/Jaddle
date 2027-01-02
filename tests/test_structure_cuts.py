"""``jaddle_structure_cuts``: every cut must hold at every feasible point
(checked by maximising its left side over the MIP with HiGHS)."""

import highspy
import numpy as np
import pytest
import scipy.sparse as sp

from jaddle import jaddle_mip as jm
from jaddle import jaddle_structure_cuts as sc

INF = highspy.kHighsInf


class Model:
    def __init__(self):
        self.c, self.lower, self.upper, self.integer, self.rows = [], [], [], [], []

    def var(self, cost=0.0, upper=INF, integer=False):
        self.c.append(cost)
        self.lower.append(0.0)
        self.upper.append(upper)
        self.integer.append(integer)
        return len(self.c) - 1

    def row(self, terms, lower=-INF, upper=INF):
        self.rows.append((terms, lower, upper))

    def highs(self, cost, integer=True, maximise=False):
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("mip_rel_gap", 0.0)
        for j in range(len(self.c)):
            h.addVar(self.lower[j], self.upper[j])
            h.changeColCost(j, float(cost[j]))
            if integer and self.integer[j]:
                h.changeColIntegrality(j, highspy.HighsVarType.kInteger)
        for terms, lo, up in self.rows:
            h.addRow(lo, up, len(terms), np.array(list(terms), np.int32),
                     np.array(list(terms.values()), float))
        if maximise:
            h.changeObjectiveSense(highspy.ObjSense.kMaximize)
        h.run()
        return h

    def mip(self):
        """The rows as ``a · x <= b``, equations first."""
        eq, le = [], []
        for terms, lo, up in self.rows:
            if lo == up:
                eq.append((terms, up))
                continue
            if up < INF:
                le.append((terms, up))
            if lo > -INF:
                le.append(({j: -v for j, v in terms.items()}, -lo))
        rows = eq + le
        A = sp.lil_matrix((len(rows), len(self.c)))
        for r, (terms, _) in enumerate(rows):
            for j, v in terms.items():
                A[r, j] = v

        class M:
            pass

        m = M()
        m.A, m.b, m.n_eq = A.tocsr(), np.array([b for _, b in rows], float), len(eq)
        m.integrality = np.array(self.integer)
        return m


def fixed_charge(seed, nodes=7, equations=False):
    """Single-commodity fixed-charge network design."""
    rng = np.random.default_rng(seed)
    model = Model()
    demand = np.zeros(nodes)
    demand[2:] = rng.integers(1, 9, nodes - 2)
    supply = demand.sum()
    demand[0], demand[1] = -np.ceil(0.7 * supply), -np.ceil(0.5 * supply)
    if equations:
        demand[1] = -(supply + demand[0])
    arcs = [(i, j) for i in range(nodes) for j in range(2, nodes)
            if i != j and rng.random() < 0.6]
    arcs += [(0, j) for j in range(2, nodes) if (0, j) not in arcs]
    flow = {}
    for a in arcs:
        flow[a] = model.var(cost=rng.integers(1, 4))
        y = model.var(cost=rng.integers(10, 40), upper=1, integer=True)
        model.row({flow[a]: 1.0, y: -float(rng.integers(15, 40))}, upper=0.0)
    for v in range(nodes):
        terms = {flow[a]: 1.0 if a[1] == v else -1.0 for a in arcs if v in a}
        model.row(terms, lower=demand[v], upper=demand[v] if equations else INF)
    return model


def production(seed, items=6, machines=3):
    """pg5_34's shape: the continuous columns of a minimum-batch and a
    capacity row cancel."""
    rng = np.random.default_rng(seed)
    model = Model()
    x = [[model.var(cost=-float(rng.integers(1, 9))) for _ in range(machines)]
         for _ in range(items)]
    z = [model.var(cost=float(rng.integers(20, 90)), upper=1, integer=True)
         for _ in range(items)]
    for i in range(items):
        low = float(rng.integers(10, 30))
        row = {x[i][k]: 1.0 for k in range(machines)}
        model.row({**row, z[i]: -low}, lower=0.0)
        model.row({**row, z[i]: -low - 10}, upper=0.0)
    for k in range(machines):
        model.row({x[i][k]: 1.0 for i in range(items)}, upper=float(rng.integers(15, 35)))
    return model


def capacitated_network(seed, nodes=5, commodities=3, mixed=False):
    """Multi-commodity flow with capacity modules."""
    rng = np.random.default_rng(seed)
    model = Model()
    arcs = [(i, j) for i in range(nodes) for j in range(nodes) if i != j]
    flow = {(a, k): model.var(cost=1.0) for a in arcs for k in range(commodities)}
    for a in arcs:
        y = model.var(cost=rng.integers(20, 60), upper=8, integer=True)
        model.row({**{flow[a, k]: 1.0 for k in range(commodities)}, y: -10.0}, upper=0.0)
    for k in range(commodities):
        source, sink = rng.choice(nodes, 2, replace=False)
        amount = float(rng.integers(3, 25))
        for v in range(nodes):
            terms = {flow[a, k]: 1.0 if a[0] == v else -1.0 for a in arcs if v in a}
            b = amount if v == source else -amount if v == sink else 0.0
            if mixed and v % 2:
                # An inequality that reads the other way round.
                model.row(terms, lower=b)
            else:
                model.row(terms, lower=b, upper=b)
    return model


def separate_rounds(model, rounds=6):
    """Cutting-plane rounds; the cuts and the LP bound before and after."""
    mip = model.mip()
    separators = sc.separators(
        mip, np.array(model.lower), np.array(model.upper), mip.integrality,
        jm.variable_bounds(mip) or None,
    )
    cuts, bounds = [], []
    lp_model = Model()
    lp_model.__dict__.update({k: list(v) for k, v in model.__dict__.items()})
    for _ in range(rounds):
        h = lp_model.highs(model.c, integer=False)
        bounds.append(h.getObjectiveValue())
        x = np.array(h.getSolution().col_value)
        found = [cut for s in separators for cut in s(x)]
        if not found:
            break
        for _, idx, coef, rhs in found:
            lp_model.row(dict(zip(idx.tolist(), coef.tolist())), upper=rhs)
        cuts += found
    return cuts, bounds


@pytest.mark.parametrize(
    "make, family",
    [
        (fixed_charge, "dicut"),
        (lambda s: fixed_charge(s, equations=True), "dicut"),
        (production, "cancelagg"),
        (capacitated_network, "netcut"),
        (lambda s: capacitated_network(s, mixed=True), "netcut"),
    ],
    ids=["dicut", "dicut-equations", "cancelling", "cut-sets", "cut-sets-mixed"],
)
def test_structure_cuts_are_valid_and_raise_the_bound(make, family):
    families, gains = set(), []
    for seed in range(8):
        model = make(seed)
        optimum = model.highs(model.c)
        if optimum.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            continue
        cuts, bounds = separate_rounds(model)
        for name, idx, coef, rhs in cuts:
            families.add(name)
            cost = np.zeros(len(model.c))
            cost[idx] = coef
            h = model.highs(cost, maximise=True)
            assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal, name
            assert h.getObjectiveValue() <= rhs + 1e-6 * (1 + abs(rhs)), (seed, name)
        assert bounds[-1] <= optimum.getObjectiveValue() + 1e-5
        gains.append(bounds[-1] - bounds[0])
    assert family in families
    assert max(gains) > 1e-3


def loaded(model):
    """``model`` as a ``jm.MIP``."""
    return jm.from_highs(model.highs(model.c))


def solve_fixed_charge(mip, **options):
    return jm.solve(
        mip, dicut_cuts=True, tree="lean", root_lp="lean", cut_round_lp="lean",
        gpu_jump=False, verbose=False, max_seconds=60, **options,
    )


def dicut_loop(mip, seconds=20.0):
    lower, upper = np.asarray(mip.lower, float), np.asarray(mip.upper, float)
    is_int = np.asarray(mip.integrality, bool)
    return sc.dicut_rows(
        mip, lower, upper, is_int,
        lambda: jm._NativeCutLP(mip, is_int, lower, upper), seconds,
    )


@pytest.mark.parametrize("equations", [False, True])
def test_native_dicuts_are_valid_with_grown_sets(equations):
    if sc._native_dicut() is None:
        pytest.skip("no native module")
    count = 0
    for seed in range(6):
        model = fixed_charge(seed, equations=equations)
        mip = model.mip()
        separator = sc.separators(
            mip, np.array(model.lower), np.array(model.upper), mip.integrality,
            None, False, True, False,
        )[0]
        separator.grow = 6
        rng = np.random.default_rng(seed)
        relaxed = model.highs(model.c, integer=False)
        points = [np.array(relaxed.getSolution().col_value)]
        points += [points[0] * rng.uniform(0, 1.2, points[0].size) for _ in range(2)]
        for x in points:
            for idx, coef, rhs in separator.separate(x):
                assert coef @ x[idx] > rhs
                assert np.unique(idx).size == idx.size
                cost = np.zeros(len(model.c))
                cost[idx] = coef
                h = model.highs(cost, maximise=True)
                assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
                assert h.getObjectiveValue() <= rhs + 1e-6 * (1 + abs(rhs))
                count += 1
    assert count > 20


def test_native_and_python_dicuts_agree_on_what_is_violated(monkeypatch):
    if sc._native_dicut() is None:
        pytest.skip("no native module")
    for seed in range(6):
        model = fixed_charge(seed)
        _, native = separate_rounds(model, rounds=20)
        with monkeypatch.context() as patch:
            patch.setattr(sc, "_native_dicut", lambda: None)
            _, python = separate_rounds(model, rounds=20)
        assert native[-1] == pytest.approx(python[-1], rel=0.02)


def test_an_unused_arc_enters_a_dicut_by_its_binary():
    """Two arcs into one sink, all of the flow on the first: the second's
    flow in the cut would let the LP move there without opening it."""
    model = Model()
    x = [model.var(upper=10) for _ in range(2)]
    y = [model.var(cost=1, upper=1, integer=True) for _ in range(2)]
    model.row({x[0]: 1, x[1]: 1}, lower=4)
    for a, b in zip(x, y):
        model.row({a: 1, b: -10}, upper=0)
    mip = model.mip()
    point = np.zeros(4)
    point[x[0]], point[y[0]] = 4, 0.4
    separator = sc.separators(
        mip, np.array(model.lower), np.array(model.upper), mip.integrality,
        None, False, True, False,
    )[0]
    for separate in (separator.separate, separator.separate_python):
        assert any(set(idx.tolist()) == set(y) for idx, _, _ in separate(point))


def test_dicut_rows_raise_the_bound_and_keep_the_optimum():
    gained = 0
    for seed in range(6):
        model = fixed_charge(seed)
        mip = loaded(model)
        optimum = model.highs(model.c)
        found = dicut_loop(mip)
        if found is None:
            continue
        A, b, stats = found
        assert A.shape == (stats["rows"], mip.num_variables)
        assert stats["bound"] > stats["bound_before"]
        assert stats["bound"] <= optimum.getObjectiveValue() + 1e-5
        x = np.array(optimum.getSolution().col_value)
        assert (A @ x <= b + 1e-6).all()
        # The rows kept give the last round's bound.
        joined = mip.with_rows(A, b)
        lp = jm._NativeCutLP(
            joined, np.asarray(mip.integrality, bool),
            np.asarray(mip.lower, float), np.asarray(mip.upper, float),
        )
        assert lp.solve(20)[3] == pytest.approx(stats["bound"], rel=1e-6)
        gained += 1
    assert gained >= 3


def test_dicut_rows_leave_other_models_alone():
    model = Model()
    y = [model.var(cost=-1, upper=1, integer=True) for _ in range(3)]
    model.row({v: 2 for v in y}, upper=3)
    assert dicut_loop(loaded(model)) is None


def test_solve_with_dicut_rows_finds_the_optimum():
    used = 0
    for seed in range(3):
        model = fixed_charge(seed)
        result = solve_fixed_charge(loaded(model))
        assert result["status"] == "optimal"
        optimum = model.highs(model.c).getObjectiveValue()
        assert result["objective"] == pytest.approx(optimum, rel=1e-3, abs=1e-3)
        assert result["bound"] <= optimum + 1e-5 * (1 + abs(optimum))
        used += result["dicut_rows"] is not None
    assert used


class RowList:
    """The rows ``_orient`` reads, as ``(columns, ±1)``."""

    def __init__(self, rows):
        self.rows = rows

    def row(self, r):
        return self.rows[r]


def orient_by_full_passes(rows, flow):
    """The rows ``_orient`` keeps, by the plain rule: while a column is in more
    than two rows, each such column drops the longest of its rows."""
    flow = dict(flow)
    while True:
        at = {}
        for r in flow:
            for j in rows.row(r)[0].tolist():
                at.setdefault(j, []).append(r)
        drop = {
            max(rs, key=lambda r: rows.row(r)[0].size) for rs in at.values() if len(rs) > 2
        }
        if not drop:
            return flow
        for r in drop:
            del flow[r]


def test_flow_rows_are_dropped_as_by_full_passes():
    rng = np.random.default_rng(2)
    for _ in range(100):
        m, n = rng.integers(3, 40, 2)
        rows = []
        for _ in range(m):
            idx = np.sort(rng.choice(n, rng.integers(1, min(n, 6) + 1), replace=False))
            rows.append((idx, rng.choice([-1.0, 1.0], idx.size)))
        rows = RowList(rows)
        kept = orient_by_full_passes(rows, dict.fromkeys(range(m), 1.0))
        components, ends = sc._orient(rows, dict.fromkeys(range(m), 1.0))
        assert {r for at in ends.values() for r, _ in at} == set(kept)
        assert all(len(at) <= 2 for at in ends.values())
        for sign in components:
            for at in ends.values():
                if len(at) == 2 and at[0][0] in sign:
                    (r, s), (q, t) = at
                    assert sign[r] * s == -sign[q] * t


def unsplittable(seed, nodes=5, demands=5):
    """Demands each on one path, the flow of an edge an integer column of a
    wide range under one capacity module of three (as rococoC10-001000)."""
    rng = np.random.default_rng(seed)
    model = Model()
    size = rng.integers(200, 9000, demands)
    ends = [rng.choice(nodes, 2, replace=False) for _ in range(demands)]
    balance = [[{} for _ in range(nodes)] for _ in range(demands)]
    for u in range(nodes):
        for v in range(u + 1, nodes):
            flow = model.var(upper=30000.0, integer=True)
            load, room, one = {flow: -1.0}, {flow: 1.0}, {}
            for capacity in (4000.0, 11000.0, 30000.0):
                cost = float(np.round(rng.uniform(0.5, 1.5) * capacity**0.7))
                module = model.var(cost, 1.0, True)
                room[module], one[module] = -capacity, 1.0
            for k in range(demands):
                for a, b in ((u, v), (v, u)):
                    arc = model.var(0.0, 1.0, True)
                    load[arc] = float(size[k])
                    balance[k][a][arc], balance[k][b][arc] = 1.0, -1.0
            model.row(load, 0.0, 0.0)
            model.row(room, upper=0.0)
            model.row(one, upper=1.0)
    for k, (start, end) in enumerate(ends):
        for v in range(nodes):
            net = float(v == start) - float(v == end)
            model.row(balance[k][v], net, net)
    return model


def test_wide_integer_flows_are_separated_as_continuous(monkeypatch):
    """The cuts hold, both searches end at HiGHS's optimum, and the root's
    bound is better than with the flows counted as integers."""
    gains = []
    for seed in range(4):
        model = unsplittable(seed)
        optimum = model.highs(model.c).getObjectiveValue()
        mip = loaded(model)
        bounds = []
        for wide in (1000.0, np.inf):
            monkeypatch.setattr(jm, "_WIDE_INTEGER", wide)
            result = jm.solve(
                mip, tree="lean", root_lp="lean", cut_round_lp="lean", presolve=False,
                gpu_jump=False, verbose=False, max_seconds=60,
            )
            assert result["status"] == "optimal"
            assert result["objective"] == pytest.approx(optimum)
            rounds = result["exact_cut_rounds"] or {}  # none: closed before them
            bounds.append(rounds.get("lp_bound") or optimum)
        gains.append(bounds[0] - bounds[1])
        native = jm.solve(mip, engine="native", lean_threads=2, max_seconds=60)
        assert native["status"] == "optimal"
        assert native["objective"] == pytest.approx(optimum)
    assert np.mean(gains) > 0


def test_an_integer_without_a_bound_stays_one():
    model = Model()
    for upper in (1.0, 1000.0, 1001.0, INF):
        model.var(1.0, upper, True)
    model.row({0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}, lower=1.0)
    search = jm._BranchAndBound.__new__(jm._BranchAndBound)
    search.cut_int = np.ones(4, bool)
    counted = search.counted_integers(np.zeros(4), np.array([1.0, 1000.0, 1001.0, np.inf]))
    assert counted.tolist() == [True, True, False, True]
