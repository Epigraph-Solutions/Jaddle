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
