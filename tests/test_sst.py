"""``jaddle_sst``: the reductions must keep an optimal solution of symmetric
MIPs (checked with HiGHS)."""

import itertools

import highspy
import numpy as np
import pytest
import scipy.sparse as sp

from jaddle import jaddle_mip as jm
from jaddle import jaddle_sst


def cycle_packing(n, rng):
    """Maximum independent set of a circulant graph: rotations and a flip."""
    steps = rng.choice(np.arange(1, n // 2), size=2, replace=False)
    edges = {tuple(sorted((i, (i + int(s)) % n))) for i in range(n) for s in steps}
    return n, sorted(edges)


def hamming_code(bits, distance):
    """cod105's shape: most words with no two closer than ``distance``."""
    words = list(itertools.product((0, 1), repeat=bits))
    return len(words), [
        (i, j)
        for i, j in itertools.combinations(range(len(words)), 2)
        if sum(a != b for a, b in zip(words[i], words[j])) < distance
    ]


def solve(n, A, b, extra=(), upper=None):
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    upper = np.ones(n) if upper is None else upper
    for j in range(n):
        h.addVar(0.0, upper[j])
        h.changeColCost(j, -1.0)
        h.changeColIntegrality(j, highspy.HighsVarType.kInteger)
    A = sp.csr_matrix(A)
    for r in range(A.shape[0]):
        s, e = A.indptr[r], A.indptr[r + 1]
        h.addRow(-highspy.kHighsInf, b[r], e - s, A.indices[s:e], A.data[s:e])
    for leader, follower in extra:
        h.addRow(-highspy.kHighsInf, 0.0, 2, np.array([follower, leader], np.int32),
                 np.array([1.0, -1.0]))
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    return h.getObjectiveValue()


GRAPHS = [cycle_packing(n, np.random.default_rng(n)) for n in (12, 17, 20, 30)]
GRAPHS += [hamming_code(4, 2), hamming_code(5, 3), hamming_code(6, 3)]


@pytest.mark.parametrize("graph", GRAPHS, ids=lambda g: f"n{g[0]}m{len(g[1])}")
@pytest.mark.parametrize("seed", [0, 1])
def test_reductions_keep_an_optimum(graph, seed):
    pytest.importorskip("jaddle._dejavu")
    n, edges = graph
    A = sp.csr_matrix(
        (np.ones(2 * len(edges)),
         (np.repeat(np.arange(len(edges)), 2), np.array(edges).reshape(-1))),
        shape=(len(edges), n),
    )
    b = np.ones(len(edges))

    class MIP:
        pass

    mip = MIP()
    mip.num_variables, mip.A, mip.b, mip.n_eq = n, A, b, 0
    mip.integrality, mip.c = np.ones(n, bool), -np.ones(n)
    # The graph's symmetries, from the model as jaddle_mip reads it.
    model = highspy.HighsLp()
    model.num_col_, model.num_row_ = n, len(edges)
    model.col_cost_, model.col_lower_, model.col_upper_ = mip.c, np.zeros(n), np.ones(n)
    model.row_lower_, model.row_upper_ = np.full(len(edges), -highspy.kHighsInf), b
    model.integrality_ = [highspy.HighsVarType.kInteger] * n
    csc = A.tocsc()
    model.a_matrix_.start_ = csc.indptr
    model.a_matrix_.index_ = csc.indices
    model.a_matrix_.value_ = csc.data
    generators = jm.symmetry_generators(jm.from_highs(model))
    assert generators
    pairs, upper, leaders = jaddle_sst.sst_reductions(
        mip, generators, np.zeros(n), np.ones(n), seed=seed
    )
    assert leaders and (pairs or (upper < 1).any())
    assert solve(n, A, b, pairs, upper) == pytest.approx(solve(n, A, b))


def test_solve_uses_the_chain_where_it_fixes_enough(monkeypatch):
    pytest.importorskip("jaddle._dejavu")
    n, edges = hamming_code(6, 3)
    A = sp.csr_matrix(
        (np.ones(2 * len(edges)),
         (np.repeat(np.arange(len(edges)), 2), np.array(edges).reshape(-1))),
        shape=(len(edges), n),
    )
    model = highspy.HighsLp()
    model.num_col_, model.num_row_ = n, len(edges)
    model.col_cost_, model.col_lower_, model.col_upper_ = -np.ones(n), np.zeros(n), np.ones(n)
    model.row_lower_ = np.full(len(edges), -highspy.kHighsInf)
    model.row_upper_ = np.ones(len(edges))
    model.integrality_ = [highspy.HighsVarType.kInteger] * n
    csc = A.tocsc()
    model.a_matrix_.start_, model.a_matrix_.index_ = csc.indptr, csc.indices
    model.a_matrix_.value_ = csc.data
    monkeypatch.setattr(jm, "_SST_MIN_COLUMNS", 1)
    result = jm.solve(jm.from_highs(model), max_seconds=60, device="cpu")
    assert result["symmetry"]["sst_leaders"] > 0 and result["symmetry"]["fixed"] > 0
    assert result["status"] == "optimal"
    assert result["objective"] == pytest.approx(solve(n, A, np.ones(len(edges))))
