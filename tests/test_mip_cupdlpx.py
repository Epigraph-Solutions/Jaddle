"""``tree="cupdlpx"``: Jaddle's tree with its node LPs solved by cuPDLPx."""

import types

import numpy as np
import pytest
import scipy.sparse as sp

cupdlpx = pytest.importorskip("cupdlpx")

import jaddle.jaddle_mip as jm
from test_mip import (
    LEAN_ONLY,
    assert_solved,
    facility_location,
    general_integer,
    knapsack,
    reference,
    solve,
)

# The tree has to find and prove the optimum itself (``LEAN_ONLY``'s root
# heuristics off, no cuts), with its node LPs on cuPDLPx.
CUPDLPX_TREE = {**LEAN_ONLY, "tree": "cupdlpx", "batch_size": 1, "cuts": False}


def test_dual_sign_matches_jaddle():
    # min -x s.t. x + y = 2, x <= 1: Jaddle's dual of the binding row is +1
    # (L = c'x + y'(Ax - b), inequality duals >= 0).
    rows = types.SimpleNamespace(
        c=np.array([-1.0, 0.0]),
        A=sp.csr_matrix([[1.0, 1.0], [1.0, 0.0]]),
        b=np.array([2.0, 1.0]),
        n_eq=1,
        lower=np.zeros(2),
        upper=np.full(2, 5.0),
    )
    status, x, _, y_ineq, _ = jm._CupdlpxNodeLP().solve(
        rows, 0, rows.lower, rows.upper, None, 10.0, 1e-6
    )
    assert status == "optimal"
    assert x[0] == pytest.approx(1.0, abs=1e-3)
    assert y_ineq[0] == pytest.approx(1.0, abs=1e-3)


def test_infeasible_node_bound_passes_cutoff():
    # x + y = 2 over x <= 0.5, y <= 1: the scaled Farkas ray's Lagrangian
    # bound is far above any objective.
    rows = types.SimpleNamespace(
        c=np.array([1.0, 1.0]),
        A=sp.csr_matrix([[1.0, 1.0]]),
        b=np.array([2.0]),
        n_eq=1,
        lower=np.zeros(2),
        upper=np.array([0.5, 1.0]),
    )
    status, _, y_eq, _, _ = jm._CupdlpxNodeLP().solve(
        rows, 0, rows.lower, rows.upper, None, 10.0, 1e-6
    )
    assert status == "infeasible"
    # min over the box of c'x + y(x + y - 2).
    reduced = rows.c + y_eq[0]
    bound = np.sum(np.minimum(reduced * rows.lower, reduced * rows.upper)) - 2 * y_eq[0]
    assert bound > 1e6


@pytest.mark.parametrize("make", [knapsack, general_integer, facility_location])
def test_cupdlpx_tree_solves(make):
    mip = make()
    result = solve(mip, **CUPDLPX_TREE)
    assert_solved(result, mip, reference(mip), rigorous=False)
    stats = result["cupdlpx_nodes"]
    if result["nodes"] > 1:
        assert stats["solves"] > 0


def test_cupdlpx_tree_needs_serial_nodes():
    with pytest.raises(ValueError, match="batch_size=1"):
        solve(knapsack(), tree="cupdlpx", batch_size=4)
