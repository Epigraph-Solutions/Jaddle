"""``root_lp="lean"`` and ``cut_round_lp="lean"``: the native simplex at the
root gives the optima HiGHS does."""

import pytest

from jaddle import jaddle_mip as jm
from test_mip import assert_solved, reference
from test_simplex import facility_location, generalised_assignment

pytest.importorskip("jaddle._native")


@pytest.mark.parametrize("make", [generalised_assignment, facility_location])
@pytest.mark.parametrize(
    "root, rounds", [("lean", "lean"), ("lean", "jaddle"), ("jaddle", "lean")]
)
def test_lean_root_keeps_the_optimum(make, root, rounds):
    mip = make()
    result = jm.solve(mip, root_lp=root, cut_round_lp=rounds, max_seconds=60)
    assert_solved(result, mip, reference(mip))
    assert result["root_lp"]["solver"] == root
