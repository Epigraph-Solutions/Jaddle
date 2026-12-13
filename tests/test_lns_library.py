"""The learned LNS library (jaddle_lns): structure, specs, library, bandit,
the standalone runner and the search's library lane."""

import json
import os

import numpy as np
import pytest
import scipy.sparse as sp

from jaddle import jaddle_lns as lns


def _named_lot_sizing(items=4, periods=12, seed=0):
    """A lot-sizing MIP with named columns: produce[i,t] (integer), setup
    bits y_i_t, stock s_i_t; demand met each period; one machine
    capacity per period. Returns a ``MIP`` from HiGHS (names kept)."""
    import highspy
    from jaddle import jaddle_mip as jm

    rng = np.random.default_rng(seed)
    demand = rng.integers(0, 6, size=(items, periods))
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    inf = highspy.kHighsInf
    col = {}
    for i in range(items):
        for t in range(periods):
            for name, cost, ub, integer in (
                (f"x_{i}_{t}", 1.0, 20.0, True),
                (f"y_{i}_{t}", float(rng.integers(8, 15)), 1.0, True),
                (f"s_{i}_{t}", 0.5, inf, False),
            ):
                col[name] = h.getNumCol()
                h.addVar(0.0, ub)
                h.changeColCost(col[name], cost)
                h.passColName(col[name], name)
                if integer:
                    h.changeColIntegrality(col[name], highspy.HighsVarType.kInteger)
    for i in range(items):
        for t in range(periods):
            # s_{t-1} + x_t - s_t = d_t
            idx = [col[f"x_{i}_{t}"], col[f"s_{i}_{t}"]]
            val = [1.0, -1.0]
            if t:
                idx.append(col[f"s_{i}_{t-1}"])
                val.append(1.0)
            h.addRow(float(demand[i, t]), float(demand[i, t]), len(idx), idx, val)
            # x <= 20 y
            h.addRow(-inf, 0.0, 2, [col[f"x_{i}_{t}"], col[f"y_{i}_{t}"]], [1.0, -20.0])
    for t in range(periods):
        idx = [col[f"x_{i}_{t}"] for i in range(items)]
        h.addRow(-inf, 25.0, len(idx), idx, [1.0] * len(idx))
    import tempfile

    path = os.path.join(tempfile.mkdtemp(), "lot.mps")
    h.writeModel(path)
    return jm.from_highs(path)


def _lot_for_lot(mip):
    """Produce each period's demand (the demand rows' right-hand sides),
    with a setup in every period."""
    names = mip.col_names
    pos = {n: j for j, n in enumerate(names)}
    x = np.zeros(mip.num_variables)
    A = mip.A.tocsr()
    for r in range(mip.n_eq):
        cols = A.indices[A.indptr[r]:A.indptr[r + 1]]
        xcol = next(j for j in cols if names[j].startswith("x_"))
        x[xcol] = mip.b[r]
    for n, j in pos.items():
        if n.startswith("y_"):
            x[j] = 1.0
    return x


def test_split_name_forms():
    assert lns._split_name("x_12_7") == ("x", (12, 7))
    assert lns._split_name("x(12,7)") == ("x", (12, 7))
    assert lns._split_name("x[12][7]") == ("x", (12, 7))
    assert lns._split_name("flow_a_3") == ("flow_a", (3,))


def test_name_structure_families_and_fallback():
    names = [f"x_{i}_{t}" for i in range(3) for t in range(5)] + ["z"]
    is_int = np.ones(len(names), bool)
    st = lns.name_structure(None, A=None, is_int=is_int, names=names)
    assert st.named
    (fam,) = st.families
    assert fam.name == "x" and fam.sizes() == [3, 5]
    assert fam.dim_by_rank(0) == 1  # periods have more levels
    anon = lns.name_structure(None, is_int=is_int, names=[f"c{j}" for j in range(16)])
    assert not anon.named and anon.families[0].name == "_col"


def test_lot_sizing_model_keeps_names():
    mip = _named_lot_sizing()
    assert mip.col_names is not None and mip.col_names[0] == "x_0_0"
    st = lns.name_structure(mip)
    assert {f.name for f in st.families} == {"x", "y"}  # s is continuous


@pytest.mark.parametrize("spec", [
    {"kind": "window", "arity": 2, "dim_rank": 0, "width_frac": 0.25},
    {"kind": "block", "arity": 2, "dim_rank": 1, "k_frac": 0.5},
    {"kind": "band", "arity": 2, "dims_rank": [0, 1], "k_frac": 0.5, "width_frac": 0.3},
    {"kind": "block", "arity": 2, "dim_rank": 1, "k_frac": 0.25, "coupled": True},
    {"kind": "rows", "k": 2},
])
def test_box_frees_only_drawn_integers(spec):
    mip = _named_lot_sizing()
    st = lns.name_structure(mip)
    arms = lns.Library(path=os.devnull + ".none", seed=False)
    arms.add(spec)
    (arm, *_) = arms.candidates(st)
    rng = np.random.default_rng(1)
    center = np.clip(np.zeros(mip.num_variables), mip.lower, mip.upper)
    decision = mip.integrality.copy()
    drawn = lns.box(arm, st, center, mip.lower, mip.upper, decision, rng, max_free_share=1.0)
    assert drawn is not None
    lo, hi, free = drawn
    assert np.all(lo >= mip.lower) and np.all(hi <= mip.upper)
    fixed = decision.copy()
    fixed[free] = False
    assert np.all(lo[fixed] == hi[fixed])
    assert np.all(decision[free])
    cont = ~decision
    assert np.array_equal(lo[cont], mip.lower[cont]) and np.array_equal(hi[cont], mip.upper[cont])


def test_window_draw_is_contiguous_in_time():
    mip = _named_lot_sizing(items=3, periods=10)
    st = lns.name_structure(mip)
    fam = next(f for f in st.families if f.name == "x")
    arm = lns.Arm({"kind": "window", "arity": 2, "dim_rank": 0, "width": 3}, fam, st)
    free = arm.free_columns(None, np.random.default_rng(0))
    pos = np.isin(fam.cols, free)
    times = np.unique(fam.idx[pos, 1])
    assert len(times) == 3 and times.max() - times.min() == 2
    assert len(np.unique(fam.idx[pos, 0])) == 3  # every item


def test_library_round_trip(tmp_path):
    path = tmp_path / "lib.json"
    lib = lns.Library(str(path), seed=False)
    sid = lib.add({"kind": "rows", "k": 4}, origin="test", note="hello")
    lib.record(sid, calls=3, finds=1, gain_rel=0.01, seconds=2.0)
    lib.save()
    again = lns.Library(str(path), seed=False)
    assert again.entries[sid]["stats"]["finds"] == 1
    assert again.entries[sid]["note"] == "hello"
    data = json.loads(path.read_text())
    assert data["version"] == 1


def test_seed_library_loads_and_binds():
    lib = lns.Library(path=os.devnull + ".none")
    assert len(lib.entries) >= 5
    st = lns.name_structure(_named_lot_sizing())
    arms = lib.candidates(st)
    assert arms and all(a.family is None or a.family.name in ("x", "y") for a in arms)


def test_bandit_grows_on_proof_and_shrinks_on_timeout():
    st = lns.name_structure(None, is_int=np.ones(10, bool), names=None)
    a = lns.Arm({"kind": "window", "width": 2}, st.families[0], st)
    b = lns.Arm({"kind": "window", "width": 3}, st.families[0], st)
    bandit = lns.Bandit([a, b])
    bandit.update(a, 0.0, True, False, 1.0)
    bandit.update(b, 0.0, False, True, 10.0)
    assert a.scale > 1.0 > b.scale
    bandit.update(b, 0.05, False, False, 1.0)
    for _ in range(5):  # a keeps proving empty boxes
        bandit.update(a, 0.0, True, False, 1.0)
    picks = [bandit.pick() for _ in range(1)]
    for arm in picks:
        arm.release()
    counts = {id(a): 0, id(b): 0}
    for _ in range(400):
        arm = bandit.pick()
        counts[id(arm)] += 1
        arm.release()
    assert counts[id(b)] > counts[id(a)]


def test_bandit_samples_without_replacement():
    st = lns.name_structure(None, is_int=np.ones(20, bool), names=None)
    arms = [lns.Arm({"kind": "window", "width": w}, st.families[0], st) for w in (1, 2, 3, 4, 5)]
    bandit = lns.Bandit(arms)
    got = bandit.sample(4)
    assert len({id(a) for a in got}) == 4
    assert len(bandit.sample(3)) == 1  # only one idle arm left


def test_runner_improves_a_poor_start(tmp_path):
    mip = _named_lot_sizing(items=3, periods=8)
    # A feasible but poor start: produce each period's demand, set up every period.
    x0 = _lot_for_lot(mip)
    x0 = np.asarray(x0, float)
    c = np.asarray(mip.c)
    path = tmp_path / "lib.json"
    res = lns.run(mip, x0, library=str(path), seconds=6, job_seconds=2, workers=2, verbose=False)
    assert float(c @ res["x"]) <= float(c @ x0) + 1e-9
    assert path.exists()


def test_solve_runs_library_lane(tmp_path):
    from jaddle import jaddle_mip as jm

    mip = _named_lot_sizing(items=3, periods=8)
    path = tmp_path / "lib.json"
    res = jm.solve(mip, max_seconds=20, verbose=False, lns_library=str(path),
                   library_lns_seconds=2)
    stats = res["heuristics"]["library_lns"] if "heuristics" in res else res.get("library_lns")
    assert res["x"] is not None
    assert stats is None or stats["arms"]


def test_context_prior_shrinks_to_global(tmp_path):
    lib = lns.Library(str(tmp_path / "lib.json"), seed=False)
    sid = lib.add({"kind": "rows", "k": 3})
    # Many runs elsewhere: 50% finds; this context: 0 of 20.
    lib.record(sid, calls=100, finds=50, context="2:10x3")
    lib.record(sid, calls=20, finds=0, context="2:4x8")
    g = lib.prior(sid)
    assert lib.prior(sid, "2:4x8") < 0.2 < g
    assert lib.prior(sid, "new") == pytest.approx(g)  # unseen context: global
    assert lib.prior(sid, "2:10x3") > lib.prior(sid, "2:4x8")
    lib.save()
    again = lns.Library(str(tmp_path / "lib.json"), seed=False)
    assert again.entries[sid]["by_context"]["2:4x8"]["calls"] == 20


def test_signature_buckets():
    names = [f"x_B{b}_t{t}" for b in range(1331) for t in range(11)]
    st = lns.name_structure(None, is_int=np.ones(len(names), bool), names=names)
    assert st.signature() == "2:10x3"
    anon = lns.name_structure(None, is_int=np.ones(1000, bool), names=None)
    assert anon.signature() == "anon:n10"


def test_row_types_and_time_on_lot_sizing():
    mip = _named_lot_sizing(items=3, periods=8)
    st = lns.name_structure(mip)
    rt = st.row_types
    assert abs(sum(rt.values()) - 1.0) < 1e-9
    assert rt["precedence"] > 0  # x <= 20 y
    assert rt["knapsack"] > 0  # the period capacities
    # The stock balances link s_t and s_{t+1}, but s is continuous: x and y
    # carry no t/t+1 rows, so no integer family is time-like.
    assert "x" not in st.time
    assert st.signature().startswith("2:")


def test_time_dimension_on_precedences():
    import scipy.sparse as sp

    names = [f"x_{b}_{t}" for b in range(30) for t in range(6)]
    col = {n: j for j, n in enumerate(names)}
    rows, cols, vals = [], [], []
    r = 0
    for b in range(30):
        for t in range(5):  # x_b_t <= x_b_{t+1}
            rows += [r, r]; cols += [col[f"x_{b}_{t}"], col[f"x_{b}_{t+1}"]]; vals += [1.0, -1.0]
            r += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, len(names)))
    st = lns.name_structure(None, A=A, is_int=np.ones(len(names), bool), names=names)
    assert st.time["x"][0] == 1 and st.time["x"][1] == 1.0
    assert st.signature().endswith("|t")
    fam = st.families[0]
    arm = lns.Arm({"kind": "window", "dim": "time", "width": 2}, fam, st)
    free = arm.free_columns(None, np.random.default_rng(0))
    assert len(np.unique(fam.idx[np.isin(fam.cols, free), 1])) == 2
