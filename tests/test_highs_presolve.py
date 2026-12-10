"""jaddle.highs_presolve: export a HiGHS-presolved model, postsolve its points."""

import highspy
import numpy as np
import pytest

from jaddle import highs_presolve
import jaddle.jaddle_mip as jm


def _write_model(path, offset=7.0, seed=2):
    """The test suite's facility location MIP (``test_mip.facility_location``),
    with an objective constant, written as a file HiGHS reads."""
    from test_mip import facility_location

    lp = jm.to_highs(facility_location(seed=seed))
    lp.offset_ = offset
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.passModel(lp)
    h.writeModel(str(path))


def test_export_and_postsolve_round_trip(tmp_path):
    model, reduced = tmp_path / "model.mps", tmp_path / "reduced.mps"
    _write_model(model)
    meta = highs_presolve.export(str(model), str(reduced))
    assert meta["status"] in ("kReduced", "kNotReduced")
    original = jm.from_highs(str(model))
    small = jm.from_highs(str(reduced))
    # The objective constant survives the file (the PaPILO MPS files had its
    # sign flipped).
    assert meta["offset"] == pytest.approx(small.offset)
    result = jm.solve(str(reduced), verbose=False)
    post = highs_presolve.postsolve(str(reduced), result["x"])
    assert post["feasible"]
    assert post["x"].size == original.num_variables
    assert post["objective"] == pytest.approx(result["objective"])
    assert post["objective"] == pytest.approx(jm.solve(str(model), verbose=False)["objective"])
    saved = tmp_path / "x.npy"
    np.save(saved, result["x"])
    out = highs_presolve.postsolve_file(str(reduced), str(saved))
    assert out["file"].endswith("x_original.npy")
    np.testing.assert_allclose(np.load(out["file"]), post["x"])


def test_postsolve_refuses_a_changed_model(tmp_path):
    model, reduced = tmp_path / "model.mps", tmp_path / "reduced.mps"
    _write_model(model)
    highs_presolve.export(str(model), str(reduced))
    x = jm.solve(str(reduced), verbose=False)["x"]
    with pytest.raises(ValueError, match="columns"):
        highs_presolve.postsolve(str(reduced), np.append(x, 0.0))
    _write_model(model, seed=3)  # another model behind the same name
    with pytest.raises(ValueError, match="no longer presolves"):
        highs_presolve.postsolve(str(reduced), x)
