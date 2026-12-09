import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jaddle-cognito" / "app"))
import server  # noqa: E402


def test_bake_seed_replaces_commented_entries():
    # The seed's ``precision="float64",  # ...`` ends in a comment: the console's
    # value must replace it, not add a second ``precision=`` (a SyntaxError).
    seed = server.seed_script("/models/m.mps", Path("/runs/m"))
    baked = server.bake_seed(seed, {"precision": "float32", "batch_size": 32, "max_nodes": 10})
    ast.parse(baked)
    lines = baked.splitlines()
    start = lines.index("settings = dict(")
    names = [line.split("=", 1)[0].strip() for line in lines[start + 1 : lines.index(")", start)] if "=" in line]
    assert names.count("precision") == 1 and names.count("max_nodes") == 1
    assert "    precision='float32',  # set in the COGNITO console (was \"float64\")" in lines


def test_post_cuts_writes_the_inbox(tmp_path):
    (tmp_path / "inbox" / "cuts").mkdir(parents=True)
    out = server.post_cuts({"dir": str(tmp_path), "cuts": {"idx": [0, 2], "coef": [1, "2"], "upper": 3}})
    assert out["sent"] == 1
    (path,) = (tmp_path / "inbox" / "cuts").glob("*.json")
    assert server.read_json(path) == [{"idx": [0, 2], "coef": [1.0, 2.0], "upper": 3.0}]


def test_post_cuts_rejects_bad_rows(tmp_path):
    import pytest

    (tmp_path / "inbox" / "cuts").mkdir(parents=True)
    for row in (
        {"idx": [0], "coef": [1]},  # no side
        {"idx": [0, 1], "coef": [1], "upper": 1},  # lengths differ
        {"idx": [-1], "coef": [1], "upper": 1},
        {"idx": [0], "coef": ["inf"], "upper": 1},
        {"idx": [0], "coef": [1], "upper": "nan"},
    ):
        with pytest.raises(ValueError):
            server.post_cuts({"dir": str(tmp_path), "cuts": row})
    assert not list((tmp_path / "inbox" / "cuts").glob("*"))
