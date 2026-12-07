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
