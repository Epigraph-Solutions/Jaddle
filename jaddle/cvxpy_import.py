"""
A CVXPY model script as an MPS file, and a point of that file back as the
model's variables. COGNITO uses this to take CVXPY models: it runs the script
once, writes ``model.mps`` for Jaddle and the agent's workers, and maps their
answers back on request.

A model script is a Python file that, when run, defines one of:

* a global ``problem``, a ``cvxpy.Problem``;
* exactly one global ``cvxpy.Problem``, under any name;
* a function ``build()`` that returns one.

The problem must be a mixed-integer LP once CVXPY has canonicalised it (see
``jaddle_cvxpy.to_mip``). Parameters are taken at the values the script gives
them.

    python -m jaddle.cvxpy_import export MODEL.py OUT.mps
    python -m jaddle.cvxpy_import unpack MODEL.py X.npy [OUT.npz] [--mps OUT.mps]

``export`` writes ``OUT.mps`` and ``OUT.mps.columns.json`` (the column map).
``unpack`` runs the script again, maps the point ``X.npy`` (one entry per
column of the MPS file, such as a Jaddle run's ``final_x.npy`` or a pool file)
onto the problem's variables, prints the objective and each variable, and saves
the values to ``OUT.npz`` (default: ``X_values.npz`` next to ``X.npy``; the
objective under ``_objective``). With
``--mps`` (default: ``model.mps`` next to ``X.npy``, if there) it first checks
that the script still builds the model that file was written from.
"""

import argparse
import json
import runpy
import sys
from pathlib import Path

import numpy as np


def load_problem(path):
    """Run the model script at ``path`` and return its ``cvxpy.Problem``
    (see the module docstring for the conventions)."""
    import cvxpy as cp

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"no model script at {path}")
    # The script's own folder first on the path, so it can import its
    # neighbours (data loaders and the like), as `python model.py` would.
    sys.path.insert(0, str(path.parent))
    try:
        scope = runpy.run_path(str(path), run_name="__cvxpy_model__")
    finally:
        sys.path.remove(str(path.parent))
    if isinstance(scope.get("problem"), cp.Problem):
        return scope["problem"]
    found = sorted(k for k, v in scope.items() if isinstance(v, cp.Problem))
    if len(found) == 1:
        return scope[found[0]]
    if not found and callable(scope.get("build")):
        problem = scope["build"]()
        if not isinstance(problem, cp.Problem):
            raise TypeError(
                f"{path.name}: build() returned a {type(problem).__name__}, "
                "not a cvxpy.Problem"
            )
        return problem
    if found:
        raise ValueError(
            f"{path.name} defines several cvxpy.Problem objects ({', '.join(found)}):"
            " name the one to solve `problem`"
        )
    raise ValueError(
        f"{path.name} defines no cvxpy.Problem: define a global `problem` or a"
        " function `build()` that returns one"
    )


def export(script, out):
    """``load_problem(script)`` written to the MPS file ``out`` (see
    ``jaddle_cvxpy.write_mps``). Returns the ``CvxpyMIP``."""
    import jaddle.jaddle_cvxpy as jcv

    problem = load_problem(script)
    out = Path(out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    return jcv.write_mps(problem, out, source=Path(script).expanduser().resolve())


def unpack_file(script, x_path, out=None, mps=None):
    """Map the point in ``x_path`` onto the variables of the problem the
    script builds. Returns ``(objective, {name: value})`` and saves the values
    to ``out``."""
    import jaddle.jaddle_cvxpy as jcv

    problem = load_problem(script)
    cm = jcv.to_mip(problem)
    x_path = Path(x_path).expanduser()
    if mps is None and (x_path.parent / "model.mps.columns.json").exists():
        mps = x_path.parent / "model.mps"
    if mps is not None:
        meta = json.loads(Path(str(mps) + ".columns.json").read_text())
        if meta["fingerprint"] != jcv.fingerprint(cm):
            raise ValueError(
                f"{Path(script).name} no longer builds the model {mps} was written"
                " from (it changed, or it draws random data without a seed):"
                " the point's columns would not match"
            )
    values = jcv.unpack(cm, problem, np.load(x_path))
    out = Path(out) if out else x_path.with_name(x_path.stem + "_values.npz")
    np.savez(out, _objective=problem.value, **values)
    return problem.value, values, out


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m jaddle.cvxpy_import",
        description="A CVXPY model script as an MPS file, and back.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export", help="write the script's problem as an MPS file")
    ex.add_argument("script")
    ex.add_argument("out")
    un = sub.add_parser("unpack", help="map a point of the MPS file onto the variables")
    un.add_argument("script")
    un.add_argument("x")
    un.add_argument("out", nargs="?")
    un.add_argument("--mps", help="the MPS file the point is of, to check against")
    args = parser.parse_args(argv)

    if args.command == "export":
        cm = export(args.script, args.out)
        print(
            f"wrote {args.out}: {cm.lp.c.shape[0]} columns"
            f" ({int(cm.integrality.sum())} integer),"
            f" {cm.lp.A_eq.shape[0] + cm.lp.A_ineq.shape[0]} rows,"
            f" {'maximize' if cm.maximise else 'minimize'}"
        )
        return
    objective, values, out = unpack_file(args.script, args.x, args.out, args.mps)
    print(f"objective {float(objective)!r}")
    with np.printoptions(threshold=50, linewidth=120):
        for name, value in values.items():
            print(f"{name} =\n{value}" if np.ndim(value) else f"{name} = {value}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
