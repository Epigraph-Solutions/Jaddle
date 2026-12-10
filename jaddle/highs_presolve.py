"""HiGHS's presolve as a separate step: presolve a model file once, solve the
reduced model with anything (``jm.solve`` and its queues included), and map
points back afterwards.

``jm.solve(model, presolve=True)`` presolves and postsolves inside one call,
which leaves the incumbent, cut and node queues no columns to work in. Here
the reduced model is a file of its own, so a whole run (COGNITO's bridge,
external workers) works in its columns, and only the answer is postsolved.

    python -m jaddle.highs_presolve export MODEL OUT.mps
        presolve MODEL, write the reduced model to OUT.mps and what postsolve
        needs to know to OUT.mps.presolve.json

    python -m jaddle.highs_presolve postsolve OUT.mps X.npy [ORIGINAL.npy]
        map the point X (in OUT.mps's columns) back to MODEL's columns,
        saved as ORIGINAL.npy (default: X_original.npy), and print its
        objective and whether it is feasible

Postsolve runs HiGHS's presolve on the original model again, which gives the
same reduced model (presolve is deterministic for the same model, HiGHS
version and options), and uses that presolve's record of the reductions. A
fingerprint of the reduced model, kept in the ``.presolve.json`` file, is
checked first, so a point is never mapped through another presolve's
reductions.
"""

import hashlib
import json
import os
import sys

import numpy as np

META_SUFFIX = ".presolve.json"


def _fingerprint(lp):
    """A hash of the reduced model's numbers: its columns, rows, matrix,
    objective, bounds and integrality."""
    digest = hashlib.sha256()
    for part in (
        lp.col_cost_, lp.col_lower_, lp.col_upper_, lp.row_lower_, lp.row_upper_,
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_,
    ):
        digest.update(np.ascontiguousarray(np.asarray(part, np.float64)).tobytes())
    digest.update(
        np.asarray([int(v) for v in lp.integrality_], np.int64).tobytes()
    )
    digest.update(np.float64(lp.offset_).tobytes())
    return digest.hexdigest()


def presolve(model, highs_options=None):
    """HiGHS's presolve of ``model`` (a file HiGHS reads): ``(highs,
    status_name)``, the ``Highs`` instance holding the reductions."""
    from jaddle import jaddle_mip as jm

    highs = jm._highs_mip(str(model), highs_options)
    status = jm._presolve(highs)
    return highs, status.name


def export(model, out, highs_options=None):
    """Presolve ``model`` and write the reduced model to ``out`` (any format
    HiGHS writes, by its extension), with ``out + ".presolve.json"``.
    Returns that file's content. Raises ``ValueError`` when presolve proves
    the model infeasible or unbounded, or solves it outright (nothing is
    left to search: solve the model itself), and ``RuntimeError`` when the
    written file does not read back as the reduced model."""
    import highspy

    model, out = os.path.abspath(model), os.path.abspath(out)
    highs, status = presolve(model, highs_options)
    if status in ("kInfeasible", "kUnboundedOrInfeasible"):
        raise ValueError(f"HiGHS presolve found {model} infeasible or unbounded ({status})")
    if status == "kReducedToEmpty":
        raise ValueError(f"HiGHS presolve solved {model} outright: solve it directly")
    original = highs.getLp()
    reduced = highs.getPresolvedLp()
    writer = highspy.Highs()
    writer.setOptionValue("output_flag", False)
    writer.passModel(reduced)
    tmp = f"{out}.{os.getpid()}.tmp{os.path.splitext(out)[1]}"
    writer.writeModel(tmp)
    # Read it back: a writer that dropped or flipped anything (the objective
    # constant's sign in an MPS file, say) must not go unnoticed.
    reader = highspy.Highs()
    reader.setOptionValue("output_flag", False)
    reader.readModel(tmp)
    back = reader.getLp()
    problems = []
    if (back.num_col_, back.num_row_) != (reduced.num_col_, reduced.num_row_):
        problems.append("its size")
    if not np.isclose(back.offset_, reduced.offset_, rtol=1e-12, atol=1e-9):
        problems.append(f"its objective constant ({back.offset_} for {reduced.offset_})")
    if not np.allclose(back.col_cost_, reduced.col_cost_, rtol=1e-12, atol=0.0):
        problems.append("its objective")
    if problems:
        os.remove(tmp)
        raise RuntimeError(f"{out} does not read back as the reduced model: " + ", ".join(problems))
    os.replace(tmp, out)
    stat = os.stat(model)
    meta = {
        "source": model,
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "highs_version": highspy.Highs().version(),
        "highs_options": highs_options or {},
        "status": status,
        "original": {"columns": original.num_col_, "rows": original.num_row_},
        "reduced": {"columns": reduced.num_col_, "rows": reduced.num_row_},
        "offset": reduced.offset_,
        "fingerprint": _fingerprint(reduced),
    }
    with open(out + META_SUFFIX + ".tmp", "w") as fh:
        json.dump(meta, fh, indent=1)
    os.replace(out + META_SUFFIX + ".tmp", out + META_SUFFIX)
    return meta


def read_meta(reduced_model):
    """The ``.presolve.json`` written beside ``reduced_model``, or ``None``."""
    try:
        with open(str(reduced_model) + META_SUFFIX) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def postsolve(reduced_model, x, feasibility_tolerance=1e-6):
    """Map ``x``, a point of ``reduced_model`` (written by ``export``), back
    to the original model's columns. Returns a dict: ``x`` (integer columns
    rounded), ``objective`` (in the original model's sense, constant
    included) and ``feasible`` (in the original model, to
    ``feasibility_tolerance``). Raises ``ValueError`` when the presolve
    record is missing or the original model no longer presolves to
    ``reduced_model``."""
    import highspy
    from jaddle import jaddle_mip as jm

    meta = read_meta(reduced_model)
    if meta is None:
        raise ValueError(f"no {META_SUFFIX} beside {reduced_model}: it was not written by export")
    x = np.asarray(x, np.float64).ravel()
    if x.size != meta["reduced"]["columns"]:
        raise ValueError(
            f"the point has {x.size} entries; {reduced_model} has "
            f"{meta['reduced']['columns']} columns"
        )
    source = meta["source"]
    if not os.path.exists(source):
        raise ValueError(f"the original model {source} is gone")
    highs, status = presolve(source, meta.get("highs_options") or None)
    if _fingerprint(highs.getPresolvedLp()) != meta["fingerprint"]:
        raise ValueError(
            f"{source} no longer presolves to {reduced_model} (the file or HiGHS changed): "
            "export it again"
        )
    solution = highspy.HighsSolution()
    solution.col_value = list(x)
    solution.value_valid = True
    solution.dual_valid = False
    highs.postsolve(solution)
    full = np.array(highs.getSolution().col_value, dtype=np.float64)
    original = jm._mip_from_highs_lp(highs.getLp())
    full[original.integrality] = np.round(full[original.integrality])
    return {
        "x": full,
        "objective": float(original.objective(full)),
        "feasible": bool(original.is_feasible(full, feasibility_tolerance)),
    }


def postsolve_file(reduced_model, point, out=None):
    """``postsolve`` of the point saved in ``point`` (``.npy``); the result's
    ``x`` is saved to ``out`` (default: ``point`` with ``_original`` before
    its extension). Returns the result, with ``"file"`` the saved path."""
    result = postsolve(reduced_model, np.load(point))
    if out is None:
        stem, ext = os.path.splitext(point)
        out = f"{stem}_original{ext or '.npy'}"
    np.save(out, result["x"])
    return dict(result, file=out)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    usage = (
        "usage: python -m jaddle.highs_presolve export MODEL OUT.mps\n"
        "       python -m jaddle.highs_presolve postsolve OUT.mps X.npy [ORIGINAL.npy]"
    )
    if len(argv) >= 3 and argv[0] == "export" and len(argv) == 3:
        try:
            meta = export(argv[1], argv[2])
        except (ValueError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        o, r = meta["original"], meta["reduced"]
        print(
            f"HiGHS presolve ({meta['status']}): {o['columns']} columns, {o['rows']} rows "
            f"-> {r['columns']} columns, {r['rows']} rows; written to {argv[2]}"
        )
        return 0
    if len(argv) in (3, 4) and argv[0] == "postsolve":
        try:
            result = postsolve_file(argv[1], argv[2], argv[3] if len(argv) == 4 else None)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(
            f"objective {result['objective']!r}, "
            f"{'feasible' if result['feasible'] else 'NOT feasible'} in the original model; "
            f"saved to {result['file']}"
        )
        return 0 if result["feasible"] else 1
    print(usage, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
