# %% [markdown]
# # Native Dual Simplex vs HiGHS
# Times Jaddle's Rust dual simplex (`jaddle._native.simplex`) on LP relaxations
# and compares it with HiGHS's simplex (one thread, presolve off):
#
# - `cold`: the root LP with no starting basis;
# - `child`: the root LP with one fractional column rounded down, warm from
#   HiGHS's optimal basis (the case branch and bound solves most);
# - `strong`: strong branching at 20 pivots a side.
#
# `--crossover` instead times the Rust crossover against HiGHS's on the
# presolved relaxation, from an interior point, from that point with 1e-4
# relative noise (closer to what a first-order solver returns) and from an
# all-zero point.
#
# Usage:
#
#     python benchmarks/benchmark_simplex.py model.mps other.mps.gz
#     python benchmarks/benchmark_simplex.py --dir path/to/instances --cold-only
#     python benchmarks/benchmark_simplex.py model.mps --crossover --seeds 3
#     python benchmarks/benchmark_simplex.py model.mps --native old/_native.abi3.so
#
# Each model runs in its own process, `--jobs` at a time (keep it low: timings
# suffer once processes compete for cache). `--native` loads another build of
# the extension, so two builds can be compared without reinstalling. Every
# optimal objective is checked against HiGHS's.

# %%
import argparse
import glob
import importlib.util
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")


def load_native(path):
    """Register the extension at ``path`` as ``jaddle._native``."""
    import jaddle

    spec = importlib.util.spec_from_file_location("jaddle._native", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["jaddle._native"] = module
    spec.loader.exec_module(module)
    jaddle._native = module


def agrees(a, b):
    return abs(a - b) <= 1e-6 * (1.0 + abs(b))


def run_model(path, args):
    if args.native:
        load_native(args.native)
    import numpy as np

    import jaddle.jaddle_mip as jm
    from jaddle._native import simplex as spx

    mip = jm.from_highs(path)
    m, n = mip.A.shape
    lo, up, ints = mip.lower, mip.upper, mip.integrality
    out = dict(model=args.label or os.path.basename(path), m=m, n=n, nnz=int(mip.A.nnz))
    lp = jm._tree_lp(mip)

    highs = jm._highs_rows(mip)
    for key, value in dict(
        output_flag=False, threads=1, presolve="off", solver="simplex",
        time_limit=float(args.seconds),
    ).items():
        highs.setOptionValue(key, value)

    def run_highs():
        start = time.perf_counter()
        highs.run()
        seconds = time.perf_counter() - start
        status = str(highs.getModelStatus()).split(".k")[-1].lower()
        return status, highs.getInfo().simplex_iteration_count, seconds

    status, pivots, seconds = run_highs()
    ref = highs.getObjectiveValue()
    out["highs_cold"] = dict(status=status, pivots=pivots, ms=1e3 * seconds)

    session = spx.SimplexSession(lp)
    start = time.perf_counter()
    res = session.solve_cold(lo, up, ints, 1_000_000, float(args.seconds))
    seconds = time.perf_counter() - start
    cold = dict(status=res[0], pivots=res[5], ms=1e3 * seconds)
    if hasattr(session, "stats"):
        cold["stats"] = session.stats()
    if res[0] == "optimal" and status == "optimal":
        cold["agrees"] = agrees(float(mip.c @ res[1]), float(mip.c @ highs.getSolution().col_value))
    out["cold"] = cold
    if args.seeds:
        # One pivot path says little about a degenerate LP: repeat with other
        # perturbations.
        cold["seeds"] = []
        for seed in range(1, args.seeds + 1):
            session = spx.SimplexSession(lp, seed)
            start = time.perf_counter()
            res = session.solve_cold(lo, up, ints, 1_000_000, float(args.seconds))
            seconds = time.perf_counter() - start
            cold["seeds"].append((res[0], res[5], 1e3 * seconds))
    if args.cold_only or status != "optimal":
        return out

    basis = jm._to_native_basis(highs.getBasis())
    x = np.array(highs.getSolution().col_value)
    fractional = np.where(ints & (np.abs(x - np.round(x)) > 1e-4))[0]
    picked = np.random.default_rng(0).permutation(fractional)[: args.children]
    if picked.size == 0:
        return out
    ours = dict(pivots=0, ms=0.0, failed=0, disagree=0)
    theirs = dict(pivots=0, ms=0.0)
    highs_basis = jm._to_highs_basis(basis)
    session = spx.SimplexSession(lp)
    for j in map(int, picked):
        child_up = up.copy()
        child_up[j] = np.floor(x[j])
        session.solve_node(lo, up, ints, basis, 1_000_000, 30.0)
        start = time.perf_counter()
        res = session.solve_node(lo, child_up, ints, None, 1_000_000, 30.0)
        ours["ms"] += 1e3 * (time.perf_counter() - start)
        ours["pivots"] += res[5]
        ours["failed"] += res[0] == "failed"

        highs.setBasis(highs_basis)
        highs.changeColBounds(j, float(lo[j]), float(child_up[j]))
        status, pivots, seconds = run_highs()
        theirs["ms"] += 1e3 * seconds
        theirs["pivots"] += pivots
        if res[0] == "optimal" and status == "optimal":
            value = float(mip.c @ highs.getSolution().col_value)
            ours["disagree"] += not agrees(float(mip.c @ res[1]), value)
        elif res[0] in ("optimal", "infeasible") and status in ("optimal", "infeasible"):
            ours["disagree"] += res[0] != status
        highs.changeColBounds(j, float(lo[j]), float(up[j]))
    out["child"], out["highs_child"] = ours, theirs
    out["children"] = int(picked.size)

    session.solve_node(lo, up, ints, basis, 1_000_000, 30.0)
    start = time.perf_counter()
    sides, pivots = session.strong_branch(lo, up, x, picked, ints, max_iters=20)
    out["strong"] = dict(
        sides=len(sides), pivots=pivots, ms=1e3 * (time.perf_counter() - start)
    )
    return out


def run_crossover(path, args):
    if args.native:
        load_native(args.native)
    import highspy
    import numpy as np

    import jaddle.jaddle_linear as jl
    from jaddle import highs_helpers as hh
    from jaddle._native import simplex as spx
    from jaddle.jaddle_basic_types import SaddleState

    def quiet():
        highs = highspy.Highs()
        highs.setOptionValue("output_flag", False)
        return highs

    limit = float(args.seconds)
    highs = quiet()
    highs.readModel(path)
    relaxed = highs.getLp()
    relaxed.integrality_ = []
    highs = quiet()
    highs.passModel(relaxed)
    highs.presolve()
    reduced = highs.getPresolvedLp()

    ipm = quiet()
    for key, value in dict(
        presolve="off", solver="ipm", run_crossover="off", time_limit=limit
    ).items():
        ipm.setOptionValue(key, value)
    ipm.passModel(reduced)
    ipm.run()
    # Without this check a failed run would pass off zeros as its point.
    if ipm.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        raise RuntimeError(f"no interior point: {ipm.getModelStatus()}")
    point = ipm.getSolution()

    lp = hh.highs_to_standard_form_sparse(reduced)
    y_eq, y_ineq = hh.highs_duals_to_jaddle(
        np.asarray(point.row_dual),
        np.asarray(reduced.row_lower_),
        np.asarray(reduced.row_upper_),
    )
    x = np.asarray(point.col_value)
    lower, upper = np.asarray(reduced.col_lower_), np.asarray(reduced.col_upper_)
    rng = np.random.default_rng(0)

    def noisy(v):
        return v + 1e-4 * (1 + np.abs(v)) * rng.standard_normal(v.size)

    points = {
        "interior": (x, y_eq, y_ineq),
        "noisy": (
            np.clip(noisy(x), lower, upper),
            noisy(y_eq),
            np.where(y_ineq > 1e-6, np.maximum(noisy(y_ineq), 0), 0.0),
        ),
        "zero": (0 * x, 0 * y_eq, 0 * y_ineq),
    }

    model = hh.jaddle_lp_to_highs(lp)
    A = standard_matrix(model)
    m_eq = lp.A_eq.shape[0]
    c = np.asarray(model.col_cost_)
    tree = spx.TreeLp(
        *A.shape, m_eq, c, np.asarray(model.row_upper_), A.indptr, A.indices, A.data
    )
    out = dict(
        model=args.label or os.path.basename(path),
        m=A.shape[0], n=A.shape[1], nnz=int(A.nnz), points={},
    )
    for name, (px, pe, pi) in points.items():
        runs = []
        for seed in range(max(args.seeds, 1)):
            session = spx.SimplexSession(tree, seed) if seed else spx.SimplexSession(tree)
            start = time.perf_counter()
            res = session.crossover(lower, upper, px, pe, pi, seconds=limit)
            seconds = time.perf_counter() - start
            stats = session.stats()
            runs.append(dict(
                status=res[0], pivots=res[5], ms=1e3 * seconds,
                push=stats.get("push_pivots"), cleanup=stats["primal_pivots"],
                drift=stats.get("push_drift"), fail=stats["last_fail"],
                fallback=stats.get("fallbacks", 0),
                obj=float(c @ res[1]) if res[0] == "optimal" else None,
            ))
        row = out["points"][name] = dict(rust=runs)
        if not args.rust_only:
            start = time.perf_counter()
            crossed = jl.crossover(
                lp, SaddleState(primal=px, dual_ineq=pi, dual_eq=pe),
                highs_options={"time_limit": limit}, host=True,
            )
            row["highs"] = dict(
                status=crossed["status"], pushes=crossed["pushes"],
                pivots=crossed["simplex_iterations"],
                ms=1e3 * (time.perf_counter() - start), obj=crossed["objective"],
            )
    return out


def standard_matrix(model):
    import scipy.sparse as sp

    matrix = model.a_matrix_
    A = sp.csc_matrix(
        (matrix.value_, matrix.index_, matrix.start_),
        shape=(model.num_row_, model.num_col_),
    )
    A.eliminate_zeros()
    A.sort_indices()
    return A


def show_crossover(r):
    print(f"{r['model']}  m={r['m']} n={r['n']} nnz={r['nnz']}")
    # Every optimum of the model, from any point or engine, must agree.
    solved = [t["obj"] for p in r["points"].values() for t in p["rust"] if t["obj"] is not None]
    solved += [
        p["highs"]["obj"] for p in r["points"].values()
        if p.get("highs", {}).get("status") == "kOptimal"
    ]
    if any(not agrees(v, solved[0]) for v in solved):
        print("  OBJECTIVES DIFFER")
    for name, p in r["points"].items():
        runs = sorted(p["rust"], key=lambda t: t["ms"])
        mid = runs[len(runs) // 2]
        push = mid["push"] if mid["push"] is not None else "?"
        line = (
            f"  {name:8s} {mid['status']:10s} {mid['pivots']:7d} piv (push {push}, "
            f"cleanup {mid['cleanup']}) {mid['ms']:8.1f} ms"
        )
        if len(runs) > 1:
            line += (
                f" [{runs[0]['ms']:.0f}-{runs[-1]['ms']:.0f}, "
                f"{sum(t['status'] == 'optimal' for t in runs)}/{len(runs)} optimal]"
            )
        if mid["drift"] is not None:
            line += f" drift {mid['drift']:.0e}"
        if mid["fallback"]:
            line += " FELL BACK"
        if mid["fail"]:
            line += f" [{mid['fail']}]"
        if "highs" in p:
            h = p["highs"]
            line += (
                f"  | HiGHS {h['status']} {h['pushes']} pushes {h['pivots']} piv "
                f"{h['ms']:.1f} ms"
            )
        print(line)
    sys.stdout.flush()


def per_pivot(row):
    return 1e3 * row["ms"] / max(row["pivots"], 1)


def show(r):
    print(f"{r['model']}  m={r['m']} n={r['n']} nnz={r['nnz']}")
    c, h = r["cold"], r["highs_cold"]
    note = "" if c.get("agrees", True) else "  OBJECTIVE DIFFERS"
    if (c.get("stats") or {}).get("last_fail"):
        note += f"  [{c['stats']['last_fail']}]"
    print(
        f"  cold    {c['status']:10s} {c['pivots']:7d} piv {c['ms']:9.1f} ms {per_pivot(c):7.0f} us/piv"
        f"  | HiGHS {h['status']:10s} {h['pivots']:7d} piv {h['ms']:9.1f} ms {per_pivot(h):7.0f} us/piv{note}"
    )
    if c.get("stats"):
        s = c["stats"]
        print(
            f"          degenerate={s['degenerate']} flips={s['flips']} "
            f"refactors={s['refactors']} perturbations={s['perturbations']}"
        )
    if c.get("seeds"):
        runs = sorted(c["seeds"], key=lambda t: t[2])
        mid = runs[len(runs) // 2]
        print(
            f"          {len(runs)} seeds: median {mid[1]} piv {mid[2]:.0f} ms, "
            f"range {runs[0][2]:.0f}-{runs[-1][2]:.0f} ms, "
            f"{sum(t[0] == 'optimal' for t in runs)} optimal"
        )
    if "child" in r:
        c, h, k = r["child"], r["highs_child"], r["children"]
        print(
            f"  child   x{k:<9d} {c['pivots']:7d} piv {c['ms'] / k:9.1f} ms {per_pivot(c):7.0f} us/piv"
            f"  | HiGHS            {h['pivots']:7d} piv {h['ms'] / k:9.1f} ms {per_pivot(h):7.0f} us/piv"
            f"  failed={c['failed']} disagree={c['disagree']}"
        )
        s = r["strong"]
        print(
            f"  strong  x{s['sides']:<9d} {s['pivots']:7d} piv {s['ms'] / max(s['sides'], 1):9.2f} ms/side"
        )
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="model files HiGHS reads")
    parser.add_argument("--dir", help="also run every .mps/.mps.gz below this directory")
    parser.add_argument("--jobs", type=int, default=2, help="models run at once (default 2)")
    parser.add_argument("--seconds", type=float, default=20.0, help="limit for each cold solve")
    parser.add_argument("--children", type=int, default=8, help="child LPs per model")
    parser.add_argument(
        "--seeds", type=int, default=0, help="also solve cold with this many perturbation seeds"
    )
    parser.add_argument("--cold-only", action="store_true")
    parser.add_argument("--crossover", action="store_true", help="time crossovers instead")
    parser.add_argument(
        "--rust-only", action="store_true", help="with --crossover, skip HiGHS's"
    )
    parser.add_argument("--native", help="extension binary to load instead of the installed one")
    parser.add_argument("--json", help="also write the results to this file")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--label", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        run = run_crossover if args.crossover else run_model
        print("RESULT " + json.dumps(run(args.models[0], args), default=int))
        return

    models = list(args.models)
    if args.dir:
        for pattern in ("*.mps", "*.mps.gz"):
            models += glob.glob(os.path.join(args.dir, "**", pattern), recursive=True)
    if not models:
        parser.error("give at least one model or --dir")
    names = [os.path.basename(p) for p in models]
    command = [sys.executable, os.path.abspath(__file__), "--worker"]
    command += ["--seconds", str(args.seconds), "--children", str(args.children)]
    command += ["--seeds", str(args.seeds)]
    command += ["--cold-only"] if args.cold_only else []
    command += ["--crossover"] if args.crossover else []
    command += ["--rust-only"] if args.rust_only else []
    command += ["--native", os.path.abspath(args.native)] if args.native else []

    pending = []
    for path, name in zip(models, names):
        if names.count(name) > 1:
            name = os.path.join(os.path.basename(os.path.dirname(path)), name)
        pending.append((name, command + ["--label", name, path]))
    running, results = [], []
    while pending or running:
        while pending and len(running) < args.jobs:
            name, cmd = pending.pop(0)
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
            )
            running.append((name, proc))
        time.sleep(0.02)
        for item in [r for r in running if r[1].poll() is not None]:
            running.remove(item)
            lines = [t for t in item[1].stdout if t.startswith("RESULT ")]
            if lines:
                results.append(json.loads(lines[-1][7:]))
                (show_crossover if args.crossover else show)(results[-1])
            else:
                print(f"{item[0]}  could not be run (exit code {item[1].returncode})")
    if not args.crossover:
        cold = [r["cold"]["status"] for r in results]
        print("cold statuses:", {k: cold.count(k) for k in sorted(set(cold))})
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
