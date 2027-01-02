"""The MIP search in Rust (``rust/src/solver``), for
``jm.solve(engine="native")``: presolve, root, tree and incumbents in one
call, on CPU threads alone."""

import os

import numpy as np
import scipy.sparse as sp

from jaddle import native_presolve

# ``jm.solve``'s settings the native search has; ``engine`` and ``model`` too.
# Any other one given a value of its own is refused.
SETTINGS = (
    "mip_rel_gap", "mip_abs_gap", "max_nodes", "max_seconds",
    "integrality_tolerance", "feasibility_tolerance", "presolve",
    "presolve_free_columns", "verbose", "mip_start", "incumbent_callback",
    "lean_threads", "cuts", "highs_options",
)
# The most threads ``lean_threads="auto"`` takes.
_MAX_THREADS = 8


def available():
    """Whether the native module has the search."""
    try:
        from jaddle._native import solver  # noqa: F401
    except ImportError:
        return False
    return True


def _arrays(mip):
    A = sp.csr_matrix(mip.A, dtype=np.float64)
    if not A.has_canonical_format:
        A = A.copy()
        A.sum_duplicates()
    return (
        A.indptr, A.indices, A.data, mip.row_lower, mip.row_upper,
        mip.lower, mip.upper, mip.c, mip.integrality,
    )


def run_linked(mip, link, **settings):
    """The native search on ``mip`` as it is, in min form with ``mip.offset``
    (so relative gap tolerances see the true objective magnitude), with
    ``link`` (a ``solver.Link``) into it while it runs: the lean feed's
    (``jaddle_mip._NativeLeanFeed``). ``settings`` are ``solver.solve_mip``'s.
    Returns what that does (bounds include ``mip.offset``)."""
    from jaddle._native import solver

    return solver.solve_mip(
        *_arrays(mip), float(mip.offset), max_nodes=None, presolve=0, link=link, **settings
    )


def solve(
    mip,
    mip_rel_gap=1e-4,
    mip_abs_gap=1e-6,
    max_nodes=None,
    max_seconds=None,
    integrality_tolerance=1e-5,
    feasibility_tolerance=1e-6,
    presolve="auto",
    presolve_free_columns=True,
    verbose=False,
    mip_start=None,
    incumbent_callback=None,
    lean_threads="auto",
    cuts=True,
    heuristics=True,
    cutoff=None,
):
    """``mip`` (a ``jaddle_mip.MIP``) solved by the native search; the
    settings are ``jm.solve``'s, and two more. ``heuristics=False`` leaves out
    the jumps, dives and sub-MIPs. ``cutoff`` (in the model's own sense) looks
    only for points better than it; with none there the status is
    ``"cutoff"`` and the cutoff the bound. Returns ``jm.solve``'s main
    entries."""
    from jaddle._native import solver
    from jaddle.jaddle_mip import check_mip_start

    if presolve not in ("auto", "native", True, False):
        raise ValueError(f"presolve must be 'auto', 'native', True or False, not {presolve!r}")
    rules = [
        bit for rule, bit in native_presolve.RULES.items()
        if presolve_free_columns or rule != "free_columns"
    ]
    threads = lean_threads
    if threads == "auto":
        threads = min(_MAX_THREADS, len(os.sched_getaffinity(0))
                      if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    start = check_mip_start(mip_start, mip)
    if start is not None:
        start = np.where(np.isnan(start), np.clip(0.0, mip.lower, mip.upper), start)
    sign = mip.sign
    if cutoff is not None:
        cutoff = sign * float(cutoff)
    history = []

    def found(x, objective, bound, nodes, seconds, source):
        history.append(dict(
            seconds=seconds, nodes=nodes, objective=sign * objective,
            bound=sign * bound, source=source,
        ))
        if incumbent_callback is not None:
            try:
                incumbent_callback(dict(history[-1], x=x))
            except Exception as error:  # the user's code must not stop the search
                print(f"incumbent_callback: {error!r}, ignored")

    out = solver.solve_mip(
        *_arrays(mip), mip.offset,
        threads=int(threads), seconds=max_seconds, max_nodes=max_nodes,
        rel_gap=mip_rel_gap, abs_gap=mip_abs_gap, int_tol=integrality_tolerance,
        feas_tol=feasibility_tolerance, presolve=sum(rules) if presolve else 0,
        cuts=bool(cuts), heuristics=bool(heuristics), verbose=verbose, cutoff=cutoff, start=start, line=print, incumbent=found,
    )
    x = out["x"]
    bound = out["bound"]
    objective = None if x is None else mip.objective(x)
    gap = np.inf
    if x is not None and np.isfinite(bound):
        gap = max(0.0, out["objective"] - bound) / max(abs(out["objective"]), 1e-10)
    nothing = out["status"] in ("infeasible", "unbounded_or_infeasible")
    result = dict(
        out,
        engine="native",
        objective=objective,
        bound=None if nothing else sign * bound,
        search_bound=None if nothing else sign * out["search_bound"],
        bound_rigorous=bound >= out["search_bound"] - 1e-9 * (1.0 + abs(out["search_bound"])),
        root_bound=sign * out["root_bound"],
        gap=gap,
        converged=out["status"] == "optimal",
        history=history,
        threads=int(threads),
    )
    if mip_start is not None:
        result["mip_start_accepted"] = out["start_accepted"]
    del result["start_accepted"]
    if verbose:
        print(
            f"{result['status']}: objective {objective}, bound {result['bound']}, gap "
            f"{100 * gap:.4f}%, {out['nodes']} nodes, {out['seconds']:.2f}s"
        )
    return result
