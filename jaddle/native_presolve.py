"""Jaddle's own presolve (``rust/src/presolve.rs``), for
``jm.solve(presolve="native")``.

Unlike HiGHS's it stops at a work limit, and it maps points both ways:
``postsolve`` takes a point of the reduced MIP to the given one's columns,
``crush`` the other way.
"""

import numpy as np
import scipy.sparse as sp

# The rules, as the bits ``rust/src/presolve.rs`` gives them.
RULES = {
    "rows": 1,  # empty, singleton, redundant and forcing rows; integer bounds
    "coefficients": 2,
    "parallel_rows": 4,
    "dual_fixing": 8,
    "dominated_columns": 16,
    "merged_items": 32,  # interchangeable rows, one row on their sums
    "doubleton_equations": 64,
    "free_columns": 128,  # and slacks
    "contained_equations": 256,  # taken off the rows that hold them
    "groups": 512,  # activities with one of each one-of group chosen
    "probing": 1024,  # each binary at 0 and at 1: fixings and equal columns
    "integer_flows": 2048,  # wide integer columns an equation defines by others
}
ALL_RULES = tuple(RULES)
# Entries the rules may read: this many per nonzero, and at least.
_WORK_PER_NONZERO = 400
_MIN_WORK = 20_000_000


def available():
    """Whether the native module has the presolve."""
    try:
        from jaddle._native import presolve  # noqa: F401
    except ImportError:
        return False
    return True


class NativePresolve:
    """The presolve of ``mip`` (a ``jaddle_mip.MIP``).

    ``status``: ``"infeasible"``, ``"empty"`` (no column left: the MIP is
    solved, by ``postsolve(())``), ``"reduced"`` or ``"not reduced"``.
    ``reduced`` is the reduced ``MIP`` (``None`` unless reduced), of the same
    objective values. ``rules`` names the rules to use, ``work`` the entries
    they may read and ``seconds`` a time limit; stopped at either, the
    reductions made until then stand (``stats["stopped"]``)."""

    def __init__(self, mip, rules=ALL_RULES, work=None, seconds=20.0):
        from jaddle._native import presolve

        self.mip = mip
        A = sp.csr_matrix(mip.A, dtype=np.float64)
        if not A.has_sorted_indices:
            A = A.sorted_indices()
        if work is None:
            work = max(_MIN_WORK, _WORK_PER_NONZERO * A.nnz)
        self._held = held = presolve.presolve(
            A.indptr, A.indices, A.data, mip.row_lower, mip.row_upper,
            mip.lower, mip.upper, mip.c, mip.integrality,
            sum(RULES[rule] for rule in rules), int(work), float(seconds),
        )
        self.reduced, self.columns = None, None
        self.stats = {
            "stopped": held.status == "limit",
            "rounds": held.rounds,
            "seconds": held.seconds,
            "rows": (A.shape[0], 0),
            "columns": (A.shape[1], 0),
            "nonzeros": (A.nnz, 0),
            "reductions": held.counts(),
        }
        if held.status == "infeasible":
            self.status = "infeasible"
            return
        arrays = held.arrays()
        self.columns = arrays["columns"]
        rows = (arrays["row_lower"].size, arrays["indices"].size)
        self.stats.update(
            rows=(A.shape[0], rows[0]),
            columns=(A.shape[1], self.columns.size),
            nonzeros=(A.nnz, rows[1]),
        )
        if self.columns.size == 0:
            self.status = "empty"
        elif sum(self.stats["reductions"].values()) == self.stats["reductions"]["work"]:
            self.status = "not reduced"
        else:
            self.status = "reduced"
            self.reduced = self._build(arrays)

    def _build(self, arrays):
        from jaddle.jaddle_linear import LP
        from jaddle.jaddle_mip import MIP

        mip = self.mip
        n = self.columns.size
        low, high = arrays["row_lower"], arrays["row_upper"]
        A = sp.csr_matrix(
            (arrays["data"], arrays["indices"], arrays["indptr"]), shape=(low.size, n)
        )
        equal = low == high
        above = ~equal & np.isfinite(high)
        below = ~equal & np.isfinite(low)
        lp = LP(
            arrays["cost"],
            A[equal].tocsc(),
            high[equal],
            sp.vstack([A[above], -A[below]], format="csr"),
            np.concatenate([high[above], -low[below]]),
            arrays["lower"],
            arrays["upper"],
        )
        reduced = MIP(
            lp, arrays["integer"], mip.offset + arrays["offset"], mip.maximise,
            mip.implied[self.columns],
        )
        if mip.col_names is not None:
            reduced.col_names = [mip.col_names[j] for j in self.columns]
        return reduced

    def postsolve(self, x):
        """A point of ``reduced`` in the given MIP's columns, its integers
        rounded."""
        full = self._held.postsolve(np.asarray(x, np.float64).reshape(-1))
        integer = self.mip.integrality
        full[integer] = np.round(full[integer])
        return np.clip(full, self.mip.lower, self.mip.upper)

    def crush_raw(self, x):
        """``x`` in ``reduced``'s columns, feasible or not."""
        point = self._held.crush(np.asarray(x, np.float64).reshape(-1))
        reduced = self.reduced
        integer = reduced.integrality
        point[integer] = np.round(point[integer])
        return np.clip(point, reduced.lower, reduced.upper)

    def crush_cut(self, idx, coef, rhs):
        """A cut ``coef · x[idx] <= rhs`` of the given MIP as ``(idx, coef,
        rhs)`` in ``reduced``'s columns, or ``None``: a cut that treats merged
        columns differently can have no such form."""
        row = np.zeros(self.mip.num_variables)
        np.add.at(row, idx, coef)
        found = self._held.crush_row(row, float(rhs))
        if found is None:
            return None
        row, rhs = found
        # What cancelled but for rounding goes, at the bound that keeps the
        # cut valid.
        tiny = (row != 0) & (np.abs(row) <= 1e-12 * max(np.abs(coef).max(initial=0.0), 1.0))
        if tiny.any():
            reduced = self.reduced
            least = np.where(row > 0, reduced.lower, reduced.upper)[tiny]
            if not np.isfinite(least).all():
                return None
            rhs -= float(row[tiny] @ least)
            row[tiny] = 0.0
        idx = np.flatnonzero(row)
        return idx, row[idx], float(rhs)

    def box(self, lower, upper):
        """A box in the given MIP's columns that holds what every point of
        the box ``[lower, upper]`` of ``reduced`` postsolves to."""
        return self._held.box_of(
            np.asarray(lower, np.float64), np.asarray(upper, np.float64),
            self.mip.lower, self.mip.upper,
        )

    def crush(self, x, tol=1e-6):
        """A feasible point of the given MIP in ``reduced``'s columns, no
        worse, or ``None``: a reduction can have left the point out."""
        if self.reduced is None:
            return None
        point = self.crush_raw(x)
        return point if self.reduced.is_feasible(point, tol) else None
