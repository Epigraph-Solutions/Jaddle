"""
Lagrangian decomposition bounds for MIPs (``lagrange_bound``).

The rows that join a MIP's blocks (``jaddle_mip.linking_blocks``, or a
partition the user gives) are moved into the objective with multipliers
``lam``. For a ``<=`` linking row ``a.x <= b`` the multiplier is ``>= 0``;
an equality linking row has a free one. What remains splits into one small
MIP per block, and

    L(lam) = sum_k min_{x_k in X_k} (c_k + A_Lk' lam).x_k  -  lam.b_L

is a valid lower bound on the MIP's optimum over the box for every feasible
``lam`` (the sign convention of Jaddle's node bounds: reduced costs
``c + A'y``, constant ``-y.b``). Its maximum is the Dantzig-Wolfe bound (the
LP over the convex hull of each block's integer points), which can be well
above the LP relaxation's bound.

Each block's subproblem is a HiGHS model built once; an evaluation changes
only its costs (and, for a node, its column bounds). A subproblem HiGHS does
not close counts with its proven dual bound, so the bound stays valid under
any time limit. Blocks that share one sparsity pattern can also be solved as
one batched JAX LP (``jaddle_linear.make_solver`` under ``vmap``): the LP
relaxation of each block, whose dual gives a weaker but valid bound, quickly,
on the device. It warms ``lam`` up before the exact phase and stands in for
a block HiGHS did not close when its LP bound is the better one.

``lam`` moves by Polyak subgradient steps, with the step factor halved when
the bound stalls (Held and Karp).

``LagrangeDual.node_bound`` evaluates ``L`` at fixed multipliers over a
branch-and-bound node's box, re-solving only the blocks whose columns the
node's box changed, and ``lagrange_repair`` turns the block solutions into a
feasible point by freeing the blocks that break a linking row and solving
the rest as a sub-MIP.
"""

import collections
import concurrent.futures
import os
import time

import numpy as np
import scipy.sparse as sp


class Decomposition(
    collections.namedtuple("Decomposition", "linking blocks block_rows")
):
    """The rows that link the blocks (``linking``), one array of columns
    per block (``blocks``) and the rows inside each block (``block_rows``).
    The same fields as ``jaddle_mip.LinkingBlocks``."""

    __slots__ = ()


class LagrangeResult(
    collections.namedtuple(
        "LagrangeResult", "bound lam x iterations history exact seconds"
    )
):
    """``bound``: the best Lagrangian bound found, in the MIP's minimisation
    form (``c @ x + offset``, or without the offset when asked); ``lam``: its
    multipliers, one per linking row; ``x``: the block solutions at that
    ``lam`` (they may break the linking rows; ``None`` when a block had no
    point); ``history``: the bound at each iteration; ``exact``: every
    subproblem was solved to optimality at the best ``lam`` (else their dual
    bounds stood in); ``seconds``: wall time."""

    __slots__ = ()


def decomposition_from_partition(mip, blocks):
    """A ``Decomposition`` from a partition of the columns (``blocks``, a
    list of column index arrays). A row is a linking row when its columns
    lie in more than one block. Columns no block names form one more
    block."""
    A = sp.csr_matrix(mip.A)
    m, n = A.shape
    block_of = np.full(n, -1, dtype=np.int64)
    columns = []
    for k, cols in enumerate(blocks):
        cols = np.unique(np.asarray(cols, dtype=np.int64).reshape(-1))
        if cols.size and (cols.min() < 0 or cols.max() >= n):
            raise ValueError(f"block {k} names a column outside 0..{n - 1}")
        if (block_of[cols] >= 0).any():
            raise ValueError(f"block {k} shares columns with an earlier block")
        block_of[cols] = k
        columns.append(cols)
    rest = np.flatnonzero(block_of < 0)
    if rest.size:
        block_of[rest] = len(columns)
        columns.append(rest)
    lengths = np.diff(A.indptr)
    full = np.flatnonzero(lengths > 0)
    owner = block_of[A.indices]
    lo = np.full(m, -1, np.int64)
    hi = np.full(m, -1, np.int64)
    if full.size:
        lo[full] = np.minimum.reduceat(owner, A.indptr[full])
        hi[full] = np.maximum.reduceat(owner, A.indptr[full])
    linking = np.flatnonzero((lengths > 0) & (lo != hi))
    inside = np.flatnonzero((lengths > 0) & (lo == hi))
    return Decomposition(
        linking.astype(np.int64),
        columns,
        [inside[lo[inside] == k].astype(np.int64) for k in range(len(columns))],
    )


def time_decomposition(mip, max_linking_share=0.6, max_block_share=0.7):
    """A ``Decomposition`` by period, or ``None``: the columns of each
    family with a time-like index (``jaddle_lns.name_structure``, from the
    model's column names) go to the block of their period; the rows that
    join periods (``x[b,t] <= x[b,t+1]``, stock balances) are the linking
    rows, and each period's rows (its capacities, its precedences) stay in
    its block. Columns of no such family form one more block. Accepted with
    at least two periods, at most ``max_linking_share`` of the rows linking
    and no block over ``max_block_share`` of the columns. On rmine11 each
    period's block is a precedence-constrained knapsack."""
    from . import jaddle_lns

    names = getattr(mip, "col_names", None)
    if not names:
        return None
    structure = jaddle_lns.name_structure(mip)
    if not structure.named or not structure.time:
        return None
    n = mip.c.size
    period = np.full(n, -1, np.int64)
    for family in structure.families:
        found = structure.time.get(family.name)
        if found is None:
            continue
        d = found[0]
        unset = period[family.cols] < 0
        period[family.cols[unset]] = family.idx[unset, d]
    values = np.unique(period[period >= 0])
    if values.size < 2:
        return None
    blocks = [np.flatnonzero(period == v) for v in values]
    decomposition = decomposition_from_partition(mip, blocks)
    m = mip.A.shape[0]
    if decomposition.linking.size > max_linking_share * m:
        return None
    if max(b.size for b in decomposition.blocks) > max_block_share * n:
        return None
    return decomposition


def find_decomposition(mip, decomposition=None):
    """``decomposition`` as a ``Decomposition``-like value: found by
    the best of ``jaddle_detect.detect`` (ranked for a Lagrangian) when
    ``None``, else ``jaddle_mip.linking_blocks``, else by period (``time_decomposition``;
    ``None`` if none finds one); detector names (a string or a list) take
    the best of those detectors; a ``jaddle_detect.Candidate`` its
    decomposition, kept when it has ``linking``, else read as a partition."""
    if decomposition is None:
        from . import jaddle_mip as jm

        from . import jaddle_detect

        # The detector first: its long-rows detector covers what
        # ``linking_blocks`` finds, and it ranks the rest for a Lagrangian.
        found = jaddle_detect.best_decomposition(mip, objective="lagrange")
        if found is None:
            found = jm.linking_blocks(mip)
        return found if found is not None else time_decomposition(mip)
    if isinstance(decomposition, (str, tuple)) or (
        isinstance(decomposition, list) and decomposition
        and all(isinstance(d, str) for d in decomposition)
    ):
        from . import jaddle_detect

        names = [decomposition] if isinstance(decomposition, str) else list(decomposition)
        return jaddle_detect.best_decomposition(mip, detectors=names, objective="lagrange")
    if hasattr(decomposition, "decomposition"):  # a jaddle_detect.Candidate
        return decomposition.decomposition
    if hasattr(decomposition, "linking"):
        return decomposition
    return decomposition_from_partition(mip, decomposition)


def _box_min(r, lower, upper):
    """``min r.x`` over the box, ``-inf`` when unbounded."""
    with np.errstate(invalid="ignore"):
        terms = np.where(r > 0, r * lower, np.where(r < 0, r * upper, 0.0))
    terms = np.nan_to_num(terms, nan=0.0, posinf=np.inf, neginf=-np.inf)
    return float(terms.sum())


class _Block:
    """One block's subproblem, a HiGHS model kept across evaluations."""

    def __init__(self, mip, cols, rows, lower, upper, time_limit):
        import highspy

        self.cols = cols
        self.rows = rows
        self.lower = np.asarray(lower[cols], np.float64)
        self.upper = np.asarray(upper[cols], np.float64)
        self.integral = mip.integrality[cols]
        self.time_limit = time_limit
        self.highs = None
        self.box = (self.lower, self.upper)  # the bounds the model has now
        if rows.size == 0:
            return  # a box: solved in closed form
        sub = sp.csc_matrix(mip.A[rows][:, cols]).astype(np.float64)
        sub.sort_indices()
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = cols.size, rows.size
        lp.col_cost_ = np.asarray(mip.c[cols], dtype=np.float64)
        lp.col_lower_ = self.lower.copy()
        lp.col_upper_ = self.upper.copy()
        lp.row_lower_ = mip.row_lower[rows].astype(np.float64)
        lp.row_upper_ = mip.row_upper[rows].astype(np.float64)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = sub.indptr
        lp.a_matrix_.index_ = sub.indices
        lp.a_matrix_.value_ = sub.data
        lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = cols.size, rows.size
        if self.integral.any():
            VT = highspy.HighsVarType
            lp.integrality_ = [
                VT.kInteger if f else VT.kContinuous for f in self.integral
            ]
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("mip_rel_gap", 0.0)
        from . import jaddle_mip as jm

        h.setOptionValue("presolve_rule_off", jm._HIGHS_PRESOLVE_RULE_OFF)
        h.passModel(lp)
        self.highs = h

    def _set_box(self, lower, upper):
        if np.array_equal(lower, self.box[0]) and np.array_equal(upper, self.box[1]):
            return
        self.highs.changeColsBounds(
            lower.size, np.arange(lower.size, dtype=np.int32), lower, upper
        )
        self.box = (lower, upper)

    def solve(self, cost, deadline, lower=None, upper=None):
        """``(dual bound, point, exact)`` of ``min cost.x`` over the block
        (within ``lower``/``upper``, block-local, default its own box). The
        bound is ``inf`` when the block has no point, ``-inf`` when it is
        unbounded below or HiGHS finds no bound in time; ``point`` is
        ``None`` without a solution."""
        lower = self.lower if lower is None else lower
        upper = self.upper if upper is None else upper
        if np.any(lower > upper):
            return np.inf, None, True
        if self.highs is None:
            value = _box_min(cost, lower, upper)
            if not np.isfinite(value):
                return -np.inf, None, False
            x = np.where(cost > 0, lower, np.where(cost < 0, upper, 0.0))
            x = np.clip(np.where(np.isfinite(x), x, 0.0), lower, upper)
            x = np.where(np.isfinite(x), x, np.where(np.isfinite(lower), lower, upper))
            return value, x, True
        import highspy

        h = self.highs
        self._set_box(lower, upper)
        h.changeColsCost(cost.size, np.arange(cost.size, dtype=np.int32), cost)
        left = deadline - time.monotonic()
        if self.time_limit:
            left = min(left, self.time_limit)
        h.setOptionValue("time_limit", h.getRunTime() + max(left, 1e-3))
        h.run()
        status = h.getModelStatus()
        info = h.getInfo()
        MS = highspy.HighsModelStatus
        if status == MS.kInfeasible:
            return np.inf, None, True
        if status in (MS.kUnbounded, MS.kUnboundedOrInfeasible):
            return -np.inf, None, False
        sol = h.getSolution()
        point = np.asarray(sol.col_value, dtype=np.float64) if sol.value_valid else None
        if self.integral.any():
            bound = float(info.mip_dual_bound)
            if not np.isfinite(bound):
                return -np.inf, point, False
            return bound, point, status == MS.kOptimal
        if status == MS.kOptimal:
            return float(info.objective_function_value), point, True
        return -np.inf, point, False


class _BatchedGroup:
    """Blocks with one sparsity pattern, their LP relaxations solved as
    one batched JAX LP (``jaddle_linear.make_solver`` under ``vmap``).
    ``bounds(costs)`` returns each member's valid LP lower bound (from its
    duals: ``-y.b`` plus the box minimum of ``c + A'y``) and LP point."""

    def __init__(self, members, lps, max_epochs, tol):
        import jax
        import jax.numpy as jnp

        from . import jaddle_linear as jl

        self.members = members  # indices into the dual's block list
        self.lps, self.max_epochs, self.tol = lps, max_epochs, tol
        self.solve = None  # compiled on first use

    def _build(self):
        import jax
        import jax.numpy as jnp

        from . import jaddle_linear as jl

        lps, max_epochs, tol = self.lps, self.max_epochs, self.tol
        template = jl.to_jaddle_sparse(lps[0])
        values = [jl.to_jaddle_sparse(lp).values() for lp in lps]
        self.template = template
        self.base = jl.LPValues(
            *[jnp.stack([jnp.asarray(getattr(v, f)) for v in values]) for f in jl.LPValues._fields]
        )
        self.A_eq = [sp.csr_matrix(lp.A_eq) for lp in lps]
        self.A_ineq = [sp.csr_matrix(lp.A_ineq) for lp in lps]
        self.b_eq = [np.asarray(lp.b_eq, np.float64) for lp in lps]
        self.b_ineq = [np.asarray(lp.b_ineq, np.float64) for lp in lps]
        self.lower = [np.asarray(lp.lower_bounds, np.float64) for lp in lps]
        self.upper = [np.asarray(lp.upper_bounds, np.float64) for lp in lps]
        solver = jl.make_solver(
            template.with_values,
            max_epochs=max_epochs,
            primal_feasibility_tolerance=tol,
            dual_feasibility_tolerance=tol,
            dual_gap_tolerance=tol,
        )
        self.solve = jax.jit(jax.vmap(solver))

    def bounds(self, costs):
        import jax.numpy as jnp

        if self.solve is None:
            self._build()

        batch = self.base._replace(c=jnp.asarray(np.stack(costs), self.base.c.dtype))
        out = self.solve(batch)
        y_eq = np.asarray(out.solution.dual_eq, np.float64)
        y_in = np.asarray(out.solution.dual_ineq, np.float64)
        x = np.asarray(out.solution.primal, np.float64)
        values = []
        for k, cost in enumerate(costs):
            ye = y_eq[k, : self.b_eq[k].size]
            yi = np.maximum(y_in[k, : self.b_ineq[k].size], 0.0)
            r = cost + self.A_eq[k].T @ ye + self.A_ineq[k].T @ yi
            values.append(
                -float(ye @ self.b_eq[k]) - float(yi @ self.b_ineq[k])
                + _box_min(r, self.lower[k], self.upper[k])
            )
        return values, [np.clip(x[k, : costs[k].size], self.lower[k], self.upper[k]) for k in range(len(costs))]


def _block_lp(mip, cols, rows, lower, upper):
    """A block's LP relaxation as a Jaddle ``LP`` (its equality rows, then
    its ``<=`` rows)."""
    from . import jaddle_linear as jl

    sub = sp.csr_matrix(mip.A[rows][:, cols]).astype(np.float64)
    eq = rows < mip.n_eq
    return jl.LP(
        c=np.asarray(mip.c[cols], np.float64),
        A_eq=sp.csc_matrix(sub[eq]),
        b_eq=mip.row_upper[rows[eq]].astype(np.float64),
        A_ineq=sp.csc_matrix(sub[~eq]),
        b_ineq=mip.row_upper[rows[~eq]].astype(np.float64),
        lower_bounds=np.asarray(lower[cols], np.float64),
        upper_bounds=np.asarray(upper[cols], np.float64),
    )


class LagrangeDual:
    """
    The Lagrangian dual of ``mip`` over a decomposition: the block
    subproblems (HiGHS models, kept) and, with ``batched``, the batched LP
    groups. ``lower``/``upper``: the box (default the MIP's).

    ``batched``: ``"auto"`` (groups of at least ``min_group`` blocks with
    one sparsity pattern, when there are any), ``True`` (every pattern,
    even a group of one) or ``False``. ``threads``: workers for the HiGHS
    subproblems (default one a block, at most the CPU count).
    """

    def __init__(
        self,
        mip,
        decomposition,
        lower=None,
        upper=None,
        block_time_limit=None,
        threads=None,
        batched="auto",
        min_group=4,
        batch_epochs=2000,
        batch_tol=1e-6,
    ):
        self.mip = mip
        self.decomposition = decomposition
        self.lower = np.asarray(mip.lower if lower is None else lower, np.float64)
        self.upper = np.asarray(mip.upper if upper is None else upper, np.float64)
        self.linking = np.asarray(decomposition.linking, dtype=np.int64)
        self.A_L = sp.csr_matrix(mip.A[self.linking])
        self.b_L = mip.row_upper[self.linking].astype(np.float64)
        self.equality = self.linking < mip.n_eq
        self.blocks = [
            _Block(mip, np.asarray(c, np.int64), np.asarray(r, np.int64),
                   self.lower, self.upper, block_time_limit)
            for c, r in zip(decomposition.blocks, decomposition.block_rows)
        ]
        self.pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=threads or max(1, min(len(self.blocks), os.cpu_count() or 1))
        )
        self.groups = []
        if batched:
            self.groups = self._make_groups(1 if batched is True else min_group,
                                            batch_epochs, batch_tol)
        self.grouped = {k for g in self.groups for k in g.members}

    @property
    def size(self):
        return self.linking.size

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)

    def _make_groups(self, min_group, epochs, tol):
        patterns = collections.defaultdict(list)
        for k, b in enumerate(self.blocks):
            if b.highs is None:
                continue
            sub = sp.csr_matrix(self.mip.A[b.rows][:, b.cols])
            sub.sort_indices()
            eq = tuple(b.rows < self.mip.n_eq)
            key = (b.cols.size, eq, sub.indptr.tobytes(), sub.indices.tobytes())
            patterns[key].append(k)
        groups = []
        for members in patterns.values():
            if len(members) < min_group:
                continue
            lps = [_block_lp(self.mip, self.blocks[k].cols, self.blocks[k].rows,
                             self.lower, self.upper) for k in members]
            groups.append(_BatchedGroup(members, lps, epochs, tol))
        return groups

    def project(self, lam):
        lam = np.asarray(lam, np.float64).copy()
        lam[~self.equality] = np.maximum(lam[~self.equality], 0.0)
        return lam

    def lp_values(self, reduced):
        """The batched groups' LP bounds and points: ``{block: (value, x)}``."""
        out = {}
        for g in list(self.groups):
            try:
                values, xs = g.bounds([reduced[self.blocks[k].cols] for k in g.members])
            except Exception:  # an LP the batched solver cannot take
                self.groups.remove(g)
                self.grouped -= set(g.members)
                continue
            out.update({k: (v, x) for k, v, x in zip(g.members, values, xs)})
        return out

    def evaluate(self, lam, deadline, lower=None, upper=None, exact=True,
                 cached=None, only=None):
        """``(L(lam) without the offset, x, all exact, per-block values)``
        over the box ``lower``/``upper`` (default the dual's). ``exact``
        False: the batched groups' blocks by their LP relaxation only.
        ``cached`` (per-block ``(value, x, exact)`` of an earlier
        evaluation at this ``lam``) and ``only`` (the blocks to solve
        again): every other block keeps its cached result."""
        reduced = self.mip.c + self.A_L.T @ lam
        lower = self.lower if lower is None else lower
        upper = self.upper if upper is None else upper
        todo = range(len(self.blocks)) if only is None else only
        results = list(cached) if cached is not None else [None] * len(self.blocks)
        lp = {}
        if not exact and self.groups and only is None:
            lp = self.lp_values(reduced)
            for k, (v, x) in lp.items():
                results[k] = (v, x, False)
        rest = [k for k in todo if k not in lp]

        def run(k):
            b = self.blocks[k]
            return b.solve(reduced[b.cols], deadline, lower[b.cols], upper[b.cols])

        for k, r in zip(rest, self.pool.map(run, rest)):
            results[k] = r
        # A block HiGHS did not close: its LP bound, when that is better.
        weak = [k for k in rest if not results[k][2] and k in self.grouped]
        if weak and only is None and lower is self.lower:
            lp = self.lp_values(reduced)
            for k in weak:
                if lp[k][0] > results[k][0]:
                    results[k] = (lp[k][0], results[k][1], False)
        values = np.array([r[0] for r in results])
        if np.isposinf(values).any():
            return np.inf, None, True, results
        value = float(values.sum()) - float(lam @ self.b_L)
        x = None
        if all(r[1] is not None for r in results):
            x = np.zeros(self.mip.c.size)
            for b, r in zip(self.blocks, results):
                x[b.cols] = r[1]
        return value, x, all(r[2] for r in results), results

    def ascend(self, lam=None, upper_bound=None, iterations=100, time_limit=60.0,
               step=2.0, patience=5, warmup=0, stop=None, on_improve=None,
               tol=1e-9, verbose=False):
        """Polyak subgradient ascent from ``lam`` (default zeros). Values
        are without the offset. ``upper_bound``: a float or a callable
        returning one (or ``None``), for the step and to stop early.
        ``warmup``: iterations on the batched LP relaxations first (when
        there are groups). ``stop``: a callable, true to stop. ``on_improve``:
        called with each new best ``LagrangeResult``."""
        started = time.monotonic()
        deadline = started + float(time_limit)
        m_L = self.size
        lam = np.zeros(m_L) if lam is None else np.asarray(lam, np.float64)
        if lam.shape != (m_L,):
            raise ValueError(f"lam has shape {lam.shape}, not ({m_L},)")
        lam = self.project(lam)
        ub = upper_bound if callable(upper_bound) else (lambda: upper_bound)

        best = -np.inf
        best_lam, best_x, best_exact = lam.copy(), None, False
        history = []
        factor = float(step)
        stall = 0
        warm = int(warmup) if self.groups else 0
        for it in range(int(iterations) + warm):
            if time.monotonic() >= deadline or (stop is not None and stop()):
                break
            exact_phase = it >= warm
            if it == warm and warm:
                factor, stall = float(step), 0  # the exact phase starts afresh
            value, x, exact, _ = self.evaluate(lam, deadline, exact=exact_phase)
            if np.isposinf(value):
                result = LagrangeResult(np.inf, lam, None, it + 1, history + [np.inf],
                                        True, time.monotonic() - started)
                if on_improve is not None:
                    on_improve(result)
                return result
            history.append(value)
            target_ub = ub()
            if value > best + tol * max(1.0, abs(best) if np.isfinite(best) else 1.0):
                best, best_lam, best_x, best_exact = value, lam.copy(), x, exact
                stall = 0
                if on_improve is not None:
                    on_improve(LagrangeResult(best, best_lam, best_x, it + 1, list(history),
                                              best_exact, time.monotonic() - started))
            else:
                stall += 1
                if stall >= patience:
                    factor *= 0.5
                    stall = 0
            if verbose:
                print(f"  lagrange {it:4d}  L {value:.6f}  best {best:.6f}  step {factor:.3g}"
                      + ("" if exact_phase else "  (batched LP)"))
            if target_ub is not None and best >= target_ub - tol * max(1.0, abs(target_ub)):
                break
            if x is None or not np.isfinite(value):
                if exact_phase:
                    break  # no subgradient to follow
                warm = it + 1
                continue
            g = self.A_L @ x - self.b_L
            # A <= row's multiplier at zero with slack has nothing to give.
            g[~self.equality & (lam <= 0) & (g < 0)] = 0.0
            norm = float(g @ g)
            if norm <= tol:
                if exact_phase:
                    break  # the block points satisfy the linking rows: L is optimal
                warm = it + 1
                continue
            target = (target_ub if target_ub is not None
                      else best + max(abs(best), 1.0) * 0.05)
            t = factor * max(target - value, tol) / norm
            lam = self.project(lam + t * g)
            if factor < 1e-6:
                if exact_phase:
                    break
                warm = it + 1
        return LagrangeResult(best, best_lam, best_x, len(history), history,
                              best_exact, time.monotonic() - started)

    def node_bound(self, lam, base, lower, upper, deadline):
        """``L(lam)`` (without the offset) over a node's box ``lower``/
        ``upper``, re-solving only the blocks whose columns that box
        changes from the dual's. ``base``: the per-block results of
        ``evaluate`` at ``lam`` over the dual's box. Returns
        ``(value, exact)``; ``inf`` when a block has no point in the box."""
        changed = [
            k for k, b in enumerate(self.blocks)
            if np.any(lower[b.cols] != self.lower[b.cols])
            or np.any(upper[b.cols] != self.upper[b.cols])
        ]
        if not changed:
            r = [x[0] for x in base]
            return float(np.sum(r)) - float(lam @ self.b_L), all(x[2] for x in base)
        value, _, exact, _ = self.evaluate(lam, deadline, lower, upper,
                                           cached=base, only=changed)
        return value, exact


def lagrange_bound(
    mip,
    decomposition=None,
    lam=None,
    upper_bound=None,
    iterations=100,
    time_limit=60.0,
    block_time_limit=None,
    step=2.0,
    patience=5,
    threads=None,
    batched="auto",
    warmup=0,
    lower=None,
    upper=None,
    offset=True,
    tol=1e-9,
    verbose=False,
):
    """
    The Lagrangian bound of ``mip`` over a block decomposition.

    ``decomposition``: ``None`` to find one (``jaddle_mip.linking_blocks``),
    a ``Decomposition`` / ``LinkingBlocks``, or a list of column arrays (a
    partition, ``decomposition_from_partition``). ``lam``: the starting
    multipliers, one per linking row (the root LP's duals of those rows
    are a good start: ``L`` then begins at the LP bound or above); default
    zeros. ``upper_bound``: an incumbent's value (same form as the result:
    with the offset unless ``offset=False``), for the Polyak step and to
    stop early once the bound reaches it. ``step``: the starting Polyak
    factor (halved after ``patience`` iterations with no new best).
    ``block_time_limit``: a cap per subproblem solve. ``batched`` and
    ``warmup``: see ``LagrangeDual`` and ``LagrangeDual.ascend``.
    ``lower``/``upper``: a box within the MIP's (default its bounds).

    Returns a ``LagrangeResult``, or ``None`` when no decomposition is
    found. The bound is valid whatever the time limits: a subproblem HiGHS
    does not close counts with its dual bound.
    """
    decomposition = find_decomposition(mip, decomposition)
    if decomposition is None:
        return None
    shift = float(mip.offset) if offset else 0.0
    dual = LagrangeDual(mip, decomposition, lower, upper, block_time_limit,
                        threads, batched)
    try:
        ub = None if upper_bound is None else float(upper_bound) - shift
        res = dual.ascend(lam, ub, iterations, time_limit, step, patience,
                          warmup, tol=tol, verbose=verbose)
    finally:
        dual.close()
    return res._replace(bound=res.bound + shift,
                        history=[h + shift for h in res.history])


def lagrange_repair(mip, decomposition, x, lower=None, upper=None, seconds=10.0,
                    tol=1e-6, max_free_share=0.5):
    """
    A feasible point from block solutions ``x`` (``LagrangeResult.x``), or
    ``None``: the blocks with a column in a linking row that ``x`` breaks
    are freed, every other block's integer columns are fixed at ``x``, and
    HiGHS solves the rest of the MIP for up to ``seconds``. When the broken
    rows touch more than ``max_free_share`` of the columns, nothing is
    tried. Returns ``(point, value without the offset)`` or ``None``.
    """
    import highspy

    from . import highs_helpers as hh

    lower = np.asarray(mip.lower if lower is None else lower, np.float64)
    upper = np.asarray(mip.upper if upper is None else upper, np.float64)
    x = np.clip(np.asarray(x, np.float64), lower, upper)
    is_int = mip.integrality
    x = np.where(is_int, np.round(x), x)
    linking = np.asarray(decomposition.linking, np.int64)
    activity = mip.A[linking] @ x
    broken = (activity > mip.row_upper[linking] + tol) | (
        activity < mip.row_lower[linking] - tol
    )
    free = np.zeros(x.size, bool)
    touched = np.zeros(x.size, bool)
    touched[mip.A[linking[broken]].indices] = True
    for cols in decomposition.blocks:
        if touched[cols].any():
            free[cols] = True
    if free.sum() > max_free_share * x.size:
        return None
    fix = is_int & ~free
    lo = np.where(fix, x, lower)
    up = np.where(fix, x, upper)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(seconds))
    from . import jaddle_mip as jm

    h.setOptionValue("presolve_rule_off", jm._HIGHS_PRESOLVE_RULE_OFF)
    h.passModel(hh.jaddle_lp_to_highs(mip.lp, is_int))
    n = x.size
    h.changeColsBounds(n, np.arange(n, dtype=np.int32), lo, up)
    h.run()
    sol = h.getSolution()
    if not sol.value_valid:
        return None
    point = np.asarray(sol.col_value, np.float64)
    if not mip.is_feasible(point, tol):
        return None
    return point, float(mip.c @ point)


class LagrangeLane:
    """
    The Lagrangian bound beside a branch-and-bound search, on a thread of
    its own (``solve(lagrange_bound=True)``). All values are without the
    offset; the search reads them on its own thread (``take``).

    First the root ascent from ``lam`` for up to ``seconds``: each new best
    goes to ``floor`` (a bound for the whole box). Then, once, a repair of
    the block solutions into a feasible point (``lagrange_repair``, up to
    ``repair_seconds``) when ``upper_bound()`` shows no incumbent or the
    point would beat it. Then node jobs: ``submit`` hands over the open
    nodes that hold the bound down as ``(key, lower, upper)``; each gets
    ``L`` at the best multipliers over its box (``LagrangeDual.node_bound``,
    at most ``node_seconds`` each), returned by ``take`` as
    ``(key, value)``.
    """

    def __init__(self, dual, lam, upper_bound, seconds, iterations=1000,
                 repair_seconds=10.0, node_seconds=1.0, warmup=0, log=None,
                 foreground=False):
        import threading

        self.dual = dual
        self.upper_bound = upper_bound
        self.seconds = float(seconds)
        self.iterations = int(iterations)
        self.repair_seconds = float(repair_seconds)
        self.node_seconds = float(node_seconds)
        self.warmup = int(warmup)
        self.log = log
        self.lock = threading.Lock()
        self.halt = threading.Event()
        self.jobs_ready = threading.Event()
        self.floor = -np.inf
        self.exact = False
        self.lam = None if lam is None else dual.project(lam)
        self.base = None  # per-block results at ``lam``, for node bounds
        self.x = None
        self.points = []
        self.node_results = []
        self.jobs = []
        self.phase = "root"
        self.stats = {"iterations": 0, "root_seconds": 0.0, "nodes": 0,
                      "nodes_raised": 0, "node_seconds": 0.0, "repairs": 0,
                      "repair_finds": 0, "infeasible": False}
        self.foreground = bool(foreground)
        if self.foreground:
            # The root ascent and the repair before returning (a serial,
            # repeatable search); the node jobs still on the thread.
            self._guard(self._root_and_repair)
        self.thread = threading.Thread(target=self._run, name="jaddle-lagrange", daemon=True)
        self.thread.start()

    # -- the search's side ---------------------------------------------------
    def idle(self):
        """Whether the lane waits for node jobs."""
        with self.lock:
            return self.phase == "nodes" and not self.jobs

    def submit(self, jobs):
        with self.lock:
            self.jobs = list(jobs)
        self.jobs_ready.set()

    def take(self):
        """``(floor, points, node results)`` since the last call."""
        with self.lock:
            points, self.points = self.points, []
            results, self.node_results = self.node_results, []
            return self.floor, points, results

    def running(self):
        return self.thread.is_alive()

    def shutdown(self, timeout=None):
        self.halt.set()
        self.jobs_ready.set()
        self.thread.join(timeout)
        self.dual.close()

    # -- the lane's side -----------------------------------------------------
    def _improve(self, result):
        with self.lock:
            if result.bound > self.floor:
                self.floor = result.bound
                self.exact = result.exact
        if self.log is not None:
            self.log(result)

    def _guard(self, work):
        try:
            return work()
        except Exception as error:  # the search goes on without the lane
            with self.lock:
                self.phase = f"failed: {error!r}"
            return False

    def _root_and_repair(self):
        self._root()
        if self.halt.is_set() or not np.isfinite(self.floor):
            with self.lock:
                self.phase = "done"
            return False
        self._repair()
        with self.lock:
            self.phase = "nodes"
        return True

    def _run(self):
        if not self.foreground and not self._guard(self._root_and_repair):
            return
        if self.phase == "nodes":
            self._guard(self._nodes)

    def _root(self):
        started = time.monotonic()
        res = self.dual.ascend(
            self.lam, self.upper_bound, self.iterations, self.seconds,
            warmup=self.warmup, stop=self.halt.is_set, on_improve=self._improve,
        )
        self.stats["iterations"] = res.iterations
        self.lam, self.x = res.lam, res.x
        if np.isposinf(res.bound):
            self.stats["infeasible"] = True
        # The blocks at the best multipliers, kept for the node bounds.
        if np.isfinite(res.bound) and not self.halt.is_set():
            _, _, _, self.base = self.dual.evaluate(
                self.lam, time.monotonic() + max(self.seconds, 1.0)
            )
        self.stats["root_seconds"] = time.monotonic() - started

    def _repair(self):
        if self.repair_seconds <= 0 or self.x is None:
            return
        self.stats["repairs"] += 1
        found = lagrange_repair(self.dual.mip, self.dual.decomposition, self.x,
                                self.dual.lower, self.dual.upper, self.repair_seconds)
        if found is None:
            return
        ub = self.upper_bound()
        if ub is None or found[1] < ub:
            self.stats["repair_finds"] += 1
            with self.lock:
                self.points.append(found[0])

    def _nodes(self):
        if self.base is None:
            return
        while not self.halt.is_set():
            self.jobs_ready.wait()
            self.jobs_ready.clear()
            with self.lock:
                jobs = list(self.jobs)
            for key, lower, upper, before in jobs:
                if self.halt.is_set():
                    return
                started = time.monotonic()
                value, _ = self.dual.node_bound(
                    self.lam, self.base, lower, upper, started + self.node_seconds
                )
                self.stats["nodes"] += 1
                self.stats["node_seconds"] += time.monotonic() - started
                if value > before:
                    self.stats["nodes_raised"] += 1
                    with self.lock:
                        self.node_results.append((key, value))
            with self.lock:
                self.jobs = []
