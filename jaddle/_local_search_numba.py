"""
LP-free primal heuristics on the host, compiled with numba (optional:
``pip install jaddle[fast]``), on the scaled rows of
``jaddle_mip._jump_rows``.

``local_mip``: the feasibility phase of Local-MIP (Lin, Zou & Cai, CP 2024;
AIJ 2025). Where Feasibility Jump moves a variable to the weighted median
of its column's rows, Local-MIP's moves come from violated rows: a "tight
move" changes one variable of a violated row by just enough to satisfy it
(integers rounded far enough), clipped to the box. Each step samples up to
``_ROWS`` violated rows and up to ``_COLS`` of each one's variables (best
from multiple selection), scores each move by its exact drop in weighted
violation, and makes the best one that is not tabu. A variable that moved
up may not move down for ``3 + rand(10)`` steps, and the reverse. When no
move helps, the violated rows get heavier by 1 and the best tight move of
one random violated row is made anyway (a breakthrough move).

``shift_values``: the shift step of shift-and-propagate (Berthold & Hendel,
2014): each listed variable moves, in its box, to the value that leaves the
fewest of its rows violated (ties: least total violation), from among its
bounds, its current value and the tight values of its rows.
"""

import numba as nb
import numpy as np

from jaddle._jump_numba import _change, _set_member, _violation

_ROWS = 3  # violated rows sampled per step
_COLS = 50  # variables sampled per row
_EPS = 1e-9


@nb.njit(cache=True, inline="always")
def _tight(xj, a, act, lo, hi, lower, upper, is_int):
    """The value of a variable (now ``xj``, coefficient ``a``) that makes a
    row with activity ``act`` meet ``[lo, hi]``, in ``[lower, upper]``."""
    if act > hi:
        target = xj + (hi - act) / a
    elif act < lo:
        target = xj + (lo - act) / a
    else:
        return xj
    if is_int:
        if target > xj:
            target = np.ceil(target - _EPS)
        else:
            target = np.floor(target + _EPS)
    return min(max(target, lower), upper)


@nb.njit(cache=True, nogil=True)
def local_mip(
    x, w,
    row_ptr, row_col, row_val, col_ptr, col_row, col_val,
    row_lower, row_upper, tol, lower, upper, is_int,
    iterations, seed,
):
    """Up to ``iterations`` moves of Local-MIP's feasibility search from
    ``x`` (changed in place), with row weights ``w`` (in place). Returns
    ``(moves, feasible)``."""
    np.random.seed(seed)
    m = row_lower.shape[0]
    n = x.shape[0]
    act = np.zeros(m)
    for i in range(m):
        s = 0.0
        for p in range(row_ptr[i], row_ptr[i + 1]):
            s += row_val[p] * x[row_col[p]]
        act[i] = s
    items = np.empty(m, np.int64)
    pos = -np.ones(m, np.int64)
    count = 0
    for i in range(m):
        if _violation(act[i], row_lower[i], row_upper[i]) > tol[i]:
            count = _set_member(i, True, items, pos, count)
    no_up = np.zeros(n, np.int64)  # tabu: no increase before this step
    no_down = np.zeros(n, np.int64)
    for step in range(iterations):
        if count == 0:
            return step, True
        best_j, best_v, best_s = -1, 0.0, 0.0
        for _ in range(min(_ROWS, count)):
            i = items[np.random.randint(count)]
            start, end = row_ptr[i], row_ptr[i + 1]
            size = end - start
            for t in range(min(_COLS, size)):
                p = start + (np.random.randint(size) if size > _COLS else t)
                j = row_col[p]
                v = _tight(
                    x[j], row_val[p], act[i], row_lower[i], row_upper[i],
                    lower[j], upper[j], is_int[j],
                )
                if v == x[j]:
                    continue
                if (v > x[j] and step < no_up[j]) or (v < x[j] and step < no_down[j]):
                    continue
                score = -_change(
                    j, v, x, act, w, col_ptr, col_row, col_val, row_lower, row_upper
                )
                if best_j < 0 or score > best_s:
                    best_j, best_v, best_s = j, v, score
        if best_j < 0 or best_s <= 1e-12:
            # Stuck: weigh the violated rows, then a breakthrough move from
            # one of them (the best tight move, tabu or not).
            for k in range(count):
                w[items[k]] += 1.0
            i = items[np.random.randint(count)]
            best_j = -1
            for p in range(row_ptr[i], row_ptr[i + 1]):
                j = row_col[p]
                v = _tight(
                    x[j], row_val[p], act[i], row_lower[i], row_upper[i],
                    lower[j], upper[j], is_int[j],
                )
                if v == x[j]:
                    continue
                score = -_change(
                    j, v, x, act, w, col_ptr, col_row, col_val, row_lower, row_upper
                )
                if best_j < 0 or score > best_s:
                    best_j, best_v, best_s = j, v, score
            if best_j < 0:
                continue  # every variable of the row is at its bound
        j, v = best_j, best_v
        d = v - x[j]
        x[j] = v
        tenure = step + 3 + np.random.randint(10)
        if d > 0:
            no_down[j] = tenure
        else:
            no_up[j] = tenure
        for p in range(col_ptr[j], col_ptr[j + 1]):
            i = col_row[p]
            act[i] += col_val[p] * d
            bad = _violation(act[i], row_lower[i], row_upper[i]) > tol[i]
            count = _set_member(i, bad, items, pos, count)
    return iterations, count == 0


@nb.njit(cache=True, nogil=True)
def shift_values(
    cols, x, act,
    col_ptr, col_row, col_val, row_lower, row_upper, tol, lower, upper, is_int,
):
    """Shift each of ``cols`` in turn (``x`` and the activities ``act`` in
    place): see the module docstring."""
    for j in cols:
        if lower[j] >= upper[j]:
            d = lower[j] - x[j]
            if d != 0.0:
                x[j] = lower[j]
                for p in range(col_ptr[j], col_ptr[j + 1]):
                    act[col_row[p]] += col_val[p] * d
            continue
        xj = x[j]
        best_v, best_count, best_total = xj, 1 << 60, np.inf
        start, end = col_ptr[j], col_ptr[j + 1]
        # Candidates: the bounds, the current value, each row's tight value.
        for c in range(-3, end - start):
            if c == -3:
                v = xj
            elif c == -2:
                v = lower[j]
            elif c == -1:
                v = upper[j]
            else:
                p = start + c
                i = col_row[p]
                v = _tight(
                    xj, col_val[p], act[i], row_lower[i], row_upper[i],
                    lower[j], upper[j], is_int[j],
                )
            if not np.isfinite(v):
                continue
            d = v - xj
            bad, total = 0, 0.0
            for p in range(start, end):
                i = col_row[p]
                viol = _violation(act[i] + col_val[p] * d, row_lower[i], row_upper[i])
                if viol > tol[i]:
                    bad += 1
                    total += viol
            if bad < best_count or (bad == best_count and total < best_total - 1e-12):
                best_v, best_count, best_total = v, bad, total
        d = best_v - xj
        if d != 0.0:
            x[j] = best_v
            for p in range(start, end):
                act[col_row[p]] += col_val[p] * d
