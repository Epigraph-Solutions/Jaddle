//! Activity-based bound propagation. `jaddle_mip.BoundPropagator` uses it.
//!
//! The rules are `BoundPropagator.__call__`'s, step for step: each pass
//! computes every row's least and largest activity over the box (infinite
//! contributions counted apart), then every entry's implied bound on its
//! variable from the rest of its row, all from the same box. Integer bounds
//! are rounded, only clear improvements of a sane size are kept, and the
//! same infeasibility tests apply. The row sums add the entries in the same
//! (column-major) order as the numpy version's `bincount`, so both give the
//! same bounds bit for bit.

#[cfg(feature = "python")]
use numpy::PyArray1;
#[cfg(feature = "python")]
use pyo3::prelude::*;

use crate::common::*;

const INF: f64 = f64::INFINITY;

/// The CSC matrix, row bounds and integrality a propagation reads.
#[derive(Clone, Copy)]
pub(crate) struct Csc<'a> {
    pub(crate) rows: Ix<'a>,
    pub(crate) vals: &'a [f64],
    pub(crate) positive: &'a [bool],
    pub(crate) col_ptr: Ix<'a>,
    pub(crate) row_lower: &'a [f64],
    pub(crate) row_upper: &'a [f64],
    pub(crate) is_int: &'a [bool],
}

#[inline(always)]
pub(crate) fn contributions(a: f64, positive: bool, lo: f64, up: f64) -> (f64, f64) {
    if positive {
        (a * lo, a * up)
    } else {
        (a * up, a * lo)
    }
}

struct Activities {
    min_act: Vec<f64>,
    max_act: Vec<f64>,
    n_min_inf: Vec<i64>,
    n_max_inf: Vec<i64>,
}

/// Per-row least and largest finite activity and the counts of infinite
/// contributions to each, summed in entry order.
fn fill_activities(s: &mut Activities, p: Csc, lower: &[f64], upper: &[f64]) {
    s.min_act.fill(0.0);
    s.max_act.fill(0.0);
    s.n_min_inf.fill(0);
    s.n_max_inf.fill(0);
    let n = p.col_ptr.len() - 1;
    for j in 0..n {
        let (lo, up) = (lower[j], upper[j]);
        for k in p.col_ptr.at(j)..p.col_ptr.at(j + 1) {
            let i = p.rows.at(k);
            let (min_c, max_c) = contributions(p.vals[k], p.positive[k], lo, up);
            if min_c.is_finite() {
                s.min_act[i] += min_c;
            } else {
                s.n_min_inf[i] += 1;
            }
            if max_c.is_finite() {
                s.max_act[i] += max_c;
            } else {
                s.n_max_inf[i] += 1;
            }
        }
    }
}

fn activities(p: Csc, lower: &[f64], upper: &[f64]) -> Activities {
    let m = p.row_lower.len();
    let mut s = Activities {
        min_act: vec![0.0; m],
        max_act: vec![0.0; m],
        n_min_inf: vec![0; m],
        n_max_inf: vec![0; m],
    };
    fill_activities(&mut s, p, lower, upper);
    s
}

fn rows_missed(s: &Activities, row_lower: &[f64], row_upper: &[f64], tol: f64) -> bool {
    for i in 0..s.min_act.len() {
        let (ru, rl) = (row_upper[i], row_lower[i]);
        if s.n_min_inf[i] == 0 && s.min_act[i] > ru + tol * (1.0 + ru.abs()) {
            return true;
        }
        if s.n_max_inf[i] == 0 && s.max_act[i] < rl - tol * (1.0 + rl.abs()) {
            return true;
        }
    }
    false
}

/// The bounds `(ub, lb)` an entry with coefficient `a` implies on its
/// variable from the rest of its row (`min_c`/`max_c` its own
/// contributions).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn implied(
    a: f64,
    positive: bool,
    min_c: f64,
    max_c: f64,
    min_act: f64,
    max_act: f64,
    nmin: i64,
    nmax: i64,
    rl: f64,
    ru: f64,
    zero_sign: f64,
) -> (f64, f64) {
    // The rest of the row's activity, this entry left out.
    let rest_min = if !min_c.is_finite() {
        if nmin == 1 { min_act } else { -INF }
    } else if nmin == 0 {
        min_act - min_c
    } else {
        -INF
    };
    let rest_max = if !max_c.is_finite() {
        if nmax == 1 { max_act } else { INF }
    } else if nmax == 0 {
        max_act - max_c
    } else {
        INF
    };
    let mut from_upper = (ru - rest_min) / a; // a x <= ru - rest_min
    let mut from_lower = (rl - rest_max) / a; // a x >= rl - rest_max
    let sign = if a > 0.0 {
        1.0
    } else if a < 0.0 {
        -1.0
    } else {
        zero_sign
    };
    if from_upper.is_nan() {
        from_upper = INF * sign;
    }
    if from_lower.is_nan() {
        from_lower = -INF * sign;
    }
    if positive {
        (from_upper, from_lower)
    } else {
        (from_lower, from_upper)
    }
}

pub(crate) fn propagate_k(
    p: Csc,
    lower: &[f64],
    upper: &[f64],
    max_passes: i64,
    tol: f64,
    round_slack: f64,
) -> (Vec<f64>, Vec<f64>, bool) {
    let mut lower = lower.to_vec();
    let mut upper = upper.to_vec();
    let n = p.col_ptr.len() - 1;
    let mut new_lower = vec![0.0; n];
    let mut new_upper = vec![0.0; n];
    let m = p.row_lower.len();
    let mut s = Activities {
        min_act: vec![0.0; m],
        max_act: vec![0.0; m],
        n_min_inf: vec![0; m],
        n_max_inf: vec![0; m],
    };
    for _ in 0..max_passes.max(0) {
        fill_activities(&mut s, p, &lower, &upper);
        if rows_missed(&s, p.row_lower, p.row_upper, tol) {
            return (lower, upper, true);
        }
        for j in 0..n {
            let (lo, up) = (lower[j], upper[j]);
            let (mut best_up, mut best_lo) = (INF, -INF);
            for k in p.col_ptr.at(j)..p.col_ptr.at(j + 1) {
                let a = p.vals[k];
                let i = p.rows.at(k);
                let (min_c, max_c) = contributions(a, p.positive[k], lo, up);
                let (ub, lb) = implied(
                    a, p.positive[k], min_c, max_c, s.min_act[i], s.max_act[i], s.n_min_inf[i],
                    s.n_max_inf[i], p.row_lower[i], p.row_upper[i], 0.0,
                );
                if ub < best_up {
                    best_up = ub;
                }
                if lb > best_lo {
                    best_lo = lb;
                }
            }
            if p.col_ptr.at(j) == p.col_ptr.at(j + 1) {
                best_up = INF;
                best_lo = -INF;
            }
            if p.is_int[j] {
                best_up = (best_up + round_slack).floor();
                best_lo = (best_lo - round_slack).ceil();
            }
            new_upper[j] = best_up;
            new_lower[j] = best_lo;
        }
        // Keep only clear improvements of a sane size.
        let mut changed = false;
        for j in 0..n {
            let (up, lo) = (upper[j], lower[j]);
            let (nu, nl) = (new_upper[j], new_lower[j]);
            if nu.abs() < 1e12 && (!up.is_finite() || nu < up - tol * (1.0 + up.abs())) {
                upper[j] = nu;
                changed = true;
            }
            if nl.abs() < 1e12 && (!lo.is_finite() || nl > lo + tol * (1.0 + lo.abs())) {
                lower[j] = nl;
                changed = true;
            }
        }
        if !changed {
            return (lower, upper, false);
        }
        for j in 0..n {
            if lower[j] > upper[j] && p.is_int[j] {
                return (lower, upper, true);
            }
            if lower[j] > upper[j] + tol * (1.0 + upper[j].abs()) {
                return (lower, upper, true);
            }
        }
        // Continuous bounds crossed by rounding error: meet in the middle.
        for j in 0..n {
            if lower[j] > upper[j] {
                let mid = 0.5 * (lower[j] + upper[j]);
                lower[j] = mid;
                upper[j] = mid;
            }
        }
    }
    // The passes ran out right after a tightening: check the rows against
    // the final box too.
    let s = activities(p, &lower, &upper);
    let missed = rows_missed(&s, p.row_lower, p.row_upper, tol);
    (lower, upper, missed)
}

/// Queue of rows: a ring of length `m`.
struct Queue {
    queued: Vec<bool>,
    ring: Vec<usize>,
    head: usize,
    tail: usize,
}

impl Queue {
    fn push(&mut self, i: usize) {
        if !self.queued[i] {
            self.queued[i] = true;
            let m = self.ring.len();
            self.ring[self.tail % m] = i;
            self.tail += 1;
        }
    }
}

/// Compute row `i`'s activity lazily from its CSR slice.
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_row_act_lazy(
    i: usize,
    row_ptr: Ix,
    row_cols: Ix,
    row_vals: &[f64],
    lower: &[f64],
    upper: &[f64],
    s: &mut Activities,
    act_valid: &mut [bool],
) {
    let mut mn = 0.0_f64;
    let mut mx = 0.0_f64;
    let mut nmn = 0i64;
    let mut nmx = 0i64;
    for q in row_ptr.at(i)..row_ptr.at(i + 1) {
        let a = row_vals[q];
        let j = row_cols.at(q);
        let (cmin, cmax) = contributions(a, a > 0.0, lower[j], upper[j]);
        if cmin.is_finite() {
            mn += cmin;
        } else {
            nmn += 1;
        }
        if cmax.is_finite() {
            mx += cmax;
        } else {
            nmx += 1;
        }
    }
    s.min_act[i] = mn;
    s.max_act[i] = mx;
    s.n_min_inf[i] = nmn;
    s.n_max_inf[i] = nmx;
    act_valid[i] = true;
}

#[allow(clippy::too_many_arguments)]
fn propagate_changed_k(
    p: Csc,
    row_ptr: Ix,
    row_cols: Ix,
    row_vals: &[f64],
    lower: &[f64],
    upper: &[f64],
    changed: Ix,
    seed_rows: Ix,
    max_work: i64,
    tol: f64,
    round_slack: f64,
) -> (Vec<f64>, Vec<f64>, bool) {
    let mut lower = lower.to_vec();
    let mut upper = upper.to_vec();
    let m = p.row_lower.len();
    for j in 0..lower.len() {
        if lower[j] > upper[j] + tol * (1.0 + upper[j].abs()) {
            return (lower, upper, true);
        }
    }
    let mut s = Activities {
        min_act: vec![0.0; m],
        max_act: vec![0.0; m],
        n_min_inf: vec![0; m],
        n_max_inf: vec![0; m],
    };
    let mut act_valid = vec![false; m];
    let mut queue = Queue {
        queued: vec![false; m],
        ring: vec![0; m.max(1)],
        head: 0,
        tail: 0,
    };
    for q in 0..changed.len() {
        let j = changed.at(q);
        for k in p.col_ptr.at(j)..p.col_ptr.at(j + 1) {
            queue.push(p.rows.at(k));
        }
    }
    for q in 0..seed_rows.len() {
        queue.push(seed_rows.at(q));
    }
    let mut work = 0i64;
    while queue.head < queue.tail && work < max_work {
        let i = queue.ring[queue.head % queue.ring.len()];
        queue.head += 1;
        queue.queued[i] = false;
        if !act_valid[i] {
            compute_row_act_lazy(i, row_ptr, row_cols, row_vals, &lower, &upper, &mut s, &mut act_valid);
        }
        let (ru, rl) = (p.row_upper[i], p.row_lower[i]);
        if s.n_min_inf[i] == 0 && s.min_act[i] > ru + tol * (1.0 + ru.abs()) {
            return (lower, upper, true);
        }
        if s.n_max_inf[i] == 0 && s.max_act[i] < rl - tol * (1.0 + rl.abs()) {
            return (lower, upper, true);
        }
        for q in row_ptr.at(i)..row_ptr.at(i + 1) {
            work += 1;
            let j = row_cols.at(q);
            let a = row_vals[q];
            if a == 0.0 {
                continue;
            }
            let pos = a > 0.0;
            let (lo, up) = (lower[j], upper[j]);
            let (min_c, max_c) = contributions(a, pos, lo, up);
            let (mut ub, mut lb) = implied(
                a, pos, min_c, max_c, s.min_act[i], s.max_act[i], s.n_min_inf[i], s.n_max_inf[i],
                rl, ru, -1.0,
            );
            if p.is_int[j] {
                ub = (ub + round_slack).floor();
                lb = (lb - round_slack).ceil();
            }
            let (mut new_lo, mut new_up) = (lo, up);
            if ub.abs() < 1e12 && (!up.is_finite() || ub < up - tol * (1.0 + up.abs())) {
                new_up = ub;
            }
            if lb.abs() < 1e12 && (!lo.is_finite() || lb > lo + tol * (1.0 + lo.abs())) {
                new_lo = lb;
            }
            if new_lo == lo && new_up == up {
                continue;
            }
            if new_lo > new_up {
                if p.is_int[j] || new_lo > new_up + tol * (1.0 + new_up.abs()) {
                    lower[j] = new_lo;
                    upper[j] = new_up;
                    return (lower, upper, true);
                }
                let mid = 0.5 * (new_lo + new_up);
                new_lo = mid;
                new_up = mid;
            }
            lower[j] = new_lo;
            upper[j] = new_up;
            for k in p.col_ptr.at(j)..p.col_ptr.at(j + 1) {
                let r_i = p.rows.at(k);
                if act_valid[r_i] {
                    let (o_min, o_max) = contributions(p.vals[k], p.positive[k], lo, up);
                    let (c_min, c_max) = contributions(p.vals[k], p.positive[k], new_lo, new_up);
                    if o_min.is_finite() {
                        s.min_act[r_i] -= o_min;
                    } else {
                        s.n_min_inf[r_i] -= 1;
                    }
                    if c_min.is_finite() {
                        s.min_act[r_i] += c_min;
                    } else {
                        s.n_min_inf[r_i] += 1;
                    }
                    if o_max.is_finite() {
                        s.max_act[r_i] -= o_max;
                    } else {
                        s.n_max_inf[r_i] -= 1;
                    }
                    if c_max.is_finite() {
                        s.max_act[r_i] += c_max;
                    } else {
                        s.n_max_inf[r_i] += 1;
                    }
                }
                queue.push(r_i);
            }
        }
    }
    // Every row whose activity changed was queued, and checked when taken.
    (lower, upper, false)
}

#[cfg(feature = "python")]
type Box3<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, bool);

/// `BoundPropagator.__call__` on CSC arrays (`rows`/`vals` of the entries,
/// `col_ptr` the column starts). Returns new `(lower, upper, infeasible)`;
/// the inputs are not changed.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn propagate<'py>(
    py: Python<'py>,
    rows: &Bound<'py, PyAny>,
    vals: &Bound<'py, PyAny>,
    positive: &Bound<'py, PyAny>,
    col_ptr: &Bound<'py, PyAny>,
    row_lower: &Bound<'py, PyAny>,
    row_upper: &Bound<'py, PyAny>,
    is_int: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    max_passes: i64,
    tol: f64,
    round_slack: f64,
) -> PyResult<Box3<'py>> {
    let (rows, vals, positive, col_ptr) = (ixs(rows)?, f64s(vals)?, bools(positive)?, ixs(col_ptr)?);
    let (row_lower, row_upper, is_int) = (f64s(row_lower)?, f64s(row_upper)?, bools(is_int)?);
    let (lower, upper) = (f64s(lower)?, f64s(upper)?);
    let p = Csc {
        rows: rows.view(),
        vals: slice(&vals),
        positive: slice(&positive),
        col_ptr: col_ptr.view(),
        row_lower: slice(&row_lower),
        row_upper: slice(&row_upper),
        is_int: slice(&is_int),
    };
    let (lower, upper) = (slice(&lower), slice(&upper));
    let (lo, up, infeasible) =
        py.detach(|| propagate_k(p, lower, upper, max_passes, tol, round_slack));
    Ok((out(py, lo), out(py, up), infeasible))
}

/// Bound propagation from the rows of the `changed` columns (and
/// `seed_rows`) only, each tightening applied at once (its rows'
/// activities updated incrementally and requeued). Stops when no row is
/// queued, on infeasibility, or after `max_work` entry visits.
/// `row_ptr`/`row_cols`/`row_vals` are the rows in CSR. Returns new
/// `(lower, upper, infeasible)`; the inputs are not changed.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn propagate_changed<'py>(
    py: Python<'py>,
    rows: &Bound<'py, PyAny>,
    vals: &Bound<'py, PyAny>,
    positive: &Bound<'py, PyAny>,
    col_ptr: &Bound<'py, PyAny>,
    row_ptr: &Bound<'py, PyAny>,
    row_cols: &Bound<'py, PyAny>,
    row_vals: &Bound<'py, PyAny>,
    row_lower: &Bound<'py, PyAny>,
    row_upper: &Bound<'py, PyAny>,
    is_int: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    changed: &Bound<'py, PyAny>,
    seed_rows: &Bound<'py, PyAny>,
    max_work: i64,
    tol: f64,
    round_slack: f64,
) -> PyResult<Box3<'py>> {
    let (rows, vals, positive, col_ptr) = (ixs(rows)?, f64s(vals)?, bools(positive)?, ixs(col_ptr)?);
    let (row_ptr, row_cols, row_vals) = (ixs(row_ptr)?, ixs(row_cols)?, f64s(row_vals)?);
    let (row_lower, row_upper, is_int) = (f64s(row_lower)?, f64s(row_upper)?, bools(is_int)?);
    let (lower, upper, changed, seed_rows) = (f64s(lower)?, f64s(upper)?, ixs(changed)?, ixs(seed_rows)?);
    let p = Csc {
        rows: rows.view(),
        vals: slice(&vals),
        positive: slice(&positive),
        col_ptr: col_ptr.view(),
        row_lower: slice(&row_lower),
        row_upper: slice(&row_upper),
        is_int: slice(&is_int),
    };
    let (row_ptr, row_cols, row_vals) = (row_ptr.view(), row_cols.view(), slice(&row_vals));
    let (lower, upper, changed, seed_rows) = (slice(&lower), slice(&upper), changed.view(), seed_rows.view());
    let (lo, up, infeasible) = py.detach(|| {
        propagate_changed_k(
            p, row_ptr, row_cols, row_vals, lower, upper, changed, seed_rows, max_work, tol,
            round_slack,
        )
    });
    Ok((out(py, lo), out(py, up), infeasible))
}

#[cfg(feature = "python")]
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(propagate, m)?)?;
    m.add_function(wrap_pyfunction!(propagate_changed, m)?)?;
    Ok(())
}
