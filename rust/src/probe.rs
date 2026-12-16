//! Probing. `jaddle_mip.probe(backend="native")` uses it, and
//! `backend="auto"` picks it when the extension is built.
//!
//! Each side of a probe is propagated incrementally: only the rows of the
//! variables whose bounds changed are visited, in passes (the rows queued by
//! one pass are the next pass's), each row's activity recomputed from the
//! box when it is visited. A side's changes are logged and undone after it.
//! The rules are `BoundPropagator`'s: the same bound from each row, integer
//! bounds rounded, only clear improvements of a sane size kept, and the
//! same infeasibility tests.

use numpy::PyArrayMethods;
use pyo3::prelude::*;

use crate::common::*;

const INF: f64 = f64::INFINITY;

#[derive(Clone, Copy)]
struct Rows<'a> {
    row_ptr: Ix<'a>,
    row_col: Ix<'a>,
    row_val: &'a [f64],
    col_ptr: Ix<'a>,
    col_row: Ix<'a>,
    row_lower: &'a [f64],
    row_upper: &'a [f64],
    is_int: &'a [bool],
    max_passes: i64,
    tol: f64,
    round_slack: f64,
}

/// `jaddle_mip._probe_split` of one variable.
#[inline(always)]
fn split_of(lo: f64, up: f64) -> f64 {
    let (lo_ok, up_ok) = (lo.is_finite(), up.is_finite());
    if lo_ok && up_ok {
        return pymin((0.5 * (lo + up)).floor(), up - 1.0);
    }
    if lo_ok {
        return lo;
    }
    if up_ok {
        return up - 1.0;
    }
    0.0
}

/// Scratch for the propagations and the log of changed bounds.
struct Work {
    queued: Vec<bool>,
    cur: Vec<usize>,
    nxt: Vec<usize>,
    mark: Vec<i64>,
    log_var: Vec<usize>,
    log_lo: Vec<f64>,
    log_up: Vec<f64>,
    n_log: usize,
}

impl Work {
    fn new(n: usize, m: usize) -> Self {
        Work {
            queued: vec![false; m],
            cur: vec![0; m],
            nxt: vec![0; m],
            mark: vec![-1; n],
            log_var: vec![0; n],
            log_lo: vec![0.0; n],
            log_up: vec![0.0; n],
            n_log: 0,
        }
    }

    /// Log `j`'s bounds the first time it changes under `stamp`.
    #[inline(always)]
    fn log(&mut self, j: usize, lower: &[f64], upper: &[f64], stamp: i64) {
        if self.mark[j] != stamp {
            self.mark[j] = stamp;
            self.log_var[self.n_log] = j;
            self.log_lo[self.n_log] = lower[j];
            self.log_up[self.n_log] = upper[j];
            self.n_log += 1;
        }
    }
}

/// Row `i`'s least and largest finite activity and the counts of infinite
/// contributions to each.
fn row_activity(p: Rows, i: usize, lower: &[f64], upper: &[f64]) -> (f64, f64, i64, i64) {
    let (mut min_act, mut max_act, mut n_min, mut n_max) = (0.0, 0.0, 0, 0);
    for k in p.row_ptr.at(i)..p.row_ptr.at(i + 1) {
        let a = p.row_val[k];
        let j = p.row_col.at(k);
        let (min_c, max_c) = if a > 0.0 {
            (a * lower[j], a * upper[j])
        } else {
            (a * upper[j], a * lower[j])
        };
        if min_c.is_finite() {
            min_act += min_c;
        } else {
            n_min += 1;
        }
        if max_c.is_finite() {
            max_act += max_c;
        } else {
            n_max += 1;
        }
    }
    (min_act, max_act, n_min, n_max)
}

/// Whether the row's whole activity range misses its bounds.
#[inline(always)]
fn missed(min_act: f64, max_act: f64, n_min: i64, n_max: i64, rl: f64, ru: f64, tol: f64) -> bool {
    (n_min == 0 && min_act > ru + tol * (1.0 + ru.abs()))
        || (n_max == 0 && max_act < rl - tol * (1.0 + rl.abs()))
}

/// Propagate from the variables `seeds` (whose bounds just changed) in
/// place, logging each changed variable once under `stamp`. Returns
/// whether the box is infeasible. `work.queued` is all false on entry and
/// on return.
fn propagate_from(
    p: Rows,
    lower: &mut [f64],
    upper: &mut [f64],
    seeds: &[usize],
    w: &mut Work,
    stamp: i64,
) -> bool {
    let mut n_next = 0usize;
    for &j in seeds {
        for k in p.col_ptr.at(j)..p.col_ptr.at(j + 1) {
            let i = p.col_row.at(k);
            if !w.queued[i] {
                w.queued[i] = true;
                w.nxt[n_next] = i;
                n_next += 1;
            }
        }
    }
    let mut passes = 0i64;
    while n_next > 0 {
        if passes >= p.max_passes {
            // The passes ran out with rows still queued: check them against
            // the final box, as the full sweep checks every row.
            let mut infeasible = false;
            for q in 0..n_next {
                let i = w.nxt[q];
                w.queued[i] = false;
                if !infeasible {
                    let (a, b, c, d) = row_activity(p, i, lower, upper);
                    infeasible = missed(a, b, c, d, p.row_lower[i], p.row_upper[i], p.tol);
                }
            }
            return infeasible;
        }
        passes += 1;
        let n_cur = n_next;
        for q in 0..n_cur {
            w.cur[q] = w.nxt[q];
            w.queued[w.cur[q]] = false;
        }
        n_next = 0;
        for q in 0..n_cur {
            let i = w.cur[q];
            let (rl, ru) = (p.row_lower[i], p.row_upper[i]);
            let (min_act, max_act, n_min, n_max) = row_activity(p, i, lower, upper);
            if missed(min_act, max_act, n_min, n_max, rl, ru, p.tol) {
                for r in 0..n_next {
                    w.queued[w.nxt[r]] = false;
                }
                return true;
            }
            for k in p.row_ptr.at(i)..p.row_ptr.at(i + 1) {
                let a = p.row_val[k];
                let j = p.row_col.at(k);
                let (lo, up) = (lower[j], upper[j]);
                let (min_c, max_c) = if a > 0.0 { (a * lo, a * up) } else { (a * up, a * lo) };
                // The rest of the row's activity, this entry left out.
                let rest_min = if !min_c.is_finite() {
                    if n_min == 1 { min_act } else { -INF }
                } else if n_min == 0 {
                    min_act - min_c
                } else {
                    -INF
                };
                let rest_max = if !max_c.is_finite() {
                    if n_max == 1 { max_act } else { INF }
                } else if n_max == 0 {
                    max_act - max_c
                } else {
                    INF
                };
                let mut from_upper = (ru - rest_min) / a;
                let mut from_lower = (rl - rest_max) / a;
                let sign = if a > 0.0 {
                    1.0
                } else if a < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                if from_upper.is_nan() {
                    from_upper = INF * sign;
                }
                if from_lower.is_nan() {
                    from_lower = -INF * sign;
                }
                let (mut nu, mut nl) = if a > 0.0 {
                    (from_upper, from_lower)
                } else {
                    (from_lower, from_upper)
                };
                if p.is_int[j] {
                    nu = (nu + p.round_slack).floor();
                    nl = (nl - p.round_slack).ceil();
                }
                let mut changed = false;
                // Only clear improvements of a sane size.
                if nu.abs() < 1e12 && (!up.is_finite() || nu < up - p.tol * (1.0 + up.abs())) {
                    w.log(j, lower, upper, stamp);
                    upper[j] = nu;
                    changed = true;
                }
                if nl.abs() < 1e12 && (!lo.is_finite() || nl > lo + p.tol * (1.0 + lo.abs())) {
                    w.log(j, lower, upper, stamp);
                    lower[j] = nl;
                    changed = true;
                }
                if !changed {
                    continue;
                }
                if lower[j] > upper[j] {
                    if p.is_int[j] || lower[j] > upper[j] + p.tol * (1.0 + upper[j].abs()) {
                        for r in 0..n_next {
                            w.queued[w.nxt[r]] = false;
                        }
                        return true;
                    }
                    // Continuous bounds crossed by rounding error: meet in
                    // the middle.
                    let mid = 0.5 * (lower[j] + upper[j]);
                    lower[j] = mid;
                    upper[j] = mid;
                }
                for kk in p.col_ptr.at(j)..p.col_ptr.at(j + 1) {
                    let r = p.col_row.at(kk);
                    if !w.queued[r] {
                        w.queued[r] = true;
                        w.nxt[n_next] = r;
                        n_next += 1;
                    }
                }
            }
        }
    }
    false
}

struct ChunkOut {
    infeasible: bool,
    consumed: i64,
    useless: i64,
    var: Vec<i64>,
    split: Vec<f64>,
    empty: Vec<bool>,
    ptr: Vec<i64>,
    idx: Vec<i64>,
    lo: Vec<f64>,
    up: Vec<f64>,
}

fn probe_chunk_k(
    p: Rows,
    order: Ix,
    lower: &mut [f64],
    upper: &mut [f64],
    useless: i64,
    max_useless: i64,
) -> ChunkOut {
    let (n, m) = (lower.len(), p.row_lower.len());
    let mut w = Work::new(n, m);
    let mut down_mark = vec![-1i64; n];
    let mut down_lo = vec![0.0; n];
    let mut down_up = vec![0.0; n];
    let mut seeds: Vec<usize> = Vec::with_capacity(n);
    let mut o = ChunkOut {
        infeasible: false,
        consumed: 0,
        useless,
        var: Vec::new(),
        split: Vec::new(),
        empty: Vec::new(),
        ptr: vec![0],
        idx: Vec::new(),
        lo: Vec::new(),
        up: Vec::new(),
    };
    let mut stamp = 0i64;
    for t in 0..order.len() {
        if max_useless >= 0 && o.useless >= max_useless {
            break;
        }
        o.consumed = t as i64 + 1;
        let v = order.at(t);
        if lower[v] >= upper[v] {
            continue;
        }
        let split = split_of(lower[v], upper[v]);
        let p_id = o.var.len();
        let mut side_empty = [false; 2];
        for side in 0..2 {
            stamp += 1;
            w.n_log = 0;
            w.log(v, lower, upper, stamp);
            if side == 0 {
                upper[v] = pymin(upper[v], split);
            } else {
                lower[v] = pymax(lower[v], split + 1.0);
            }
            let empty = propagate_from(p, lower, upper, &[v], &mut w, stamp);
            side_empty[side] = empty;
            if !empty {
                for q in 0..w.n_log {
                    let j = w.log_var[q];
                    o.idx.push(j as i64);
                    o.lo.push(lower[j]);
                    o.up.push(upper[j]);
                    if side == 0 {
                        down_mark[j] = p_id as i64;
                        down_lo[j] = lower[j];
                        down_up[j] = upper[j];
                    }
                }
            }
            o.ptr.push(o.idx.len() as i64);
            for q in 0..w.n_log {
                // undo the side
                let j = w.log_var[q];
                lower[j] = w.log_lo[q];
                upper[j] = w.log_up[q];
            }
        }
        o.var.push(v as i64);
        o.split.push(split);
        o.empty.extend_from_slice(&side_empty);
        let (down_empty, up_empty) = (side_empty[0], side_empty[1]);
        if down_empty && up_empty {
            o.infeasible = true;
            break;
        }
        // What holds everywhere: the feasible side's box when the other is
        // empty, else the hull of the two.
        seeds.clear();
        let base = 2 * p_id;
        if down_empty || up_empty {
            let side = if down_empty { 1 } else { 0 };
            for q in o.ptr[base + side] as usize..o.ptr[base + side + 1] as usize {
                let j = o.idx[q] as usize;
                let mut changed = false;
                if o.lo[q] > lower[j] {
                    lower[j] = o.lo[q];
                    changed = true;
                }
                if o.up[q] < upper[j] {
                    upper[j] = o.up[q];
                    changed = true;
                }
                if changed {
                    seeds.push(j);
                }
            }
        } else {
            for q in o.ptr[base + 1] as usize..o.ptr[base + 2] as usize {
                let j = o.idx[q] as usize;
                if down_mark[j] != p_id as i64 {
                    continue;
                }
                let nl = pymin(down_lo[j], o.lo[q]);
                let nu = pymax(down_up[j], o.up[q]);
                let mut changed = false;
                if nl > lower[j] {
                    lower[j] = nl;
                    changed = true;
                }
                if nu < upper[j] {
                    upper[j] = nu;
                    changed = true;
                }
                if changed {
                    seeds.push(j);
                }
            }
        }
        if !seeds.is_empty() {
            stamp += 1;
            w.n_log = 0;
            if propagate_from(p, lower, upper, &seeds, &mut w, stamp) {
                o.infeasible = true;
                break;
            }
        }
        let learned = o.ptr[base + 1] - o.ptr[base] > 1 || o.ptr[base + 2] - o.ptr[base + 1] > 1;
        o.useless = if !seeds.is_empty() || learned { 0 } else { o.useless + 1 };
    }
    o
}

#[allow(clippy::too_many_arguments)]
fn rows_of<'a>(
    row_ptr: &'a IxArr,
    row_col: &'a IxArr,
    row_val: &'a numpy::PyReadonlyArray1<f64>,
    col_ptr: &'a IxArr,
    col_row: &'a IxArr,
    row_lower: &'a numpy::PyReadonlyArray1<f64>,
    row_upper: &'a numpy::PyReadonlyArray1<f64>,
    is_int: &'a numpy::PyReadonlyArray1<bool>,
    max_passes: i64,
    tol: f64,
    round_slack: f64,
) -> Rows<'a> {
    Rows {
        row_ptr: row_ptr.view(),
        row_col: row_col.view(),
        row_val: slice(row_val),
        col_ptr: col_ptr.view(),
        col_row: col_row.view(),
        row_lower: slice(row_lower),
        row_upper: slice(row_upper),
        is_int: slice(is_int),
        max_passes,
        tol,
        round_slack,
    }
}

/// Propagate in place from the variables `seeds` (whose bounds changed).
/// Returns whether the box is infeasible.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn propagate(
    py: Python<'_>,
    row_ptr: &Bound<'_, PyAny>,
    row_col: &Bound<'_, PyAny>,
    row_val: &Bound<'_, PyAny>,
    col_ptr: &Bound<'_, PyAny>,
    col_row: &Bound<'_, PyAny>,
    row_lower: &Bound<'_, PyAny>,
    row_upper: &Bound<'_, PyAny>,
    is_int: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    seeds: &Bound<'_, PyAny>,
    max_passes: i64,
    tol: f64,
    round_slack: f64,
) -> PyResult<bool> {
    let (rp, rc, rv, cp, cr) = (ixs(row_ptr)?, ixs(row_col)?, f64s(row_val)?, ixs(col_ptr)?, ixs(col_row)?);
    let (rl, ru, ii) = (f64s(row_lower)?, f64s(row_upper)?, bools(is_int)?);
    let (mut lower, mut upper, seeds) = (rw::<f64>(lower, "lower")?, rw::<f64>(upper, "upper")?, ixs(seeds)?);
    let p = rows_of(&rp, &rc, &rv, &cp, &cr, &rl, &ru, &ii, max_passes, tol, round_slack);
    let (lower, upper, seeds) = (slice_mut(&mut lower), slice_mut(&mut upper), seeds.view());
    Ok(py.detach(|| {
        let seeds: Vec<usize> = (0..seeds.len()).map(|k| seeds.at(k)).collect();
        let mut w = Work::new(lower.len(), p.row_lower.len());
        propagate_from(p, lower, upper, &seeds, &mut w, 0)
    }))
}

/// `jaddle_mip.probe` over the variables `order`, in order, with the box
/// `lower`/`upper` tightened in place. Returns `(infeasible, consumed,
/// probed, useless, var, split, empty, ptr, idx, lo, up)`: the variables of
/// `order` gone through, those probed, and for probe `p` and side `s` (0:
/// `x <= split`) whether it is empty and, when it is not, its implications
/// `idx`/`lo`/`up` over `ptr[2p + s]:ptr[2p + s + 1]`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn probe_chunk<'py>(
    py: Python<'py>,
    order: &Bound<'py, PyAny>,
    row_ptr: &Bound<'py, PyAny>,
    row_col: &Bound<'py, PyAny>,
    row_val: &Bound<'py, PyAny>,
    col_ptr: &Bound<'py, PyAny>,
    col_row: &Bound<'py, PyAny>,
    row_lower: &Bound<'py, PyAny>,
    row_upper: &Bound<'py, PyAny>,
    is_int: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    max_passes: i64,
    tol: f64,
    round_slack: f64,
    useless: i64,
    max_useless: i64,
) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
    let order = ixs(order)?;
    let (rp, rc, rv, cp, cr) = (ixs(row_ptr)?, ixs(row_col)?, f64s(row_val)?, ixs(col_ptr)?, ixs(col_row)?);
    let (rl, ru, ii) = (f64s(row_lower)?, f64s(row_upper)?, bools(is_int)?);
    let (mut lower, mut upper) = (rw::<f64>(lower, "lower")?, rw::<f64>(upper, "upper")?);
    let p = rows_of(&rp, &rc, &rv, &cp, &cr, &rl, &ru, &ii, max_passes, tol, round_slack);
    let (order, lower, upper) = (order.view(), slice_mut(&mut lower), slice_mut(&mut upper));
    let o = py.detach(|| probe_chunk_k(p, order, lower, upper, useless, max_useless));
    let probed = o.var.len();
    let empty = out(py, o.empty).reshape([probed, 2])?;
    (
        o.infeasible,
        o.consumed,
        probed as i64,
        o.useless,
        out(py, o.var),
        out(py, o.split),
        empty,
        out(py, o.ptr),
        out(py, o.idx),
        out(py, o.lo),
        out(py, o.up),
    )
        .into_pyobject(py)
}

pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(propagate, m)?)?;
    m.add_function(wrap_pyfunction!(probe_chunk, m)?)?;
    Ok(())
}
