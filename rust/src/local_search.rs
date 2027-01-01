//! LP-free primal heuristics on the host, on the scaled rows of
//! `jaddle_mip._jump_rows`.
//!
//! `local_mip`: the feasibility phase of Local-MIP (Lin, Zou & Cai, CP
//! 2024; AIJ 2025). Moves come from violated rows: a "tight move" changes
//! one variable of a violated row by just enough to satisfy it (integers
//! rounded far enough), clipped to the box. Each step samples up to `ROWS`
//! violated rows and up to `COLS` of each one's variables, scores each move
//! by its exact drop in weighted violation, and makes the best one that is
//! not tabu. A variable that moved up may not move down for `3 + rand(10)`
//! steps, and the reverse. When no move helps, the violated rows get
//! heavier by 1 and the best tight move of one random violated row is made
//! anyway (a breakthrough move).
//!
//! `shift_values`: the shift step of shift-and-propagate (Berthold &
//! Hendel, 2014): each listed variable moves, in its box, to the value that
//! leaves the fewest of its rows violated (ties: least total violation),
//! from among its bounds, its current value and the tight values of its
//! rows.

#[cfg(feature = "python")]
use pyo3::prelude::*;

use crate::common::*;
use crate::jump::{change, violation, Model, Set, Sparse};

const ROWS: usize = 3; // violated rows sampled per step
const COLS: usize = 50; // variables sampled per row
const EPS: f64 = 1e-9;

/// The value of a variable (now `xj`, coefficient `a`) that makes a row
/// with activity `act` meet `[lo, hi]`, in `[lower, upper]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn tight(xj: f64, a: f64, act: f64, lo: f64, hi: f64, lower: f64, upper: f64, is_int: bool) -> f64 {
    let mut target = if act > hi {
        xj + (hi - act) / a
    } else if act < lo {
        xj + (lo - act) / a
    } else {
        return xj;
    };
    if is_int {
        target = if target > xj { (target - EPS).ceil() } else { (target + EPS).floor() };
    }
    pymin(pymax(target, lower), upper)
}

fn local_mip_k(
    md: Model,
    row_upper: &[f64],
    x: &mut [f64],
    w: &mut [f64],
    iterations: i64,
    seed: u64,
) -> (i64, bool) {
    let mut rng = Rng::new(seed);
    let m = md.row_lower.len();
    let n = x.len();
    let (rows, cols, rl, ru) = (md.rows, md.cols, md.row_lower, row_upper);
    let mut act = vec![0.0; m];
    for i in 0..m {
        let mut s = 0.0;
        for p in rows.ptr.at(i)..rows.ptr.at(i + 1) {
            s += rows.val[p] * x[rows.idx.at(p)];
        }
        act[i] = s;
    }
    let mut viol = Set::new(m);
    for i in 0..m {
        if violation(act[i], rl[i], ru[i]) > md.tol[i] {
            viol.set(i, true);
        }
    }
    let mut no_up = vec![0i64; n]; // tabu: no increase before this step
    let mut no_down = vec![0i64; n];
    for step in 0..iterations.max(0) {
        if viol.count == 0 {
            return (step, true);
        }
        let (mut best_j, mut best_v, mut best_s): (i64, f64, f64) = (-1, 0.0, 0.0);
        for _ in 0..ROWS.min(viol.count) {
            let i = viol.items[rng.below(viol.count)];
            let (start, end) = (rows.ptr.at(i), rows.ptr.at(i + 1));
            let size = end - start;
            for t in 0..COLS.min(size) {
                let p = start + if size > COLS { rng.below(size) } else { t };
                let j = rows.idx.at(p);
                let v = tight(x[j], rows.val[p], act[i], rl[i], ru[i], md.lower[j], md.upper[j], md.is_int[j]);
                if v == x[j] {
                    continue;
                }
                if (v > x[j] && step < no_up[j]) || (v < x[j] && step < no_down[j]) {
                    continue;
                }
                let score = -change(j, v, x, &act, w, cols, rl, ru);
                if best_j < 0 || score > best_s {
                    best_j = j as i64;
                    best_v = v;
                    best_s = score;
                }
            }
        }
        if best_j < 0 || best_s <= 1e-12 {
            // Stuck: weigh the violated rows, then a breakthrough move from
            // one of them (the best tight move, tabu or not).
            for k in 0..viol.count {
                w[viol.items[k]] += 1.0;
            }
            let i = viol.items[rng.below(viol.count)];
            best_j = -1;
            for p in rows.ptr.at(i)..rows.ptr.at(i + 1) {
                let j = rows.idx.at(p);
                let v = tight(x[j], rows.val[p], act[i], rl[i], ru[i], md.lower[j], md.upper[j], md.is_int[j]);
                if v == x[j] {
                    continue;
                }
                let score = -change(j, v, x, &act, w, cols, rl, ru);
                if best_j < 0 || score > best_s {
                    best_j = j as i64;
                    best_v = v;
                    best_s = score;
                }
            }
            if best_j < 0 {
                continue; // every variable of the row is at its bound
            }
        }
        let (j, v) = (best_j as usize, best_v);
        let d = v - x[j];
        x[j] = v;
        let tenure = step + 3 + rng.below(10) as i64;
        if d > 0.0 {
            no_down[j] = tenure;
        } else {
            no_up[j] = tenure;
        }
        for p in cols.ptr.at(j)..cols.ptr.at(j + 1) {
            let i = cols.idx.at(p);
            act[i] += cols.val[p] * d;
            viol.set(i, violation(act[i], rl[i], ru[i]) > md.tol[i]);
        }
    }
    (iterations, viol.count == 0)
}

/// Up to `iterations` moves of Local-MIP's feasibility search from `x`
/// (changed in place), with row weights `w` (in place). Returns `(moves,
/// feasible)`.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn local_mip(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    row_ptr: &Bound<'_, PyAny>,
    row_col: &Bound<'_, PyAny>,
    row_val: &Bound<'_, PyAny>,
    col_ptr: &Bound<'_, PyAny>,
    col_row: &Bound<'_, PyAny>,
    col_val: &Bound<'_, PyAny>,
    row_lower: &Bound<'_, PyAny>,
    row_upper: &Bound<'_, PyAny>,
    tol: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    is_int: &Bound<'_, PyAny>,
    iterations: i64,
    seed: u64,
) -> PyResult<(i64, bool)> {
    let (mut x, mut w) = (rw::<f64>(x, "x")?, rw::<f64>(w, "w")?);
    let (rp, rc, rv) = (ixs(row_ptr)?, ixs(row_col)?, f64s(row_val)?);
    let (cp, cr, cv) = (ixs(col_ptr)?, ixs(col_row)?, f64s(col_val)?);
    let (rl, ru, tl) = (f64s(row_lower)?, f64s(row_upper)?, f64s(tol)?);
    let (lo, up, ii) = (f64s(lower)?, f64s(upper)?, bools(is_int)?);
    let md = Model {
        rows: Sparse { ptr: rp.view(), idx: rc.view(), val: slice(&rv) },
        cols: Sparse { ptr: cp.view(), idx: cr.view(), val: slice(&cv) },
        row_lower: slice(&rl),
        tol: slice(&tl),
        lower: slice(&lo),
        upper: slice(&up),
        is_int: slice(&ii),
    };
    let ru = slice(&ru);
    let (x, w) = (slice_mut(&mut x), slice_mut(&mut w));
    Ok(py.detach(|| local_mip_k(md, ru, x, w, iterations, seed)))
}

/// Shift each of `cols` in turn (`x` and the activities `act` in place):
/// see the module docstring.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn shift_values(
    py: Python<'_>,
    cols: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    act: &Bound<'_, PyAny>,
    col_ptr: &Bound<'_, PyAny>,
    col_row: &Bound<'_, PyAny>,
    col_val: &Bound<'_, PyAny>,
    row_lower: &Bound<'_, PyAny>,
    row_upper: &Bound<'_, PyAny>,
    tol: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    is_int: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let which = ixs(cols)?;
    let (mut x, mut act) = (rw::<f64>(x, "x")?, rw::<f64>(act, "act")?);
    let (cp, cr, cv) = (ixs(col_ptr)?, ixs(col_row)?, f64s(col_val)?);
    let (rl, ru, tl) = (f64s(row_lower)?, f64s(row_upper)?, f64s(tol)?);
    let (lo, up, ii) = (f64s(lower)?, f64s(upper)?, bools(is_int)?);
    let c = Sparse { ptr: cp.view(), idx: cr.view(), val: slice(&cv) };
    let (rl, ru, tl, lo, up, ii) = (slice(&rl), slice(&ru), slice(&tl), slice(&lo), slice(&up), slice(&ii));
    let which = which.view();
    let (x, act) = (slice_mut(&mut x), slice_mut(&mut act));
    py.detach(|| {
        for q in 0..which.len() {
            let j = which.at(q);
            let (start, end) = (c.ptr.at(j), c.ptr.at(j + 1));
            if lo[j] >= up[j] {
                let d = lo[j] - x[j];
                if d != 0.0 {
                    x[j] = lo[j];
                    for p in start..end {
                        act[c.idx.at(p)] += c.val[p] * d;
                    }
                }
                continue;
            }
            let xj = x[j];
            let (mut best_v, mut best_count, mut best_total) = (xj, 1i64 << 60, f64::INFINITY);
            // Candidates: the bounds, the current value, each row's tight value.
            for cand in -3..(end - start) as i64 {
                let v = match cand {
                    -3 => xj,
                    -2 => lo[j],
                    -1 => up[j],
                    _ => {
                        let p = start + cand as usize;
                        let i = c.idx.at(p);
                        tight(xj, c.val[p], act[i], rl[i], ru[i], lo[j], up[j], ii[j])
                    }
                };
                if !v.is_finite() {
                    continue;
                }
                let d = v - xj;
                let (mut bad, mut total) = (0i64, 0.0);
                for p in start..end {
                    let i = c.idx.at(p);
                    let viol = violation(act[i] + c.val[p] * d, rl[i], ru[i]);
                    if viol > tl[i] {
                        bad += 1;
                        total += viol;
                    }
                }
                if bad < best_count || (bad == best_count && total < best_total - 1e-12) {
                    best_v = v;
                    best_count = bad;
                    best_total = total;
                }
            }
            let d = best_v - xj;
            if d != 0.0 {
                x[j] = best_v;
                for p in start..end {
                    act[c.idx.at(p)] += c.val[p] * d;
                }
            }
        }
    });
    Ok(())
}

#[cfg(feature = "python")]
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(local_mip, m)?)?;
    m.add_function(wrap_pyfunction!(shift_values, m)?)?;
    Ok(())
}
