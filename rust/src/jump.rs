//! Incremental Feasibility Jump on the host. `jaddle_mip.feasibility_jump`
//! uses it when the extension is built.
//!
//! The rules are those of the device version (`jaddle_mip._jump_chunk`):
//! each variable's jump value is the value in its bounds that minimises the
//! weighted violation of its column's rows (the weighted median of the
//! rows' interval ends; integers try both roundings, and the best neighbour
//! when that is the current value), and its score is the exact drop in
//! weighted violation. The difference is in the bookkeeping, as in
//! Luteberget & Sartor's and HiGHS's implementations: one variable moves
//! per step, and only what it touches is updated.
//!
//! Each step moves the best of up to `SAMPLE` variables sampled from those
//! with a positive score. When there is none, the violated rows get heavier
//! by 1 and the best variable of a random violated row moves anyway (1% of
//! the time a random one).

use std::time::{Duration, Instant};

#[cfg(feature = "python")]
use numpy::PyArray1;
#[cfg(feature = "python")]
use pyo3::prelude::*;

use crate::common::*;

const SAMPLE: usize = 25; // improving variables sampled per step, as in HiGHS
const INSERTION_SORT_MAX: usize = 64; // interval ends sorted in place up to this many
const EPS: f64 = 1e-12;
const HALT_MOVES: i64 = 64; // moves between looks at the clock
const HALT_SECONDS: f64 = 0.1; // between looks at `stop`, which take the GIL
const INF: f64 = f64::INFINITY;

#[inline(always)]
pub fn violation(act: f64, lo: f64, hi: f64) -> f64 {
    pymax(act - hi, 0.0) + pymax(lo - act, 0.0)
}

/// A sparse matrix by columns (or rows): starts, indices, values.
#[derive(Clone, Copy)]
pub struct Sparse<'a> {
    pub ptr: Ix<'a>,
    pub idx: Ix<'a>,
    pub val: &'a [f64],
}

/// The change in weighted violation from moving variable `j` alone to
/// `value`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn change(
    j: usize,
    value: f64,
    x: &[f64],
    act: &[f64],
    w: &[f64],
    cols: Sparse,
    row_lower: &[f64],
    row_upper: &[f64],
) -> f64 {
    let d = value - x[j];
    let mut total = 0.0;
    for p in cols.ptr.at(j)..cols.ptr.at(j + 1) {
        let i = cols.idx.at(p);
        let new = act[i] + cols.val[p] * d;
        total += w[i]
            * (violation(new, row_lower[i], row_upper[i])
                - violation(act[i], row_lower[i], row_upper[i]));
    }
    total
}

/// A set of indices `items[..count]` with their positions (`-1`: out).
pub struct Set {
    pub items: Vec<usize>,
    pos: Vec<i64>,
    pub count: usize,
}

impl Set {
    pub fn new(n: usize) -> Self {
        Set { items: vec![0; n], pos: vec![-1; n], count: 0 }
    }

    /// Put `k` in (`member`) or out of the set.
    #[inline(always)]
    pub fn set(&mut self, k: usize, member: bool) {
        if member && self.pos[k] < 0 {
            self.items[self.count] = k;
            self.pos[k] = self.count as i64;
            self.count += 1;
        } else if !member && self.pos[k] >= 0 {
            let last = self.items[self.count - 1];
            let at = self.pos[k] as usize;
            self.items[at] = last;
            self.pos[last] = at as i64;
            self.pos[k] = -1;
            self.count -= 1;
        }
    }
}

/// The fixed data of a search.
#[derive(Clone, Copy)]
pub struct Model<'a> {
    pub rows: Sparse<'a>,
    pub cols: Sparse<'a>,
    pub row_lower: &'a [f64],
    pub tol: &'a [f64],
    pub lower: &'a [f64],
    pub upper: &'a [f64],
    pub is_int: &'a [bool],
}

/// `(target, change)` of variable `j` (see the module docstring).
#[allow(clippy::too_many_arguments)]
fn jump_value(
    j: usize,
    x: &[f64],
    act: &[f64],
    w: &[f64],
    cols: Sparse,
    row_lower: &[f64],
    row_upper: &[f64],
    lower: &[f64],
    upper: &[f64],
    is_int: &[bool],
    buf_v: &mut [f64],
    buf_w: &mut [f64],
    buf_ord: &mut Vec<usize>,
) -> (f64, f64) {
    let start = cols.ptr.at(j);
    let k = cols.ptr.at(j + 1) - start;
    let xj = x[j];
    let mut half = 0.0;
    for q in 0..k {
        let p = start + q;
        let i = cols.idx.at(p);
        let a = cols.val[p];
        let rest = act[i] - a * xj;
        let t_lower = (row_lower[i] - rest) / a;
        let t_upper = (row_upper[i] - rest) / a;
        if a > 0.0 {
            buf_v[2 * q] = t_lower;
            buf_v[2 * q + 1] = t_upper;
        } else {
            buf_v[2 * q] = t_upper;
            buf_v[2 * q + 1] = t_lower;
        }
        let wt = w[i] * a.abs();
        buf_w[2 * q] = wt;
        buf_w[2 * q + 1] = wt;
        half += wt;
    }
    let mut best = xj;
    let size = 2 * k;
    let threshold = half * (1.0 - 1e-12);
    if size > 0 && size <= INSERTION_SORT_MAX {
        // The weighted median of the interval ends, sorted in place with
        // their weights: no allocation.
        for q in 1..size {
            let v = buf_v[q];
            let wv = buf_w[q];
            let mut r = q as isize - 1;
            while r >= 0 && buf_v[r as usize] > v {
                buf_v[r as usize + 1] = buf_v[r as usize];
                buf_w[r as usize + 1] = buf_w[r as usize];
                r -= 1;
            }
            buf_v[(r + 1) as usize] = v;
            buf_w[(r + 1) as usize] = wv;
        }
        let mut running = 0.0;
        for q in 0..size {
            running += buf_w[q];
            if running >= threshold {
                best = buf_v[q];
                break;
            }
        }
    } else if size > 0 {
        // Long columns: insertion sort would be quadratic.
        argsort_unstable_into(&buf_v[..size], buf_ord);
        let mut running = 0.0;
        for &o in buf_ord.iter() {
            running += buf_w[o];
            if running >= threshold {
                best = buf_v[o];
                break;
            }
        }
    }
    let (lo, hi) = (lower[j], upper[j]);
    best = pymin(pymax(best, lo), hi);
    if !best.is_finite() {
        best = xj;
    }
    let (down, up) = if is_int[j] {
        (pymin(pymax(best.floor(), lo), hi), pymin(pymax(best.ceil(), lo), hi))
    } else {
        (best, best)
    };
    let ch = |v: f64| change(j, v, x, act, w, cols, row_lower, row_upper);
    let change_down = ch(down);
    let change_up = if up == down { change_down } else { ch(up) };
    let (mut target, mut chg) = if change_up < change_down {
        (up, change_up)
    } else {
        (down, change_down)
    };
    if is_int[j] && (target - xj).abs() <= EPS {
        // The best value other than the current one: a neighbour (the
        // function is convex).
        let below = pymin(pymax(xj - 1.0, lo), hi);
        let above = pymin(pymax(xj + 1.0, lo), hi);
        let change_below = if below < xj { ch(below) } else { INF };
        let change_above = if above > xj { ch(above) } else { INF };
        if change_above < change_below {
            target = above;
            chg = change_above;
        } else {
            target = below;
            chg = change_below;
        }
    }
    (target, chg)
}

/// The search's moving parts.
struct State {
    x_target: Vec<f64>,
    score: Vec<f64>,
    good: Set,
    buf_v: Vec<f64>,
    buf_w: Vec<f64>,
    buf_ord: Vec<usize>,
}

impl State {
    #[allow(clippy::too_many_arguments)]
    fn refresh(&mut self, k: usize, md: Model, x: &[f64], act: &[f64], w: &[f64], row_upper: &[f64]) {
        let (t, chg) = jump_value(
            k, x, act, w, md.cols, md.row_lower, row_upper, md.lower, md.upper, md.is_int,
            &mut self.buf_v, &mut self.buf_w, &mut self.buf_ord,
        );
        self.x_target[k] = t;
        let movable = (t - x[k]).abs() > EPS;
        self.score[k] = if movable { -chg } else { -INF };
        self.good.set(k, self.score[k] > EPS);
    }

    /// Row `i`'s term in `score[k]` at activity `act_i`, per unit weight.
    #[inline(always)]
    fn row_term(&self, k: usize, a: f64, act_i: f64, x: &[f64], rl: f64, ru: f64) -> f64 {
        let moved = act_i + a * (self.x_target[k] - x[k]);
        violation(act_i, rl, ru) - violation(moved, rl, ru)
    }
}

pub(crate) struct RunOut {
    moves: i64,
    pub(crate) found: bool,
    target: Vec<f64>,
    score: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_k(
    md: Model,
    x: &mut [f64],
    w: &mut [f64],
    row_upper: &mut [f64],
    iterations: i64,
    seed: u64,
    improve_row: i64,
    improve_abs: f64,
    improve_rel: f64,
    best_x: &mut [f64],
    mut halt: impl FnMut() -> bool,
) -> RunOut {
    let mut rng = Rng::new(seed);
    let m = md.row_lower.len();
    let n = x.len();
    let (rows, cols) = (md.rows, md.cols);
    let mut act = vec![0.0; m];
    for i in 0..m {
        let mut s = 0.0;
        for p in rows.ptr.at(i)..rows.ptr.at(i + 1) {
            s += rows.val[p] * x[rows.idx.at(p)];
        }
        act[i] = s;
    }
    let mut violated = Set::new(m);
    for i in 0..m {
        if violation(act[i], md.row_lower[i], row_upper[i]) > md.tol[i] {
            violated.set(i, true);
        }
    }
    let mut longest = 1;
    for j in 0..n {
        longest = longest.max(cols.ptr.at(j + 1) - cols.ptr.at(j));
    }
    let mut st = State {
        x_target: vec![0.0; n],
        score: vec![0.0; n],
        good: Set::new(n),
        buf_v: vec![0.0; 2 * longest],
        buf_w: vec![0.0; 2 * longest],
        buf_ord: Vec::with_capacity(if 2 * longest > INSERTION_SORT_MAX { 2 * longest } else { 0 }),
    };
    for j in 0..n {
        st.refresh(j, md, x, &act, w, row_upper);
    }
    // Variables with two values (binaries): the jump is always the other
    // value, so a row's change only changes that row's term in the score,
    // updated in O(1). Others get their jump value recomputed.
    let flip: Vec<bool> = (0..n)
        .map(|j| md.is_int[j] && md.upper[j] - md.lower[j] == 1.0)
        .collect();
    let mut stamp = vec![0i64; n];
    let mut dirty = vec![0usize; n];
    let mut epoch = 0i64;
    let mut moves = 0i64;
    let mut found = false;
    loop {
        if violated.count == 0 {
            found = true;
            if improve_row < 0 {
                break;
            }
            best_x.copy_from_slice(x);
            // Ask for a better point: the objective row's bound drops below
            // this one's objective. Only that row changes: its two-valued
            // variables' terms are updated, the rest recomputed.
            let i = improve_row as usize;
            let gap = pymax(improve_abs, improve_rel * act[i].abs());
            epoch += 1;
            let mut n_dirty = 0;
            let rl = md.row_lower[i];
            for p in rows.ptr.at(i)..rows.ptr.at(i + 1) {
                let k = rows.idx.at(p);
                if flip[k] {
                    st.score[k] -= w[i] * st.row_term(k, rows.val[p], act[i], x, rl, row_upper[i]);
                }
            }
            row_upper[i] = act[i] - gap;
            for p in rows.ptr.at(i)..rows.ptr.at(i + 1) {
                let k = rows.idx.at(p);
                if flip[k] {
                    st.score[k] += w[i] * st.row_term(k, rows.val[p], act[i], x, rl, row_upper[i]);
                    let good = st.score[k] > EPS;
                    st.good.set(k, good);
                } else if stamp[k] != epoch {
                    stamp[k] = epoch;
                    dirty[n_dirty] = k;
                    n_dirty += 1;
                }
            }
            for q in 0..n_dirty {
                st.refresh(dirty[q], md, x, &act, w, row_upper);
            }
            let bad = violation(act[i], rl, row_upper[i]) > md.tol[i];
            violated.set(i, bad);
            if violated.count == 0 {
                break; // the gap is within the row's tolerance
            }
            continue;
        }
        if moves >= iterations || (moves % HALT_MOVES == HALT_MOVES - 1 && halt()) {
            break;
        }
        moves += 1;
        let mut j: i64 = -1;
        if st.good.count > 0 {
            let mut best = -INF;
            let n_good = st.good.count;
            if n_good <= SAMPLE {
                for q in 0..n_good {
                    let k = st.good.items[q];
                    if st.score[k] > best {
                        best = st.score[k];
                        j = k as i64;
                    }
                }
            } else {
                for _ in 0..SAMPLE {
                    let k = st.good.items[rng.below(n_good)];
                    if st.score[k] > best {
                        best = st.score[k];
                        j = k as i64;
                    }
                }
            }
        } else {
            // A local minimum: the violated rows get heavier (which changes
            // the scores of their variables), then a variable of a random
            // violated row moves anyway.
            epoch += 1;
            let mut n_dirty = 0;
            for q in 0..violated.count {
                let i = violated.items[q];
                w[i] += 1.0;
                for p in rows.ptr.at(i)..rows.ptr.at(i + 1) {
                    let k = rows.idx.at(p);
                    if flip[k] {
                        st.score[k] += st.row_term(k, rows.val[p], act[i], x, md.row_lower[i], row_upper[i]);
                        let good = st.score[k] > EPS;
                        st.good.set(k, good);
                    } else if stamp[k] != epoch {
                        stamp[k] = epoch;
                        dirty[n_dirty] = k;
                        n_dirty += 1;
                    }
                }
            }
            for q in 0..n_dirty {
                st.refresh(dirty[q], md, x, &act, w, row_upper);
            }
            let r = violated.items[rng.below(violated.count)];
            let pick_random = rng.random() < 0.01;
            let mut best = -INF;
            let mut seen = 0usize;
            for p in rows.ptr.at(r)..rows.ptr.at(r + 1) {
                let k = rows.idx.at(p);
                if (st.x_target[k] - x[k]).abs() <= EPS {
                    continue;
                }
                seen += 1;
                if pick_random {
                    // Reservoir sampling: each movable variable equally likely.
                    if rng.below(seen) == 0 {
                        j = k as i64;
                    }
                } else if st.score[k] > best || j < 0 {
                    best = st.score[k];
                    j = k as i64;
                }
            }
        }
        if j < 0 {
            continue;
        }
        let j = j as usize;
        // Move `j`: its rows' activities change; in each, the other
        // variables' scores (two-valued ones) or jump values (the rest).
        let d = st.x_target[j] - x[j];
        x[j] = st.x_target[j];
        epoch += 1;
        stamp[j] = epoch;
        let mut n_dirty = 0;
        for p in cols.ptr.at(j)..cols.ptr.at(j + 1) {
            let i = cols.idx.at(p);
            let old = act[i];
            let new = old + cols.val[p] * d;
            act[i] = new;
            let (rl, ru) = (md.row_lower[i], row_upper[i]);
            violated.set(i, violation(new, rl, ru) > md.tol[i]);
            for q in rows.ptr.at(i)..rows.ptr.at(i + 1) {
                let k = rows.idx.at(q);
                if k == j {
                    continue;
                }
                if flip[k] {
                    let a = rows.val[q];
                    st.score[k] += w[i] * (st.row_term(k, a, new, x, rl, ru) - st.row_term(k, a, old, x, rl, ru));
                    let good = st.score[k] > EPS;
                    st.good.set(k, good);
                } else if stamp[k] != epoch {
                    stamp[k] = epoch;
                    dirty[n_dirty] = k;
                    n_dirty += 1;
                }
            }
        }
        st.refresh(j, md, x, &act, w, row_upper);
        for q in 0..n_dirty {
            st.refresh(dirty[q], md, x, &act, w, row_upper);
        }
    }
    RunOut { moves, found, target: st.x_target, score: st.score }
}

/// Up to `iterations` moves from `x` with row weights `w` (both updated in
/// place). Returns `(moves, found, target, score)`: whether a point meeting
/// every row was reached, and each variable's jump value and score at the
/// end.
///
/// With `improve_row` (the objective row `c·x <= cutoff`, scaled; −1:
/// none), the search goes on from each point it reaches: the point is
/// copied to `best_x`, the row's bound drops to the point's objective less
/// `max(improve_abs, improve_rel·|objective|)` (scaled), and the moves
/// continue with the weights as they are. `best_x` then holds the best
/// point found, and `row_upper` (changed in place) its tightened bound.
///
/// The run ends early once `stop` (a `threading.Event`, looked at every
/// `HALT_SECONDS`) is set or `seconds` have passed; until then neither
/// changes what it does.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (
    x, w, row_ptr, row_col, row_val, col_ptr, col_row, col_val, row_lower, row_upper, tol,
    lower, upper, is_int, iterations, seed, improve_row, improve_abs, improve_rel, best_x,
    stop=None, seconds=None,
))]
#[allow(clippy::too_many_arguments)]
fn run<'py>(
    py: Python<'py>,
    x: &Bound<'py, PyAny>,
    w: &Bound<'py, PyAny>,
    row_ptr: &Bound<'py, PyAny>,
    row_col: &Bound<'py, PyAny>,
    row_val: &Bound<'py, PyAny>,
    col_ptr: &Bound<'py, PyAny>,
    col_row: &Bound<'py, PyAny>,
    col_val: &Bound<'py, PyAny>,
    row_lower: &Bound<'py, PyAny>,
    row_upper: &Bound<'py, PyAny>,
    tol: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    is_int: &Bound<'py, PyAny>,
    iterations: i64,
    seed: u64,
    improve_row: i64,
    improve_abs: f64,
    improve_rel: f64,
    best_x: &Bound<'py, PyAny>,
    stop: Option<Py<PyAny>>,
    seconds: Option<f64>,
) -> PyResult<(i64, bool, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (mut x, mut w) = (rw::<f64>(x, "x")?, rw::<f64>(w, "w")?);
    let (rp, rc, rv) = (ixs(row_ptr)?, ixs(row_col)?, f64s(row_val)?);
    let (cp, cr, cv) = (ixs(col_ptr)?, ixs(col_row)?, f64s(col_val)?);
    let (rl, mut ru, tl) = (f64s(row_lower)?, rw::<f64>(row_upper, "row_upper")?, f64s(tol)?);
    let (lo, up, ii) = (f64s(lower)?, f64s(upper)?, bools(is_int)?);
    let mut best = rw::<f64>(best_x, "best_x")?;
    let md = Model {
        rows: Sparse { ptr: rp.view(), idx: rc.view(), val: slice(&rv) },
        cols: Sparse { ptr: cp.view(), idx: cr.view(), val: slice(&cv) },
        row_lower: slice(&rl),
        tol: slice(&tl),
        lower: slice(&lo),
        upper: slice(&up),
        is_int: slice(&ii),
    };
    let (x, w, ru, best) = (slice_mut(&mut x), slice_mut(&mut w), slice_mut(&mut ru), slice_mut(&mut best));
    if improve_row >= 0 && best.len() != x.len() {
        return Err(pyo3::exceptions::PyValueError::new_err("best_x must be as long as x"));
    }
    let started = Instant::now();
    let mut looked = started;
    let halt = || {
        let now = Instant::now();
        if seconds.is_some_and(|s| (now - started).as_secs_f64() >= s) {
            return true;
        }
        let Some(stop) = &stop else { return false };
        if now - looked < Duration::from_secs_f64(HALT_SECONDS) {
            return false;
        }
        looked = now;
        // An error here (not an event) never stops the run.
        Python::attach(|py| {
            stop.call_method0(py, "is_set").and_then(|set| set.is_truthy(py)).unwrap_or(false)
        })
    };
    let o = py.detach(|| {
        run_k(md, x, w, ru, iterations, seed, improve_row, improve_abs, improve_rel, best, halt)
    });
    Ok((o.moves, o.found, out(py, o.target), out(py, o.score)))
}

/// `(target, change)` of variable `j`: its jump value and the change in
/// weighted violation from moving it there. `buf_v`/`buf_w` are scratch of
/// at least twice the column's length.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(name = "_jump")]
#[allow(clippy::too_many_arguments)]
fn jump_py(
    j: usize,
    x: &Bound<'_, PyAny>,
    act: &Bound<'_, PyAny>,
    w: &Bound<'_, PyAny>,
    col_ptr: &Bound<'_, PyAny>,
    col_row: &Bound<'_, PyAny>,
    col_val: &Bound<'_, PyAny>,
    row_lower: &Bound<'_, PyAny>,
    row_upper: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    is_int: &Bound<'_, PyAny>,
    buf_v: &Bound<'_, PyAny>,
    buf_w: &Bound<'_, PyAny>,
) -> PyResult<(f64, f64)> {
    let (x, act, w) = (f64s(x)?, f64s(act)?, f64s(w)?);
    let (cp, cr, cv) = (ixs(col_ptr)?, ixs(col_row)?, f64s(col_val)?);
    let (rl, ru, lo, up, ii) = (f64s(row_lower)?, f64s(row_upper)?, f64s(lower)?, f64s(upper)?, bools(is_int)?);
    let (mut bv, mut bw) = (rw::<f64>(buf_v, "buf_v")?, rw::<f64>(buf_w, "buf_w")?);
    let cols = Sparse { ptr: cp.view(), idx: cr.view(), val: slice(&cv) };
    let mut buf_ord = Vec::new();
    Ok(jump_value(
        j, slice(&x), slice(&act), slice(&w), cols, slice(&rl), slice(&ru), slice(&lo),
        slice(&up), slice(&ii), slice_mut(&mut bv), slice_mut(&mut bw), &mut buf_ord,
    ))
}

#[cfg(feature = "python")]
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run, m)?)?;
    m.add_function(wrap_pyfunction!(jump_py, m)?)?;
    Ok(())
}
