//! Lagrangian bounds. `jaddle_mip.box_bound`, `lagrangian_terms`,
//! `_exact_side_bound` and `_BranchAndBound.bound_over` use these.
//!
//! Each is the numpy version's arithmetic in one pass over the columns,
//! with no temporaries: the search calls them tens of thousands of times on
//! vectors of a few thousand entries. The reduced costs `c + Aᵀy` are
//! summed in the same (CSR) order as scipy's product, so they match it bit
//! for bit; the bound's sum runs in column order where numpy's is
//! pairwise, so the bounds can differ in the last bits.

#[cfg(feature = "python")]
use numpy::PyArray1;
#[cfg(feature = "python")]
use pyo3::prelude::*;

use crate::common::*;

const INF: f64 = f64::INFINITY;

/// `rⱼlⱼ` or `rⱼuⱼ`, whichever is smaller (0 when `rⱼ` is 0).
#[inline(always)]
fn term(rj: f64, lo: f64, up: f64) -> f64 {
    if rj > 0.0 {
        rj * lo
    } else if rj < 0.0 {
        rj * up
    } else {
        0.0
    }
}

/// A continuous variable's bound moved out by 1e-7·(1 + |bound|).
#[inline(always)]
fn widen(value: f64, down: bool, continuous: bool) -> f64 {
    if !continuous {
        return value;
    }
    let step = 1e-7 * (1.0 + value.abs());
    if down {
        value - step
    } else {
        value + step
    }
}

fn box_bound_k(constant: f64, r: &[f64], lower: &[f64], upper: &[f64], tol: f64) -> (f64, bool) {
    let mut total = 0.0;
    let mut rigorous = true;
    for j in 0..r.len() {
        let rj = r[j];
        let t = term(rj, lower[j], upper[j]);
        if !t.is_finite() {
            if rj.abs() > tol {
                return (-INF, true);
            }
            rigorous = false;
            continue;
        }
        total += t;
    }
    (constant + total, rigorous)
}

pub(crate) fn widened_box_bound_k(
    constant: f64,
    r: &[f64],
    lower: &[f64],
    upper: &[f64],
    is_int: &[bool],
    tol: f64,
) -> (f64, bool) {
    let mut total = 0.0;
    let mut rigorous = true;
    for j in 0..r.len() {
        let rj = r[j];
        let cont = !is_int[j];
        let t = term(rj, widen(lower[j], true, cont), widen(upper[j], false, cont));
        if !t.is_finite() {
            if rj.abs() > tol {
                return (-INF, true);
            }
            rigorous = false;
            continue;
        }
        total += t;
    }
    (constant + total, rigorous)
}

/// Reduced-cost fixing sets no bound past this. A reduced cost of 1e-15 that
/// is only rounding gives an unbounded integer a bound of 1e16, and the next
/// dual bound is then off by rounding times that: it can pass the optimum.
pub(crate) const MAX_FIXED_BOUND: f64 = 1e9;

/// How far a solution's objective may lie above `bound` and still beat
/// `cutoff`, for reduced-cost fixing. The cutoff is taken a hair higher, as in
/// Python's `reduced_cost_tightening`: with no room at all, a reduced cost of
/// 1e-15 that is only rounding would fix its variable and lose the optimum.
#[inline]
pub(crate) fn reduced_cost_room(cutoff: f64, bound: f64) -> f64 {
    cutoff + 1e-9 * (1.0 + cutoff.abs()) - bound
}

/// `cⱼ + (Aᵀy)ⱼ` from the CSR rows of `Aᵀ`, in scipy's order.
#[inline(always)]
pub(crate) fn reduced_cost(c: &[f64], ptr: Ix, idx: Ix, val: &[f64], y: &[f64], j: usize) -> f64 {
    let mut s = 0.0;
    for k in ptr.at(j)..ptr.at(j + 1) {
        s += val[k] * y[idx.at(k)];
    }
    c[j] + s
}

/// The inequality duals clipped to `y >= 0`, in place.
#[inline(always)]
pub(crate) fn clip_duals(y: &mut [f64], n_eq: usize) {
    for v in y.iter_mut().skip(n_eq) {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

/// `−bᵀy`.
#[inline(always)]
pub(crate) fn constant_of(b: &[f64], y: &[f64]) -> f64 {
    let mut s = 0.0;
    for i in 0..y.len() {
        s += b[i] * y[i];
    }
    -s
}

fn box_value(constant: f64, r: &[f64], lo: &[f64], up: &[f64]) -> f64 {
    let mut total = 0.0;
    for j in 0..r.len() {
        let t = term(r[j], lo[j], up[j]);
        if !t.is_finite() {
            return -INF;
        }
        total += t;
    }
    constant + total
}

// `dual_ascent`: a step that ends at a wall (a reduced cost that would
// point at an infinite bound past it) stops this far inside, relative to
// 1 + |t|, so the reduced cost recomputed from the duals keeps its sign.
const WALL_MARGIN: f64 = 1e-10;
// A row moves only when its slope is more than this share of its terms.
const SLOPE_TOL: f64 = 1e-12;

/// The step `t` of one row's dual that maximises the Lagrangian bound
/// along it (`dual_ascent`), with `t >= floor`. `bp`/`wt`/`order` are scratch
/// buffers sized for at least the row's length.
#[allow(clippy::too_many_arguments)]
fn row_step(
    idx: Ix,
    val: &[f64],
    start: usize,
    end: usize,
    bi: f64,
    floor: f64,
    r: &[f64],
    lo: &[f64],
    up: &[f64],
    bp: &mut [f64],
    wt: &mut [f64],
    order: &mut Vec<usize>,
) -> f64 {
    let (mut tlo, mut thi) = (floor, INF);
    for k in start..end {
        let a = val[k];
        if a == 0.0 {
            continue;
        }
        let j = idx.at(k);
        if lo[j] == -INF {
            // rⱼ + a·t <= 0
            let w = -r[j] / a;
            if a > 0.0 {
                thi = pymin(thi, w);
            } else {
                tlo = pymax(tlo, w);
            }
        }
        if up[j] == INF {
            // rⱼ + a·t >= 0
            let w = -r[j] / a;
            if a > 0.0 {
                tlo = pymax(tlo, w);
            } else {
                thi = pymin(thi, w);
            }
        }
    }
    if !(tlo <= thi) {
        return 0.0;
    }
    let mut t0 = 0.0;
    if tlo > 0.0 {
        t0 = tlo;
        let margin = WALL_MARGIN * (1.0 + t0.abs());
        if t0 + margin <= thi {
            t0 += margin;
        }
    } else if thi < 0.0 {
        t0 = thi;
        let margin = WALL_MARGIN * (1.0 + t0.abs());
        if t0 - margin >= tlo {
            t0 -= margin;
        }
    }
    // The slopes just right and left of t0, and the kinks either side.
    let mut right = -bi;
    let mut left = -bi;
    let mut scale = bi.abs();
    let mut count = 0usize;
    for k in start..end {
        let a = val[k];
        if a == 0.0 {
            continue;
        }
        let j = idx.at(k);
        let (l, u) = (lo[j], up[j]);
        if l == -INF {
            if u == INF {
                continue; // a free column: the interval is its one point
            }
            right += a * u;
            left += a * u;
            scale += (a * u).abs();
        } else if u == INF || l == u {
            right += a * l;
            left += a * l;
            scale += (a * l).abs();
        } else {
            let w = -r[j] / a;
            let (at_l, at_u) = (a * l, a * u);
            scale += pymax(at_l.abs(), at_u.abs());
            // Before its kink a column sits where −a points, after it at a's.
            let before = if a > 0.0 { at_u } else { at_l };
            let after = if a > 0.0 { at_l } else { at_u };
            if w > t0 {
                right += before;
                left += before;
            } else if w < t0 {
                right += after;
                left += after;
            } else {
                right += after;
                left += before;
                continue;
            }
            bp[count] = w;
            wt[count] = a.abs() * (u - l);
            count += 1;
        }
    }
    let tol = SLOPE_TOL * scale + 1e-300;
    if right > tol && t0 < thi {
        argsort_unstable_into(&bp[..count], order);
        let mut t = t0;
        for &o in order.iter() {
            let w = bp[o];
            if w <= t0 {
                continue;
            }
            if w > thi {
                break;
            }
            t = w;
            right -= wt[o];
            if right <= 0.0 {
                return t;
            }
        }
        if thi < INF {
            let margin = WALL_MARGIN * (1.0 + thi.abs());
            return if thi - margin >= t { thi - margin } else { t };
        }
        return t; // unbounded above (the row is infeasible): its last kink
    }
    if left < -tol && t0 > tlo {
        argsort_unstable_into(&bp[..count], order);
        let mut t = t0;
        for &o in order.iter().rev() {
            let w = bp[o];
            if w >= t0 {
                continue;
            }
            if w < tlo {
                break;
            }
            t = w;
            left += wt[o];
            if left >= 0.0 {
                return t;
            }
        }
        if tlo == floor {
            return tlo;
        }
        if tlo > -INF {
            let margin = WALL_MARGIN * (1.0 + tlo.abs());
            return if tlo + margin <= t { tlo + margin } else { t };
        }
        return t;
    }
    t0
}

/// Coordinate ascent on the Lagrangian bound (see the Python docstring of
/// `jaddle_mip.DualPolish`). Returns `(y, moves)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dual_ascent_k(
    c: &[f64],
    ptr: Ix,
    idx: Ix,
    val: &[f64],
    b: &[f64],
    n_eq: usize,
    y: &[f64],
    lower: &[f64],
    upper: &[f64],
    is_int: &[bool],
    sweeps: usize,
    target: f64,
    cols: Option<(Ix, Ix)>,
) -> (Vec<f64>, i64) {
    let m = b.len();
    let n = c.len();
    let mut y = y.to_vec();
    clip_duals(&mut y, n_eq);
    let mut lo = vec![0.0; n];
    let mut up = vec![0.0; n];
    for j in 0..n {
        let cont = !is_int[j];
        lo[j] = widen(lower[j], true, cont);
        up[j] = widen(upper[j], false, cont);
    }
    let mut r = c.to_vec();
    let mut width = 0;
    for i in 0..m {
        width = width.max(ptr.at(i + 1) - ptr.at(i));
        let yi = y[i];
        if yi != 0.0 {
            for k in ptr.at(i)..ptr.at(i + 1) {
                r[idx.at(k)] += val[k] * yi;
            }
        }
    }
    let mut constant = if target < INF { constant_of(b, &y) } else { 0.0 };
    let mut bp = vec![0.0; width];
    let mut wt = vec![0.0; width];
    let mut order = Vec::with_capacity(width);
    // Column-dirty active-set narrowing: O(nnz) with no column-index scatter
    // writes, so dense columns stay cheap. When more than half the columns
    // moved in the previous sweep, skip the check and run a plain full sweep.
    let mut prev_col_dirty = vec![true; n];
    let mut next_col_dirty = vec![false; n];
    let mut check_dirty = false;
    let mut dirty_col_count = n;
    let mut moves = 0i64;
    let mut hit_target = false;
    let _ = cols;
    for sweep in 0..sweeps {
        let mut moved = 0i64;
        let use_dirty = check_dirty && sweep > 0;
        if use_dirty && dirty_col_count == 0 {
            break;
        }
        next_col_dirty.fill(false);
        let mut next_dirty_cols = 0usize;
        let mut track_dirty = true;
        for i in 0..m {
            let (start, end) = (ptr.at(i), ptr.at(i + 1));
            if start == end {
                continue;
            }
            if use_dirty {
                let mut touched = false;
                for k in start..end {
                    if prev_col_dirty[idx.at(k)] {
                        touched = true;
                        break;
                    }
                }
                if !touched {
                    continue;
                }
            }
            let floor = if i >= n_eq { -y[i] } else { -INF };
            let mut t = row_step(
                idx, val, start, end, b[i], floor, &r, &lo, &up, &mut bp, &mut wt, &mut order,
            );
            if t == 0.0 {
                continue;
            }
            if t <= floor {
                t = floor;
                y[i] = 0.0;
            } else {
                y[i] += t;
            }
            if target < INF {
                constant -= b[i] * t;
            }
            if track_dirty {
                for k in start..end {
                    let j = idx.at(k);
                    r[j] += val[k] * t;
                    if !next_col_dirty[j] {
                        next_col_dirty[j] = true;
                        next_dirty_cols += 1;
                    }
                }
                if next_dirty_cols > n / 2 {
                    track_dirty = false;
                }
            } else {
                for k in start..end {
                    r[idx.at(k)] += val[k] * t;
                }
            }
            moved += 1;
            if target < INF && moved % 512 == 0 && box_value(constant, &r, &lo, &up) >= target {
                hit_target = true;
                break;
            }
        }
        moves += moved;
        if hit_target || moved == 0 {
            break;
        }
        if target < INF {
            constant = constant_of(b, &y);
            if box_value(constant, &r, &lo, &up) >= target {
                break;
            }
        }
        check_dirty = track_dirty;
        dirty_col_count = next_dirty_cols;
        if check_dirty {
            std::mem::swap(&mut prev_col_dirty, &mut next_col_dirty);
        }
    }
    (y, moves)
}

/// The reduced costs `c + Aᵀy` with `A` as CSR rows, and the widest row.
fn reduced_costs_by_row(c: &[f64], ptr: Ix, idx: Ix, val: &[f64], y: &[f64]) -> (Vec<f64>, usize) {
    let m = ptr.len() - 1;
    let mut r = c.to_vec();
    let mut width = 0;
    for i in 0..m {
        width = width.max(ptr.at(i + 1) - ptr.at(i));
        if y[i] != 0.0 {
            for k in ptr.at(i)..ptr.at(i + 1) {
                r[idx.at(k)] += val[k] * y[i];
            }
        }
    }
    (r, width)
}

/// Passes of `dual_sign_fix` on the total shortfall: returns whether any
/// column still had shortfall (mutates `y` and `r` in place).
#[allow(clippy::too_many_arguments)]
fn sign_fix_abs(
    ptr: Ix,
    idx: Ix,
    val: &[f64],
    n_eq: usize,
    y: &mut [f64],
    r: &mut [f64],
    width: usize,
    lo: &[f64],
    up: &[f64],
    margin: &[f64],
    sweeps: usize,
) -> bool {
    let m = ptr.len() - 1;
    let mut bp = Vec::new();
    let mut wt = Vec::new();
    let mut order = Vec::new();
    for sweep in 0..=sweeps {
        let mut total = 0.0;
        for j in 0..r.len() {
            if up[j] == INF && r[j] < margin[j] {
                total += margin[j] - r[j];
            }
            if lo[j] == -INF && r[j] > -margin[j] {
                total += r[j] + margin[j];
            }
        }
        if total == 0.0 {
            return false;
        }
        if sweep == sweeps {
            return true;
        }
        if bp.is_empty() && width > 0 {
            bp.resize(2 * width, 0.0);
            wt.resize(2 * width, 0.0);
            order.reserve(2 * width);
        }
        for i in 0..m {
            let (start, end) = (ptr.at(i), ptr.at(i + 1));
            let floor = if i >= n_eq { -y[i] } else { -INF };
            let (mut right, mut left, mut count) = (0.0, 0.0, 0usize);
            for k in start..end {
                let a = val[k];
                if a == 0.0 {
                    continue;
                }
                let j = idx.at(k);
                for side in 0..2 {
                    let (w, falling);
                    if side == 0 {
                        if up[j] != INF {
                            continue;
                        }
                        w = (margin[j] - r[j]) / a; // r + a t >= margin
                        falling = a > 0.0; // violated before w
                    } else {
                        if lo[j] != -INF {
                            continue;
                        }
                        w = (-margin[j] - r[j]) / a; // r + a t <= -margin
                        falling = a < 0.0;
                    }
                    let wa = a.abs();
                    if falling {
                        if w > 0.0 {
                            right -= wa;
                        }
                        if w >= 0.0 {
                            left -= wa;
                        }
                    } else {
                        if w <= 0.0 {
                            right += wa;
                        }
                        if w < 0.0 {
                            left += wa;
                        }
                    }
                    bp[count] = w;
                    wt[count] = wa;
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            let mut t = 0.0;
            if right < -1e-12 {
                argsort_unstable_into(&bp[..count], &mut order);
                for &o in &order {
                    let w = bp[o];
                    if w <= 0.0 {
                        continue;
                    }
                    right += wt[o];
                    t = w;
                    if right >= 0.0 {
                        break;
                    }
                }
            } else if left > 1e-12 && floor < 0.0 {
                argsort_unstable_into(&bp[..count], &mut order);
                for &o in order.iter().rev() {
                    let w = bp[o];
                    if w >= 0.0 {
                        continue;
                    }
                    if w < floor {
                        t = floor;
                        break;
                    }
                    left -= wt[o];
                    t = w;
                    if left <= 0.0 {
                        break;
                    }
                }
            }
            if t == 0.0 {
                continue;
            }
            if t <= floor {
                t = floor;
                y[i] = 0.0;
            } else {
                y[i] += t;
            }
            for k in start..end {
                r[idx.at(k)] += val[k] * t;
            }
        }
    }
    true
}

/// Passes of `dual_sign_fix` on the squared shortfall. Returns `(y,
/// wrong)`, `wrong` the reduced costs still pointing at an infinite bound.
#[allow(clippy::too_many_arguments)]
fn sign_fix_square(
    ptr: Ix,
    idx: Ix,
    val: &[f64],
    cptr: Ix,
    cidx: Ix,
    n_eq: usize,
    mut y: Vec<f64>,
    mut r: Vec<f64>,
    width: usize,
    lo: &[f64],
    up: &[f64],
    margin: &[f64],
    slack: &[f64],
    full_sweeps: usize,
    sweeps: usize,
) -> (Vec<f64>, i64) {
    let m = ptr.len() - 1;
    let mut bw = vec![0.0; 2 * width];
    let mut ba = vec![0.0; 2 * width];
    let mut bd = vec![0.0; 2 * width];
    let mut order = Vec::with_capacity(2 * width);
    let mut visit = vec![true; m];
    let mut last_count = 0i64;
    for sweep in 0..=sweeps {
        let mut cnt = 0i64;
        // After the first passes over every row, only the rows of the
        // columns still on the wrong side are visited.
        let narrow = sweep >= full_sweeps;
        if narrow {
            visit.iter_mut().for_each(|v| *v = false);
        }
        for j in 0..r.len() {
            let mut bad = false;
            if up[j] == INF && r[j] < -slack[j] {
                cnt += 1;
                bad = true;
            }
            if lo[j] == -INF && r[j] > slack[j] {
                cnt += 1;
                bad = true;
            }
            if bad && narrow {
                for k in cptr.at(j)..cptr.at(j + 1) {
                    visit[cidx.at(k)] = true;
                }
            }
        }
        last_count = cnt;
        if cnt == 0 || sweep == sweeps {
            break;
        }
        for i in 0..m {
            if narrow && !visit[i] {
                continue;
            }
            let (start, end) = (ptr.at(i), ptr.at(i + 1));
            let floor = if i >= n_eq { -y[i] } else { -INF };
            // Each term: v(t) = max(0, d − a t) with its own (a, d); active
            // before w = d/a if a > 0, after it if a < 0.
            let mut count = 0usize;
            for k in start..end {
                let a = val[k];
                if a == 0.0 {
                    continue;
                }
                let j = idx.at(k);
                if up[j] == INF {
                    // need r >= margin: d = margin − r, shrinks by a t
                    bw[count] = (margin[j] - r[j]) / a;
                    ba[count] = a;
                    bd[count] = margin[j] - r[j];
                    count += 1;
                }
                if lo[j] == -INF {
                    // need r <= −margin: d = r + margin, grows by a t
                    bw[count] = -(r[j] + margin[j]) / a;
                    ba[count] = -a;
                    bd[count] = r[j] + margin[j];
                    count += 1;
                }
            }
            if count == 0 {
                continue;
            }
            // The derivative at 0: over the active terms (d > 0) of −2 a d.
            let mut g0 = 0.0;
            for q in 0..count {
                if bd[q] > 0.0 {
                    g0 -= ba[q] * bd[q];
                }
            }
            if g0 == 0.0 {
                continue;
            }
            argsort_unstable_into(&bw[..count], &mut order);
            let mut t = 0.0;
            if g0 < 0.0 {
                // move right
                let (mut p, mut qq) = (0.0, 0.0);
                for q in 0..count {
                    let (a, d) = (ba[q], bd[q]);
                    if (a > 0.0 && d > 0.0) || (a < 0.0 && d >= 0.0) {
                        p += a * d;
                        qq += a * a;
                    }
                }
                let mut pos = 0usize;
                while pos < count && bw[order[pos]] <= 0.0 {
                    pos += 1;
                }
                loop {
                    let nxt = if pos < count { bw[order[pos]] } else { INF };
                    if qq > 0.0 {
                        let ts = p / qq;
                        if ts <= nxt {
                            t = pymax(ts, 0.0);
                            break;
                        }
                    }
                    if pos >= count {
                        if qq == 0.0 {
                            t = 0.0;
                        }
                        break;
                    }
                    let q = order[pos];
                    let (a, d) = (ba[q], bd[q]);
                    if a > 0.0 {
                        p -= a * d;
                        qq -= a * a;
                    } else {
                        p += a * d;
                        qq += a * a;
                    }
                    t = nxt;
                    pos += 1;
                    if qq <= 1e-300 && p >= 0.0 {
                        break;
                    }
                }
            } else {
                // move left
                let (mut p, mut qq) = (0.0, 0.0);
                for q in 0..count {
                    let (a, d) = (ba[q], bd[q]);
                    if (a > 0.0 && d >= 0.0) || (a < 0.0 && d > 0.0) {
                        p += a * d;
                        qq += a * a;
                    }
                }
                let mut pos = count as isize - 1;
                while pos >= 0 && bw[order[pos as usize]] >= 0.0 {
                    pos -= 1;
                }
                loop {
                    let nxt = if pos >= 0 { bw[order[pos as usize]] } else { -INF };
                    if qq > 0.0 {
                        let ts = p / qq;
                        if ts >= nxt {
                            t = pymin(ts, 0.0);
                            break;
                        }
                    }
                    if pos < 0 {
                        break;
                    }
                    let q = order[pos as usize];
                    let (a, d) = (ba[q], bd[q]);
                    if a > 0.0 {
                        p += a * d;
                        qq += a * a;
                    } else {
                        p -= a * d;
                        qq -= a * a;
                    }
                    t = nxt;
                    pos -= 1;
                    if qq <= 1e-300 && p <= 0.0 {
                        break;
                    }
                }
                if t < floor {
                    t = floor;
                }
            }
            if t == 0.0 || !t.is_finite() {
                continue;
            }
            if i >= n_eq && y[i] + t <= 0.0 {
                t = -y[i];
                y[i] = 0.0;
            } else {
                y[i] += t;
            }
            for k in start..end {
                r[idx.at(k)] += val[k] * t;
            }
        }
    }
    (y, last_count)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dual_sign_fix_k(
    c: &[f64],
    ptr: Ix,
    idx: Ix,
    val: &[f64],
    cptr: Ix,
    cidx: Ix,
    n_eq: usize,
    y: &[f64],
    lower: &[f64],
    upper: &[f64],
    margin: &[f64],
    sweeps: usize,
    full_sweeps: usize,
    square_sweeps: usize,
) -> (Vec<f64>, i64) {
    if !(lower.iter().any(|&v| v == -INF) || upper.iter().any(|&v| v == INF)) {
        return (y.to_vec(), 0);
    }
    let mut y = y.to_vec();
    clip_duals(&mut y, n_eq);
    // A free column's reduced cost has no side to be on: it is taken to
    // zero, and counted as there within round-off.
    let mut margin = margin.to_vec();
    let mut slack = vec![0.0; c.len()];
    for j in 0..c.len() {
        if lower[j] == -INF && upper[j] == INF {
            slack[j] = 1e-3 * margin[j];
            margin[j] = 0.0;
        }
    }
    let (mut r, width) = reduced_costs_by_row(c, ptr, idx, val, &y);
    if sweeps > 0 {
        if !sign_fix_abs(ptr, idx, val, n_eq, &mut y, &mut r, width, lower, upper, &margin, sweeps) {
            return (y, 0);
        }
    }
    sign_fix_square(
        ptr, idx, val, cptr, cidx, n_eq, y, r, width, lower, upper, &margin, &slack, full_sweeps,
        square_sweeps,
    )
}

fn count(v: i64) -> usize {
    v.max(0) as usize
}

/// `jaddle_mip.box_bound`: `(bound, rigorous)`.
#[cfg(feature = "python")]
#[pyfunction]
fn box_bound(
    py: Python<'_>,
    constant: f64,
    r: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    tol: f64,
) -> PyResult<(f64, bool)> {
    let (r, lo, up) = (f64s(r)?, f64s(lower)?, f64s(upper)?);
    let (r, lo, up) = (slice(&r), slice(&lo), slice(&up));
    Ok(py.detach(|| box_bound_k(constant, r, lo, up, tol)))
}

/// `box_bound` with the continuous variables' bounds widened
/// (`_BranchAndBound.bound_over`).
#[cfg(feature = "python")]
#[pyfunction]
fn widened_box_bound(
    py: Python<'_>,
    constant: f64,
    r: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    is_int: &Bound<'_, PyAny>,
    tol: f64,
) -> PyResult<(f64, bool)> {
    let (r, lo, up, ii) = (f64s(r)?, f64s(lower)?, f64s(upper)?, bools(is_int)?);
    let (r, lo, up, ii) = (slice(&r), slice(&lo), slice(&up), slice(&ii));
    Ok(py.detach(|| widened_box_bound_k(constant, r, lo, up, ii, tol)))
}

/// `jaddle_mip.lagrangian_terms` with `Aᵀ` as CSR arrays: `(−bᵀy, r)`.
/// `y` is copied, not changed.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn lagrangian_terms<'py>(
    py: Python<'py>,
    c: &Bound<'py, PyAny>,
    ptr: &Bound<'py, PyAny>,
    idx: &Bound<'py, PyAny>,
    val: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    n_eq: i64,
    y: &Bound<'py, PyAny>,
) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
    let (c, ptr, idx, val, b, y) = (f64s(c)?, ixs(ptr)?, ixs(idx)?, f64s(val)?, f64s(b)?, f64s(y)?);
    let (c, ptr, idx, val, b, y) = (slice(&c), ptr.view(), idx.view(), slice(&val), slice(&b), slice(&y));
    let (constant, r) = py.detach(|| {
        let mut y = y.to_vec();
        clip_duals(&mut y, count(n_eq));
        let r: Vec<f64> = (0..c.len()).map(|j| reduced_cost(c, ptr, idx, val, &y, j)).collect();
        (constant_of(b, &y), r)
    });
    Ok((constant, out(py, r)))
}

/// Fused exact `lagrangian_terms` + `widened_box_bound` in one GIL-released
/// pass: returns `(constant, r, bound, rigorous)` with `r = c + Aᵀy` summed
/// in CSR-of-`Aᵀ` order.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn terms_and_widened_bound<'py>(
    py: Python<'py>,
    c: &Bound<'py, PyAny>,
    ptr: &Bound<'py, PyAny>,
    idx: &Bound<'py, PyAny>,
    val: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    n_eq: i64,
    y: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    is_int: &Bound<'py, PyAny>,
    tol: f64,
) -> PyResult<(f64, Bound<'py, PyArray1<f64>>, f64, bool)> {
    let (c, ptr, idx, val, b, y) = (f64s(c)?, ixs(ptr)?, ixs(idx)?, f64s(val)?, f64s(b)?, f64s(y)?);
    let (lower, upper, is_int) = (f64s(lower)?, f64s(upper)?, bools(is_int)?);
    let (c, ptr, idx, val, b, y) = (slice(&c), ptr.view(), idx.view(), slice(&val), slice(&b), slice(&y));
    let (lower, upper, is_int) = (slice(&lower), slice(&upper), slice(&is_int));
    let (constant, r, bound, rigorous) = py.detach(|| {
        let mut y = y.to_vec();
        clip_duals(&mut y, count(n_eq));
        let r: Vec<f64> = (0..c.len()).map(|j| reduced_cost(c, ptr, idx, val, &y, j)).collect();
        let constant = constant_of(b, &y);
        let (bound, rigorous) = widened_box_bound_k(constant, &r, lower, upper, is_int, tol);
        (constant, r, bound, rigorous)
    });
    Ok((constant, out(py, r), bound, rigorous))
}

/// `jaddle_mip._exact_side_bound` in one pass: the duals assembled and
/// clipped, reduced costs at infinite bounds no larger than
/// `roundoff·(1 + max|c|)` zeroed, continuous bounds widened, and the box
/// bound. `y_ineq` must hold at least `m − n_eq` entries.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn exact_side_bound(
    py: Python<'_>,
    c: &Bound<'_, PyAny>,
    ptr: &Bound<'_, PyAny>,
    idx: &Bound<'_, PyAny>,
    val: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    n_eq: i64,
    y_eq: &Bound<'_, PyAny>,
    y_ineq: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    upper: &Bound<'_, PyAny>,
    is_int: &Bound<'_, PyAny>,
    roundoff: f64,
    tol: f64,
) -> PyResult<(f64, bool)> {
    let (c, ptr, idx, val, b) = (f64s(c)?, ixs(ptr)?, ixs(idx)?, f64s(val)?, f64s(b)?);
    let (y_eq, y_ineq, lower, upper, is_int) =
        (f64s(y_eq)?, f64s(y_ineq)?, f64s(lower)?, f64s(upper)?, bools(is_int)?);
    let (c, ptr, idx, val, b) = (slice(&c), ptr.view(), idx.view(), slice(&val), slice(&b));
    let (y_eq, y_ineq, lower, upper, is_int) =
        (slice(&y_eq), slice(&y_ineq), slice(&lower), slice(&upper), slice(&is_int));
    let n_eq = count(n_eq);
    let m = b.len();
    if y_ineq.len() < m.saturating_sub(n_eq) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "y_ineq is shorter than the inequality rows",
        ));
    }
    Ok(py.detach(|| {
        let mut y = vec![0.0; m];
        for i in 0..n_eq.min(y_eq.len()).min(m) {
            y[i] = y_eq[i];
        }
        for i in n_eq..m {
            y[i] = y_ineq[i - n_eq];
        }
        clip_duals(&mut y, n_eq);
        let largest = c.iter().fold(0.0, |acc: f64, v| pymax(acc, v.abs()));
        let limit = roundoff * (1.0 + largest);
        let mut total = 0.0;
        let mut rigorous = true;
        for j in 0..c.len() {
            let mut rj = reduced_cost(c, ptr, idx, val, &y, j);
            let (lo, up) = (lower[j], upper[j]);
            if ((rj > 0.0 && !lo.is_finite()) || (rj < 0.0 && !up.is_finite())) && rj.abs() <= limit {
                rj = 0.0;
            }
            let cont = !is_int[j];
            let t = term(rj, widen(lo, true, cont), widen(up, false, cont));
            if !t.is_finite() {
                if rj.abs() > tol {
                    return (-INF, true);
                }
                rigorous = false;
                continue;
            }
            total += t;
        }
        (constant_of(b, &y) + total, rigorous)
    }))
}

/// Coordinate ascent on the Lagrangian bound
/// `g(y) = −bᵀy + Σⱼ min(rⱼlⱼ, rⱼuⱼ)`, `r = c + Aᵀy`, from the duals `y`,
/// with `A` as CSR arrays (by row) and the continuous bounds widened as
/// `widened_box_bound` does: each row's dual moves to where the slope of
/// `g` along it changes sign, for `sweeps` passes, or until a pass moves
/// nothing or the bound reaches `target`. Returns `(y, moves)`; `y` is a
/// new array.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (c, ptr, idx, val, b, n_eq, y, lower, upper, is_int, sweeps, target, cptr=None, cidx=None))]
#[allow(clippy::too_many_arguments)]
fn dual_ascent<'py>(
    py: Python<'py>,
    c: &Bound<'py, PyAny>,
    ptr: &Bound<'py, PyAny>,
    idx: &Bound<'py, PyAny>,
    val: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    n_eq: i64,
    y: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    is_int: &Bound<'py, PyAny>,
    sweeps: i64,
    target: f64,
    cptr: Option<&Bound<'py, PyAny>>,
    cidx: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, i64)> {
    let (c, ptr, idx, val, b, y) = (f64s(c)?, ixs(ptr)?, ixs(idx)?, f64s(val)?, f64s(b)?, f64s(y)?);
    let (lower, upper, is_int) = (f64s(lower)?, f64s(upper)?, bools(is_int)?);
    let cptr_arr = cptr.map(ixs).transpose()?;
    let cidx_arr = cidx.map(ixs).transpose()?;
    let cols = match (cptr_arr.as_ref(), cidx_arr.as_ref()) {
        (Some(cp), Some(ci)) => Some((cp.view(), ci.view())),
        _ => None,
    };
    let (c, ptr, idx, val, b, y) = (slice(&c), ptr.view(), idx.view(), slice(&val), slice(&b), slice(&y));
    let (lower, upper, is_int) = (slice(&lower), slice(&upper), slice(&is_int));
    let (y, moves) = py.detach(|| {
        dual_ascent_k(
            c, ptr, idx, val, b, count(n_eq), y, lower, upper, is_int, count(sweeps), target, cols,
        )
    });
    Ok((out(py, y), moves))
}

/// Duals near `y` whose reduced costs `r = c + Aᵀy` point at no infinite
/// bound, so their Lagrangian bound is finite and rigorous: passes on the
/// total shortfall (weighted medians), then on the squared shortfall, the
/// first `full_sweeps` of those over every row and the rest over the rows
/// of the columns still on the wrong side (`cptr`/`cidx`). Returns `(y,
/// wrong)`: `wrong` reduced costs still point at an infinite bound.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn dual_sign_fix<'py>(
    py: Python<'py>,
    c: &Bound<'py, PyAny>,
    ptr: &Bound<'py, PyAny>,
    idx: &Bound<'py, PyAny>,
    val: &Bound<'py, PyAny>,
    cptr: &Bound<'py, PyAny>,
    cidx: &Bound<'py, PyAny>,
    n_eq: i64,
    y: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    margin: &Bound<'py, PyAny>,
    sweeps: i64,
    full_sweeps: i64,
    square_sweeps: i64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, i64)> {
    let (c, ptr, idx, val, cptr, cidx) =
        (f64s(c)?, ixs(ptr)?, ixs(idx)?, f64s(val)?, ixs(cptr)?, ixs(cidx)?);
    let (y, lower, upper, margin) = (f64s(y)?, f64s(lower)?, f64s(upper)?, f64s(margin)?);
    let (c, ptr, idx, val, cptr, cidx) =
        (slice(&c), ptr.view(), idx.view(), slice(&val), cptr.view(), cidx.view());
    let (y, lower, upper, margin) = (slice(&y), slice(&lower), slice(&upper), slice(&margin));
    let (y, wrong) = py.detach(|| {
        dual_sign_fix_k(
            c, ptr, idx, val, cptr, cidx, count(n_eq), y, lower, upper, margin, count(sweeps),
            count(full_sweeps), count(square_sweeps),
        )
    });
    Ok((out(py, y), wrong))
}

#[cfg(feature = "python")]
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(box_bound, m)?)?;
    m.add_function(wrap_pyfunction!(widened_box_bound, m)?)?;
    m.add_function(wrap_pyfunction!(lagrangian_terms, m)?)?;
    m.add_function(wrap_pyfunction!(terms_and_widened_bound, m)?)?;
    m.add_function(wrap_pyfunction!(exact_side_bound, m)?)?;
    m.add_function(wrap_pyfunction!(dual_ascent, m)?)?;
    m.add_function(wrap_pyfunction!(dual_sign_fix, m)?)?;
    Ok(())
}
