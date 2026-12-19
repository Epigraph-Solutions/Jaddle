//! Cut separation from rows. `jaddle_mip.CutSeparator(backend="native")`
//! uses it, and `backend="auto"` picks it when the extension is built.
//!
//! One call (`separate`) does a whole round: for each tight row and sense,
//! the lifted cover cuts of the row, its aggregation path, the c-MIR cut of
//! each level (with variable-bound substitution), the flow cover cut of
//! each level with a continuous variable, and the cover cuts of the levels
//! beyond the row. The cuts are cleaned (`clean_cut`) and come back in the
//! order the numpy separators give them. Every function here mirrors the
//! numpy one of the same name in `jaddle_mip` step for step, so the cuts
//! are the same up to rounding in the last bits: sums here run in entry
//! order, numpy's pairwise or in BLAS.

use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::common::*;

const COVER: i64 = 0; // cut families, as `separate` reports them
const MIR: i64 = 1;
const FLOW: i64 = 2;
const GUB: i64 = 3;
const VB_TIE: f64 = 1e-6; // `jaddle_mip._VB_TIE`
const CMIR_FLIP_WORK: usize = 200_000; // `jaddle_mip._CMIR_FLIP_WORK`
const CMIR_MIN_FLIPS: usize = 16;
// `jaddle_mip._CUT_MIN_RANGE` and `_CUT_MIN_COEF`: a cut whose left side
// moves by at most the first over the box, or whose largest coefficient is
// below the second, is round-off and is dropped.
const CUT_MIN_RANGE: f64 = 1e-6;
const CUT_MIN_COEF: f64 = 1e-9;
const COVER_CLASSES: usize = 8; // `jaddle_mip._COVER_CLASSES`
const INF: f64 = f64::INFINITY;

/// A cut `coef · x[idx] <= rhs`.
type Cut = (Vec<i64>, Vec<f64>, f64);

/// The columns' values and boxes a round reads.
#[derive(Clone, Copy)]
struct Point<'a> {
    x: &'a [f64],
    lower: &'a [f64],
    upper: &'a [f64],
}

/// Variable bounds by column: entries `ptr[y]..ptr[y + 1]` (kind 0 for an
/// upper bound `y <= d + c·z`, 1 for a lower one).
#[derive(Clone, Copy)]
struct Vb<'a> {
    ptr: Ix<'a>,
    kind: Ix<'a>,
    z: Ix<'a>,
    c: &'a [f64],
    d: &'a [f64],
}

#[inline(always)]
fn norm(v: &[f64]) -> f64 {
    v.iter().map(|a| a * a).sum::<f64>().sqrt()
}

/// `(coef · x[idx] − rhs) / ‖coef‖`.
fn efficacy(idx: &[i64], coef: &[f64], rhs: f64, x: &[f64]) -> f64 {
    let mut total = 0.0;
    for k in 0..idx.len() {
        total += coef[k] * x[idx[k] as usize];
    }
    (total - rhs) / norm(coef)
}

fn neg(v: &[f64]) -> Vec<f64> {
    v.iter().map(|a| -a).collect()
}

fn gather<T: Copy>(v: &[T], at: &[usize]) -> Vec<T> {
    at.iter().map(|&k| v[k]).collect()
}

/// `jaddle_mip._clean_cut`.
fn clean_cut(idx: &[i64], coef: &[f64], rhs: f64, pt: Point, cut_tiny: f64) -> Option<Cut> {
    let mut ix = Vec::with_capacity(idx.len());
    let mut co = Vec::with_capacity(idx.len());
    for k in 0..idx.len() {
        if coef[k] != 0.0 {
            ix.push(idx[k]);
            co.push(coef[k]);
        }
    }
    let mut rhs = rhs;
    if ix.is_empty() || !rhs.is_finite() {
        return None;
    }
    let largest = co.iter().fold(0.0, |m: f64, c| pymax(m, c.abs()));
    let tiny: Vec<bool> = co.iter().map(|c| c.abs() < cut_tiny * largest).collect();
    if tiny.iter().any(|&t| t) {
        let mut worst = 0.0;
        for k in 0..ix.len() {
            if !tiny[k] {
                continue;
            }
            let c = co[k];
            let j = ix[k] as usize;
            let w = if c > 0.0 { c * pt.lower[j] } else { c * pt.upper[j] };
            if !w.is_finite() {
                return None;
            }
            worst += w;
        }
        rhs -= worst;
        let (mut i2, mut c2) = (Vec::new(), Vec::new());
        for k in 0..ix.len() {
            if !tiny[k] {
                i2.push(ix[k]);
                c2.push(co[k]);
            }
        }
        ix = i2;
        co = c2;
    }
    // Round-off (`jaddle_mip._cut_is_roundoff`).
    let mut largest = 0.0;
    let mut spread = 0.0;
    for k in 0..co.len() {
        let a = co[k].abs();
        largest = pymax(largest, a);
        let j = ix[k] as usize;
        spread += a * (pt.upper[j] - pt.lower[j]);
    }
    if largest < CUT_MIN_COEF || spread <= CUT_MIN_RANGE {
        return None;
    }
    Some((ix, co, rhs + 1e-9 * (1.0 + rhs.abs())))
}

// Lifted knapsack covers

struct Knapsack {
    cols: Vec<i64>,
    w: Vec<f64>,
    comp: Vec<bool>,
    z: Vec<f64>,
    capacity: f64,
}

/// `jaddle_mip._knapsack`.
#[allow(clippy::too_many_arguments)]
fn knapsack(idx: &[i64], a: &[f64], b: f64, pt: Point, is_binary: &[bool], tol: f64) -> Option<Knapsack> {
    let k = idx.len();
    let n_bin = idx.iter().filter(|&&j| is_binary[j as usize]).count();
    if n_bin < 2 {
        return None;
    }
    let mut low = 0.0;
    for p in 0..k {
        let j = idx[p] as usize;
        if is_binary[j] {
            continue;
        }
        let v = if a[p] > 0.0 { a[p] * pt.lower[j] } else { a[p] * pt.upper[j] };
        if !v.is_finite() {
            return None;
        }
        low += v;
    }
    let mut ks = Knapsack {
        cols: Vec::with_capacity(n_bin),
        w: Vec::with_capacity(n_bin),
        comp: Vec::with_capacity(n_bin),
        z: Vec::with_capacity(n_bin),
        capacity: 0.0,
    };
    let mut comp_sum = 0.0;
    for p in 0..k {
        let j = idx[p] as usize;
        if !is_binary[j] {
            continue;
        }
        let c = a[p] < 0.0;
        let weight = a[p].abs();
        if c {
            comp_sum += weight;
        }
        let zp = if c { 1.0 - pt.x[j] } else { pt.x[j] };
        let useful = weight > 1e-12;
        if useful {
            ks.cols.push(idx[p]);
            ks.w.push(weight);
            ks.comp.push(c);
            ks.z.push(pymin(pymax(zp, 0.0), 1.0));
        }
    }
    let mut capacity = b - low + comp_sum;
    capacity += tol * (1.0 + pymax(b.abs(), capacity.abs()));
    if capacity < 0.0 || ks.w.iter().sum::<f64>() <= capacity + 1e-9 * (1.0 + capacity.abs()) {
        return None;
    }
    ks.capacity = capacity;
    Some(ks)
}

/// `jaddle_mip._lift_cover`: `(violated, π)`; `π` is the lifted
/// coefficients when `violated`.
fn lift_cover(cover: &[usize], w: &[f64], z: &[f64], capacity: f64, floor: Option<&[f64]>) -> (bool, Vec<f64>) {
    let rhs = cover.len() as i64 - 1;
    let mut pi = match floor {
        Some(f) => f.to_vec(),
        None => vec![0.0; w.len()],
    };
    let mut outside = vec![true; w.len()];
    for &item in cover {
        pi[item] = 1.0;
        outside[item] = false;
    }
    if rhs < 0 {
        return (false, pi);
    }
    let rhs_u = rhs as usize;
    // The cover alone reaches value v at least weight with its v lightest.
    let mut least = vec![0.0; rhs_u + 1];
    let mut lightest = gather(w, cover);
    lightest.sort_by(|a, b| fcmp(*a, *b));
    for v in 0..rhs_u {
        least[v + 1] = least[v] + lightest[v];
    }
    let slack = 1e-9 * (1.0 + capacity.abs());
    let rest: Vec<usize> = (0..w.len()).filter(|&q| outside[q]).collect();
    let order = stable_by_two(&neg(&gather(z, &rest)), &neg(&gather(w, &rest)));
    let mut decided = false;
    for &o in &order {
        let item = rest[o];
        if !decided && z[item] <= 0.0 {
            // Only items at zero are left: the violation is final.
            decided = true;
            let mut violation = -(rhs as f64);
            for q in 0..pi.len() {
                violation += pi[q] * z[q];
            }
            if violation <= 1e-6 {
                return (false, pi);
            }
        }
        let room = capacity - w[item] + slack;
        let alpha = if room < 0.0 {
            rhs_u
        } else {
            let mut top = rhs_u;
            while least[top] > room {
                top -= 1;
            }
            rhs_u - top
        };
        if alpha == 0 {
            continue;
        }
        pi[item] = pymax(alpha as f64, pi[item]);
        for v in (alpha..=rhs_u).rev() {
            least[v] = pymin(least[v], least[v - alpha] + w[item]);
        }
    }
    (true, pi)
}

/// Whether the cut is one of those found already.
fn cut_found(found: &[Cut], idx: &[i64], coef: &[f64], rhs: f64) -> bool {
    found.iter().any(|(i, c, r)| *r == rhs && i.as_slice() == idx && c.as_slice() == coef)
}

/// Whether `load = Σ w z` over an integral `z` fits under `threshold`.
fn integral_and_fits(w: &[f64], z: &[f64], threshold: f64) -> bool {
    let mut load = 0.0;
    for q in 0..z.len() {
        let z_int = (z[q] + 0.5).floor();
        if (z[q] - z_int).abs() > 1e-9 {
            return false;
        }
        load += w[q] * z_int;
    }
    load <= threshold
}

/// The first prefix of `order` whose weight passes `threshold`, trimmed of
/// the members (least `trim` first) it can do without, sorted.
fn greedy_cover(order: &[usize], weight: &[f64], trim: &[f64], threshold: f64) -> Option<Vec<usize>> {
    let mut total = 0.0;
    let mut end = None;
    for (p, &o) in order.iter().enumerate() {
        total += weight[o];
        if total > threshold {
            end = Some(p);
            break;
        }
    }
    let chosen = &order[..end? + 1];
    let mut total = 0.0;
    for &g in chosen {
        total += weight[g];
    }
    let mut keep = vec![true; chosen.len()];
    for position in argsort(&gather(trim, chosen)) {
        if total - weight[chosen[position]] > threshold {
            total -= weight[chosen[position]];
            keep[position] = false;
        }
    }
    let mut kept: Vec<usize> = (0..chosen.len()).filter(|&q| keep[q]).map(|q| chosen[q]).collect();
    kept.sort_unstable();
    Some(kept)
}

/// The cut of a lifted cover `pi` over the knapsack, unless it is weak or
/// found already: `(efficacy, cut)`.
fn cover_cut_of(ks: &Knapsack, pi: &[f64], rhs_z: f64, found: &[Cut]) -> Option<(f64, Cut)> {
    let mut violation = 0.0;
    for q in 0..pi.len() {
        violation += pi[q] * ks.z[q];
    }
    violation -= rhs_z;
    if violation <= 1e-6 {
        return None;
    }
    let members: Vec<usize> = (0..pi.len()).filter(|&q| pi[q] != 0.0).collect();
    let mut coef = Vec::with_capacity(members.len());
    let mut rhs = rhs_z;
    for &q in &members {
        coef.push(if ks.comp[q] { -pi[q] } else { pi[q] });
        if ks.comp[q] {
            rhs -= pi[q];
        }
    }
    let cols = gather(&ks.cols, &members);
    if cut_found(found, &cols, &coef, rhs) {
        return None;
    }
    Some((violation / norm(&gather(pi, &members)), (cols, coef, rhs)))
}

/// The cuts, most efficacious first (ties in the order found).
fn by_efficacy(efficacies: Vec<f64>, cuts: Vec<Cut>) -> Vec<Cut> {
    if cuts.len() <= 1 {
        return cuts;
    }
    let order = argsort(&neg(&efficacies));
    let mut slots: Vec<Option<Cut>> = cuts.into_iter().map(Some).collect();
    order.iter().map(|&k| slots[k].take().unwrap()).collect()
}

/// `jaddle_mip.gub_cover_cuts`: the cuts, most violated first.
#[allow(clippy::too_many_arguments)]
fn gub_cover_cuts_k(idx: &[i64], a: &[f64], b: f64, pt: Point, is_binary: &[bool], gub: Ix, tol: f64) -> Vec<Cut> {
    let mut cuts: Vec<Cut> = Vec::new();
    let Some(ks) = knapsack(idx, a, b, pt, is_binary, tol) else {
        return cuts;
    };
    let (w, z) = (&ks.w, &ks.z);
    let k = ks.cols.len();
    let group: Vec<i64> = (0..k)
        .map(|p| if ks.comp[p] { -1 } else { gub.get(ks.cols[p] as usize) })
        .collect();
    let mut label = vec![0usize; k];
    let mut count = 0usize;
    let mut previous = -1i64;
    for p in argsort_int(&group) {
        if group[p] < 0 || group[p] != previous {
            count += 1;
        }
        label[p] = count - 1;
        previous = group[p];
    }
    let mut size = vec![0i64; count];
    for p in 0..k {
        size[label[p]] += 1;
    }
    if size.iter().copied().max().unwrap_or(0) < 2 {
        return cuts;
    }
    let capacity = ks.capacity;
    let threshold = capacity + 1e-9 * (1.0 + capacity.abs());
    if integral_and_fits(w, z, threshold) {
        return cuts;
    }
    let mut rep = vec![usize::MAX; count];
    for p in 0..k {
        let q = rep[label[p]];
        if q == usize::MAX || z[p] > z[q] || (z[p] == z[q] && w[p] > w[q]) {
            rep[label[p]] = p;
        }
    }
    let wr = gather(w, &rep);
    let mut heavy = vec![false; k];
    let mut mass = vec![0.0; count];
    let mut z_total = 0.0;
    for p in 0..k {
        heavy[p] = w[p] >= wr[label[p]];
        if heavy[p] {
            mass[label[p]] += z[p];
        }
        z_total += z[p];
    }
    let open: Vec<f64> = mass.iter().map(|m| 1.0 - m).collect();
    let ratio: Vec<f64> = (0..count).map(|g| open[g] / wr[g]).collect();
    let orders = [argsort(&ratio), stable_by_two(&open, &neg(&wr)), argsort(&neg(&wr))];
    let mut seen: Vec<Vec<usize>> = Vec::new();
    let mut efficacies = Vec::new();
    for order in &orders {
        let Some(chosen) = greedy_cover(order, &wr, &mass, threshold) else {
            continue;
        };
        if chosen.iter().map(|&g| size[g]).max().unwrap_or(0) < 2 {
            continue;
        }
        if seen.contains(&chosen) {
            continue;
        }
        seen.push(chosen.clone());
        let rhs_z = chosen.len() as f64 - 1.0;
        let in_cover: f64 = chosen.iter().map(|&g| mass[g]).sum();
        if in_cover - rhs_z + pymax(rhs_z, 1.0) * (z_total - in_cover) <= 1e-6 {
            continue;
        }
        let mut inside = vec![false; count];
        for &g in &chosen {
            inside[g] = true;
        }
        let floor: Vec<f64> = (0..k)
            .map(|p| if inside[label[p]] && heavy[p] { 1.0 } else { 0.0 })
            .collect();
        let mut cover = gather(&rep, &chosen);
        cover.sort_unstable();
        let (violated, pi) = lift_cover(&cover, w, z, capacity, Some(&floor));
        if !violated {
            continue;
        }
        if let Some((eff, cut)) = cover_cut_of(&ks, &pi, rhs_z, &cuts) {
            efficacies.push(eff);
            cuts.push(cut);
        }
    }
    by_efficacy(efficacies, cuts)
}

/// `jaddle_mip._class_covers`, appended to `covers`.
fn class_covers(w: &[f64], z: &[f64], threshold: f64, covers: &mut Vec<Vec<usize>>) {
    let by_weight = argsort(w);
    let mut masses = Vec::new();
    let mut found: Vec<Vec<usize>> = Vec::new();
    let mut start = 0;
    while start < by_weight.len() {
        let v = w[by_weight[start]];
        let mut end = start + 1;
        while end < by_weight.len() && w[by_weight[end]] == v {
            end += 1;
        }
        let need = (threshold / v).floor() as i64 + 1;
        if 2 <= need && need <= (end - start) as i64 {
            let members = &by_weight[start..end];
            let order = argsort(&neg(&gather(z, members)));
            let mut cover: Vec<usize> = order[..need as usize].iter().map(|&q| members[q]).collect();
            let mass: f64 = cover.iter().map(|&q| z[q]).sum();
            if mass > 1e-9 {
                masses.push(mass);
                cover.sort_unstable();
                found.push(cover);
            }
        }
        start = end;
    }
    if found.is_empty() {
        return;
    }
    let order = argsort(&neg(&masses));
    for &k in order.iter().take(COVER_CLASSES) {
        covers.push(found[k].clone());
    }
}

/// `jaddle_mip.cover_cuts`: the cuts, most violated first.
#[allow(clippy::too_many_arguments)]
fn cover_cuts_k(idx: &[i64], a: &[f64], b: f64, pt: Point, is_binary: &[bool], max_covers: i64, tol: f64) -> Vec<Cut> {
    let mut cuts: Vec<Cut> = Vec::new();
    let Some(ks) = knapsack(idx, a, b, pt, is_binary, tol) else {
        return cuts;
    };
    let (w, z, capacity) = (&ks.w, &ks.z, ks.capacity);
    let threshold = capacity + 1e-9 * (1.0 + capacity.abs());
    if integral_and_fits(w, z, threshold) {
        return cuts;
    }
    let open: Vec<f64> = z.iter().map(|v| 1.0 - v).collect();
    let ratio: Vec<f64> = (0..w.len()).map(|q| open[q] / w[q]).collect();
    let orders = [argsort(&ratio), stable_by_two(&open, &neg(w)), argsort(&neg(w))];
    let z_total: f64 = z.iter().sum(); // z is in [0, 1]: its positive part is itself
    let mut covers: Vec<Vec<usize>> = Vec::new();
    for order in orders.iter().take(max_covers.clamp(0, 3) as usize) {
        if let Some(cover) = greedy_cover(order, w, z, threshold) {
            covers.push(cover);
        }
    }
    if max_covers >= 3 {
        class_covers(w, z, threshold, &mut covers);
    }
    let mut seen: Vec<&Vec<usize>> = Vec::new();
    let mut efficacies = Vec::new();
    for cover in &covers {
        if seen.contains(&cover) {
            continue;
        }
        seen.push(cover);
        let rhs_z = cover.len() as f64 - 1.0;
        let in_cover: f64 = cover.iter().map(|&q| z[q]).sum();
        if in_cover - rhs_z + rhs_z * (z_total - in_cover) <= 1e-6 {
            continue;
        }
        let (violated, pi) = lift_cover(cover, w, z, capacity, None);
        if !violated {
            continue;
        }
        if let Some((eff, cut)) = cover_cut_of(&ks, &pi, rhs_z, &cuts) {
            efficacies.push(eff);
            cuts.push(cut);
        }
    }
    by_efficacy(efficacies, cuts)
}

// c-MIR

/// One gathered row for the c-MIR: coefficients, values, boxes and
/// integrality of its entries.
struct Gathered<'a> {
    a: &'a [f64],
    b: f64,
    xv: &'a [f64],
    lo: &'a [f64],
    up: &'a [f64],
    integer: &'a [bool],
}

/// The MIR coefficient of entry `p` for divisor `delta` and fraction `f`.
#[inline(always)]
fn mir_coef(g: &Gathered, use_upper: &[bool], p: usize, delta: f64, f: f64) -> f64 {
    let sign = if use_upper[p] { -1.0 } else { 1.0 };
    let at = g.a[p] * sign;
    if g.integer[p] {
        let q = at / delta;
        let fj = q - q.floor();
        (q.floor() + pymax(fj - f, 0.0) / (1.0 - f)) * sign
    } else if at < 0.0 {
        at / (delta * (1.0 - f)) * sign
    } else {
        0.0
    }
}

/// `β/δ` after the shift to the chosen bounds, and its fraction, or `None`
/// when the fraction is too near an integer.
#[inline(always)]
fn mir_beta(g: &Gathered, use_upper: &[bool], delta: f64) -> Option<(f64, f64)> {
    let mut beta = g.b;
    for p in 0..g.a.len() {
        beta -= g.a[p] * if use_upper[p] { g.up[p] } else { g.lo[p] };
    }
    beta /= delta;
    let f = beta - beta.floor();
    if !(0.01..=0.99).contains(&f) {
        return None;
    }
    Some((beta, f))
}

/// `jaddle_mip._cmir_for`: `(efficacy, coef, rhs)`.
fn cmir_for(g: &Gathered, use_upper: &[bool], delta: f64) -> Option<(f64, Vec<f64>, f64)> {
    let (beta, f) = mir_beta(g, use_upper, delta)?;
    let coef: Vec<f64> = (0..g.a.len()).map(|p| mir_coef(g, use_upper, p, delta, f)).collect();
    let nrm = norm(&coef);
    if nrm == 0.0 {
        return None;
    }
    let mut rhs = beta.floor();
    let mut lhs = 0.0;
    for p in 0..g.a.len() {
        rhs += coef[p] * if use_upper[p] { g.up[p] } else { g.lo[p] };
        lhs += coef[p] * g.xv[p];
    }
    Some(((lhs - rhs) / nrm, coef, rhs))
}

/// `cmir_for`'s efficacy alone, without building the cut: the same sums in
/// the same order, so the same bits.
fn cmir_efficacy(g: &Gathered, use_upper: &[bool], delta: f64) -> Option<f64> {
    let (beta, f) = mir_beta(g, use_upper, delta)?;
    let mut squares = 0.0;
    let mut rhs = beta.floor();
    let mut lhs = 0.0;
    for p in 0..g.a.len() {
        let c = mir_coef(g, use_upper, p, delta, f);
        squares += c * c;
        rhs += c * if use_upper[p] { g.up[p] } else { g.lo[p] };
        lhs += c * g.xv[p];
    }
    let nrm = squares.sqrt();
    if nrm == 0.0 {
        return None;
    }
    Some((lhs - rhs) / nrm)
}

/// `jaddle_mip._cmir_search` over gathered entries: `(coef, rhs)` with
/// `coef` aligned with the entries.
fn cmir_core(g: &Gathered, max_divisors: i64) -> Option<(Vec<f64>, f64)> {
    let k = g.a.len();
    if !g.integer.iter().any(|&v| v) {
        return None;
    }
    let mut use_upper = vec![false; k];
    let mut candidates = Vec::new();
    for p in 0..k {
        use_upper[p] = g.up[p].is_finite() && (!g.lo[p].is_finite() || g.up[p] - g.xv[p] < g.xv[p] - g.lo[p]);
        let bound = if use_upper[p] { g.up[p] } else { g.lo[p] };
        if !bound.is_finite() {
            return None;
        }
        let t = pymax(if use_upper[p] { g.up[p] - g.xv[p] } else { g.xv[p] - g.lo[p] }, 0.0);
        if g.integer[p] && t > 1e-6 && g.a[p].abs() > 1e-9 {
            candidates.push(g.a[p].abs());
        }
    }
    if candidates.is_empty() {
        return None;
    }
    candidates.sort_by(|a, b| fcmp(*a, *b));
    candidates.dedup();
    candidates.reverse();
    candidates.truncate(max_divisors.max(0) as usize);
    candidates.push(1.0);
    let mut best: Option<(f64, f64)> = None; // (efficacy, delta)
    for &delta in &candidates {
        if let Some(eff) = cmir_efficacy(g, &use_upper, delta) {
            if best.is_none_or(|(e, _)| eff > e) {
                best = Some((eff, delta));
            }
        }
    }
    let (mut best_eff, mut best_delta) = best?;
    for scale in [2.0, 4.0, 8.0] {
        // From the best divisor so far, which this loop moves.
        let delta = best_delta / scale;
        if let Some(eff) = cmir_efficacy(g, &use_upper, delta) {
            if eff > best_eff {
                best_eff = eff;
                best_delta = delta;
            }
        }
    }
    // Complementation flips, for integers strictly inside finite bounds.
    let which: Vec<usize> = (0..k)
        .filter(|&p| {
            g.integer[p]
                && g.lo[p].is_finite()
                && g.up[p].is_finite()
                && g.xv[p] > g.lo[p] + 1e-6
                && g.xv[p] < g.up[p] - 1e-6
        })
        .collect();
    let distance: Vec<f64> = which.iter().map(|&p| -pymin(g.xv[p] - g.lo[p], g.up[p] - g.xv[p])).collect();
    let flips = CMIR_MIN_FLIPS.max(CMIR_FLIP_WORK / k.max(1));
    for &q in argsort(&distance).iter().take(flips) {
        let j = which[q];
        use_upper[j] = !use_upper[j];
        match cmir_efficacy(g, &use_upper, best_delta) {
            Some(eff) if eff > best_eff + 1e-12 => best_eff = eff,
            _ => use_upper[j] = !use_upper[j],
        }
    }
    if best_eff <= 1e-9 {
        return None;
    }
    let (_, coef, rhs) = cmir_for(g, &use_upper, best_delta)?;
    Some((coef, rhs))
}

/// `jaddle_mip._cmir_search` over the columns `idx`.
fn cmir_search(idx: &[i64], a: &[f64], b: f64, pt: Point, is_int: &[bool], max_divisors: i64) -> Option<(Vec<f64>, f64)> {
    let at: Vec<usize> = idx.iter().map(|&j| j as usize).collect();
    let (xv, lo, up, integer) = (gather(pt.x, &at), gather(pt.lower, &at), gather(pt.upper, &at), gather(is_int, &at));
    cmir_core(&Gathered { a, b, xv: &xv, lo: &lo, up: &up, integer: &integer }, max_divisors)
}

/// Scratch over the columns, left as found: positions (all −1) and sums
/// (all 0).
struct Scratch {
    pos: Vec<i64>,
    acc: Vec<f64>,
}

impl Scratch {
    /// Add `v` to column `col`'s sum, noting it in `touched`.
    #[inline(always)]
    fn add(&mut self, col: usize, v: f64, touched: &mut Vec<usize>) {
        if self.pos[col] < 0 {
            self.pos[col] = 0;
            touched.push(col);
        }
        self.acc[col] += v;
    }

    /// The columns touched (sorted) and their sums, the scratch reset.
    fn collect(&mut self, touched: &mut [usize]) -> (Vec<i64>, Vec<f64>) {
        touched.sort_unstable();
        let mut cols = Vec::with_capacity(touched.len());
        let mut coef = Vec::with_capacity(touched.len());
        for &j in touched.iter() {
            cols.push(j as i64);
            coef.push(self.acc[j]);
            self.acc[j] = 0.0;
            self.pos[j] = -1;
        }
        (cols, coef)
    }
}

/// `jaddle_mip._substituted_cmir`.
#[allow(clippy::too_many_arguments)]
fn substituted_cmir(
    idx: &[i64],
    a: &[f64],
    b: f64,
    pt: Point,
    is_int: &[bool],
    max_divisors: i64,
    vb: Vb,
    sc: &mut Scratch,
) -> Option<Cut> {
    let n = pt.x.len();
    let size = idx.len();
    let mut b = b;
    // `coef` as an insertion-ordered dict: keys, values, and alive.
    let mut keys: Vec<usize> = Vec::with_capacity(2 * size);
    let mut vals: Vec<f64> = Vec::with_capacity(2 * size);
    let mut alive: Vec<bool> = Vec::with_capacity(2 * size);
    for p in 0..size {
        let j = idx[p] as usize;
        if sc.pos[j] < 0 {
            sc.pos[j] = keys.len() as i64;
            keys.push(j);
            vals.push(0.0);
            alive.push(true);
        }
        vals[sc.pos[j] as usize] = a[p];
    }
    struct Sub {
        kind: i64,
        y: usize,
        z: usize,
        c: f64,
        d: f64,
        t_coef: f64,
        t_value: f64,
    }
    let mut subs: Vec<Sub> = Vec::new();
    for p in 0..size {
        let y = idx[p] as usize;
        if is_int[y] || vb.ptr.at(y) == vb.ptr.at(y + 1) {
            continue;
        }
        let (a_y, x_y) = (vals[sc.pos[y] as usize], pt.x[y]);
        // Ties go to the side whose shifted term the MIR drops (kind 1, a
        // lower bound, when a_y > 0; kind 0 when a_y < 0), as in jaddle_mip.
        let prefer = if a_y > 0.0 { 1 } else { 0 };
        let (lb_distance, ub_distance) = (x_y - pt.lower[y], pt.upper[y] - x_y);
        let mut best_distance = pymin(lb_distance, ub_distance);
        let mut held = if lb_distance <= ub_distance { 1 } else { 0 };
        let mut best: Option<usize> = None;
        for e in vb.ptr.at(y)..vb.ptr.at(y + 1) {
            let implied = vb.d[e] + vb.c[e] * pt.x[vb.z.at(e)];
            let kind = vb.kind.get(e);
            let distance = if kind == 0 { implied - x_y } else { x_y - implied };
            let better = if distance < best_distance - VB_TIE {
                true
            } else if distance <= best_distance + VB_TIE {
                kind == prefer || held != prefer
            } else {
                false
            };
            if better {
                best_distance = distance;
                best = Some(e);
                held = kind;
            }
        }
        let Some(e) = best else { continue };
        let (kind, z, c, d) = (vb.kind.get(e), vb.z.at(e), vb.c[e], vb.d[e]);
        alive[sc.pos[y] as usize] = false;
        if sc.pos[z] < 0 {
            sc.pos[z] = keys.len() as i64;
            keys.push(z);
            vals.push(0.0);
            alive.push(true);
        }
        vals[sc.pos[z] as usize] += a_y * c;
        b -= a_y * d;
        let implied = d + c * pt.x[z];
        subs.push(Sub {
            kind,
            y,
            z,
            c,
            d,
            t_coef: if kind == 0 { -a_y } else { a_y },
            t_value: pymax(if kind == 0 { implied - x_y } else { x_y - implied }, 0.0),
        });
    }
    for &key in &keys {
        sc.pos[key] = -1;
    }
    if subs.is_empty() {
        return None;
    }
    // The search over the remaining columns and the `t`s.
    let mut e_idx: Vec<usize> = Vec::new();
    let mut e_a: Vec<f64> = Vec::new();
    for q in 0..keys.len() {
        if alive[q] {
            e_idx.push(keys[q]);
            e_a.push(vals[q]);
        }
    }
    for (s, sub) in subs.iter().enumerate() {
        e_idx.push(n + s);
        e_a.push(sub.t_coef);
    }
    let largest = e_a.iter().fold(1.0, |m: f64, v| pymax(m, v.abs()));
    let keep: Vec<usize> = (0..e_a.len()).filter(|&q| e_a[q].abs() > 1e-12 * largest).collect();
    let e_idx = gather(&e_idx, &keep);
    let e_a = gather(&e_a, &keep);
    let m = e_idx.len();
    let (mut e_x, mut e_lo, mut e_up, mut e_int) = (vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![false; m]);
    for q in 0..m {
        let j = e_idx[q];
        if j < n {
            e_x[q] = pt.x[j];
            e_lo[q] = pt.lower[j];
            e_up[q] = pt.upper[j];
            e_int[q] = is_int[j];
        } else {
            e_x[q] = subs[j - n].t_value;
            e_lo[q] = 0.0;
            e_up[q] = INF;
            e_int[q] = false;
        }
    }
    let g = Gathered { a: &e_a, b, xv: &e_x, lo: &e_lo, up: &e_up, integer: &e_int };
    let (c_coef, mut rhs) = cmir_core(&g, max_divisors)?;
    // Back to the columns through each `t`'s bound.
    let mut touched = Vec::with_capacity(2 * m);
    for q in 0..m {
        let (j, gq) = (e_idx[q], c_coef[q]);
        if j < n {
            sc.add(j, gq, &mut touched);
            continue;
        }
        let sub = &subs[j - n];
        let sign = if sub.kind == 0 { 1.0 } else { -1.0 }; // t = sign·(d + c·z − y)
        rhs -= sign * gq * sub.d;
        sc.add(sub.z, sign * gq * sub.c, &mut touched);
        sc.add(sub.y, -sign * gq, &mut touched);
    }
    let (o_idx, o_coef) = sc.collect(&mut touched);
    let largest = o_coef.iter().fold(1.0, |m: f64, v| pymax(m, v.abs()));
    let nz: Vec<usize> = (0..o_coef.len()).filter(|&q| o_coef[q].abs() > 1e-12 * largest).collect();
    let (o_idx, o_coef) = (gather(&o_idx, &nz), gather(&o_coef, &nz));
    if o_idx.is_empty() || efficacy(&o_idx, &o_coef, rhs, pt.x) <= 1e-9 {
        return None;
    }
    Some((o_idx, o_coef, rhs))
}

/// `jaddle_mip.cmir_cut`.
#[allow(clippy::too_many_arguments)]
fn cmir_cut(
    idx: &[i64],
    a: &[f64],
    b: f64,
    pt: Point,
    is_int: &[bool],
    max_divisors: i64,
    vb: Option<Vb>,
    sc: &mut Scratch,
) -> Option<Cut> {
    let plain = cmir_search(idx, a, b, pt, is_int, max_divisors).map(|(c, r)| (idx.to_vec(), c, r));
    let Some(vb) = vb else { return plain };
    let Some(sub) = substituted_cmir(idx, a, b, pt, is_int, max_divisors, vb, sc) else {
        return plain;
    };
    match plain {
        Some(p) if !(efficacy(&sub.0, &sub.1, sub.2, pt.x) > efficacy(&p.0, &p.1, p.2, pt.x)) => Some(p),
        _ => Some(sub),
    }
}

// Flow covers

/// The flow set (`_flow_set`), one arc per nonzero term.
#[derive(Default)]
struct Arcs {
    sign: Vec<i64>,
    u: Vec<f64>,
    fcol: Vec<usize>,
    fcoef: Vec<f64>,
    f0: Vec<f64>,
    w: Vec<i64>, // −1: w ≡ 1
    fval: Vec<f64>,
    wval: Vec<f64>,
}

impl Arcs {
    #[allow(clippy::too_many_arguments)]
    fn push(&mut self, sign: i64, u: f64, fcol: usize, fcoef: f64, f0: f64, w: i64, fval: f64, wval: f64) {
        self.sign.push(sign);
        self.u.push(u);
        self.fcol.push(fcol);
        self.fcoef.push(fcoef);
        self.f0.push(f0);
        self.w.push(w);
        self.fval.push(fval);
        self.wval.push(wval);
    }
}

/// A flow cover cut's terms: arc, coefficient of its flow and of its
/// binary.
struct Terms {
    arc: Vec<usize>,
    cf: Vec<f64>,
    cw: Vec<f64>,
    rhs: f64,
}

/// `jaddle_mip._flow_cut_columns`.
fn flow_cut_columns(arcs: &Arcs, t: &Terms, sc: &mut Scratch) -> Option<Cut> {
    let mut rhs = t.rhs;
    let mut touched = Vec::with_capacity(2 * t.arc.len());
    for q in 0..t.arc.len() {
        let (i, cf, cw) = (t.arc[q], t.cf[q], t.cw[q]);
        if cf != 0.0 {
            sc.add(arcs.fcol[i], cf * arcs.fcoef[i], &mut touched);
            rhs -= cf * arcs.f0[i];
        }
        if cw != 0.0 {
            if arcs.w[i] < 0 {
                rhs -= cw; // w ≡ 1
            } else {
                sc.add(arcs.w[i] as usize, cw, &mut touched);
            }
        }
    }
    let (cols, coef) = sc.collect(&mut touched);
    let keep: Vec<usize> = (0..coef.len()).filter(|&q| coef[q].abs() > 1e-12).collect();
    let (cols, coef) = (gather(&cols, &keep), gather(&coef, &keep));
    if cols.is_empty() {
        return None;
    }
    Some((cols, coef, rhs))
}

/// `jaddle_mip._gfci`.
fn gfci(arcs: &Arcs, b: f64, plus: &[usize], minus: &[usize]) -> Option<Terms> {
    let sum_plus: f64 = plus.iter().map(|&i| arcs.u[i]).sum();
    let sum_minus: f64 = minus.iter().map(|&i| arcs.u[i]).sum();
    let lam = sum_plus - sum_minus - b;
    if lam <= 1e-9 {
        return None;
    }
    let n_arcs = arcs.sign.len();
    let mut t = Terms { arc: Vec::new(), cf: Vec::new(), cw: Vec::new(), rhs: b + sum_minus };
    for &i in plus {
        let excess = pymax(arcs.u[i] - lam, 0.0);
        t.arc.push(i);
        t.cf.push(1.0);
        t.cw.push(-excess);
        t.rhs -= excess;
    }
    let mut in_minus = vec![false; n_arcs];
    for &i in minus {
        in_minus[i] = true;
    }
    for i in 0..n_arcs {
        if arcs.sign[i] > 0 || in_minus[i] {
            continue;
        }
        t.arc.push(i);
        if lam * arcs.wval[i] < arcs.fval[i] {
            t.cf.push(0.0);
            t.cw.push(-lam);
        } else {
            t.cf.push(-1.0);
            t.cw.push(0.0);
        }
    }
    Some(t)
}

/// `jaddle_mip.flow_cover_cut`.
#[allow(clippy::too_many_arguments)]
fn flow_cover_cut(idx: &[i64], a: &[f64], b: f64, pt: Point, is_int: &[bool], vb: Option<Vb>, sc: &mut Scratch) -> Option<Cut> {
    let (x, lower, upper) = (pt.x, pt.lower, pt.upper);
    let mut b = b;
    let mut arcs = Arcs::default();
    for p in 0..idx.len() {
        let (j, aj) = (idx[p] as usize, a[p]);
        if aj == 0.0 {
            continue;
        }
        let (sign, mag) = if aj > 0.0 { (1, aj) } else { (-1, -aj) };
        let binary = is_int[j] && lower[j] == 0.0 && upper[j] == 1.0;
        let (mut vub_z, mut vub_c): (i64, f64) = (-1, 0.0);
        if let (false, true, Some(vb)) = (is_int[j], lower[j] == 0.0, vb) {
            for e in vb.ptr.at(j)..vb.ptr.at(j + 1) {
                if vb.kind.get(e) != 0 {
                    continue;
                }
                let (z, c, d) = (vb.z.at(e), vb.c[e], vb.d[e]);
                if d == 0.0 && c > 0.0 && is_int[z] && lower[z] == 0.0 && upper[z] == 1.0
                    && (vub_z < 0 || c * x[z] < vub_c * x[vub_z as usize])
                {
                    vub_z = z as i64; // the tightest at x
                    vub_c = c;
                }
            }
        }
        if vub_z >= 0 {
            arcs.push(sign, mag * vub_c, j, mag, 0.0, vub_z, mag * x[j], x[vub_z as usize]);
        } else if binary {
            arcs.push(sign, mag, j, mag, 0.0, j as i64, mag * x[j], x[j]);
        } else {
            let (lo, up) = (lower[j], upper[j]);
            if up.is_finite() && (!lo.is_finite() || up - x[j] < x[j] - lo) {
                b -= aj * up; // y = up − t: the term flips to the other side
                arcs.push(-sign, mag * (up - lo), j, -mag, mag * up, -1, mag * (up - x[j]), 1.0);
            } else if lo.is_finite() {
                b -= aj * lo;
                arcs.push(sign, mag * (up - lo), j, mag, -mag * lo, -1, mag * (x[j] - lo), 1.0);
            } else {
                return None; // a free variable
            }
        }
    }
    let n_arcs = arcs.sign.len();
    if n_arcs == 0 {
        return None;
    }
    let plus: Vec<usize> = (0..n_arcs).filter(|&i| arcs.sign[i] > 0 && arcs.u[i].is_finite()).collect();
    let minus: Vec<usize> = (0..n_arcs).filter(|&i| arcs.sign[i] < 0 && arcs.u[i].is_finite()).collect();
    let saturated: Vec<usize> = minus
        .iter()
        .copied()
        .filter(|&i| arcs.wval[i] > 1.0 - 1e-6 && arcs.fval[i] >= arcs.u[i] - 1e-6)
        .collect();
    let openness: Vec<f64> = plus.iter().map(|&i| (1.0 - arcs.wval[i]) / pymax(arcs.u[i], 1e-12)).collect();
    let neg_u: Vec<f64> = plus.iter().map(|&i| -arcs.u[i]).collect();
    let order: Vec<usize> = stable_by_two(&openness, &neg_u).iter().map(|&q| plus[q]).collect();
    let mut best: Option<Cut> = None;
    let mut best_eff = 1e-6;
    for side in 0..2 {
        let cover_minus: &[usize] = if side == 0 { &[] } else { &saturated };
        let need_minus: f64 = cover_minus.iter().map(|&i| arcs.u[i]).sum();
        let need = b + need_minus;
        let (mut end, mut total) = (0usize, 0.0);
        for &i in &order {
            end += 1;
            total += arcs.u[i];
            if total > need + 1e-9 {
                break;
            }
        }
        if total <= need + 1e-9 {
            continue;
        }
        let cover = &order[..end];
        let mut keep = vec![true; end];
        for position in argsort(&gather(&arcs.wval, cover)) {
            if total - arcs.u[cover[position]] > need + 1e-9 {
                keep[position] = false;
                total -= arcs.u[cover[position]];
            }
        }
        let trimmed_cover: Vec<usize> = (0..end).filter(|&q| keep[q]).map(|q| cover[q]).collect();
        for cover_plus in [cover, trimmed_cover.as_slice()] {
            let Some(terms) = gfci(&arcs, b, cover_plus, cover_minus) else {
                continue;
            };
            let Some(cut) = flow_cut_columns(&arcs, &terms, sc) else {
                continue;
            };
            let eff = efficacy(&cut.0, &cut.1, cut.2, x);
            if eff > best_eff {
                best_eff = eff;
                best = Some(cut);
            }
        }
    }
    best
}

// Aggregation paths and the round

/// The matrix by rows and by columns, and the rows' data, that aggregation
/// reads.
#[derive(Clone, Copy)]
struct Matrix<'a> {
    a_ptr: Ix<'a>,
    a_idx: Ix<'a>,
    a_val: &'a [f64],
    b_rows: &'a [f64],
    is_eq: &'a [bool],
    c_ptr: Ix<'a>,
    c_row: Ix<'a>,
    c_val: &'a [f64],
    relative: &'a [f64],
}

/// `CutSeparator._cancel_order`: the positions worth cancelling, best
/// first.
fn cancel_order(idx: &[i64], a: &[f64], pt: Point, is_int: &[bool], aggregate_integers: bool) -> Vec<usize> {
    let k = idx.len();
    let mut score = vec![0.0; k];
    let mut best = -INF;
    for p in 0..k {
        let j = idx[p] as usize;
        let d = if is_int[j] {
            -1.0
        } else {
            let d = pymin(pt.x[j] - pt.lower[j], pt.upper[j] - pt.x[j]);
            if d.is_nan() {
                0.0
            } else if d == INF {
                1e30
            } else if d == -INF {
                -f64::MAX
            } else {
                d
            }
        };
        score[p] = d;
        best = pymax(best, d);
    }
    if best <= 1e-6 {
        if !aggregate_integers {
            return Vec::new();
        }
        for p in 0..k {
            let j = idx[p] as usize;
            score[p] = if is_int[j] {
                let frac = pt.x[j] - pt.x[j].floor();
                a[p].abs() * pymin(frac, 1.0 - frac)
            } else {
                -1.0
            };
        }
    }
    let order = argsort(&neg(&score));
    let count = order.iter().take_while(|&&q| score[q] > 1e-6).count();
    order[..count].to_vec()
}

/// `CutSeparator._partner`: `(row, weight)`.
fn partner(col: usize, coef: f64, used: &[usize], mx: Matrix) -> Option<(usize, f64)> {
    let (c_start, c_end) = (mx.c_ptr.at(col), mx.c_ptr.at(col + 1));
    let rows: Vec<usize> = (c_start..c_end).map(|q| mx.c_row.at(q)).collect();
    let rel: Vec<f64> = rows.iter().map(|&r| mx.relative[r]).collect();
    for q in argsort(&rel) {
        let (r2, a2) = (rows[q], mx.c_val[c_start + q]);
        if a2 == 0.0 || used.contains(&r2) {
            continue;
        }
        let weight = -coef / a2;
        if weight < 0.0 && !mx.is_eq[r2] {
            continue; // a <= row can only be added with a weight >= 0
        }
        return Some((r2, weight));
    }
    None
}

/// `CutSeparator._add_row`.
fn add_row(idx: &[i64], a: &[f64], b: f64, col: usize, row: usize, lam: f64, mx: Matrix) -> (Vec<i64>, Vec<f64>, f64) {
    let (s2, e2) = (mx.a_ptr.at(row), mx.a_ptr.at(row + 1));
    let mut both: Vec<i64> = idx.to_vec();
    both.extend((s2..e2).map(|q| mx.a_idx.get(q)));
    let mut values: Vec<f64> = a.to_vec();
    values.extend((s2..e2).map(|q| lam * mx.a_val[q]));
    let order = argsort_int(&both);
    let mut merged_idx: Vec<i64> = Vec::with_capacity(both.len());
    let mut merged: Vec<f64> = Vec::with_capacity(both.len());
    for q in order {
        if merged_idx.last() != Some(&both[q]) {
            merged_idx.push(both[q]);
            merged.push(0.0);
        }
        *merged.last_mut().unwrap() += values[q];
    }
    let mut largest = 1.0;
    for q in 0..merged.len() {
        if merged_idx[q] == col as i64 {
            merged[q] = 0.0;
        }
        largest = pymax(largest, merged[q].abs());
    }
    let keep: Vec<usize> = (0..merged.len()).filter(|&q| merged[q].abs() > 1e-12 * largest).collect();
    (gather(&merged_idx, &keep), gather(&merged, &keep), b + lam * mx.b_rows[row])
}

/// `CutSeparator._aggregation_path`: each level's columns, coefficients
/// and right-hand side.
#[allow(clippy::too_many_arguments)]
fn aggregation_path(
    r: usize,
    s: f64,
    pt: Point,
    is_int: &[bool],
    mx: Matrix,
    max_aggregation: i64,
    aggregate_integers: bool,
    aggregation_width: i64,
) -> Vec<(Vec<i64>, Vec<f64>, f64)> {
    let (start, end) = (mx.a_ptr.at(r), mx.a_ptr.at(r + 1));
    let idx = mx.a_idx.range(start, end);
    let a: Vec<f64> = (start..end).map(|q| s * mx.a_val[q]).collect();
    let b = s * mx.b_rows[r];
    let mut path = vec![(idx.clone(), a.clone(), b)];
    if max_aggregation <= 0 || idx.is_empty() {
        return path;
    }
    let mut starts: Vec<(usize, usize, f64)> = Vec::new(); // (column, row, weight)
    let order = cancel_order(&idx, &a, pt, is_int, aggregate_integers);
    for &pos in order.iter().take(aggregation_width.max(0) as usize) {
        let Some((r2, lam)) = partner(idx[pos] as usize, a[pos], &[r], mx) else {
            continue;
        };
        if !starts.iter().any(|&(_, row, l)| row == r2 && l == lam) {
            starts.push((idx[pos] as usize, r2, lam));
        }
    }
    for &(first_col, first_row, first_lam) in &starts {
        let (mut col, mut r2, mut lam) = (first_col, first_row, first_lam);
        let mut used = vec![r];
        let (mut level_idx, mut level_a, mut level_b) = (idx.clone(), a.clone(), b);
        for level in 0..max_aggregation {
            if level > 0 {
                let order = cancel_order(&level_idx, &level_a, pt, is_int, aggregate_integers);
                let Some(&pos) = order.first() else { break };
                col = level_idx[pos] as usize;
                match partner(col, level_a[pos], &used, mx) {
                    Some((row, l)) => {
                        r2 = row;
                        lam = l;
                    }
                    None => break,
                }
            }
            (level_idx, level_a, level_b) = add_row(&level_idx, &level_a, level_b, col, r2, lam, mx);
            used.push(r2);
            if level_idx.is_empty() {
                break;
            }
            path.push((level_idx.clone(), level_a.clone(), level_b));
        }
    }
    path
}

/// A round's settings.
struct Settings {
    max_aggregation: i64,
    aggregate_integers: bool,
    flow_covers: bool,
    max_divisors: i64,
    max_covers: i64,
    knapsack_tol: f64,
    cut_tiny: f64,
    gub_covers: bool,
    aggregation_width: i64,
    cmir_per_row: i64,
}

struct Found {
    family: Vec<i64>,
    ptr: Vec<i64>,
    idx: Vec<i64>,
    coef: Vec<f64>,
    rhs: Vec<f64>,
}

impl Found {
    /// Append the cut, cleaned (`clean_cut`), unless cleaning drops it.
    fn add(&mut self, family: i64, cut: &Cut, pt: Point, cut_tiny: f64) {
        if let Some((idx, coef, rhs)) = clean_cut(&cut.0, &cut.1, cut.2, pt, cut_tiny) {
            self.family.push(family);
            self.idx.extend_from_slice(&idx);
            self.coef.extend_from_slice(&coef);
            self.ptr.push(self.idx.len() as i64);
            self.rhs.push(rhs);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn separate_k(
    rows: Ix,
    pt: Point,
    is_int: &[bool],
    is_binary: &[bool],
    mx: Matrix,
    vb: Option<Vb>,
    gub: Ix,
    st: &Settings,
) -> Found {
    let n = pt.x.len();
    let mut sc = Scratch { pos: vec![-1; n], acc: vec![0.0; n] };
    let mut found = Found { family: Vec::new(), ptr: vec![0], idx: Vec::new(), coef: Vec::new(), rhs: Vec::new() };
    for q in 0..rows.len() {
        let r = rows.at(q);
        let (start, end) = (mx.a_ptr.at(r), mx.a_ptr.at(r + 1));
        if end == start {
            continue;
        }
        let row_idx = mx.a_idx.range(start, end);
        for s in [1.0, -1.0] {
            if s < 0.0 && !mx.is_eq[r] {
                break;
            }
            let row_a: Vec<f64> = (start..end).map(|k| s * mx.a_val[k]).collect();
            let row_b = s * mx.b_rows[r];
            for cut in cover_cuts_k(&row_idx, &row_a, row_b, pt, is_binary, st.max_covers, st.knapsack_tol) {
                found.add(COVER, &cut, pt, st.cut_tiny);
            }
            if st.gub_covers {
                for cut in gub_cover_cuts_k(&row_idx, &row_a, row_b, pt, is_binary, gub, st.knapsack_tol) {
                    found.add(GUB, &cut, pt, st.cut_tiny);
                }
            }
            let path = aggregation_path(
                r, s, pt, is_int, mx, st.max_aggregation, st.aggregate_integers, st.aggregation_width,
            );
            // `_path_cuts`: the `cmir_per_row` best c-MIR cuts over the
            // levels, then each level's flow cover cut and, beyond the row,
            // its cover cuts.
            let mut mir_eff: Vec<f64> = Vec::new();
            let mut mir: Vec<Cut> = Vec::new();
            let mut extra: Vec<(i64, Cut)> = Vec::new();
            for (level, (idx, a, b)) in path.iter().enumerate() {
                if let Some(cut) = cmir_cut(idx, a, *b, pt, is_int, st.max_divisors, vb, &mut sc) {
                    let eff = efficacy(&cut.0, &cut.1, cut.2, pt.x);
                    if eff > 0.0 {
                        mir_eff.push(-eff);
                        mir.push(cut);
                    }
                }
                if st.flow_covers && !idx.iter().all(|&j| is_int[j as usize]) {
                    if let Some(cut) = flow_cover_cut(idx, a, *b, pt, is_int, vb, &mut sc) {
                        extra.push((FLOW, cut));
                    }
                }
                if level > 0 {
                    for cut in cover_cuts_k(idx, a, *b, pt, is_binary, st.max_covers, st.knapsack_tol) {
                        extra.push((COVER, cut));
                    }
                }
            }
            for &k in argsort(&mir_eff).iter().take(st.cmir_per_row.max(0) as usize) {
                found.add(MIR, &mir[k], pt, st.cut_tiny);
            }
            for (family, cut) in &extra {
                found.add(*family, cut, pt, st.cut_tiny);
            }
        }
    }
    found
}

/// `CutSeparator._separate` without the clique and implied-bound cuts: the
/// cleaned cuts of the rows `rows` (already the tight ones, in order) as
/// `(family, ptr, idx, coef, rhs)`, cut `k` being family `family[k]`
/// (`COVER`, `MIR`, `FLOW`, `GUB`) over `idx[ptr[k]:ptr[k + 1]]`.
#[pyfunction]
#[pyo3(signature = (
    rows, x, lower, upper, is_int, is_binary,
    a_ptr, a_idx, a_val, b_rows, is_eq, c_ptr, c_row, c_val, relative,
    has_vb, vb_ptr, vb_kind, vb_z, vb_c, vb_d,
    max_aggregation, aggregate_integers, flow_covers, max_divisors, max_covers,
    knapsack_tol, cut_tiny, gub, gub_covers, aggregation_width=1, cmir_per_row=1,
))]
#[allow(clippy::too_many_arguments)]
fn separate<'py>(
    py: Python<'py>,
    rows: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    is_int: &Bound<'py, PyAny>,
    is_binary: &Bound<'py, PyAny>,
    a_ptr: &Bound<'py, PyAny>,
    a_idx: &Bound<'py, PyAny>,
    a_val: &Bound<'py, PyAny>,
    b_rows: &Bound<'py, PyAny>,
    is_eq: &Bound<'py, PyAny>,
    c_ptr: &Bound<'py, PyAny>,
    c_row: &Bound<'py, PyAny>,
    c_val: &Bound<'py, PyAny>,
    relative: &Bound<'py, PyAny>,
    has_vb: bool,
    vb_ptr: &Bound<'py, PyAny>,
    vb_kind: &Bound<'py, PyAny>,
    vb_z: &Bound<'py, PyAny>,
    vb_c: &Bound<'py, PyAny>,
    vb_d: &Bound<'py, PyAny>,
    max_aggregation: i64,
    aggregate_integers: bool,
    flow_covers: bool,
    max_divisors: i64,
    max_covers: i64,
    knapsack_tol: f64,
    cut_tiny: f64,
    gub: &Bound<'py, PyAny>,
    gub_covers: bool,
    aggregation_width: i64,
    cmir_per_row: i64,
) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
    let rows = ixs(rows)?;
    let (x, lower, upper, is_int, is_binary) = (f64s(x)?, f64s(lower)?, f64s(upper)?, bools(is_int)?, bools(is_binary)?);
    let (a_ptr, a_idx, a_val, b_rows, is_eq) = (ixs(a_ptr)?, ixs(a_idx)?, f64s(a_val)?, f64s(b_rows)?, bools(is_eq)?);
    let (c_ptr, c_row, c_val, relative) = (ixs(c_ptr)?, ixs(c_row)?, f64s(c_val)?, f64s(relative)?);
    let (vb_ptr, vb_kind, vb_z, vb_c, vb_d) = (ixs(vb_ptr)?, ixs(vb_kind)?, ixs(vb_z)?, f64s(vb_c)?, f64s(vb_d)?);
    let gub = ixs(gub)?;
    let pt = Point { x: slice(&x), lower: slice(&lower), upper: slice(&upper) };
    let mx = Matrix {
        a_ptr: a_ptr.view(),
        a_idx: a_idx.view(),
        a_val: slice(&a_val),
        b_rows: slice(&b_rows),
        is_eq: slice(&is_eq),
        c_ptr: c_ptr.view(),
        c_row: c_row.view(),
        c_val: slice(&c_val),
        relative: slice(&relative),
    };
    let vb = has_vb.then(|| Vb {
        ptr: vb_ptr.view(),
        kind: vb_kind.view(),
        z: vb_z.view(),
        c: slice(&vb_c),
        d: slice(&vb_d),
    });
    let st = Settings {
        max_aggregation,
        aggregate_integers,
        flow_covers,
        max_divisors,
        max_covers,
        knapsack_tol,
        cut_tiny,
        gub_covers,
        aggregation_width,
        cmir_per_row,
    };
    let (rows, gub, is_int, is_binary) = (rows.view(), gub.view(), slice(&is_int), slice(&is_binary));
    let f = py.detach(|| separate_k(rows, pt, is_int, is_binary, mx, vb, gub, &st));
    (out(py, f.family), out(py, f.ptr), out(py, f.idx), out(py, f.coef), out(py, f.rhs)).into_pyobject(py)
}

type CutLists<'py> = (Bound<'py, PyList>, Bound<'py, PyList>, Bound<'py, PyList>);

fn cut_lists(py: Python<'_>, cuts: Vec<Cut>) -> PyResult<CutLists<'_>> {
    let (idx, coef, rhs) = (PyList::empty(py), PyList::empty(py), PyList::empty(py));
    for (i, c, r) in cuts {
        idx.append(out(py, i))?;
        coef.append(out(py, c))?;
        rhs.append(r)?;
    }
    Ok((idx, coef, rhs))
}

/// `jaddle_mip.cover_cuts`: lists of the cuts' columns, coefficients and
/// right-hand sides, most violated first.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn cover_cuts<'py>(
    py: Python<'py>,
    idx: &Bound<'py, PyAny>,
    a: &Bound<'py, PyAny>,
    b: f64,
    x: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    is_binary: &Bound<'py, PyAny>,
    max_covers: i64,
    tol: f64,
) -> PyResult<CutLists<'py>> {
    let (idx, a, x, lower, upper, is_binary) = (ixs(idx)?, f64s(a)?, f64s(x)?, f64s(lower)?, f64s(upper)?, bools(is_binary)?);
    let v = idx.view();
    let idx = v.range(0, v.len());
    let pt = Point { x: slice(&x), lower: slice(&lower), upper: slice(&upper) };
    let cuts = cover_cuts_k(&idx, slice(&a), b, pt, slice(&is_binary), max_covers, tol);
    cut_lists(py, cuts)
}

/// `jaddle_mip.gub_cover_cuts`: lists of the cuts' columns, coefficients
/// and right-hand sides, most violated first.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gub_cover_cuts<'py>(
    py: Python<'py>,
    idx: &Bound<'py, PyAny>,
    a: &Bound<'py, PyAny>,
    b: f64,
    x: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    is_binary: &Bound<'py, PyAny>,
    gub: &Bound<'py, PyAny>,
    tol: f64,
) -> PyResult<CutLists<'py>> {
    let (idx, a, x, lower, upper, is_binary, gub) =
        (ixs(idx)?, f64s(a)?, f64s(x)?, f64s(lower)?, f64s(upper)?, bools(is_binary)?, ixs(gub)?);
    let v = idx.view();
    let idx = v.range(0, v.len());
    let pt = Point { x: slice(&x), lower: slice(&lower), upper: slice(&upper) };
    let cuts = gub_cover_cuts_k(&idx, slice(&a), b, pt, slice(&is_binary), gub.view(), tol);
    cut_lists(py, cuts)
}

/// `jaddle_mip._lift_cover`: `(violated, π)`.
#[pyfunction]
#[pyo3(name = "_lift_cover", signature = (cover, w, z, capacity, floor=None))]
fn lift_cover_py<'py>(
    py: Python<'py>,
    cover: &Bound<'py, PyAny>,
    w: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    capacity: f64,
    floor: Option<&Bound<'py, PyAny>>,
) -> PyResult<(bool, Bound<'py, PyArray1<f64>>)> {
    let (cover, w, z) = (ixs(cover)?, f64s(w)?, f64s(z)?);
    let floor = floor.map(f64s).transpose()?;
    let v = cover.view();
    let cover: Vec<usize> = (0..v.len()).map(|k| v.at(k)).collect();
    let (ok, pi) = lift_cover(&cover, slice(&w), slice(&z), capacity, floor.as_ref().map(slice));
    Ok((ok, out(py, pi)))
}

/// `jaddle_mip._clean_cut`: `(ok, idx, coef, rhs)`.
#[pyfunction]
#[pyo3(name = "_clean_cut")]
#[allow(clippy::type_complexity)]
fn clean_cut_py<'py>(
    py: Python<'py>,
    idx: &Bound<'py, PyAny>,
    coef: &Bound<'py, PyAny>,
    rhs: f64,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    cut_tiny: f64,
) -> PyResult<(bool, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>, f64)> {
    let (idx, coef, lower, upper) = (ixs(idx)?, f64s(coef)?, f64s(lower)?, f64s(upper)?);
    let v = idx.view();
    let idx = v.range(0, v.len());
    // `x` is not read: the box alone decides.
    let pt = Point { x: &[], lower: slice(&lower), upper: slice(&upper) };
    Ok(match clean_cut(&idx, slice(&coef), rhs, pt, cut_tiny) {
        Some((i, c, r)) => (true, out(py, i), out(py, c), r),
        None => (false, out(py, Vec::new()), out(py, Vec::new()), rhs),
    })
}

/// `jaddle_mip.postprocess_cut` on one cut (`coef` over the columns `idx`),
/// in place: the strengthened right-hand side.
#[allow(clippy::too_many_arguments)]
fn postprocess_cut_k(
    idx: &[usize],
    coef: &mut [f64],
    mut rhs: f64,
    lower: &[f64],
    upper: &[f64],
    is_int: &[bool],
    max_denominator: i64,
    max_coef: f64,
) -> f64 {
    let n = idx.len();
    let mut maximum = 0.0;
    let mut finite = true;
    for k in 0..n {
        let (c, j) = (coef[k], idx[k]);
        let t = if c > 0.0 { c * upper[j] } else { c * lower[j] };
        if !t.is_finite() {
            finite = false;
            break;
        }
        maximum += t;
    }
    if finite && maximum > rhs {
        let mut unit: Vec<usize> = (0..n)
            .filter(|&k| {
                let j = idx[k];
                is_int[j] && lower[j].is_finite() && upper[j].is_finite() && upper[j] - lower[j] == 1.0
            })
            .collect();
        // Largest |coefficient| first, ties by position (a stable sort).
        unit.sort_by(|&a, &b| fcmp(-coef[a].abs(), -coef[b].abs()));
        for k in unit {
            let c = coef[k];
            let d = rhs - (maximum - c.abs());
            if d <= 1e-9 * (1.0 + rhs.abs()) || d >= c.abs() {
                continue;
            }
            let before = rhs;
            let j = idx[k];
            if c > 0.0 {
                coef[k] = c - d;
                rhs -= d * (1.0 + lower[j]);
            } else {
                coef[k] = c + d;
                rhs -= d * (1.0 - upper[j]);
            }
            maximum += rhs - before;
        }
    }
    if n > 0 && idx.iter().all(|&j| is_int[j]) {
        let smallest = coef.iter().filter(|c| **c != 0.0).fold(f64::INFINITY, |m, c| m.min(c.abs()));
        if smallest.is_finite() {
            for denominator in 1..=max_denominator {
                let s = denominator as f64 / smallest;
                if coef.iter().fold(0.0f64, |m, c| m.max((c * s).abs())) > max_coef {
                    break;
                }
                let integral = coef.iter().all(|c| {
                    let v = c * s;
                    (v - v.round_ties_even()).abs() <= 1e-9 * v.abs().max(1.0)
                });
                if integral {
                    for c in coef.iter_mut() {
                        *c = (*c * s).round_ties_even();
                    }
                    let q = rhs * s;
                    rhs = (q + 1e-6 * (1.0 + q.abs())).floor();
                    break;
                }
            }
        }
    }
    rhs
}

/// `jaddle_mip.postprocess_cut` over many cuts at once: cut `i` has the
/// entries `ptr[i]..ptr[i+1]` of `idx`/`coef` and right-hand side `rhs[i]`.
/// Returns the new coefficients (same layout) and right-hand sides.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn postprocess_cuts<'py>(
    py: Python<'py>,
    ptr: &Bound<'py, PyAny>,
    idx: &Bound<'py, PyAny>,
    coef: &Bound<'py, PyAny>,
    rhs: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    is_int: &Bound<'py, PyAny>,
    max_denominator: i64,
    max_coef: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (ptr, idx, coef, rhs) = (ixs(ptr)?, ixs(idx)?, f64s(coef)?, f64s(rhs)?);
    let (lower, upper, is_int) = (f64s(lower)?, f64s(upper)?, bools(is_int)?);
    let (ptr, idx) = (ptr.view(), idx.view());
    let (coef, rhs, lower, upper, is_int) = (slice(&coef), slice(&rhs), slice(&lower), slice(&upper), slice(&is_int));
    let (c, r) = py.detach(|| {
        let mut c = coef.to_vec();
        let mut r = rhs.to_vec();
        let mut cols = Vec::new();
        for i in 0..r.len() {
            let (a, b) = (ptr.at(i), ptr.at(i + 1));
            cols.clear();
            cols.extend((a..b).map(|k| idx.at(k)));
            r[i] = postprocess_cut_k(&cols, &mut c[a..b], r[i], lower, upper, is_int, max_denominator, max_coef);
        }
        (c, r)
    });
    Ok((out(py, c), out(py, r)))
}


/// `jaddle_mip._spread_out`'s greedy pass: candidates (unit rows, CSR
/// `d_ptr`/`d_idx`/`d_val`) taken in `order`, skipping each whose |cosine|
/// with a held row (unit rows, CSR `h_*`) or with a candidate taken before
/// it exceeds `max_parallelism`; stops at `max_cuts`. Returns the taken
/// candidates. Each candidate's cosines come from a column index of the
/// held and taken rows, accumulated into a dense buffer that only the rows
/// it touched are reset in: no product matrix is formed.
#[allow(clippy::too_many_arguments)]
fn spread_out_k(
    d_ptr: &[i64], d_idx: &[i64], d_val: &[f64], order: &[i64], max_cuts: usize,
    h_ptr: &[i64], h_idx: &[i64], h_val: &[f64], n: usize, max_parallelism: f64,
) -> Vec<i64> {
    let held = h_ptr.len().saturating_sub(1);
    // Column -> (row, value) over the held rows, then the taken ones.
    let mut by_col: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
    for r in 0..held {
        for k in h_ptr[r] as usize..h_ptr[r + 1] as usize {
            by_col[h_idx[k] as usize].push((r as u32, h_val[k]));
        }
    }
    let mut dots = vec![0.0f64; held + max_cuts];
    let mut touched: Vec<u32> = Vec::new();
    let mut chosen = Vec::with_capacity(max_cuts.min(order.len()));
    for &i in order {
        if chosen.len() >= max_cuts {
            break;
        }
        let (a, b) = (d_ptr[i as usize] as usize, d_ptr[i as usize + 1] as usize);
        for k in a..b {
            let v = d_val[k];
            for &(r, w) in &by_col[d_idx[k] as usize] {
                let slot = &mut dots[r as usize];
                if *slot == 0.0 {
                    touched.push(r);
                }
                *slot += v * w;
                if *slot == 0.0 {
                    *slot = f64::MIN_POSITIVE; // stays marked as touched
                }
            }
        }
        let mut parallel = false;
        for &r in &touched {
            if dots[r as usize].abs() > max_parallelism {
                parallel = true;
            }
            dots[r as usize] = 0.0;
        }
        touched.clear();
        if parallel {
            continue;
        }
        let id = (held + chosen.len()) as u32;
        for k in a..b {
            by_col[d_idx[k] as usize].push((id, d_val[k]));
        }
        chosen.push(i);
    }
    chosen
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn spread_out<'py>(
    py: Python<'py>,
    d_ptr: &Bound<'py, PyAny>,
    d_idx: &Bound<'py, PyAny>,
    d_val: &Bound<'py, PyAny>,
    order: &Bound<'py, PyAny>,
    max_cuts: usize,
    h_ptr: &Bound<'py, PyAny>,
    h_idx: &Bound<'py, PyAny>,
    h_val: &Bound<'py, PyAny>,
    n: usize,
    max_parallelism: f64,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let (d_ptr, d_idx, d_val, order) =
        (ro::<i64>(d_ptr, "int64")?, ro::<i64>(d_idx, "int64")?, f64s(d_val)?, ro::<i64>(order, "int64")?);
    let (h_ptr, h_idx, h_val) = (ro::<i64>(h_ptr, "int64")?, ro::<i64>(h_idx, "int64")?, f64s(h_val)?);
    let (dp, di, dv, o, hp, hi, hv) = (
        slice(&d_ptr), slice(&d_idx), slice(&d_val), slice(&order),
        slice(&h_ptr), slice(&h_idx), slice(&h_val),
    );
    let chosen = py.detach(|| spread_out_k(dp, di, dv, o, max_cuts, hp, hi, hv, n, max_parallelism));
    Ok(out(py, chosen))
}

pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(spread_out, m)?)?;
    m.add_function(wrap_pyfunction!(clean_cut_py, m)?)?;
    m.add_function(wrap_pyfunction!(separate, m)?)?;
    m.add_function(wrap_pyfunction!(postprocess_cuts, m)?)?;
    m.add_function(wrap_pyfunction!(cover_cuts, m)?)?;
    m.add_function(wrap_pyfunction!(gub_cover_cuts, m)?)?;
    m.add_function(wrap_pyfunction!(lift_cover_py, m)?)?;
    m.add("COVER", COVER)?;
    m.add("MIR", MIR)?;
    m.add("FLOW", FLOW)?;
    m.add("GUB", GUB)?;
    Ok(())
}
