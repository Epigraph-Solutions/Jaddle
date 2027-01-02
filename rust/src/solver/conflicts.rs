//! What closed regions teach the rest of the tree: rows that every point
//! better than the cutoff keeps, as `jaddle_mip.ConflictPool` has them.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::simplex::matrix::TreeLp;
use crate::simplex::plunge::{ConflictRows, PropConflict, PropEngine};

const MAX_ROWS: usize = 2000;
const TOL: f64 = 1e-6;
/// Binary fixings a no-good may start from.
const MAX_FIXINGS: usize = 64;
/// The pool's seconds: free ones, and a share of the node LPs'.
const FREE_SECONDS: f64 = 0.1;
const SHARE: f64 = 0.1;
/// The root's row keeps columns that can use up this part of its room.
const ROOT_KEEP: f64 = 64.0;

/// `coef · x[idx] <= offset`, plus the cutoff where `objective`.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub idx: Vec<u32>,
    pub coef: Vec<f64>,
    pub offset: f64,
    pub objective: bool,
}

/// A box within the root's.
pub struct Within<'a> {
    pub lower: &'a [f64],
    pub upper: &'a [f64],
    pub root_lower: &'a [f64],
    pub root_upper: &'a [f64],
}

/// The seconds the next plunge may spend on the pool: what is left of its
/// share, and the time the nodes it pruned would have taken.
pub fn budget(lp_seconds: f64, nodes: usize, pruned: usize, spent: f64) -> f64 {
    FREE_SECONDS + SHARE * lp_seconds + pruned as f64 * lp_seconds / nodes.max(1) as f64 - spent
}

/// The proof `constant + r·x <= target` (the cutoff, or 0 from a dual ray),
/// cut down to the columns that close the box it was learnt in; the others go
/// to the right side at their least over the root box. `None` when it does
/// not close the box, or is long.
pub fn proof(
    constant: f64, r: &[f64], at: &Within, cutoff: Option<f64>, max_nnz: usize,
) -> Option<Row> {
    let scale = r.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if scale == 0.0 || !constant.is_finite() || cutoff.is_some_and(|c| !c.is_finite()) {
        return None;
    }
    let least = |j: usize, lo: &[f64], up: &[f64]| if r[j] > 0.0 { r[j] * lo[j] } else { r[j] * up[j] };
    let (mut kept, mut rest): (Vec<(f64, usize)>, f64) = (Vec::new(), 0.0);
    let (mut local, mut size) = (0.0, 0.0);
    for j in (0..r.len()).filter(|&j| r[j] != 0.0) {
        let tighter = if r[j] > 0.0 { at.lower[j] > at.root_lower[j] } else { at.upper[j] < at.root_upper[j] };
        let global = least(j, at.root_lower, at.root_upper);
        if tighter && r[j].abs() > 1e-9 * scale {
            let here = least(j, at.lower, at.upper);
            local += here;
            let gain = here - global;
            kept.push((if gain.is_finite() { gain } else { f64::INFINITY }, j));
        } else {
            rest += global;
            size += global.abs();
        }
    }
    let rhs = cutoff.unwrap_or(0.0) - constant - rest;
    let slack = local - rhs;
    if kept.is_empty() || !rhs.is_finite() || slack.is_nan() || slack <= 0.0 {
        return None;
    }
    // Those that do least for it go too, while it still closes the box.
    let margin = TOL * (1.0 + rhs.abs()) + 1e-9 * (1.0 + constant.abs());
    kept.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut gone, mut first) = (0.0, 0);
    while first < kept.len() && gone + kept[first].0 < slack - 2.0 * margin {
        let (gain, j) = kept[first];
        gone += gain;
        let global = least(j, at.root_lower, at.root_upper);
        rest += global;
        size += global.abs();
        first += 1;
    }
    let mut idx: Vec<u32> = kept[first..].iter().map(|k| k.1 as u32).collect();
    if idx.is_empty() || idx.len() > max_nnz {
        return None;
    }
    idx.sort_unstable();
    let coef: Vec<f64> = idx.iter().map(|&j| r[j as usize]).collect();
    let offset = -constant - rest + 1e-9 * (1.0 + constant.abs() + size);
    let side = offset + cutoff.unwrap_or(0.0);
    let here: f64 = idx.iter().map(|&j| least(j as usize, at.lower, at.upper)).sum();
    (here.is_finite() && here > side + TOL * (1.0 + side.abs()))
        .then_some(Row { idx, coef, offset, objective: cutoff.is_some() })
}

/// Maximum resolution steps in cut-based propagation conflict analysis.
const MAX_RESOLVE_STEPS: usize = 16;

/// Strengthens a globally valid non-objective conflict row (`coef · x <= offset`)
/// via binary coefficient tightening over the root box `[root_lower, root_upper]`.
pub fn strengthen_farkas(
    row: &mut Row,
    is_int: &[bool],
    root_lower: &[f64],
    root_upper: &[f64],
) {
    if row.objective || row.idx.is_empty() {
        return;
    }
    let mut max_act = 0.0_f64;
    for (&j, &a) in row.idx.iter().zip(&row.coef) {
        let j = j as usize;
        let hi = if a > 0.0 { a * root_upper[j] } else { a * root_lower[j] };
        if !hi.is_finite() {
            return;
        }
        max_act += hi;
    }
    let excess = (max_act - row.offset) * (1.0 + 1e-9) + 1e-9;
    if !excess.is_finite() || excess <= 1e-6 * (1.0 + row.offset.abs()) {
        return;
    }
    for k in 0..row.idx.len() {
        let j = row.idx[k] as usize;
        if !(is_int[j] && root_lower[j] == 0.0 && root_upper[j] == 1.0) {
            continue;
        }
        let a = row.coef[k];
        if a > excess + 1e-9 * a.abs() {
            let delta = a - excess;
            row.coef[k] = excess;
            row.offset -= delta;
        } else if -a > excess + 1e-9 * a.abs() {
            row.coef[k] = -excess;
        }
    }
}

/// Helper: build a binary no-good row from `(var, fixed_to_one)` pairs and
/// verify in one propagation pass that fixing them on the root box is empty.
fn verify_clause(
    prop: &mut PropEngine,
    lp: &TreeLp,
    is_int: &[bool],
    at: &Within,
    lits: &[(usize, bool)],
    tol: f64,
) -> Option<Row> {
    if lits.is_empty() || lits.len() > MAX_FIXINGS {
        return None;
    }
    let (mut lower, mut upper) = (at.root_lower.to_vec(), at.root_upper.to_vec());
    let mut changed = Vec::with_capacity(lits.len());
    for &(j, val_one) in lits {
        if !(is_int[j] && at.root_lower[j] == 0.0 && at.root_upper[j] == 1.0) {
            return None;
        }
        let v = if val_one { 1.0 } else { 0.0 };
        (lower[j], upper[j]) = (v, v);
        changed.push(j);
    }
    if !prop.propagate_changed(lp, is_int, &mut lower, &mut upper, &changed, tol) {
        return None;
    }
    let mut pairs: Vec<(usize, bool)> = lits.to_vec();
    pairs.sort_unstable_by_key(|&(j, _)| j);
    pairs.dedup_by_key(|p| p.0);
    let ones = pairs.iter().filter(|&&(_, one)| one).count();
    Some(Row {
        idx: pairs.iter().map(|&(j, _)| j as u32).collect(),
        coef: pairs.iter().map(|&(_, one)| if one { 1.0 } else { -1.0 }).collect(),
        offset: ones as f64 - 1.0,
        objective: false,
    })
}

/// Cut-based linear resolution on a propagation conflict: starts from the
/// failing row `conflict_row` and resolves against reason rows in reverse
/// trail order until the combined globally-valid row closes `at` directly.
fn resolve_cut(
    lp: &TreeLp,
    is_int: &[bool],
    conflict: &PropConflict,
    at: &Within,
    tol: f64,
    max_nnz: usize,
) -> Option<Row> {
    let crow = conflict.conflict_row;
    if crow >= lp.m {
        return None;
    }
    let mut w: BTreeMap<usize, f64> = BTreeMap::new();
    let sgn0 = if conflict.conflict_is_upper { 1.0 } else { -1.0 };
    for k in lp.csr_ptr[crow]..lp.csr_ptr[crow + 1] {
        let a = sgn0 * lp.csr_val[k];
        if a != 0.0 {
            w.insert(lp.csr_idx[k] as usize, a);
        }
    }
    let mut rhs = sgn0 * lp.b[crow];
    if !rhs.is_finite() {
        return None;
    }

    let min_act = |w: &BTreeMap<usize, f64>, lo: &[f64], up: &[f64]| -> f64 {
        let mut s = 0.0;
        for (&j, &a) in w {
            let t = if a > 0.0 { a * lo[j] } else { a * up[j] };
            if !t.is_finite() {
                return f64::NEG_INFINITY;
            }
            s += t;
        }
        s
    };

    let mut steps = 0usize;
    let mut size_accum = rhs.abs();
    for d in conflict.trail.iter().rev() {
        if min_act(&w, at.lower, at.upper) > rhs + tol * (1.0 + rhs.abs()) {
            break;
        }
        if steps >= MAX_RESOLVE_STEPS || d.row >= lp.m {
            break;
        }
        let Some(&wv) = w.get(&d.var) else { continue };
        let needed = (wv > 0.0 && d.is_lower) || (wv < 0.0 && !d.is_lower);
        if !needed {
            continue;
        }
        let rsgn = if d.row_is_upper { 1.0 } else { -1.0 };
        let mut rv = 0.0;
        for k in lp.csr_ptr[d.row]..lp.csr_ptr[d.row + 1] {
            if lp.csr_idx[k] as usize == d.var {
                rv = rsgn * lp.csr_val[k];
                break;
            }
        }
        if wv * rv >= 0.0 || rv.abs() < 1e-12 {
            continue;
        }
        let lam = -wv / rv;
        if !lam.is_finite() || !(1e-4..=1e4).contains(&lam) {
            continue;
        }
        let row_len = lp.csr_ptr[d.row + 1] - lp.csr_ptr[d.row];
        if w.len() + row_len > 3 * max_nnz + 32 {
            break;
        }
        let drhs = rsgn * lp.b[d.row];
        if !drhs.is_finite() {
            continue;
        }
        rhs += lam * drhs;
        size_accum += (lam * drhs).abs();
        for k in lp.csr_ptr[d.row]..lp.csr_ptr[d.row + 1] {
            let j = lp.csr_idx[k] as usize;
            let add = lam * rsgn * lp.csr_val[k];
            let entry = w.entry(j).or_insert(0.0);
            let mag = entry.abs().max(add.abs());
            *entry += add;
            size_accum += add.abs();
            if entry.abs() <= 1e-12 * mag {
                w.remove(&j);
            }
        }
        w.remove(&d.var);
        steps += 1;
    }

    if w.is_empty() || w.len() > 2 * max_nnz + 32 {
        return None;
    }
    let rhs_safe = rhs + 1e-9 * (1.0 + rhs.abs() + size_accum);
    if min_act(&w, at.lower, at.upper) <= rhs_safe + tol * (1.0 + rhs_safe.abs()) {
        return None;
    }
    let (mut max_a, mut min_a) = (0.0_f64, f64::INFINITY);
    for &a in w.values() {
        let av = a.abs();
        if av > max_a {
            max_a = av;
        }
        if av < min_a {
            min_a = av;
        }
    }
    if max_a == 0.0 || max_a / min_a > 1e6 {
        return None;
    }
    let mut r = vec![0.0_f64; lp.n];
    for (&j, &a) in &w {
        r[j] = a;
    }
    let mut row = proof(-rhs_safe, &r, at, None, max_nnz)?;
    strengthen_farkas(&mut row, is_int, at.root_lower, at.root_upper);
    Some(row)
}

/// Reason-trail 1-UIP + cut-based conflict analysis for a propagation failure.
/// Returns up to two globally valid conflict rows (a linear resolved cut and/or
/// a minimal 1-UIP binary clause), falling back to `nogood` if needed.
pub fn analyze_prop_conflict(
    prop: &mut PropEngine,
    lp: &TreeLp,
    is_int: &[bool],
    conflict: &PropConflict,
    at: &Within,
    tol: f64,
    max_nnz: usize,
) -> Vec<Row> {
    let mut out = Vec::new();
    // 1. Cut-based linear resolution (works for general integers & continuous too).
    if let Some(cut) = resolve_cut(lp, is_int, conflict, at, tol, max_nnz) {
        out.push(cut);
    }

    // 2. Reason-trail 1-UIP binary clause extraction.
    let is_bin = |j: usize| is_int[j] && at.root_lower[j] == 0.0 && at.root_upper[j] == 1.0;
    let mut deduced_pos: BTreeMap<(usize, bool), usize> = BTreeMap::new();
    for (k, d) in conflict.trail.iter().enumerate() {
        deduced_pos.entry((d.var, d.is_lower)).or_insert(k);
    }
    let row_reasons = |r: usize, is_upper: bool, skip: Option<usize>| -> Vec<(usize, bool)> {
        let sgn = if is_upper { 1.0 } else { -1.0 };
        let mut out = Vec::new();
        for q in lp.csr_ptr[r]..lp.csr_ptr[r + 1] {
            let j = lp.csr_idx[q] as usize;
            if Some(j) == skip {
                continue;
            }
            let a = sgn * lp.csr_val[q];
            if a == 0.0 {
                continue;
            }
            let need_lower = a > 0.0;
            let tightened = if need_lower {
                at.lower[j] > at.root_lower[j] || deduced_pos.contains_key(&(j, true))
            } else {
                at.upper[j] < at.root_upper[j] || deduced_pos.contains_key(&(j, false))
            };
            if tightened {
                out.push((j, need_lower));
            }
        }
        out
    };

    if conflict.conflict_row < lp.m {
        let mut clause: HashSet<(usize, bool)> = HashSet::new();
        for lit in row_reasons(conflict.conflict_row, conflict.conflict_is_upper, conflict.wipeout_var) {
            clause.insert(lit);
        }
        if let Some(wv) = conflict.wipeout_var {
            // The opposite bound on `wv` was already active before `conflict_row` fired.
            let prev_is_lower = {
                // Find sign of `wv` in `conflict_row`: if `conflict_row` pushed upper, prev was lower.
                let sgn = if conflict.conflict_is_upper { 1.0 } else { -1.0 };
                let mut aw = 0.0;
                for q in lp.csr_ptr[conflict.conflict_row]..lp.csr_ptr[conflict.conflict_row + 1] {
                    if lp.csr_idx[q] as usize == wv {
                        aw = sgn * lp.csr_val[q];
                        break;
                    }
                }
                aw > 0.0
            };
            clause.insert((wv, prev_is_lower));
        }

        let mut uip_saved = false;
        let to_bin_lits = |c: &HashSet<(usize, bool)>| -> Option<Vec<(usize, bool)>> {
            if c.is_empty() || c.len() > MAX_FIXINGS {
                return None;
            }
            let mut lits = Vec::with_capacity(c.len());
            for &(j, is_lower) in c {
                if !is_bin(j) {
                    return None;
                }
                // For a binary in [0, 1], a tightened lower bound means x_j = 1,
                // and a tightened upper bound means x_j = 0.
                lits.push((j, is_lower));
            }
            Some(lits)
        };

        for (k, d) in conflict.trail.iter().enumerate().rev() {
            let deduced_in_clause =
                clause.iter().filter(|lit| deduced_pos.contains_key(lit)).count();
            if deduced_in_clause == 1 && !uip_saved {
                if let Some(lits) = to_bin_lits(&clause) {
                    if let Some(row) = verify_clause(prop, lp, is_int, at, &lits, tol) {
                        out.push(row);
                        uip_saved = true;
                    }
                }
            }
            let key = (d.var, d.is_lower);
            if clause.contains(&key) && deduced_pos.get(&key) == Some(&k) && d.row < lp.m {
                clause.remove(&key);
                for lit in row_reasons(d.row, d.row_is_upper, Some(d.var)) {
                    clause.insert(lit);
                }
                if clause.len() > 2 * MAX_FIXINGS {
                    break;
                }
            }
        }
        if !uip_saved {
            if let Some(lits) = to_bin_lits(&clause) {
                if let Some(row) = verify_clause(prop, lp, is_int, at, &lits, tol) {
                    out.push(row);
                }
            }
        }
    }

    if out.is_empty() {
        if let Some(row) = nogood(prop, lp, is_int, at, tol) {
            out.push(row);
        }
    }
    out
}

/// The binary fixings of a box that propagation closed, cut down to a set
/// that propagation alone still closes from the root box, as a row.
pub fn nogood(prop: &mut PropEngine, lp: &TreeLp, is_int: &[bool], at: &Within, tol: f64) -> Option<Row> {
    let mut kept: Vec<usize> = (0..is_int.len())
        .filter(|&j| {
            is_int[j] && at.root_lower[j] == 0.0 && at.root_upper[j] == 1.0 && at.lower[j] == at.upper[j]
        })
        .collect();
    if kept.is_empty() || kept.len() > MAX_FIXINGS {
        return None;
    }
    let (mut lower, mut upper) = (at.root_lower.to_vec(), at.root_upper.to_vec());
    let mut empty = |keep: &[usize]| {
        for &j in keep {
            (lower[j], upper[j]) = (at.lower[j], at.upper[j]);
        }
        let empty = prop.propagate_changed(lp, is_int, &mut lower, &mut upper, keep, tol);
        for &j in keep.iter().chain(&prop.moved) {
            (lower[j], upper[j]) = (at.root_lower[j], at.root_upper[j]);
        }
        empty
    };
    if !empty(&kept) {
        return None; // the box needed more than these
    }
    // Blocks of fixings are dropped, halved down to single ones.
    let mut block = (kept.len() / 2).max(1);
    loop {
        let mut i = 0;
        while i < kept.len() {
            let trial: Vec<usize> =
                kept[..i].iter().chain(kept.iter().skip(i + block)).copied().collect();
            if !trial.is_empty() && empty(&trial) {
                kept = trial;
            } else {
                i += block;
            }
        }
        if block == 1 {
            break;
        }
        block /= 2;
    }
    let ones = kept.iter().filter(|&&j| at.lower[j] == 1.0).count();
    Some(Row {
        idx: kept.iter().map(|&j| j as u32).collect(),
        coef: kept.iter().map(|&j| if at.lower[j] == 1.0 { 1.0 } else { -1.0 }).collect(),
        offset: ones as f64 - 1.0,
        objective: false,
    })
}

/// The rows as the plunges read them, and each one's id (`u64::MAX`: none).
pub struct Snapshot {
    pub rows: ConflictRows,
    pub ids: Vec<u64>,
}

struct Held {
    id: u64,
    used: u64,
    row: Row,
}

pub struct ConflictPool {
    n: usize,
    /// By id. A full pool drops the one that has gone longest unused.
    rows: Vec<Held>,
    next: u64,
    clock: u64,
    /// The objective, and the root's reduced costs.
    objective: Option<Row>,
    root: Option<Row>,
    shown: Option<Arc<Snapshot>>,
    made: Option<Instant>,
    fresh: usize,
}

impl ConflictPool {
    pub fn new(c: &[f64]) -> Self {
        let idx: Vec<u32> = (0..c.len()).filter(|&j| c[j] != 0.0).map(|j| j as u32).collect();
        let coef: Vec<f64> = idx.iter().map(|&j| c[j as usize]).collect();
        ConflictPool {
            n: c.len(),
            rows: Vec::new(),
            next: 0,
            clock: 0,
            objective: (!idx.is_empty()).then_some(Row { idx, coef, offset: 0.0, objective: true }),
            root: None,
            shown: None,
            made: None,
            fresh: 0,
        }
    }

    /// The most columns of a proof.
    pub fn max_nnz(n: usize) -> usize {
        (n / 10).max(25)
    }

    pub fn add(&mut self, row: Row) {
        if self.rows.len() >= MAX_ROWS {
            let oldest = (0..self.rows.len()).min_by_key(|&k| self.rows[k].used).expect("a full pool");
            self.rows.remove(oldest);
        }
        self.clock += 1;
        self.rows.push(Held { id: self.next, used: self.clock, row });
        self.next += 1;
        self.fresh += 1;
    }

    /// The rows with these ids tightened or closed a box.
    pub fn mark_used(&mut self, ids: impl Iterator<Item = u64>) {
        self.clock += 1;
        for id in ids {
            if let Ok(k) = self.rows.binary_search_by_key(&id, |held| held.id) {
                self.rows[k].used = self.clock;
            }
        }
    }

    /// The root's Lagrangian terms, `constant + r·x <= cutoff` over its box.
    pub fn set_root(&mut self, constant: f64, r: &[f64], lower: &[f64], upper: &[f64], cutoff: f64) {
        self.root = None;
        self.shown = None;
        let least = |j: usize| if r[j] > 0.0 { r[j] * lower[j] } else { r[j] * upper[j] };
        let used: Vec<usize> = (0..r.len()).filter(|&j| r[j] != 0.0).collect();
        let total: f64 = used.iter().map(|&j| least(j)).sum();
        let room = cutoff - constant - total;
        if !room.is_finite() || room < 0.0 {
            return;
        }
        let (mut idx, mut coef, mut rest, mut size) = (Vec::new(), Vec::new(), 0.0, 0.0);
        for j in used {
            let span = r[j].abs() * (upper[j] - lower[j]);
            if span > 0.0 && span * ROOT_KEEP >= room {
                idx.push(j as u32);
                coef.push(r[j]);
            } else {
                rest += least(j);
                size += least(j).abs();
            }
        }
        if !idx.is_empty() {
            let offset = -constant - rest + 1e-9 * (1.0 + constant.abs() + size);
            self.root = Some(Row { idx, coef, offset, objective: true });
        }
    }

    /// The rows, made again when a tenth are new or a second has passed. An
    /// older snapshot's rows hold too.
    pub fn snapshot(&mut self) -> Option<Arc<Snapshot>> {
        let old = self.made.is_none_or(|at| at.elapsed() >= Duration::from_secs(1));
        let due = self.fresh > 0 && (old || self.fresh >= (self.rows.len() / 10).max(16));
        if self.shown.is_none() || due {
            let held = self.rows.iter().map(|held| (held.id, &held.row));
            let fixed = self.root.iter().chain(&self.objective).map(|row| (u64::MAX, row));
            let (mut ptr, mut idx, mut val) = (vec![0], Vec::new(), Vec::new());
            let (mut offset, mut objective, mut ids) = (Vec::new(), Vec::new(), Vec::new());
            for (id, row) in held.chain(fixed) {
                idx.extend(&row.idx);
                val.extend(&row.coef);
                ptr.push(idx.len());
                offset.push(row.offset);
                objective.push(row.objective);
                ids.push(id);
            }
            self.shown = (!ids.is_empty())
                .then(|| ConflictRows::new(self.n, ptr, idx, val, offset, objective))
                .flatten()
                .map(|rows| Arc::new(Snapshot { rows, ids }));
            self.made = Some(Instant::now());
            self.fresh = 0;
        }
        self.shown.clone()
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_proof_keeps_what_closes_its_box() {
        // x0 + x1 + 0.1 x2 <= 1.5 closes x0 = x1 = 1; x2's bound did nothing.
        let at = Within {
            lower: &[1.0, 1.0, 1.0],
            upper: &[1.0; 3],
            root_lower: &[0.0; 3],
            root_upper: &[1.0; 3],
        };
        let row = proof(-1.5, &[1.0, 1.0, 0.1], &at, None, 9).unwrap();
        assert_eq!((row.idx, row.objective), (vec![0, 1], false));
        assert!((row.offset - 1.5).abs() < 1e-6);
        assert!(proof(-1.5, &[1.0, 1.0, 0.1], &at, None, 1).is_none());
        assert!(proof(-9.0, &[1.0, 1.0, 0.1], &at, None, 9).is_none());
    }

    #[test]
    fn a_nogood_drops_the_fixings_it_does_not_need() {
        // x0 + x1 <= 1, with x2 fixed as well.
        let lp = TreeLp::from_csc(1, 3, 0, vec![0.0; 3], vec![1.0], &[0, 1, 2, 2], &[0, 0], &[1.0, 1.0]);
        let at = Within { lower: &[1.0, 1.0, 0.0], upper: &[1.0, 1.0, 0.0], root_lower: &[0.0; 3], root_upper: &[1.0; 3] };
        let row = nogood(&mut PropEngine::new(1), &lp, &[true; 3], &at, 1e-6).unwrap();
        assert_eq!(row, Row { idx: vec![0, 1], coef: vec![1.0; 2], offset: 1.0, objective: false });
    }

    #[test]
    fn a_full_pool_drops_the_row_unused_longest() {
        let mut pool = ConflictPool::new(&[1.0]);
        let row = Row { idx: vec![0], coef: vec![1.0], offset: 0.0, objective: false };
        for _ in 0..MAX_ROWS {
            pool.add(row.clone());
        }
        pool.mark_used([0].into_iter());
        pool.add(row);
        assert_eq!((pool.rows.len(), pool.rows[0].id, pool.rows[1].id), (MAX_ROWS, 0, 2));
    }

    #[test]
    fn cut_resolution_and_uip_analyze_a_chain() {
        // Row 0: x0 - x1 <= 0  (x0 = 1 => x1 = 1)
        // Row 1: x1 + x2 <= 1  (x1 = 1, x2 = 1 => infeasible)
        // With x3 fixed irrelevantly, fixing x0 = 1, x2 = 1 propagates to infeasible.
        let lp = TreeLp::from_csc(
            2,
            4,
            0,
            vec![0.0; 4],
            vec![0.0, 1.0],
            &[0, 1, 3, 4, 4],
            &[0, 0, 1, 1],
            &[1.0, -1.0, 1.0, 1.0],
        );
        let is_int = [true; 4];
        let root_lo = [0.0; 4];
        let root_up = [1.0; 4];
        let lo0 = [1.0, 0.0, 1.0, 1.0];
        let up0 = [1.0, 1.0, 1.0, 1.0];
        let (mut lo, mut up) = (lo0, up0);
        let mut prop = PropEngine::new(2);
        assert!(prop.propagate_changed(&lp, &is_int, &mut lo, &mut up, &[0, 2], 1e-6));
        let (crow, cis_up, wvar) = prop.conflict_row.expect("conflict row recorded");
        let pc = PropConflict {
            lower: lo0.to_vec(),
            upper: up0.to_vec(),
            trail: prop.trail.clone(),
            conflict_row: crow,
            conflict_is_upper: cis_up,
            wipeout_var: wvar,
        };
        let at = Within { lower: &lo0, upper: &up0, root_lower: &root_lo, root_upper: &root_up };
        let rows = analyze_prop_conflict(&mut PropEngine::new(2), &lp, &is_int, &pc, &at, 1e-6, 10);
        assert!(!rows.is_empty());
        // Every learned row must be valid for all feasible points (x0<=x1, x1+x2<=1)
        // and violated by the closed box (x0=1, x2=1).
        for row in &rows {
            for x0 in 0..=1 {
                for x1 in 0..=1 {
                    for x2 in 0..=1 {
                        for x3 in 0..=1 {
                            if x0 <= x1 && x1 + x2 <= 1 {
                                let x = [x0 as f64, x1 as f64, x2 as f64, x3 as f64];
                                let lhs: f64 =
                                    row.idx.iter().zip(&row.coef).map(|(&j, &c)| c * x[j as usize]).sum();
                                assert!(lhs <= row.offset + 1e-6, "invalid conflict row: {row:?} at {x:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn strengthen_farkas_tightens_big_binary_coef() {
        // 5 x0 + x1 <= 2 over x0, x1 in [0, 1] -> max_act = 6, excess = 4 -> 4 x0 + x1 <= 1.
        let mut row = Row { idx: vec![0, 1], coef: vec![5.0, 1.0], offset: 2.0, objective: false };
        strengthen_farkas(&mut row, &[true, true], &[0.0, 0.0], &[1.0, 1.0]);
        assert!((row.coef[0] - 4.0).abs() < 1e-7 && (row.offset - 1.0).abs() < 1e-7);
    }
}
