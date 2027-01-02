//! Cuts at single nodes of the lean tree (`lean_cuts="node"`): a node's LP is
//! the shared one plus the cuts it was given, and its children's bases carry
//! those rows with them. Every cut is valid in the whole tree, so a row may
//! stay or go anywhere.

use std::sync::Arc;

use crate::simplex::dual::{CompactBasis, SimplexSolver, HS_BASIC};

/// Rounds at one node, cuts in one round, and the violation (over the cut's
/// norm) worth a row.
pub const MAX_ROUNDS: usize = 3;
const MAX_CUTS: usize = 50;
const MIN_EFFICACY: f64 = 1e-3;
/// Two cuts of one round are at most this parallel (cosine).
const MAX_PARALLEL: f64 = 0.9;
/// Every node this shallow is tried, whatever the back-off.
const ALWAYS_DEPTH: usize = 8;
/// Below that depth, at most every so many nodes.
const MIN_EVERY: usize = 2;

/// `coef x <= rhs` rows, in CSR form. `local[i]` is true when cut `i` was
/// derived using local node bounds and is valid only in that node's subtree.
#[derive(Clone, Debug, Default)]
pub struct CutRows {
    pub ptr: Vec<usize>,
    pub idx: Vec<usize>,
    pub val: Vec<f64>,
    pub rhs: Vec<f64>,
    pub local: Vec<bool>,
}

impl CutRows {
    pub fn new() -> Self {
        CutRows { ptr: vec![0], ..Default::default() }
    }

    pub fn len(&self) -> usize {
        self.rhs.len()
    }

    pub fn has_local(&self) -> bool {
        self.local.iter().any(|&v| v)
    }

    pub fn is_local(&self, i: usize) -> bool {
        self.local.get(i).copied().unwrap_or(false)
    }

    pub fn row(&self, i: usize) -> (&[usize], &[f64]) {
        let at = self.ptr[i]..self.ptr[i + 1];
        (&self.idx[at.clone()], &self.val[at])
    }

    pub fn push(&mut self, idx: &[usize], val: &[f64], rhs: f64) {
        self.push_marked(idx, val, rhs, false);
    }

    pub fn push_marked(&mut self, idx: &[usize], val: &[f64], rhs: f64, is_local: bool) {
        self.idx.extend_from_slice(idx);
        self.val.extend_from_slice(val);
        self.ptr.push(self.idx.len());
        self.rhs.push(rhs);
        self.local.push(is_local);
    }

    fn efficacy(&self, i: usize, x: &[f64]) -> f64 {
        let (idx, val) = self.row(i);
        let (mut act, mut sq) = (-self.rhs[i], 0.0);
        for (&j, &a) in idx.iter().zip(val) {
            act += a * x[j];
            sq += a * a;
        }
        act / sq.sqrt().max(1e-12)
    }
}

/// How often nodes are given cuts, for one worker: `every` doubles while
/// fewer than a fifth of the tries help and halves above two fifths.
pub struct CutPace {
    every: usize,
    since: usize,
    tried: usize,
    helped: usize,
}

impl Default for CutPace {
    fn default() -> Self {
        CutPace { every: 4, since: 0, tried: 0, helped: 0 }
    }
}

impl CutPace {
    pub fn due(&mut self, depth: usize) -> bool {
        if depth <= ALWAYS_DEPTH {
            return true;
        }
        self.since += 1;
        if self.since >= self.every {
            self.since = 0;
            return true;
        }
        false
    }

    pub fn record(&mut self, helped: bool) {
        self.tried += 1;
        self.helped += helped as usize;
        if self.tried == 20 {
            if self.helped < 4 {
                self.every = (2 * self.every).min(1 << 14);
            } else if self.helped > 8 {
                self.every = (self.every / 2).max(MIN_EVERY);
            }
            (self.tried, self.helped) = (0, 0);
        }
    }
}

/// The cut rows an LP of `base_m` rows may hold.
pub fn max_rows(base_m: usize) -> usize {
    (base_m / 2).max(20)
}

/// The cuts `x` violates most, from the `pool` and the tableau's Gomory cuts
/// (`fresh`), no two of them nearly parallel.
pub fn select(pool: Option<&CutRows>, fresh: &CutRows, x: &[f64], room: usize) -> CutRows {
    let mut found: Vec<(f64, &CutRows, usize)> = Vec::new();
    for rows in pool.into_iter().chain([fresh]) {
        for i in 0..rows.len() {
            let e = rows.efficacy(i, x);
            if e >= MIN_EFFICACY {
                found.push((e, rows, i));
            }
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    found.truncate(4 * MAX_CUTS);
    let mut taken = CutRows::new();
    let mut norms: Vec<f64> = Vec::new();
    let mut dense = vec![0.0_f64; x.len()];
    for (_, rows, i) in found {
        if taken.len() >= MAX_CUTS.min(room) {
            break;
        }
        let (idx, val) = rows.row(i);
        for (&j, &a) in idx.iter().zip(val) {
            dense[j] = a;
        }
        let norm = val.iter().map(|a| a * a).sum::<f64>().sqrt();
        let parallel = (0..taken.len()).any(|k| {
            let (kidx, kval) = taken.row(k);
            let dot: f64 = kidx.iter().zip(kval).map(|(&j, &a)| a * dense[j]).sum();
            dot > MAX_PARALLEL * norm * norms[k]
        });
        for &j in idx {
            dense[j] = 0.0;
        }
        if !parallel {
            taken.push_marked(idx, val, rows.rhs[i], rows.is_local(i));
            norms.push(norm);
        }
    }
    taken
}

/// `basis` without its cut rows whose slacks are basic (`base_m`: the rows
/// before the cuts), its other cut rows kept.
pub fn without_slack_cuts(basis: &CompactBasis, base_m: usize) -> CompactBasis {
    let Some(cuts) = &basis.cuts else { return basis.clone() };
    let keep: Vec<usize> =
        (0..cuts.len()).filter(|&k| basis.row_status[base_m + k] != HS_BASIC).collect();
    if keep.len() == cuts.len() {
        return basis.clone();
    }
    let mut rows = CutRows::new();
    for &k in &keep {
        let (idx, val) = cuts.row(k);
        rows.push_marked(idx, val, cuts.rhs[k], cuts.is_local(k));
    }
    let mut out = basis
        .compacted(base_m, &keep, base_m + keep.len())
        .expect("only rows with basic slacks go");
    out.cuts = (!keep.is_empty()).then(|| Arc::new(rows));
    out
}

/// Put `new` cuts into the solver's LP, drop its slack ones, and return the
/// basis to solve on from.
pub fn exchange(solver: &mut SimplexSolver, new: &CutRows) -> CompactBasis {
    let base_m = solver.base_m();
    let basis = without_slack_cuts(&solver.get_basis(), base_m);
    let mut rows = basis.cuts.as_ref().map_or_else(CutRows::new, |c| c.as_ref().clone());
    for i in 0..new.len() {
        let (idx, val) = new.row(i);
        rows.push_marked(idx, val, new.rhs[i], new.is_local(i));
    }
    let mut basis = basis.widened(base_m + rows.len());
    let rows = Arc::new(rows);
    basis.cuts = Some(Arc::clone(&rows));
    solver.set_cuts(Some(rows));
    basis
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_takes_violated_cuts_that_differ() {
        let mut pool = CutRows::new();
        pool.push(&[0, 1], &[1.0, 1.0], 1.0); // violated by 0.6
        pool.push(&[0, 1], &[1.0, 0.99], 1.0); // nearly the same
        pool.push(&[2], &[1.0], 1.0); // holds
        let mut fresh = CutRows::new();
        fresh.push(&[0, 2], &[1.0, -1.0], 0.0); // violated by 0.8
        let taken = select(Some(&pool), &fresh, &[0.8, 0.8, 0.0], 100);
        assert_eq!(taken.len(), 2);
        assert_eq!(select(Some(&pool), &fresh, &[0.8, 0.8, 0.0], 1).len(), 1);
        assert_eq!(select(None, &CutRows::new(), &[0.8, 0.8, 0.0], 9).len(), 0);
    }

    #[test]
    fn pace_backs_off_and_returns() {
        let mut pace = CutPace::default();
        for _ in 0..20 {
            pace.record(false);
        }
        assert_eq!(pace.every, 8);
        for _ in 0..40 {
            pace.record(true);
        }
        assert_eq!(pace.every, 2);
        assert!(pace.due(3) && !pace.due(20) && pace.due(20));
    }
}
