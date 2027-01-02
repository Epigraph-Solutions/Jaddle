//! What closed regions teach the rest of the tree: rows that every point
//! better than the cutoff keeps, as `jaddle_mip.ConflictPool` has them.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::simplex::matrix::TreeLp;
use crate::simplex::plunge::{ConflictRows, PropEngine};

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
}
