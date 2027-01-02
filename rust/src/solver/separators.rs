//! A round of separation at one point of the root LP: the separators of
//! `crate::separate` and `super::cliques` over the searched rows and the cuts
//! in the LP, and the choice among what they find.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::cliques::{
    ConflictGraph, Limits, RowsOf, VariableBounds, binaries, gub_partition, variable_bounds_with,
};
use crate::common::{Ix, argsort};
use crate::separate::{
    Matrix, Point, Scratch, Settings, Vb, clean_cut, cmir_cut, cover_cuts_k, mod_k_cuts_k, postprocess_cut_k, separate_k,
    zero_half_cuts_k,
};
use crate::simplex::matrix::TreeLp;

/// Rows within this of tight, relative to `1 + |b|`, start a separation, and
/// at most so many of them.
const TIGHT: f64 = 0.05;
const MAX_ROWS: usize = 2000;
const TINY: f64 = 1e-6;
const KNAPSACK_TOL: f64 = 1e-6;
const ZERO_HALF_ROWS: usize = 10_000;
const ZERO_HALF_WORK: usize = 200_000_000;
const MOD_K_ROWS: usize = 2000;
const MOD_K_WORK: usize = 100_000_000;
/// The least distance a cut must cut off.
pub const MIN_EFFICACY: f64 = 1e-4;
const MAX_PARALLELISM: f64 = 0.99;
/// The score's weights beside the efficacy: along the objective, integer
/// support, and the distance towards the incumbent.
const WEIGHTS: (f64, f64, f64) = (0.1, 0.1, 0.5);
/// An integer with more values than this is a flow to the separators.
const WIDE: f64 = 1000.0;
/// Chunks of rows a thread, and the entries below which one thread will do.
const CHUNKS: usize = 8;
const MIN_WORK: usize = 2000;

/// The columns separation counts as integers: not those of a wide finite range.
/// The flows of a network are often declared integer (rococoC10), and flow
/// covers, variable bounds and summed rows need them continuous. A relaxation,
/// so every cut still holds. An integer without a bound stays one: it may be
/// the multiple in a parity row (enlight).
pub fn counted_integers(is_int: &[bool], lower: &[f64], upper: &[f64]) -> Vec<bool> {
    (0..is_int.len())
        .map(|j| {
            let range = upper[j] - lower[j];
            is_int[j] && !(range.is_finite() && range > WIDE)
        })
        .collect()
}

/// `coef · x[idx] <= rhs`.
#[derive(Clone, Debug, PartialEq)]
pub struct Cut {
    pub idx: Vec<i64>,
    pub coef: Vec<f64>,
    pub rhs: f64,
}

/// What makes two cuts the same but for the right-hand side.
pub type Side = (Vec<i64>, Vec<u64>);

impl Cut {
    pub fn from((idx, coef, rhs): (Vec<i64>, Vec<f64>, f64)) -> Self {
        Cut { idx, coef, rhs }
    }

    pub fn side(&self) -> Side {
        (self.idx.clone(), self.coef.iter().map(|c| c.to_bits()).collect())
    }

    pub fn dot(&self, x: &[f64]) -> f64 {
        self.idx.iter().zip(&self.coef).map(|(&j, c)| c * x[j as usize]).sum()
    }

    pub fn norm(&self) -> f64 {
        self.coef.iter().map(|c| c * c).sum::<f64>().sqrt()
    }

    pub fn efficacy(&self, x: &[f64]) -> f64 {
        (self.dot(x) - self.rhs) / self.norm()
    }
}

/// Rows in CSR and CSC form, in the index type the kernels read.
pub struct Rows {
    pub ptr: Vec<i64>,
    pub idx: Vec<i64>,
    pub val: Vec<f64>,
    pub b: Vec<f64>,
    pub n_eq: usize,
}

impl Rows {
    pub fn of(lp: &TreeLp) -> Self {
        Rows {
            ptr: lp.csr_ptr.iter().map(|&k| k as i64).collect(),
            idx: lp.csr_idx.iter().map(|&j| j as i64).collect(),
            val: lp.csr_val.clone(),
            b: lp.b.clone(),
            n_eq: lp.n_eq,
        }
    }

    pub fn view(&self) -> RowsOf<'_> {
        RowsOf { ptr: &self.ptr, idx: &self.idx, val: &self.val, b: &self.b, n_eq: self.n_eq }
    }

    fn push(&mut self, cut: &Cut) {
        self.idx.extend(&cut.idx);
        self.val.extend(&cut.coef);
        self.ptr.push(self.idx.len() as i64);
        self.b.push(cut.rhs);
    }
}

/// The searched rows and their structure over a box that holds for every
/// point worth finding.
pub struct Separators<'a> {
    pub rows: Rows,
    c_ptr: Vec<i64>,
    c_row: Vec<i64>,
    c_val: Vec<f64>,
    is_eq: Vec<bool>,
    pub is_int: &'a [bool],
    pub is_binary: Vec<bool>,
    pub lower: &'a [f64],
    pub upper: &'a [f64],
    graph: ConflictGraph,
    gub: Option<Vec<i64>>,
    bounds: VariableBounds,
    threads: usize,
}

/// Probing-derived binary conflicts and continuous variable bounds passed into
/// root cut separators.
#[derive(Clone, Default)]
pub struct ProbingInfo {
    pub conflicts: Vec<(u32, u32)>,
    pub vbounds: Vec<(i64, i64, i64, f64, f64)>,
}

impl<'a> Separators<'a> {
    pub fn new(
        lp: &TreeLp, is_int: &'a [bool], lower: &'a [f64], upper: &'a [f64], threads: usize,
    ) -> Self {
        Self::with(lp, is_int, lower, upper, threads, true, None)
    }

    pub fn with_probing(
        lp: &TreeLp,
        is_int: &'a [bool],
        lower: &'a [f64],
        upper: &'a [f64],
        threads: usize,
        probing: Option<&ProbingInfo>,
    ) -> Self {
        Self::with(lp, is_int, lower, upper, threads, true, probing)
    }

    fn with(
        lp: &TreeLp, is_int: &'a [bool], lower: &'a [f64], upper: &'a [f64], threads: usize,
        conflicts: bool, probing: Option<&ProbingInfo>,
    ) -> Self {
        let rows = Rows::of(lp);
        let is_binary = binaries(is_int, lower, upper);
        let none = vec![false; if conflicts { 0 } else { is_int.len() }];
        let of = if conflicts { &is_binary } else { &none };
        let mut graph = ConflictGraph::new(rows.view(), of, lower, upper, 1e-6);
        if conflicts {
            if let Some(info) = probing {
                graph.add_conflicts(&info.conflicts, &is_binary);
            }
        }
        let extra_vb = probing.map_or(&[][..], |info| &info.vbounds[..]);
        Separators {
            c_ptr: lp.csc_ptr.iter().map(|&k| k as i64).collect(),
            c_row: lp.csc_idx.iter().map(|&i| i as i64).collect(),
            c_val: lp.csc_val.clone(),
            is_eq: (0..lp.m).map(|r| r < lp.n_eq).collect(),
            gub: gub_partition(rows.view(), &is_binary, Some(&graph)),
            bounds: variable_bounds_with(rows.view(), is_int, extra_vb),
            rows,
            is_int,
            is_binary,
            lower,
            upper,
            graph,
            threads,
        }
    }

    /// The rows and their variable bounds, without the conflicts.
    pub fn bare(lp: &TreeLp, is_int: &'a [bool], lower: &'a [f64], upper: &'a [f64]) -> Self {
        Self::with(lp, is_int, lower, upper, 1, false, None)
    }

    /// What each searched row has to spare at `x`.
    pub fn slacks(&self, x: &[f64]) -> Vec<f64> {
        let rows = self.rows.view();
        (0..rows.len())
            .map(|r| {
                let (idx, val) = rows.row(r);
                rows.b[r] - idx.iter().zip(val).map(|(&j, a)| a * x[j as usize]).sum::<f64>()
            })
            .collect()
    }

    fn variable_bounds(&self) -> Option<Vb<'_>> {
        (!self.bounds.kind.is_empty()).then(|| Vb {
            ptr: Ix::I64(&self.bounds.ptr),
            kind: Ix::I64(&self.bounds.kind),
            z: Ix::I64(&self.bounds.z),
            c: &self.bounds.c,
            d: &self.bounds.d,
        })
    }

    /// The c-MIR cut and, with `covers`, the cover cuts of a valid row
    /// `a · x[idx] <= b`.
    pub(crate) fn of_row(
        &self, idx: &[i64], a: &[f64], b: f64, x: &[f64], covers: bool, scratch: &mut Scratch,
    ) -> Vec<Cut> {
        let pt = Point { x, lower: self.lower, upper: self.upper };
        let mir = cmir_cut(idx, a, b, pt, self.is_int, 64, self.variable_bounds(), scratch);
        let mut cuts: Vec<Cut> = mir.map(Cut::from).into_iter().collect();
        if covers {
            let found = cover_cuts_k(idx, a, b, pt, &self.is_binary, 3, KNAPSACK_TOL);
            cuts.extend(found.into_iter().map(Cut::from));
        }
        cuts
    }

    /// The cuts of the searched rows that `x` violates.
    pub fn of_rows(&self, x: &[f64]) -> Vec<Cut> {
        let rows = self.rows.view();
        let mut relative = self.slacks(x);
        for (r, slack) in relative.iter_mut().enumerate() {
            *slack = if r < rows.n_eq { slack.abs() } else { *slack } / (1.0 + rows.b[r].abs());
        }
        let tight: Vec<i64> = (0..rows.len()).filter(|&r| relative[r] <= TIGHT).map(|r| r as i64).collect();
        let keys: Vec<f64> = tight.iter().map(|&r| relative[r as usize]).collect();
        let tight: Vec<i64> = argsort(&keys).into_iter().take(MAX_ROWS).map(|k| tight[k]).collect();
        let pt = Point { x, lower: self.lower, upper: self.upper };
        let mx = Matrix {
            a_ptr: Ix::I64(&self.rows.ptr),
            a_idx: Ix::I64(&self.rows.idx),
            a_val: &self.rows.val,
            b_rows: &self.rows.b,
            is_eq: &self.is_eq,
            c_ptr: Ix::I64(&self.c_ptr),
            c_row: Ix::I64(&self.c_row),
            c_val: &self.c_val,
            relative: &relative,
        };
        let vb = self.variable_bounds();
        let gub: &[i64] = self.gub.as_deref().unwrap_or(&[]);
        let settings = Settings {
            max_aggregation: 2,
            aggregate_integers: true,
            flow_covers: true,
            max_divisors: 64,
            max_covers: 3,
            knapsack_tol: KNAPSACK_TOL,
            cut_tiny: TINY,
            gub_covers: self.gub.is_some(),
            aggregation_width: 3,
            cmir_per_row: 3,
        };
        let run = |rows: &[i64]| -> Vec<Cut> {
            let found =
                separate_k(Ix::I64(rows), pt, self.is_int, &self.is_binary, mx, vb, Ix::I64(gub), &settings);
            (0..found.rhs.len())
                .map(|k| {
                    let at = found.ptr[k] as usize..found.ptr[k + 1] as usize;
                    Cut { idx: found.idx[at.clone()].to_vec(), coef: found.coef[at].to_vec(), rhs: found.rhs[k] }
                })
                .collect()
        };
        let work: usize = tight.iter().map(|&r| 16 + rows.row(r as usize).0.len()).sum();
        // Each call clears scratch over the columns, so a chunk is no smaller
        // than what makes that cheap.
        let chunk = tight
            .len()
            .div_ceil(CHUNKS * self.threads)
            .max(tight.len() * self.lower.len() / 20_000_000)
            .max(1);
        let chunks: Vec<&[i64]> = tight.chunks(chunk).collect();
        let next = AtomicUsize::new(0);
        let threads = if work < MIN_WORK { 1 } else { self.threads.min(chunks.len()) };
        let worker = || {
            let mut out = Vec::new();
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(rows) = chunks.get(k) else { return out };
                out.push((k, run(rows)));
            }
        };
        let mut of_chunk: Vec<(usize, Vec<Cut>)> = Vec::new();
        let mut cuts = std::thread::scope(|scope| {
            let others: Vec<_> = (1..threads).map(|_| scope.spawn(worker)).collect();
            let cliques = self.graph.cuts(x, Limits::default());
            of_chunk.extend(worker());
            for other in others {
                of_chunk.extend(other.join().expect("a separation thread"));
            }
            cliques
                .iter()
                .filter_map(|(idx, coef, rhs)| clean_cut(idx, coef, *rhs, pt, TINY))
                .map(Cut::from)
                .collect::<Vec<_>>()
        });
        of_chunk.sort_by_key(|c| c.0);
        cuts.extend(of_chunk.into_iter().flat_map(|c| c.1));
        cuts
    }

    /// Zero-half and mod-k cuts of the rows of `lp` (the searched ones and
    /// the cuts) with `objective`, a bound on the objective as a row.
    pub fn of_lp(&self, lp: &TreeLp, objective: Option<&Cut>, x: &[f64], most: usize) -> Vec<Cut> {
        let mut rows = Rows::of(lp);
        if let Some(cut) = objective {
            rows.push(cut);
        }
        let pt = Point { x, lower: self.lower, upper: self.upper };
        let (ptr, idx) = (Ix::I64(&rows.ptr), Ix::I64(&rows.idx));
        let mod_k = |modulus| {
            mod_k_cuts_k(
                ptr, idx, &rows.val, &rows.b, rows.n_eq, pt, self.is_int, modulus, most, 1e-6,
                MOD_K_ROWS, MOD_K_WORK, TINY,
            )
        };
        let half = || {
            zero_half_cuts_k(
                ptr, idx, &rows.val, &rows.b, rows.n_eq, pt, self.is_int, most, 1e-6,
                ZERO_HALF_ROWS, ZERO_HALF_WORK, TINY,
            )
        };
        let mut cuts = if self.threads > 1 {
            std::thread::scope(|scope| {
                let others = [3, 5].map(|k| scope.spawn(move || mod_k(k)));
                let mut cuts = half();
                for other in others {
                    cuts.extend(other.join().expect("a separation thread"));
                }
                cuts
            })
        } else {
            [half(), mod_k(3), mod_k(5)].concat()
        };
        cuts.truncate(most);
        let mut cuts: Vec<Cut> = cuts.into_iter().map(Cut::from).collect();
        cuts.extend(objective.filter(|cut| cut.dot(x) > cut.rhs + 1e-6).cloned());
        cuts
    }

    /// Strengthens each cut over the box.
    pub fn strengthen(&self, cuts: &mut [Cut]) {
        let one = |cut: &mut Cut| {
            let idx: Vec<usize> = cut.idx.iter().map(|&j| j as usize).collect();
            cut.rhs = postprocess_cut_k(
                &idx, &mut cut.coef, cut.rhs, self.lower, self.upper, self.is_int, 64, 1e6,
            );
        };
        let work: usize = cuts.iter().map(|cut| cut.idx.len()).sum();
        if self.threads == 1 || work < 10 * MIN_WORK {
            return cuts.iter_mut().for_each(one);
        }
        let each = cuts.len().div_ceil(self.threads);
        std::thread::scope(|scope| {
            for part in cuts.chunks_mut(each) {
                scope.spawn(move || part.iter_mut().for_each(one));
            }
        });
    }
}

/// `cuts` without repeats, in order.
pub fn unique(cuts: Vec<Cut>) -> Vec<Cut> {
    let mut seen: HashSet<(Side, u64)> = HashSet::new();
    cuts.into_iter().filter(|cut| seen.insert((cut.side(), cut.rhs.to_bits()))).collect()
}

/// The cuts of `cuts` to add at `x`, as indices, the best first: efficacious,
/// along the objective `c`, on integers, far towards the `incumbent`, and no
/// two nearly parallel.
pub fn select(
    cuts: &[Cut], x: &[f64], c: &[f64], is_int: &[bool], incumbent: Option<&[f64]>, most: usize,
) -> Vec<usize> {
    let efficacy: Vec<f64> = cuts.iter().map(|cut| cut.efficacy(x)).collect();
    let keep: Vec<usize> = (0..cuts.len()).filter(|&k| efficacy[k] >= MIN_EFFICACY).collect();
    let top = keep.iter().map(|&k| efficacy[k]).fold(0.0, f64::max);
    let c_norm = c.iter().map(|v| v * v).sum::<f64>().sqrt();
    let d: Option<Vec<f64>> = incumbent.map(|best| best.iter().zip(x).map(|(b, x)| b - x).collect());
    let length = d.as_ref().map_or(0.0, |d| d.iter().map(|v| v * v).sum::<f64>().sqrt());
    let directed: Vec<f64> = match &d {
        Some(d) if length > 0.0 => keep
            .iter()
            .map(|&k| {
                let toward = cuts[k].dot(d);
                let far = if toward < 0.0 { efficacy[k] * cuts[k].norm() * length / -toward } else { 0.0 };
                if far.is_finite() { far.max(efficacy[k]) } else { efficacy[k] }
            })
            .collect(),
        _ => Vec::new(),
    };
    let far = directed.iter().copied().fold(0.0, f64::max);
    let score: Vec<f64> = keep
        .iter()
        .enumerate()
        .map(|(at, &k)| {
            let cut = &cuts[k];
            let mut score = efficacy[k] / top;
            if c_norm > 0.0 {
                score += WEIGHTS.0 * cut.dot(c).abs() / (cut.norm() * c_norm);
            }
            let whole = cut.idx.iter().filter(|&&j| is_int[j as usize]).count();
            score += WEIGHTS.1 * whole as f64 / cut.idx.len().max(1) as f64;
            if far > 0.0 {
                score += WEIGHTS.2 * directed[at] / far;
            }
            -score
        })
        .collect();
    let order: Vec<usize> = argsort(&score).into_iter().map(|at| keep[at]).collect();
    // No two taken are nearly parallel.
    let mut taken: Vec<usize> = Vec::new();
    let mut dense = vec![0.0; x.len()];
    for at in order {
        if taken.len() >= most {
            break;
        }
        let cut = &cuts[at];
        let norm = cut.norm();
        cut.idx.iter().zip(&cut.coef).for_each(|(&j, c)| dense[j as usize] = c / norm);
        if !taken.iter().any(|&k| parallel(&dense, &cuts[k])) {
            taken.push(at);
        }
        cut.idx.iter().for_each(|&j| dense[j as usize] = 0.0);
    }
    taken
}

/// Whether the cosine of the unit vector `u` and `cut` passes
/// `MAX_PARALLELISM`. What is left of both vectors bounds the rest of the
/// product, so most pairs are told apart by their first entries.
fn parallel(u: &[f64], cut: &Cut) -> bool {
    let norm = cut.norm();
    let (mut dot, mut of_u, mut of_v) = (0.0, 0.0, 0.0);
    for (idx, coef) in cut.idx.chunks(32).zip(cut.coef.chunks(32)) {
        for (&j, c) in idx.iter().zip(coef) {
            let (a, b) = (u[j as usize], c / norm);
            dot += a * b;
            of_u += a * a;
            of_v += b * b;
        }
        let rest = (1.0_f64 - of_u).max(0.0) * (1.0_f64 - of_v).max(0.0);
        if f64::abs(dot) + rest.sqrt() < MAX_PARALLELISM - 1e-9 {
            return false;
        }
    }
    f64::abs(dot) > MAX_PARALLELISM
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_integers_count_as_flows() {
        let inf = f64::INFINITY;
        let counted = counted_integers(
            &[true, true, true, true, false], &[0.0, 0.0, 0.0, -inf, 0.0], &[1.0, 1000.0, 1001.0, inf, 1.0],
        );
        assert_eq!(counted, [true, true, false, true, false]);
    }

    #[test]
    fn select_drops_parallel_and_kept_cuts() {
        let cut = |coef: [f64; 3], rhs| Cut { idx: vec![0, 1, 2], coef: coef.to_vec(), rhs };
        let cuts = [
            cut([1.0, 1.0, 0.1], 0.5),
            cut([2.0, 2.0, 0.2], 1.2),   // the first, weaker
            cut([1.0, -1.0, 0.5], -0.5), // across it
            cut([1.0, 1.0, 1.0], 9.0),   // holds
        ];
        let x = [0.5, 0.5, 0.0];
        assert_eq!(select(&cuts, &x, &[0.0; 3], &[true; 3], None, 9), vec![0, 2]);
        assert_eq!(select(&cuts, &x, &[0.0; 3], &[true; 3], None, 1), vec![0]);
    }
}
