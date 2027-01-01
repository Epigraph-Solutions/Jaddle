//! Conflicts between binaries and the cuts from them, as
//! `jaddle_mip.ConflictGraph` has them. Literal `2j` is `x_j` and `2j + 1` is
//! `1 - x_j`; two literals conflict when no point of the box has both at 1.

use std::collections::{HashMap, HashSet};

use crate::common::argsort;

/// Conflicts a row may add beyond the clique it stores.
const MAX_EXTRA_EDGES: usize = 10_000;
/// Literals that start a clique in a round, and adjacency checks spent on
/// lifting one clique and on a whole round.
const MAX_STARTS: usize = 2000;
const LIFT_CHECKS: i64 = 20_000;
const ROUND_CHECKS: i64 = 1_000_000;
/// Bytes of neighbourhoods held in a round.
const MASK_BYTES: usize = 256 << 20;
const MAX_CUTS: usize = 200;
const MIN_VIOLATION: f64 = 1e-6;
const ZERO: f64 = 1e-9;
const KNAPSACK_TOL: f64 = 1e-6;

/// Rows `a·x <= b` in CSR form, the first `n_eq` of them equations.
#[derive(Clone, Copy)]
pub struct RowsOf<'a> {
    pub ptr: &'a [i64],
    pub idx: &'a [i64],
    pub val: &'a [f64],
    pub b: &'a [f64],
    pub n_eq: usize,
}

impl<'a> RowsOf<'a> {
    pub fn len(&self) -> usize {
        self.b.len()
    }

    pub fn row(&self, r: usize) -> (&'a [i64], &'a [f64]) {
        let at = self.ptr[r] as usize..self.ptr[r + 1] as usize;
        (&self.idx[at.clone()], &self.val[at])
    }
}

/// The binaries of the box.
pub fn binaries(is_int: &[bool], lower: &[f64], upper: &[f64]) -> Vec<bool> {
    (0..is_int.len()).map(|j| is_int[j] && lower[j] == 0.0 && upper[j] == 1.0).collect()
}

pub struct ConflictGraph {
    n: usize,
    pub cliques: Vec<Vec<u32>>,
    /// The cliques each literal is in, and its conflicts outside them.
    of: Vec<Vec<u32>>,
    extra: Vec<Vec<u32>>,
}

impl ConflictGraph {
    /// The conflicts each row shows by itself over the box: raising two of
    /// its literals from its least activity passes its side.
    pub fn new(rows: RowsOf, is_binary: &[bool], lower: &[f64], upper: &[f64], tol: f64) -> Self {
        let n = is_binary.len();
        let mut graph = ConflictGraph {
            n,
            cliques: Vec::new(),
            of: vec![Vec::new(); 2 * n],
            extra: vec![Vec::new(); 2 * n],
        };
        let mut seen: HashSet<Vec<u32>> = HashSet::new();
        for sign in [1.0, -1.0] {
            for r in 0..if sign > 0.0 { rows.len() } else { rows.n_eq } {
                graph.add_row(rows, r, sign, is_binary, lower, upper, tol, &mut seen);
            }
        }
        for edges in &mut graph.extra {
            edges.sort_unstable();
            edges.dedup();
        }
        graph
    }

    #[allow(clippy::too_many_arguments)]
    fn add_row(
        &mut self, rows: RowsOf, r: usize, sign: f64, is_binary: &[bool], lower: &[f64],
        upper: &[f64], tol: f64, seen: &mut HashSet<Vec<u32>>,
    ) {
        let (idx, val) = rows.row(r);
        let rhs = sign * rows.b[r];
        let (mut least, mut biggest) = (0.0, 0.0_f64);
        for (&j, &v) in idx.iter().zip(val) {
            let (j, a) = (j as usize, sign * v);
            if a != 0.0 {
                least += if a > 0.0 { a * lower[j] } else { a * upper[j] };
                if is_binary[j] {
                    biggest = biggest.max(a.abs());
                }
            }
        }
        let slack = rhs - least;
        let limit = slack + tol * (1.0 + rhs.abs());
        if !slack.is_finite() || slack < -tol || 2.0 * biggest <= limit {
            return;
        }
        let (mut cost, mut literal) = (Vec::new(), Vec::new());
        for (&j, &v) in idx.iter().zip(val) {
            let a = sign * v;
            if is_binary[j as usize] && a != 0.0 {
                cost.push(-a.abs());
                literal.push(2 * j as u32 + (a < 0.0) as u32);
            }
        }
        let order = argsort(&cost);
        let cost: Vec<f64> = order.iter().map(|&k| -cost[k]).collect();
        let literal: Vec<u32> = order.iter().map(|&k| literal[k]).collect();
        // The longest prefix whose last two terms conflict.
        let k = 1 + cost.windows(2).filter(|w| w[0] + w[1] > limit).count();
        if k < 2 {
            return;
        }
        let mut clique = literal[..k].to_vec();
        clique.sort_unstable();
        if seen.insert(clique.clone()) {
            for &l in &clique {
                self.of[l as usize].push(self.cliques.len() as u32);
            }
            self.cliques.push(clique);
        }
        let mut budget = MAX_EXTRA_EDGES;
        for p in 0..k {
            if k >= cost.len() || cost[p] + cost[k] <= limit || budget == 0 {
                break;
            }
            let later = k + cost[k..].iter().filter(|&&c| c > limit - cost[p]).count();
            for &q in literal[k..later].iter().take(budget) {
                self.extra[literal[p] as usize].push(q);
                self.extra[q as usize].push(literal[p]);
            }
            budget = budget.saturating_sub(later - k);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.cliques.is_empty()
    }

    /// The literals in conflict with `u`, as bits.
    fn mask(&self, u: u32) -> Vec<u64> {
        let mut bits = vec![0u64; (2 * self.n).div_ceil(64)];
        let mut set = |l: u32| bits[l as usize / 64] |= 1 << (l % 64);
        for &k in &self.of[u as usize] {
            self.cliques[k as usize].iter().for_each(|&l| set(l));
        }
        self.extra[u as usize].iter().for_each(|&l| set(l));
        bits[u as usize / 64] &= !(1 << (u % 64));
        bits
    }

    /// Clique cuts violated by `x`. From each literal with a positive value,
    /// largest first, a clique grows through its neighbours with positive
    /// values; a violated one is lifted with neighbours at zero.
    pub fn cuts(&self, x: &[f64]) -> Vec<(Vec<i64>, Vec<f64>, f64)> {
        let value: Vec<f64> = (0..2 * self.n)
            .map(|l| if l % 2 == 0 { x[l / 2] } else { 1.0 - x[l / 2] })
            .collect();
        let positive: Vec<u32> = (0..2 * self.n as u32)
            .filter(|&l| {
                let l = l as usize;
                value[l] > ZERO && !(self.of[l].is_empty() && self.extra[l].is_empty())
            })
            .collect();
        let mut in_clique: HashMap<u32, Vec<u32>> = HashMap::new();
        for &u in &positive {
            for &k in &self.of[u as usize] {
                in_clique.entry(k).or_default().push(u);
            }
        }
        // `mark[l] == stamp`: `l` is a positive neighbour of the literal
        // last stamped.
        let (mut mark, mut stamp) = (vec![0u32; 2 * self.n], 0u32);
        let mut near_of = |u: u32, near: &mut Vec<u32>| {
            stamp += 1;
            near.clear();
            mark[u as usize] = stamp;
            let mut take = |l: u32| {
                if mark[l as usize] != stamp {
                    mark[l as usize] = stamp;
                    near.push(l);
                }
            };
            for &l in &self.extra[u as usize] {
                if value[l as usize] > ZERO {
                    take(l);
                }
            }
            for k in &self.of[u as usize] {
                in_clique[k].iter().for_each(|&l| take(l));
            }
        };
        let down = |a: &u32, b: &u32| {
            value[*b as usize].total_cmp(&value[*a as usize]).then(a.cmp(b))
        };
        let mut starts = positive.clone();
        starts.sort_by(down);
        starts.truncate(MAX_STARTS);
        let zero: Vec<u64> = value
            .chunks(64)
            .map(|c| c.iter().enumerate().fold(0, |w, (k, &v)| w | ((v <= ZERO) as u64) << k))
            .collect();
        let most_masks = (MASK_BYTES / (8 * zero.len()).max(1)).max(1);
        let mut masks: HashMap<u32, Vec<u64>> = HashMap::new();
        let mut seen: HashSet<Vec<u32>> = HashSet::new();
        let (mut cuts, mut round_checks) = (Vec::new(), ROUND_CHECKS);
        let (mut common, mut near) = (Vec::new(), Vec::new());
        for s in starts {
            near_of(s, &mut common);
            common.sort_by(down);
            let mut clique = vec![s];
            // The first of those in conflict with every member joins.
            while !common.is_empty() {
                let l = common.remove(0);
                clique.push(l);
                near_of(l, &mut near);
                let held: HashSet<u32> = near.iter().copied().collect();
                common.retain(|l| held.contains(l));
            }
            let total: f64 = clique.iter().map(|&l| value[l as usize]).sum();
            if total <= 1.0 + MIN_VIOLATION {
                continue;
            }
            let mut key = clique.clone();
            key.sort_unstable();
            if !seen.insert(key) {
                continue;
            }
            let budget = LIFT_CHECKS.min(round_checks);
            if masks.len() + clique.len() > most_masks {
                masks.clear();
            }
            let first = masks.entry(s).or_insert_with(|| self.mask(s)).clone();
            let mut all: Vec<u64> = first.iter().zip(&zero).map(|(a, b)| a & b).collect();
            let candidates = all.clone();
            for &l in &clique[1..] {
                let mask = masks.entry(l).or_insert_with(|| self.mask(l));
                all.iter_mut().zip(mask.iter()).for_each(|(a, b)| *a &= b);
            }
            let mut checks = budget;
            'lift: for w in 0..candidates.len() {
                let mut left = candidates[w];
                while left != 0 {
                    if checks <= 0 {
                        break 'lift;
                    }
                    let bit = left.trailing_zeros();
                    left &= left - 1;
                    checks -= clique.len() as i64;
                    if all[w] >> bit & 1 == 1 {
                        let l = (64 * w) as u32 + bit;
                        clique.push(l);
                        if masks.len() >= most_masks {
                            masks.clear();
                        }
                        let mask = masks.entry(l).or_insert_with(|| self.mask(l));
                        all.iter_mut().zip(mask.iter()).for_each(|(a, b)| *a &= b);
                    }
                }
            }
            round_checks -= budget - checks.max(0);
            clique.sort_unstable();
            let flipped = clique.iter().filter(|&&l| l % 2 == 1).count();
            cuts.push((
                clique.iter().map(|&l| (l / 2) as i64).collect(),
                clique.iter().map(|&l| if l % 2 == 0 { 1.0 } else { -1.0 }).collect(),
                1.0 - flipped as f64,
            ));
            if cuts.len() >= MAX_CUTS {
                break;
            }
        }
        cuts
    }
}

/// Disjoint sets of binaries with at most one at 1 (`_gub_partition`): each
/// column's set or -1, or `None` without any.
pub fn gub_partition(
    rows: RowsOf,
    is_binary: &[bool],
    graph: Option<&ConflictGraph>,
) -> Option<Vec<i64>> {
    let mut sets: Vec<Vec<usize>> = Vec::new();
    for r in 0..rows.len() {
        let (idx, val) = rows.row(r);
        if idx.len() < 2 || !idx.iter().zip(val).all(|(&j, &a)| is_binary[j as usize] && a > 0.0) {
            continue;
        }
        let (mut low, mut next) = (f64::INFINITY, f64::INFINITY);
        for &a in val {
            if a < low {
                (low, next) = (a, low);
            } else if a < next {
                next = a;
            }
        }
        if low + next > rows.b[r] + KNAPSACK_TOL * (1.0 + rows.b[r].abs()) {
            sets.push(idx.iter().map(|&j| j as usize).collect());
        }
    }
    for clique in graph.iter().flat_map(|g| &g.cliques) {
        if clique.len() >= 2 && clique.iter().all(|&l| l % 2 == 0 && is_binary[l as usize / 2]) {
            sets.push(clique.iter().map(|&l| l as usize / 2).collect());
        }
    }
    sets.sort_by_key(|set| std::cmp::Reverse(set.len()));
    let mut gub = vec![-1; is_binary.len()];
    let mut count = 0;
    for set in sets {
        let free: Vec<usize> = set.into_iter().filter(|&j| gub[j] < 0).collect();
        if free.len() >= 2 {
            free.into_iter().for_each(|j| gub[j] = count);
            count += 1;
        }
    }
    (count > 0).then_some(gub)
}

/// Variable bounds by column, in the arrays the separators read: kind 0 for
/// `y <= d + c·z`, 1 for `y >= d + c·z`, a column's upper ones first.
#[derive(Default)]
pub struct VariableBounds {
    pub ptr: Vec<i64>,
    pub kind: Vec<i64>,
    pub z: Vec<i64>,
    pub c: Vec<f64>,
    pub d: Vec<f64>,
}

/// The variable bounds of the rows with two entries, a continuous and an
/// integer one.
pub fn variable_bounds(rows: RowsOf, is_int: &[bool]) -> VariableBounds {
    let mut found: Vec<(i64, i64, i64, f64, f64)> = Vec::new();
    for r in 0..rows.len() {
        let (idx, val) = rows.row(r);
        if idx.len() != 2 || is_int[idx[0] as usize] == is_int[idx[1] as usize] {
            continue;
        }
        let k = is_int[idx[0] as usize] as usize;
        let (a_y, a_z, b) = (val[k], val[1 - k], rows.b[r]);
        if a_y.abs() <= 1e-9 || !b.is_finite() {
            continue;
        }
        for kind in 0..2 {
            if r < rows.n_eq || (kind == 0) == (a_y > 0.0) {
                found.push((idx[k], kind, idx[1 - k], -a_z / a_y, b / a_y));
            }
        }
    }
    found.sort_by_key(|f| (f.0, f.1));
    let mut out = VariableBounds { ptr: vec![0; is_int.len() + 1], ..Default::default() };
    for (y, kind, z, c, d) in found {
        out.ptr[y as usize + 1] += 1;
        out.kind.push(kind);
        out.z.push(z);
        out.c.push(c);
        out.d.push(d);
    }
    for j in 0..is_int.len() {
        out.ptr[j + 1] += out.ptr[j];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clique_across_rows() {
        // Three edges make a triangle that no row shows.
        let (ptr, idx) = ([0, 2, 4, 6], [0, 1, 1, 2, 0, 2]);
        let (val, b) = ([1.0; 6], [1.0; 3]);
        let rows = RowsOf { ptr: &ptr, idx: &idx, val: &val, b: &b, n_eq: 0 };
        let (lower, upper, binary) = ([0.0; 3], [1.0; 3], [true; 3]);
        let graph = ConflictGraph::new(rows, &binary, &lower, &upper, 1e-6);
        assert_eq!(graph.cuts(&[0.5; 3]), vec![(vec![0, 1, 2], vec![1.0; 3], 1.0)]);
        assert!(graph.cuts(&[0.5, 0.5, 0.0]).is_empty());
        let gub = gub_partition(rows, &binary, Some(&graph)).unwrap();
        assert_eq!(gub, vec![0, 0, -1]);
    }

    #[test]
    fn a_variable_bound_from_each_side() {
        let (ptr, idx) = ([0, 2, 4], [0, 1, 0, 1]);
        let (val, b) = ([1.0, 2.0, 1.0, -5.0], [6.0, 0.0]);
        let rows = RowsOf { ptr: &ptr, idx: &idx, val: &val, b: &b, n_eq: 1 };
        let found = variable_bounds(rows, &[false, true]);
        assert_eq!((found.ptr, found.kind), (vec![0, 3, 3], vec![0, 0, 1]));
        assert_eq!((found.c, found.d), (vec![-2.0, 5.0, -2.0], vec![6.0, 0.0, 6.0]));
    }
}
