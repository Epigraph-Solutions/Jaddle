//! The root's cut rounds on the dual simplex, each from the last basis, and
//! the pool the tree's nodes take cuts from (`exact_cut_loop` and `_CutPool`
//! of `jaddle_mip`).

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::search::Search;
use super::separators::{Cut, MIN_EFFICACY, ProbingInfo, Separators, Side, counted_integers, select, unique};
use super::structure::{Dicut, Structure};
use super::tree::{RC_TOL, ROUNDOFF};
use crate::simplex::dual::{CompactBasis, HS_BASIC, SimplexSolver};
use crate::simplex::matrix::TreeLp;
use crate::simplex::node_cuts::CutRows;
use crate::simplex::tree::{NodeSolveResult, deadline_in, solve_cold, solve_node};

const ROUNDS: usize = 50;
const PER_ROUND: usize = 500;
const GOMORY: usize = 400;
/// Cut rows the LP may hold, and the rounds one may be idle.
const MAX_ROWS: usize = 10_000;
const AGE: usize = 10;
/// The rounds' share of the time limit.
const SHARE: f64 = 0.25;
/// The rounds end when three gain less than this share of the gap (or of the
/// bound), or less than `MIN_RATE` of it a second.
const MIN_PROGRESS: f64 = 1e-3;
const MIN_RATE: f64 = 0.01;
/// A root this fractional may be moved within its optimal face.
const FLAT: f64 = 0.15;
/// Where between the LP point and the incumbent the second point of a round
/// starts, and where it is given up.
const INOUT: f64 = 0.5;
const INOUT_MOST: f64 = 0.9;
const POOL: usize = 10_000;
/// `network_rows`: its seconds and rounds, new rows a round, the nodes a
/// sink's set grows to, the rounds a slack row stays, the least share of a
/// network's arcs with a binary, and the rounds of little gain that end it.
const NETWORK_SECONDS: f64 = 20.0;
const NETWORK_ROUNDS: usize = 60;
const NETWORK_NEW: usize = 1000;
const NETWORK_GROW: usize = 10;
const NETWORK_SLACK: usize = 3;
const NETWORK_SWITCHED: f64 = 0.1;
const NETWORK_STALL: usize = 5;

/// An LP solved to a vertex.
pub struct Vertex {
    pub x: Vec<f64>,
    /// Duals of all its rows, the equations first.
    pub y: Vec<f64>,
    pub value: f64,
    pub basis: CompactBasis,
}

impl Vertex {
    pub fn of(solved: NodeSolveResult) -> Option<Self> {
        if solved.status != "optimal" {
            return None;
        }
        let mut y = solved.y_eq?;
        y.extend(solved.y_ineq?);
        Some(Vertex { x: solved.x?, y, value: solved.obj, basis: solved.basis? })
    }
}

/// The cuts found so far, for the nodes' own rounds: each holds in the whole
/// tree. Root cuts are prioritized over weaker tree cuts on eviction.
#[derive(Default)]
pub struct Pool {
    cuts: Vec<(u64, Cut, f64, bool)>,
    held: HashSet<u64>,
    shown: Option<Arc<CutRows>>,
    made: Option<Instant>,
    changed: bool,
}

impl Pool {
    pub fn add(&mut self, cut: &Cut, max_nnz: usize) {
        self.add_scored(cut, max_nnz, 0.0, false);
    }

    pub fn add_scored(&mut self, cut: &Cut, max_nnz: usize, score: f64, root: bool) {
        if cut.idx.is_empty() || cut.idx.len() > max_nnz {
            return;
        }
        let mut hasher = DefaultHasher::new();
        (cut.side(), cut.rhs.to_bits()).hash(&mut hasher);
        let key = hasher.finish();
        if !self.held.insert(key) {
            return;
        }
        self.cuts.push((key, cut.clone(), score, root));
        self.changed = true;
        if self.cuts.len() > POOL {
            // Keep root cuts and highest-scoring cuts; drop the weakest 10%.
            let mut order: Vec<usize> = (0..self.cuts.len()).collect();
            order.sort_by(|&a, &b| {
                self.cuts[a]
                    .3
                    .cmp(&self.cuts[b].3)
                    .then_with(|| self.cuts[a].2.total_cmp(&self.cuts[b].2))
            });
            let drop_n = POOL / 10;
            let mut dropped = vec![false; self.cuts.len()];
            for &idx in order.iter().take(drop_n) {
                dropped[idx] = true;
                self.held.remove(&self.cuts[idx].0);
            }
            let mut keep_idx = 0;
            self.cuts.retain(|_| {
                let keep = !dropped[keep_idx];
                keep_idx += 1;
                keep
            });
        }
    }

    /// The cuts as rows, made again at most once a second.
    pub fn rows(&mut self) -> Option<Arc<CutRows>> {
        if self.changed && self.made.is_none_or(|at| at.elapsed() >= Duration::from_secs(1)) {
            let mut rows = CutRows::new();
            for (_, cut, _, _) in &self.cuts {
                let idx: Vec<usize> = cut.idx.iter().map(|&j| j as usize).collect();
                rows.push(&idx, &cut.coef, cut.rhs);
            }
            self.shown = Some(Arc::new(rows));
            self.made = Some(Instant::now());
            self.changed = false;
        }
        self.shown.clone()
    }
}

/// The most entries of a pooled cut, and of a Gomory cut.
pub fn max_nnz(n: usize) -> (usize, usize) {
    let pooled = (n / 8).max(64);
    (pooled, pooled.max(n.min((n / 4).max(128))))
}

struct Row {
    cut: Cut,
    idle: usize,
}

fn with_cuts(base: &TreeLp, cuts: &[Row]) -> TreeLp {
    let (mut ptr, mut idx, mut val, mut rhs) = (vec![0], Vec::new(), Vec::new(), Vec::new());
    for Row { cut, .. } in cuts {
        idx.extend(cut.idx.iter().map(|&j| j as usize));
        val.extend(&cut.coef);
        ptr.push(idx.len());
        rhs.push(cut.rhs);
    }
    base.with_appended_ineq_rows(&rhs, &ptr, &idx, &val)
}

/// What the rounds leave: the searched rows with the cuts tight at the last
/// vertex, and that vertex.
pub struct Rounds {
    pub lp: Arc<TreeLp>,
    pub vertex: Vertex,
    pub rounds: usize,
    pub cuts: Vec<Cut>,
    /// Seconds of the LPs, Gomory cuts, separation and face moves.
    pub seconds: [f64; 4],
}

struct Loop<'s, 'a> {
    search: &'s Search<'a>,
    solver: SimplexSolver,
    lower: &'s [f64],
    upper: &'s [f64],
    pivots: usize,
    lps: usize,
}

impl Loop<'_, '_> {
    fn is_int(&self) -> &[bool] {
        &self.search.problem.arrays.integer
    }

    /// The LP from `basis`, and from cold where that fails.
    fn solve(&mut self, basis: &CompactBasis) -> Option<Vertex> {
        let is_int = &self.search.problem.arrays.integer;
        let left = self.search.seconds_left();
        let mut solved = solve_node(
            &mut self.solver, Some(basis), self.lower, self.upper, is_int, 10_000_000, left, None,
        );
        self.pivots += solved.pivots;
        self.lps += 1;
        if solved.status == "failed" {
            let left = self.search.seconds_left();
            solved = solve_cold(&mut self.solver, self.lower, self.upper, is_int, 10_000_000, left);
            self.pivots += solved.pivots;
            self.lps += 1;
        }
        Vertex::of(solved)
    }

    fn fractional(&self, x: &[f64]) -> usize {
        let tol = self.search.options.int_tol;
        let off = |(&v, &int): (&f64, &bool)| int && (v - v.round()).abs() > tol;
        x.iter().zip(self.is_int()).filter(|&pair| off(pair)).count()
    }

    /// Another vertex of the optimal face, with fewer fractional integers:
    /// up to three passes of pivots towards the rounding.
    fn face_moves(&mut self, mut vertex: Vertex, seconds: f64) -> Vertex {
        let ends = deadline_in(seconds);
        let mut before = self.fractional(&vertex.x);
        for _ in 0..3 {
            if before == 0 || ends.is_some_and(|at| Instant::now() >= at) {
                break;
            }
            let is_int = &self.search.problem.arrays.integer;
            let moved = self.solver.face_moves(is_int, (10 * before).max(200), ends).is_ok();
            let after = if moved {
                let basis = self.solver.get_basis();
                self.solve(&basis)
            } else {
                None
            };
            let same = |v: &Vertex| (v.value - vertex.value).abs() <= 1e-7 * vertex.value.abs().max(1.0);
            let Some(after) = after.filter(|v| self.fractional(&v.x) < before && same(v)) else {
                // The solver holds the other vertex: back to this one.
                let basis = vertex.basis.clone();
                return self.solve(&basis).unwrap_or(vertex);
            };
            let now = self.fractional(&after.x);
            let slow = now as f64 > 0.9 * before as f64;
            (vertex, before) = (after, now);
            if slow {
                break;
            }
        }
        vertex
    }
}

/// Whether the rounds should end: `history` is the best bound after each,
/// `times` its seconds, and `gap` what is left to the incumbent.
fn stalled(history: &[f64], times: &[f64], offset: f64, incumbent: Option<f64>) -> bool {
    let k = history.len();
    if k < 4 {
        return false;
    }
    let gain = history[k - 1] - history[k - 4];
    let mut scale = (history[k - 1] + offset).abs().max(1.0);
    if let Some(value) = incumbent {
        scale = scale.min((value - history[k - 1]).max(1e-9 * scale));
    }
    if !gain.is_finite() || gain <= MIN_PROGRESS * scale {
        return true;
    }
    times[k - 1] - times[0] >= 0.5 && gain < MIN_RATE * scale * (times[k - 1] - times[k - 4]).max(1e-3)
}

/// The searched rows `base` with the rows of fixed-charge networks that raise
/// the root's bound, and the vertex there. Many rounds of up to a thousand
/// rows each, on an LP of milliseconds; `None` without such a network or gain.
pub fn network_rows(
    search: &Search<'_>, base: &Arc<TreeLp>, first: &Vertex, lower: &[f64], upper: &[f64],
) -> Option<(Arc<TreeLp>, Vertex, usize)> {
    let is_int = &search.problem.arrays.integer[..];
    let separators = Separators::bare(base, is_int, lower, upper);
    let networks = Dicut::new(&separators)?.switched(NETWORK_SWITCHED)?;
    let left = search.seconds_left();
    let limit = NETWORK_SECONDS.min((0.1 * left).max((left / 3.0).min(5.0)));
    let started = Instant::now();
    let spare = || limit - started.elapsed().as_secs_f64();
    let solver = SimplexSolver::new(Arc::clone(base));
    let mut run = Loop { search, solver, lower, upper, pivots: 0, lps: 0 };
    let mut values = vec![first.value];
    let mut held: Vec<Row> = Vec::new();
    let mut last: Option<(Vec<Cut>, Vertex)> = None;
    for _ in 0..NETWORK_ROUNDS {
        if spare() <= 0.0 || search.stopped() {
            break;
        }
        let at = last.as_ref().map_or(first, |l| &l.1);
        let mut new: Vec<(f64, Cut)> = networks
            .cuts(&at.x, NETWORK_GROW, spare())
            .into_iter()
            .map(|mut cut| {
                let need = -cut.rhs; // positive
                cut.coef.iter_mut().for_each(|c| *c /= need);
                cut.rhs = -1.0;
                (cut.dot(&at.x) + 1.0, cut)
            })
            .filter(|(violation, _)| *violation > 1e-4)
            .collect();
        if new.is_empty() {
            break;
        }
        new.sort_by(|a, b| b.0.total_cmp(&a.0));
        new.truncate(NETWORK_NEW);
        let keep: Vec<usize> = (0..held.len())
            .filter(|&k| {
                held[k].idle < NETWORK_SLACK || at.basis.row_status[base.m + k] != HS_BASIC
            })
            .collect();
        let basis = at.basis.compacted(base.m, &keep, base.m + keep.len() + new.len());
        let mut old: Vec<Option<Row>> = held.into_iter().map(Some).collect();
        held = keep.iter().filter_map(|&k| old[k].take()).collect();
        held.extend(new.into_iter().map(|(_, cut)| Row { cut, idle: 0 }));
        run.solver.set_lp(Arc::new(with_cuts(base, &held)));
        let Some(vertex) = basis.and_then(|basis| run.solve(&basis)) else { break };
        for row in &mut held {
            let tight = -1.0 - row.cut.dot(&vertex.x) <= 1e-7;
            row.idle = if tight { 0 } else { row.idle + 1 };
        }
        values.push(vertex.value);
        last = Some((held.iter().map(|row| row.cut.clone()).collect(), vertex));
        let k = values.len();
        if k > NETWORK_STALL
            && values[k - 1] - values[k - 1 - NETWORK_STALL] < 1e-3 * (values[k - 1] - values[0])
        {
            break;
        }
    }
    {
        let mut state = search.lock();
        state.counters.pivots += run.pivots;
        state.counters.lps += run.lps;
    }
    let (cuts, vertex) = last?;
    if vertex.value - first.value < 1e-4 * vertex.value.abs().max(1.0) {
        return None;
    }
    let (lp, vertex, kept) = tight_only(base, &cuts, vertex);
    Some((lp, vertex, kept.len()))
}

/// `base` with the `cuts` tight at `vertex`. A cut whose slack is basic is
/// not: the vertex, its duals and its basis are the same without it.
fn tight_only(base: &Arc<TreeLp>, cuts: &[Cut], mut vertex: Vertex) -> (Arc<TreeLp>, Vertex, Vec<Cut>) {
    let tight: Vec<usize> =
        (0..cuts.len()).filter(|&k| vertex.basis.row_status[base.m + k] != HS_BASIC).collect();
    let rows: Vec<Row> = tight.iter().map(|&k| Row { cut: cuts[k].clone(), idle: 0 }).collect();
    vertex.basis = vertex
        .basis
        .compacted(base.m, &tight, base.m + tight.len())
        .expect("only cuts with basic slacks go");
    let duals: Vec<f64> = tight.iter().map(|&k| vertex.y[base.m + k]).collect();
    vertex.y.truncate(base.m);
    vertex.y.extend(duals);
    let lp = if rows.is_empty() { Arc::clone(base) } else { Arc::new(with_cuts(base, &rows)) };
    (lp, vertex, rows.into_iter().map(|row| row.cut).collect())
}

/// Cut rounds from the `first` vertex of `base` over the box, which every cut
/// then needs. `solver` holds that vertex.
pub fn rounds(
    search: &Search<'_>, base: &Arc<TreeLp>, solver: SimplexSolver, first: Vertex, lower: &[f64],
    upper: &[f64], probing: Option<&ProbingInfo>,
) -> Rounds {
    let problem = search.problem;
    let n = problem.n();
    let is_int = &problem.arrays.integer[..];
    let started = Instant::now();
    let clock = || started.elapsed().as_secs_f64();
    let most_seconds = SHARE * search.seconds_left();
    let (pool_nnz, gomory_nnz) = max_nnz(n);
    let mut seconds = [0.0; 4];
    let mut run = Loop { search, solver, lower, upper, pivots: 0, lps: 0 };
    let counted = counted_integers(is_int, lower, upper);
    let separators = Separators::with_probing(base, &counted, lower, upper, search.threads(), probing);
    let mut structure = Structure::new(&separators);
    seconds[2] += clock();

    let mut counts = vec![run.fractional(&first.x)];
    let free = (0..n).filter(|&j| is_int[j] && lower[j] < upper[j]).count();
    let mut flat = counts[0] as f64 >= FLAT * free.max(1) as f64;
    let mut history = vec![first.value];
    let mut times = vec![clock()];
    let mut held: Vec<Row> = Vec::new();
    let mut lp = Arc::clone(base);
    // The last round that was solved: its cuts, LP and vertex.
    let mut last: (Vec<Cut>, Vertex) = (Vec::new(), first);
    let mut rounds = 0;
    let mut inout: Option<(f64, Option<f64>)> = None;
    // Running average of past LP vertices for incumbent-free in-out separation.
    let mut avg_x = last.1.x.clone();
    while rounds < ROUNDS {
        if search.stopped() || clock() > most_seconds || counts.last() == Some(&0) {
            break;
        }
        search.service();
        let x = last.1.x.clone();
        if rounds > 0 {
            for j in 0..n {
                avg_x[j] = 0.7 * avg_x[j] + 0.3 * x[j];
            }
        }
        let at = clock();
        let gomory = run.solver.gomory_cuts(lower, upper, is_int, GOMORY, gomory_nnz, MIN_EFFICACY);
        seconds[1] += clock() - at;
        let at = clock();
        let mut candidates: Vec<Cut> =
            gomory.into_iter().map(|(idx, coef, rhs, _)| Cut { idx, coef, rhs }).collect();
        candidates.extend(separators.of_rows(&x));
        candidates.extend(structure.cuts(&separators, &x));
        let (incumbent, objective) = {
            let state = search.lock();
            let best = state.incumbent.as_ref().map(|(value, x)| (*value, x.clone()));
            (best, search.objective_row(state.bound()))
        };
        candidates.extend(separators.of_lp(&lp, objective.as_ref(), &x, 2 * PER_ROUND));
        // In-out separation: toward the incumbent when one exists, or toward
        // the moving average of past LP vertices once rounds >= 1.
        let mut second = None;
        if let Some((value, best)) = &incumbent {
            if inout.is_none_or(|(of, _)| of != *value) {
                inout = Some((*value, Some(INOUT)));
            }
            if let Some((_, Some(share))) = inout {
                let point: Vec<f64> = (0..n)
                    .map(|j| (share * x[j] + (1.0 - share) * best[j]).max(lower[j]).min(upper[j]))
                    .collect();
                second = Some(candidates.len());
                candidates.extend(separators.of_rows(&point));
                candidates.extend(structure.cuts(&separators, &point));
                candidates.extend(separators.of_lp(&lp, objective.as_ref(), &point, 2 * PER_ROUND));
            }
        } else if rounds >= 1 {
            let diff: f64 = (0..n).map(|j| (x[j] - avg_x[j]).abs()).fold(0.0, f64::max);
            if diff > 1e-4 {
                let point: Vec<f64> = (0..n)
                    .map(|j| (0.5 * x[j] + 0.5 * avg_x[j]).max(lower[j]).min(upper[j]))
                    .collect();
                second = Some(candidates.len());
                candidates.extend(separators.of_rows(&point));
                candidates.extend(structure.cuts(&separators, &point));
            }
        }
        separators.strengthen(&mut candidates);
        let first_part: HashSet<(Side, u64)> = second.map_or_else(HashSet::new, |k| {
            candidates[..k].iter().map(|cut| (cut.side(), cut.rhs.to_bits())).collect()
        });
        let candidates = unique(candidates);
        let best = incumbent.as_ref().map(|(_, x)| &x[..]);
        let chosen = select(&candidates, &x, &base.c, is_int, best, PER_ROUND);
        // Not those the LP holds already, unless with a tighter side.
        let mut have: HashMap<Side, f64> = HashMap::new();
        for row in held.iter().filter(|row| row.idle < AGE) {
            let side = have.entry(row.cut.side()).or_insert(row.cut.rhs);
            *side = side.min(row.cut.rhs);
        }
        let mut found: Vec<Cut> = chosen
            .into_iter()
            .map(|k| candidates[k].clone())
            .filter(|cut| {
                have.get(&cut.side()).is_none_or(|rhs| cut.rhs < rhs - 1e-12 * (1.0 + rhs.abs()))
            })
            .collect();
        if let (Some(_), Some((_, share))) = (second, &mut inout) {
            let helped = found.iter().any(|cut| !first_part.contains(&(cut.side(), cut.rhs.to_bits())));
            if !helped {
                *share = share.map(|s| 0.5 * (1.0 + s)).filter(|&s| s <= INOUT_MOST);
            }
        }
        {
            let mut pool = search.pool.lock().unwrap();
            for cut in &candidates {
                let eff = cut.efficacy(&x);
                if eff >= MIN_EFFICACY {
                    pool.add_scored(cut, pool_nnz, eff, true);
                }
            }
        }
        seconds[2] += clock() - at;
        if found.is_empty() {
            break;
        }
        // Idle cuts go, the longest idle first when there is no room.
        let slack = |k: usize| last.1.basis.row_status[base.m + k] == HS_BASIC;
        let mut keep: Vec<bool> = (0..held.len()).map(|k| held[k].idle < AGE || !slack(k)).collect();
        let kept = keep.iter().filter(|&&k| k).count();
        let mut excess = (kept + found.len()).saturating_sub(MAX_ROWS);
        if excess > 0 {
            let mut idle: Vec<usize> =
                (0..held.len()).filter(|&k| keep[k] && held[k].idle > 0 && slack(k)).collect();
            idle.sort_by_key(|&k| std::cmp::Reverse(held[k].idle));
            for &k in idle.iter().take(excess) {
                keep[k] = false;
            }
            excess -= excess.min(idle.len());
            found.truncate(found.len().saturating_sub(excess));
            if found.is_empty() {
                break;
            }
        }
        let keep: Vec<usize> = (0..held.len()).filter(|&k| keep[k]).collect();
        let mut old: Vec<Option<Row>> = held.into_iter().map(Some).collect();
        held = keep.iter().filter_map(|&k| old[k].take()).collect();
        held.extend(found.into_iter().map(|cut| Row { cut, idle: 0 }));
        let at = clock();
        lp = Arc::new(with_cuts(base, &held));
        run.solver.set_lp(Arc::clone(&lp));
        let basis = last.1.basis.compacted(base.m, &keep, base.m + held.len());
        let solved = match basis {
            Some(basis) => run.solve(&basis),
            None => None,
        };
        seconds[0] += clock() - at;
        rounds += 1;
        // Infeasible with the cuts, or out of time: the round before stands,
        // and the tree sees for itself.
        let Some(mut vertex) = solved else { break };
        if flat && vertex.value - history[0] > 1e-9 * vertex.value.abs().max(1.0) {
            flat = false;
        }
        if flat {
            let at = clock();
            vertex = run.face_moves(vertex, (most_seconds - at).min(60.0));
            seconds[3] += clock() - at;
        }
        counts.push(run.fractional(&vertex.x));
        let duals = &vertex.y[base.m..];
        let scale = 1e-9 * (1.0 + duals.iter().copied().fold(0.0, f64::max));
        for (row, &y) in held.iter_mut().zip(duals) {
            let slack = row.cut.rhs - row.cut.dot(&vertex.x);
            let idle = slack > 1e-6 * (1.0 + row.cut.rhs.abs()) && y <= scale;
            row.idle = if idle { row.idle + 1 } else { 0 };
        }
        let (bound, rigorous) =
            lp.exact_side_bound(&vertex.y, lower, upper, is_int, ROUNDOFF, RC_TOL);
        let value = vertex.value;
        last = (held.iter().map(|row| row.cut.clone()).collect(), vertex);
        let closed = {
            let mut state = search.lock();
            search.raise_root(&mut state, bound, rigorous);
            search.log(&mut state, ' ', false);
            search.report(&state);
            state.gap_closed(search)
        };
        if closed {
            break;
        }
        history.push(history[history.len() - 1].max(value));
        times.push(clock());
        let fewer = |counts: &[usize]| {
            let k = counts.len().saturating_sub(3);
            let least = |c: &[usize]| c.iter().min().map_or(f64::INFINITY, |&v| v as f64);
            least(&counts[k..]) < 0.95 * least(&counts[..k])
        };
        if flat && fewer(&counts) {
            continue; // progress the bound does not show
        }
        if stalled(&history, &times, problem.arrays.offset, incumbent.map(|held| held.0)) {
            break;
        }
    }
    let (lp, vertex, cuts) = tight_only(base, &last.0, last.1);
    let mut state = search.lock();
    state.counters.pivots += run.pivots;
    state.counters.lps += run.lps;
    drop(state);
    Rounds { lp, vertex, rounds, cuts, seconds }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pool_drops_repeats_and_long_cuts() {
        let mut pool = Pool::default();
        let cut = Cut { idx: vec![0, 1], coef: vec![1.0, 1.0], rhs: 1.0 };
        pool.add(&cut, 2);
        pool.add(&cut, 2);
        pool.add(&Cut { rhs: 2.0, ..cut.clone() }, 1);
        assert_eq!(pool.rows().unwrap().len(), 1);
    }

    #[test]
    fn rounds_end_when_the_bound_stands_still() {
        let times = [0.0, 0.1, 0.2, 0.3];
        assert!(!stalled(&[0.0, 1.0, 2.0], &times[..3], 0.0, None));
        assert!(!stalled(&[0.0, 1.0, 2.0, 3.0], &times, 0.0, None));
        assert!(stalled(&[3.0, 3.0, 3.0, 3.0], &times, 0.0, None));
        assert!(!stalled(&[3.0, 3.0, 3.0, 3.001], &times, 0.0, Some(3.01)));
    }
}
