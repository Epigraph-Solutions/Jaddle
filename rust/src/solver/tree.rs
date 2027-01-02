//! The tree: worker threads that share one queue. A worker takes a node,
//! plunges from it in `run_plunge` and files what is left, holding the lock
//! only to take and to file.
//!
//! A region is always in the queue, held by a worker (`State::active`) or
//! closed (`State::closed`), and moves between them under the lock, so the
//! global bound never skips one.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use super::conflicts::{self, ConflictPool, Snapshot, Within};
use super::cuts::{Vertex, max_nnz};
use super::heuristics;
use super::queue::{Node, Order};
use super::search::{RootBox, Search, State};
use super::separators::{Cut, MIN_EFFICACY};
use crate::simplex::boxes::{Bounds, compress, expand};
use crate::simplex::dual::SimplexSolver;
use crate::simplex::matrix::TreeLp;
use crate::simplex::node_cuts::CutPace;
use crate::simplex::plunge::{
    PlungeChild, PlungeConfig, PlungeFallback, PlungeOutput, PropEngine, run_plunge,
};
use crate::simplex::tree;

const INF: f64 = f64::INFINITY;
/// Reduced costs this small, relative to `1 + max|c|`, are round-off.
pub const ROUNDOFF: f64 = 1e-9;
/// The LP's own dual tolerance: a wrong-sign reduced cost at an infinite
/// bound up to it leaves a bound that is not rigorous but usable.
pub const RC_TOL: f64 = 1e-7;
/// Nodes in one call, and the seconds after which it returns with siblings
/// other threads may want.
const BATCH_NODES: usize = 24;
const BATCH_SECONDS: f64 = 0.05;
/// Nodes of one plunge, with and before an incumbent.
const PLUNGE_NODES: usize = 64;
const DIVE_NODES: usize = 10_000;
/// Every so many nodes the best estimate goes first, not the best bound.
const ESTIMATE_EVERY: usize = 2;
const STRONG_CANDIDATES: usize = 8;
const STRONG_LOOKAHEAD: usize = 4;
const RELIABLE: usize = 4;
/// Strong branching's pivots before a column needs fewer probes: a share of
/// the node LPs', and free ones.
const STRONG_SHARE: f64 = 1.0;
const STRONG_FREE: f64 = 100_000.0;
/// Between a linked caller's reports of the bound, which scan the open nodes.
const REPORT_EVERY: Duration = Duration::from_millis(250);
const CONFLICT_DECAY: f64 = 0.95;
/// Bases of queued nodes, in bytes.
const BASIS_BYTES: usize = 2_000_000_000;
/// Cold solves tried, each with other perturbations, before a node whose LP
/// fails is split without one.
const COLD_TRIES: u64 = 3;

/// What branching has learned, by column, with a cached immutable snapshot so
/// workers share `Arc<History>` across plunges without cloning `11 * n` f64s
/// on every plunge.
#[derive(Clone)]
pub struct History {
    pub pc_sum: [Vec<f64>; 2],
    pub pc_count: [Vec<f64>; 2],
    pub conflict: Vec<f64>,
    /// What the next conflict adds to its columns' scores; it grows.
    bump: f64,
    pub cutoffs: [Vec<f64>; 2],
    pub children: [Vec<f64>; 2],
    pub inference_sum: [Vec<f64>; 2],
    pub inference_count: [Vec<f64>; 2],
    dirty: usize,
    cached: Option<Arc<History>>,
}

impl History {
    pub fn new(n: usize) -> Self {
        let pair = || [vec![0.0; n], vec![0.0; n]];
        History {
            pc_sum: pair(),
            pc_count: pair(),
            conflict: vec![0.0; n],
            bump: 1.0,
            cutoffs: pair(),
            children: pair(),
            inference_sum: pair(),
            inference_count: pair(),
            dirty: 0,
            cached: None,
        }
    }

    /// Cheap O(1) `Arc` snapshot of the history, rebuilt only after enough
    /// updates have accumulated (proportional to column count).
    pub fn snapshot(&mut self) -> Arc<History> {
        let refresh = (self.conflict.len() / 2048).clamp(1, 64);
        if self.cached.is_none() || self.dirty >= refresh {
            let snap = Arc::new(History {
                pc_sum: self.pc_sum.clone(),
                pc_count: self.pc_count.clone(),
                conflict: self.conflict.clone(),
                bump: self.bump,
                cutoffs: self.cutoffs.clone(),
                children: self.children.clone(),
                inference_sum: self.inference_sum.clone(),
                inference_count: self.inference_count.clone(),
                dirty: 0,
                cached: None,
            });
            self.cached = Some(Arc::clone(&snap));
            self.dirty = 0;
            snap
        } else {
            Arc::clone(self.cached.as_ref().unwrap())
        }
    }

    pub fn invalidate(&mut self) {
        self.cached = None;
    }

    /// The columns a closed box had moved from the root's gain a score.
    fn bump(&mut self, root: &RootBox, lower: &[f64], upper: &[f64]) {
        for j in 0..lower.len() {
            if lower[j] > root.lower[j] || upper[j] < root.upper[j] {
                self.conflict[j] += self.bump;
            }
        }
        self.bump /= CONFLICT_DECAY;
        if self.bump > 1e100 {
            self.conflict.iter_mut().for_each(|v| *v /= self.bump);
            self.bump = 1.0;
        }
        self.dirty += 1;
    }

    fn learn(&mut self, out: &PlungeOutput) {
        let any = !out.pc_obs.is_empty() || !out.branch_stats.is_empty();
        for &(side, var, gain) in &out.pc_obs {
            self.pc_sum[side as usize][var] += gain;
            self.pc_count[side as usize][var] += 1.0;
        }
        for &(var, inferred_down, inferred_up, cut_down, cut_up) in &out.branch_stats {
            for (side, inferred, cut) in [(0, inferred_down, cut_down), (1, inferred_up, cut_up)] {
                self.children[side][var] += 1.0;
                self.cutoffs[side][var] += cut as f64;
                if inferred > 0 {
                    self.inference_sum[side][var] += inferred as f64;
                    self.inference_count[side][var] += 1.0;
                }
            }
        }
        if any {
            self.dirty += 1;
        }
    }
}

fn wide(bounds: &Bounds) -> Vec<f64> {
    match bounds {
        Bounds::Narrow(v) => v.iter().map(|&x| x as f64).collect(),
        Bounds::Wide(v) => v.clone(),
    }
}

/// A node of the box `[lower, upper]`, which lies in `root`.
fn node_of(root: &RootBox, child: PlungeChild, epoch: usize) -> Node {
    let (columns, lower, upper) = compress(&root.lower, &root.upper, &child.lower, &child.upper);
    Node {
        columns,
        lower,
        upper,
        bound: child.bound.max(child.proven),
        proven: child.proven,
        estimate: child.estimate,
        depth: child.depth,
        branch: child.branch,
        basis: child.basis,
        epoch,
        failures: 0,
    }
}

/// A node a worker goes on with: the nodes its plunge may still take, and
/// whether the worker's solver holds its LP.
struct Held {
    node: Node,
    left: usize,
    hot: bool,
}

enum Next {
    Node(Held),
    /// The others hold all there are.
    Idle,
    End,
}

struct Worker<'a> {
    search: &'a Search<'a>,
    index: usize,
    solver: SimplexSolver,
    prop: PropEngine,
    conflict_prop: PropEngine,
    /// For no-goods, over the shared rows.
    nogood_prop: PropEngine,
    pace: CutPace,
    lp: Arc<TreeLp>,
}

/// Runs the tree on the search's queue until it is empty, closed or stopped.
pub fn run(search: &Search<'_>) {
    std::thread::scope(|scope| {
        for index in 0..search.options.threads {
            scope.spawn(move || {
                let worker = std::panic::AssertUnwindSafe(|| Worker::new(search, index).run());
                if std::panic::catch_unwind(worker).is_err() {
                    search.crashed.store(true, Ordering::Relaxed);
                    search.halt.store(true, Ordering::Relaxed);
                }
            });
        }
        // This thread watches the clock and the gap, and writes the log.
        let mut reported = Instant::now();
        loop {
            search.service();
            let state = search.lock();
            if state.done || search.halt.load(Ordering::Relaxed) {
                break;
            }
            if search.stop.load(Ordering::Relaxed) {
                search.halt.store(true, Ordering::Relaxed); // the caller's
                break;
            }
            let (mut state, _) = search.wake.wait_timeout(state, Duration::from_millis(5)).unwrap();
            if search.out_of_time() {
                state.status = "time_limit";
                search.halt.store(true, Ordering::Relaxed);
            } else if state.gap_closed(search) {
                state.done = true;
                search.halt.store(true, Ordering::Relaxed);
            } else if search.should_restart(&state) {
                state.status = "restart";
                state.done = true;
                search.halt.store(true, Ordering::Relaxed);
            }
            search.log(&mut state, ' ', false);
            if reported.elapsed() >= REPORT_EVERY {
                search.report(&state);
                reported = Instant::now();
            }
        }
        search.wake.notify_all();
    });
}

impl<'a> Worker<'a> {
    fn new(search: &'a Search<'a>, index: usize) -> Self {
        let lp = search.lock().lp.clone();
        let mut solver = SimplexSolver::new(Arc::clone(&lp));
        solver.stop = Some(Arc::clone(&search.halt));
        Worker {
            search,
            index,
            solver,
            prop: PropEngine::new(lp.m),
            conflict_prop: PropEngine::new(0),
            nogood_prop: PropEngine::new(lp.m),
            pace: CutPace::default(),
            lp,
        }
    }

    fn run(&mut self) {
        let mut held = None;
        loop {
            if self.resting() {
                if let Some(Held { node, .. }) = held.take() {
                    let mut state = self.search.lock();
                    state.active[self.index] = None;
                    state.queue.push(node);
                }
            } else if held.is_none() {
                self.heuristic();
            }
            let next = held.take().map_or_else(|| self.take(), Next::Node);
            held = match next {
                Next::Node(job) => self.plunge(job),
                Next::Idle => None,
                Next::End => return,
            };
        }
    }

    /// Whether this worker is to take no nodes for now.
    fn resting(&self) -> bool {
        self.search.parked() || self.index >= self.search.threads()
    }

    /// Runs a heuristic if it is time for one. This worker holds no node.
    fn heuristic(&mut self) {
        let search = self.search;
        if !search.options.heuristics || search.halt.load(Ordering::Relaxed) {
            return;
        }
        let (root_seconds, with_point) = {
            let state = search.lock();
            if state.done {
                return;
            }
            (state.counters.root_seconds, state.incumbent.is_some())
        };
        if let Some(turn) = heuristics::turn(search, root_seconds, with_point) {
            heuristics::run(search, turn, &mut self.solver, &mut self.prop, &self.lp);
        }
    }

    /// The next node, counted as this worker's.
    fn take(&self) -> Next {
        let search = self.search;
        let mut state = search.lock();
        loop {
            if state.done || search.halt.load(Ordering::Relaxed) {
                return Next::End;
            }
            if state.nodes >= search.options.max_nodes {
                state.status = "node_limit";
                search.halt.store(true, Ordering::Relaxed);
                search.wake.notify_all();
                return Next::End;
            }
            state.takes += 1;
            let order = if state.diving() {
                Order::Newest
            } else if state.takes % ESTIMATE_EVERY == 0 {
                Order::Estimate
            } else {
                Order::Bound
            };
            let node = if self.resting() { None } else { state.queue.take(order) };
            if let Some(node) = node {
                if node.bound >= state.cutoff {
                    state.close(node.bound, node.proven);
                    continue;
                }
                state.active[self.index] = Some((node.bound, node.proven));
                let left = if state.diving() { DIVE_NODES } else { PLUNGE_NODES };
                return Next::Node(Held { node, left, hot: false });
            }
            if state.queue.len() == 0 && state.active.iter().all(Option::is_none) {
                state.done = true;
                search.halt.store(true, Ordering::Relaxed); // heuristics still at work
                search.wake.notify_all();
                return Next::End;
            }
            let waited;
            (state, waited) = search.wake.wait_timeout(state, Duration::from_millis(2)).unwrap();
            if waited.timed_out() {
                return Next::Idle;
            }
        }
    }

    /// One `run_plunge` from `job`, its results filed. Returns the node to go
    /// on with, still this worker's.
    fn plunge(&mut self, job: Held) -> Option<Held> {
        let search = self.search;
        let problem = search.problem;
        let options = &search.options;
        let Held { mut node, left, hot } = job;
        let hunting;
        let (root, whole, cutoff, cutoff_bound, steps, node_pivots, strong_pivots, lps, root_basis, best, budget);
        {
            let mut state = search.lock();
            if search.halt.load(Ordering::Relaxed) {
                state.active[self.index] = None;
                state.queue.push(node);
                return None;
            }
            root = Arc::clone(&state.root);
            whole = !state.root_cut_off;
            (cutoff, cutoff_bound) = (state.cutoff, state.cutoff_bound);
            hunting = state.diving();
            let mut most = (left + 1).min(BATCH_NODES);
            // Its siblings reach the queue only when the call returns.
            let threads = search.threads();
            if threads > 1 && state.queue.len() < threads {
                most = most.min(2);
            }
            steps = most.min(options.max_nodes.saturating_sub(state.nodes).max(1));
            let c = &state.counters;
            budget = conflicts::budget(
                c.lp_seconds + c.strong_seconds, state.nodes, c.conflict_pruned, c.conflict_seconds,
            );
            (node_pivots, strong_pivots, lps) = (c.pivots, c.strong_pivots, c.lps);
            root_basis = state.root_basis.clone();
            best = if options.cuts { state.incumbent.as_ref().map(|b| b.1.clone()) } else { None };
        }
        let history = search.history.lock().unwrap().snapshot();
        let strong_iters = match lps {
            0 => 100,
            _ => (2 * node_pivots / lps).clamp(10, 100),
        };
        let (mut lower, mut upper) = (root.lower.clone(), root.upper.clone());
        let columns: Vec<usize> = node.columns.iter().map(|&j| j as usize).collect();
        let is_int = &problem.arrays.integer;
        expand(
            &columns, &wide(&node.lower), &wide(&node.upper), is_int, options.feas_tol,
            &mut lower, &mut upper,
        );
        let hot = hot && self.solver.has_basis;
        // A node without a basis starts from the root's.
        let basis = if hot { None } else { node.basis.take().or(root_basis) };
        let several = search.threads() > 1;
        // Cuts for single nodes (even before an incumbent is found).
        let cuts = options.cuts;
        let pool = if cuts { search.pool.lock().unwrap().rows() } else { None };
        let learning = budget > 0.0;
        let rows = if learning { search.conflicts.lock().unwrap().snapshot() } else { None };
        let (pool_nnz, gmi_nnz) = max_nnz(problem.n());
        let mut out = run_plunge(
            &mut self.solver,
            &mut self.prop,
            &mut self.conflict_prop,
            &mut self.pace,
            &lower,
            &upper,
            node.bound,
            node.proven,
            node.depth,
            node.branch,
            basis,
            hot,
            &PlungeConfig {
                is_int,
                root_lower: &root.lower,
                root_upper: &root.upper,
                pc_sum_down: &history.pc_sum[0],
                pc_sum_up: &history.pc_sum[1],
                pc_cnt_down: &history.pc_count[0],
                pc_cnt_up: &history.pc_count[1],
                conflict_score: &history.conflict,
                branch_cutoffs_down: &history.cutoffs[0],
                branch_cutoffs_up: &history.cutoffs[1],
                branch_children_down: &history.children[0],
                branch_children_up: &history.children[1],
                inference_sum_down: &history.inference_sum[0],
                inference_sum_up: &history.inference_sum[1],
                inference_cnt_down: &history.inference_count[0],
                inference_cnt_up: &history.inference_count[1],
                cutoff,
                cutoff_bound,
                objective_step: problem.step,
                int_tol: options.int_tol,
                roundoff: ROUNDOFF,
                rc_tol: RC_TOL,
                prop_tol: options.feas_tol,
                base_ineq: problem.n_ineq,
                max_steps: steps,
                strong_candidates: STRONG_CANDIDATES,
                strong_iters,
                reliable: RELIABLE,
                strong_lookahead: STRONG_LOOKAHEAD,
                strong_cutoff: true,
                plunge_child_mode: 2,
                do_propagate: true,
                do_conflicts: learning,
                want_cuts: false,
                gmi_max_nnz: gmi_nnz,
                gmi_max_cuts: 32,
                gmi_min_eff: MIN_EFFICACY,
                node_seconds: search.seconds_left(),
                total_seconds: search.seconds_left(),
                conflicts: rows.as_ref().map(|shown| &shown.rows),
                conflict_cutoff: search.proof_cutoff(cutoff),
                conflict_budget: budget.max(0.0),
                node_pivots: node_pivots as f64,
                strong_pivots: strong_pivots as f64,
                strong_share: STRONG_SHARE,
                strong_free: STRONG_FREE,
                hunting,
                node_cuts: cuts,
                cut_pool: pool.as_deref(),
                incumbent: best.as_deref(),
                live: Some(&search.live),
                batch_seconds: if several { BATCH_SECONDS } else { INF },
            },
        );
        search.history.lock().unwrap().learn(&out);
        if !out.gmi_cuts.is_empty() {
            let mut pool = search.pool.lock().unwrap();
            let mut shared = Vec::new();
            for (idx, coef, rhs, eff) in out.gmi_cuts.drain(..).flat_map(|(_, cuts)| cuts) {
                let cut = Cut { idx, coef, rhs };
                let keeps = best.as_ref().is_none_or(|b| {
                    cut.dot(b) <= rhs + 1e-6 * (1.0 + rhs.abs())
                });
                if keeps {
                    pool.add_scored(&cut, pool_nnz, eff, false);
                    if whole {
                        shared.push(cut);
                    }
                }
            }
            drop(pool);
            search.share(shared);
        }
        let learnt = self.learn(&root, rows.as_deref(), &mut out);
        out.conflict_seconds += learnt;
        self.file(&root, node, left, out)
    }

    /// Adds what the regions `out` closed teach to the pool. Returns its
    /// seconds.
    fn learn(&mut self, root: &RootBox, rows: Option<&Snapshot>, out: &mut PlungeOutput) -> f64 {
        let started = Instant::now();
        let search = self.search;
        let (cutoff, _) = search.live.get();
        let cutoff = search.proof_cutoff(cutoff);
        fn inside<'a>(root: &'a RootBox, lower: &'a [f64], upper: &'a [f64]) -> Within<'a> {
            Within { lower, upper, root_lower: &root.lower, root_upper: &root.upper }
        }
        let max_nnz = ConflictPool::max_nnz(root.lower.len());
        let mut new = Vec::new();
        let (is_int, tol) = (&search.problem.arrays.integer, search.options.feas_tol);
        for (lower, upper, constant, r) in out.farkas_proofs.drain(..) {
            if let Some(mut row) =
                conflicts::proof(constant, &r, &inside(root, &lower, &upper), None, max_nnz)
            {
                conflicts::strengthen_farkas(&mut row, is_int, &root.lower, &root.upper);
                new.push(row);
            }
        }
        for (lower, upper, constant, r) in out.obj_proofs.drain(..) {
            new.extend(conflicts::proof(constant, &r, &inside(root, &lower, &upper), Some(cutoff), max_nnz));
        }
        for pc in out.prop_conflicts.drain(..) {
            let at = inside(root, &pc.lower, &pc.upper);
            new.extend(conflicts::analyze_prop_conflict(
                &mut self.nogood_prop, &self.lp, is_int, &pc, &at, tol, max_nnz,
            ));
        }
        for (lower, upper) in out.prop_nogoods.drain(..) {
            new.extend(conflicts::nogood(&mut self.nogood_prop, &self.lp, is_int, &inside(root, &lower, &upper), tol));
        }
        if !new.is_empty() || !out.conflict_acted.is_empty() {
            let mut pool = search.conflicts.lock().unwrap();
            if let Some(shown) = rows {
                let acted = out.conflict_acted.iter().map(|&i| shown.ids[i]);
                pool.mark_used(acted.filter(|&id| id != u64::MAX));
            }
            new.into_iter().for_each(|row| pool.add(row));
        }
        if !out.conflict_boxes.is_empty() {
            let mut history = search.history.lock().unwrap();
            for (lower, upper) in out.conflict_boxes.drain(..) {
                history.bump(root, &lower, &upper);
            }
        }
        started.elapsed().as_secs_f64()
    }

    /// Files what `out` left of `node`, which stays this worker's until then.
    fn file(&mut self, root: &RootBox, node: Node, left: usize, mut out: PlungeOutput) -> Option<Held> {
        let search = self.search;
        let epoch = node.epoch;
        // Worked out before the lock is taken: an integral point, the
        // siblings' changes against the root box, and a failed LP.
        let mut children: Vec<Node> = Vec::new();
        let mut closed = std::mem::take(&mut out.closed_leaves);
        let siblings = out.siblings.len();
        children.extend(out.siblings.drain(..).map(|child| node_of(root, child, epoch)));
        let mut unresolved = None;
        if let (Some((x, bound, rigorous, proven)), Some(leaf)) =
            (out.incumbent.take(), out.incumbent_node.take())
        {
            let bound = bound.max(node.bound);
            match self.integral_leaf(x, bound, leaf) {
                Leaf::Closed => closed.push((bound, rigorous, proven.max(node.proven))),
                Leaf::Settled(bound, settled) => {
                    closed.push((bound, settled >= bound, settled.max(proven).max(node.proven)))
                }
                Leaf::Split(parts) => {
                    children.extend(parts.into_iter().map(|child| node_of(root, child, epoch)))
                }
                Leaf::Unresolved => unresolved = Some(bound),
            }
        }
        if let Some(fallback) = out.fallback.take() {
            self.rescue(root, fallback, &node, &mut children, &mut closed, &mut unresolved);
        }
        let next = out.continuation.take().map(|(child, hot)| (node_of(root, child, epoch), hot));

        let mut state = search.lock();
        state.nodes += out.nodes;
        let c = &mut state.counters;
        c.lps += out.lps;
        c.pivots += out.pivots;
        c.lp_seconds += out.lp_seconds;
        c.strong_lps += out.strong_lps;
        c.strong_pivots += out.strong_pivots;
        c.strong_seconds += out.strong_seconds;
        c.conflict_pruned += out.conflict_pruned;
        c.conflict_seconds += out.conflict_seconds;
        c.node_cut_rounds += out.node_cut_rounds;
        c.node_cuts += out.node_cuts;
        c.infeasible += out.infeasible;
        c.leaves += out.leaves;
        for (bound, rigorous, proven) in closed {
            state.close(bound, if rigorous { proven.max(bound) } else { proven });
        }
        if let Some(bound) = unresolved {
            state.unresolved += 1;
            state.close(bound, bound);
            state.unresolved_bound = state.unresolved_bound.min(bound);
        }
        for child in children {
            state.file(child);
        }
        state.queue.trim(BASIS_BYTES);
        let mut held = None;
        if let Some((child, hot)) = next {
            let left = left.saturating_sub(siblings);
            if child.bound >= state.cutoff {
                state.close(child.bound, child.proven);
            } else if left > 0 || siblings == 0 {
                held = Some(Held { node: child, left, hot });
            } else {
                state.queue.push(child);
            }
        }
        state.active[self.index] = held.as_ref().map(|h| (h.node.bound, h.node.proven));
        drop(state);
        if siblings > 0 || held.is_none() {
            search.wake.notify_all();
        }
        held
    }

    /// Settles a node whose LP point `x` is integral to the tolerance. The
    /// point rounded may cost more than the LP's, or miss a row: behind a
    /// large capacity the last 1e-6 of a binary carries flow. Better points
    /// may then be left in the box, and it is split on the integer furthest
    /// from its rounding.
    fn integral_leaf(&mut self, x: Vec<f64>, bound: f64, leaf: PlungeChild) -> Leaf {
        let search = self.search;
        let value = search.offer(&x, 'T');
        let cutoff = search.lock().cutoff;
        let target = match value {
            Some(value) => {
                let offset = search.problem.arrays.offset;
                cutoff.min(value - 1e-6 * (1.0 + (value + offset).abs()))
            }
            None => cutoff,
        };
        let is_int = &search.problem.arrays.integer;
        let free: Vec<usize> =
            (0..x.len()).filter(|&j| is_int[j] && leaf.lower[j] < leaf.upper[j]).collect();
        if bound >= target {
            return Leaf::Closed;
        }
        let off = |j: usize| (x[j] - x[j].round()).abs();
        let Some(&first) = free.first() else {
            // Every integer is fixed: its LP's point, off the rows by more
            // than the tolerance or worse than its bound, is all there is. It
            // closes on the bound of an LP of its own.
            return match self.settle(&leaf) {
                Some((settled, _)) if short(settled.max(bound), target) => Leaf::Unresolved,
                Some((settled, proven)) => Leaf::Settled(settled.max(bound), proven),
                None if search.halt.load(Ordering::Relaxed) => Leaf::Split(vec![leaf]),
                None => Leaf::Unresolved,
            };
        };
        let mut var = free.iter().copied().fold(first, |a, b| if off(b) > off(a) { b } else { a });
        if off(var) <= 1e-12 {
            let weight = |j: usize| search.problem.lp.c[j].abs();
            var = free.iter().copied().fold(first, |a, b| if weight(b) > weight(a) { b } else { a });
        }
        let at = x[var].round();
        Leaf::Split(split(&leaf, var, if at < leaf.upper[var] { at } else { at - 1.0 }))
    }

    /// Whether every integer of the box is fixed.
    fn whole(&self, leaf: &PlungeChild) -> bool {
        let is_int = &self.search.problem.arrays.integer;
        (0..is_int.len()).all(|j| !is_int[j] || leaf.lower[j] >= leaf.upper[j])
    }

    /// The end of a box with every integer fixed, its continuous columns given
    /// the model's own bounds again: fixing at the cutoff can leave them a
    /// range too thin for an LP. Offers the best point, and returns its bound
    /// and the rigorous one, or `None` if that LP fails as well.
    fn settle(&self, leaf: &PlungeChild) -> Option<(f64, f64)> {
        let search = self.search;
        let a = &search.problem.arrays;
        let lp = &search.problem.lp;
        let (mut lower, mut upper) = (a.lower.clone(), a.upper.clone());
        for j in (0..lower.len()).filter(|&j| a.integer[j]) {
            (lower[j], upper[j]) = (leaf.lower[j], leaf.upper[j]);
        }
        for seed in 0..COLD_TRIES {
            let mut solver = SimplexSolver::new(Arc::clone(lp));
            solver.stop = Some(Arc::clone(&search.halt));
            solver.reseed(seed + 1);
            let solved = tree::solve_cold(
                &mut solver, &lower, &upper, &a.integer, 1_000_000, search.seconds_left(),
            );
            if solved.status == "infeasible" {
                let floor = search.lock().cutoff_bound;
                return Some((floor, floor));
            }
            if let Some(vertex) = Vertex::of(solved) {
                let (mut bound, mut rigorous) =
                    lp.exact_side_bound(&vertex.y, &lower, &upper, &a.integer, ROUNDOFF, RC_TOL);
                if let Some(tight) = lp.box_side_bound(&vertex.y, &lower, &upper, ROUNDOFF) {
                    if tight > bound {
                        (bound, rigorous) = (tight, true);
                    }
                }
                // A point off the rows by more than the tolerance settles
                // nothing, unless the box is past the cutoff.
                if search.offer(&vertex.x, 'T').is_some() || bound >= search.lock().cutoff {
                    return Some((bound, if rigorous { bound } else { -INF }));
                }
            }
        }
        None
    }

    /// A node whose LP did not finish. Out of time it goes back as it was.
    /// After a numerical failure it is solved from cold, with other
    /// perturbations each time, and goes back with that basis; if nothing
    /// helps it is split on its box alone.
    fn rescue(
        &mut self,
        root: &RootBox,
        fallback: PlungeFallback,
        node: &Node,
        children: &mut Vec<Node>,
        closed: &mut Vec<(f64, bool, f64)>,
        unresolved: &mut Option<f64>,
    ) {
        let search = self.search;
        let mut child = PlungeChild {
            bound: fallback.bound.max(node.bound),
            proven: fallback.proven.max(node.proven),
            estimate: fallback.bound.max(node.bound),
            lower: fallback.lower,
            upper: fallback.upper,
            depth: fallback.depth,
            branch: fallback.branch,
            basis: fallback.basis,
        };
        if fallback.is_timeout || search.halt.load(Ordering::Relaxed) {
            children.push(node_of(root, child, node.epoch));
            return;
        }
        if self.whole(&child) {
            match self.settle(&child) {
                Some((bound, proven)) => {
                    let bound = bound.max(child.bound);
                    closed.push((bound, proven >= bound, proven.max(child.proven)));
                }
                None if search.halt.load(Ordering::Relaxed) => {
                    children.push(node_of(root, child, node.epoch));
                }
                None => *unresolved = Some(child.bound),
            }
            return;
        }
        search.lock().counters.failures += 1;
        let is_int = &search.problem.arrays.integer;
        // Its cold basis failed too when warm: no more of those.
        let again = node.failures > 0 && child.depth == node.depth;
        for seed in 0..if again { 0 } else { COLD_TRIES } {
            let mut solver = SimplexSolver::new(Arc::clone(&self.lp));
            solver.stop = Some(Arc::clone(&search.halt));
            solver.reseed(seed + 1);
            let solved = tree::solve_cold(
                &mut solver, &child.lower, &child.upper, is_int, 1_000_000, search.seconds_left(),
            );
            match solved.status {
                "optimal" => {
                    child.basis = solved.basis;
                    let mut back = node_of(root, child, node.epoch);
                    back.failures = 1;
                    children.push(back);
                    return;
                }
                "infeasible" => {
                    let floor = child.bound.max(search.lock().cutoff_bound);
                    closed.push((floor, true, child.proven.max(floor)));
                    return;
                }
                "time_limit" => {
                    children.push(node_of(root, child, node.epoch));
                    return;
                }
                _ => {}
            }
        }
        child.basis = None;
        // The integer with the most values left, split in the middle.
        let width = |j: usize| child.upper[j] - child.lower[j];
        let widest = (0..is_int.len())
            .filter(|&j| is_int[j] && width(j) > 0.0)
            .max_by(|&a, &b| width(a).total_cmp(&width(b)));
        match widest {
            Some(var) => {
                let (lo, up) = (child.lower[var], child.upper[var]);
                let at = match (lo.is_finite(), up.is_finite()) {
                    (true, true) => ((lo + up) / 2.0).floor(),
                    (true, false) => lo + lo.abs() + 1.0,
                    (false, true) => up - up.abs() - 2.0,
                    (false, false) => 0.0,
                };
                children.extend(split(&child, var, at).into_iter().map(|c| node_of(root, c, node.epoch)));
            }
            None => *unresolved = Some(child.bound),
        }
    }
}

/// Whether `bound` falls short of `target` by more than round-off.
pub fn short(bound: f64, target: f64) -> bool {
    target.is_finite() && bound < target - 1e-6 * (1.0 + target.abs())
}

enum Leaf {
    Closed,
    /// Closed on this bound, and this rigorous one.
    Settled(f64, f64),
    Split(Vec<PlungeChild>),
    /// Every integer is fixed, and there is no point that holds.
    Unresolved,
}

/// `node` with `x[var] <= at` and with `x[var] >= at + 1`. Nothing is learnt
/// from either about `var`'s pseudocosts.
fn split(node: &PlungeChild, var: usize, at: f64) -> Vec<PlungeChild> {
    [true, false]
        .into_iter()
        .map(|down| {
            let (mut lower, mut upper) = (node.lower.clone(), node.upper.clone());
            if down {
                upper[var] = at;
            } else {
                lower[var] = at + 1.0;
            }
            PlungeChild {
                lower,
                upper,
                bound: node.bound,
                proven: node.proven,
                estimate: node.estimate,
                depth: node.depth + 1,
                branch: Some((var, down, 0.0, f64::NAN)),
                basis: node.basis.clone(),
            }
        })
        .filter(|child| child.lower[var] <= child.upper[var])
        .collect()
}

impl State {
    /// A new node to the queue, or closed when its bound is at the cutoff.
    pub fn file(&mut self, node: Node) {
        if node.bound >= self.cutoff {
            self.close(node.bound, node.proven);
        } else {
            self.queue.push(node);
        }
    }
}
