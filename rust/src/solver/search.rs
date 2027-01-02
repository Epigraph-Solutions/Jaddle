//! The search's entry (`solve`), its shared state, and the root.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::conflicts::ConflictPool;
use super::link::Link;
use super::heuristics::{self, Columns, JumpModel, Ledger, one_opt};
use super::cuts::{self, Pool, Vertex};
use super::model::{Problem, cleaned, is_feasible, objective};
use super::queue::{Node, Queue};
use super::separators::{Cut, ProbingInfo};
use super::tree::{self, History, RC_TOL, ROUNDOFF};
use crate::bound::MAX_FIXED_BOUND;
use crate::presolve::{ALL_RULES, Arrays, Presolved, presolve_model};
use crate::probe::{Lists, probe_binaries};
use crate::simplex::dual::{CompactBasis, FailReason, SimplexSolver};
use crate::simplex::matrix::TreeLp;
use crate::simplex::plunge::{LiveCutoff, PropEngine, RowsView};
use crate::simplex::tree::{solve_cold, solve_node, strong_branch_with_prop};

const INF: f64 = f64::INFINITY;
/// A bound this close below the cutoff, relative, closes the gap.
const GAP_ROUNDOFF: f64 = 1e-9;
/// Presolve's entries read: per nonzero, and at least; and its seconds.
const PRESOLVE_WORK: u64 = 400;
const PRESOLVE_MIN_WORK: u64 = 20_000_000;
const PRESOLVE_SECONDS: f64 = 20.0;
/// Nodes the tree looks depth first for a point when a jump has found one.
const JUMP_DIVE_NODES: usize = 2000;
/// Seconds for an LP over the continuous columns of a rounded point.
const COMPLETE_SECONDS: f64 = 5.0;
/// Fast root probing budget to harvest conflicts and variable bounds for cuts.
const ROOT_PROBE_WORK: u64 = 15_000_000;
const ROOT_PROBE_SECONDS: f64 = 0.25;
/// Root strong branching pass: candidates, lookahead, pivots, and time cap.
const ROOT_STRONG_CANDIDATES: usize = 32;
const ROOT_STRONG_LOOKAHEAD: usize = 8;
const ROOT_STRONG_ITERS: usize = 150;
const ROOT_STRONG_SECONDS: f64 = 1.5;
/// Tree restarts: at most this many re-presolves after global fixings accrue.
const MAX_RESTARTS: usize = 2;
const RESTART_MIN_NODES: usize = 64;
const RESTART_MAX_NODES: usize = 2048;
const RESTART_MIN_FIX_SHARE: f64 = 0.10;
const RESTART_MIN_FIXES: usize = 5;

#[derive(Clone)]
pub struct Options {
    pub threads: usize,
    /// Infinity for no limit.
    pub seconds: f64,
    pub max_nodes: usize,
    pub rel_gap: f64,
    pub abs_gap: f64,
    pub int_tol: f64,
    pub feas_tol: f64,
    /// The rules of presolve (`presolve_model`), 0 for none.
    pub presolve: u32,
    /// Cuts, at the root and at single nodes.
    pub cuts: bool,
    /// Jumps, dives and sub-MIPs.
    pub heuristics: bool,
    /// Only points that cost less than this are looked for.
    pub cutoff: Option<f64>,
    pub verbose: bool,
    /// A point to start from, in the given columns.
    pub start: Option<Vec<f64>>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            threads: 1,
            seconds: INF,
            max_nodes: usize::MAX,
            rel_gap: 1e-4,
            abs_gap: 1e-6,
            int_tol: 1e-5,
            feas_tol: 1e-6,
            presolve: ALL_RULES,
            cuts: true,
            heuristics: true,
            cutoff: None,
            verbose: false,
            start: None,
        }
    }
}

/// What the search tells its caller while it runs.
pub enum Event {
    Line(String),
    /// Cuts that hold for every point of the model. Only with a `Link`, as are
    /// these two.
    Cuts(Vec<Cut>),
    /// The bound proved so far.
    Progress { bound: f64, nodes: usize, open: usize, leaves: usize },
    /// A better point, in the given columns.
    Incumbent { x: Vec<f64>, objective: f64, bound: f64, nodes: usize, seconds: f64, source: char },
}

#[derive(Clone, Default)]
pub struct Counters {
    pub lps: usize,
    pub pivots: usize,
    pub lp_seconds: f64,
    pub strong_lps: usize,
    pub strong_pivots: usize,
    pub infeasible: usize,
    pub leaves: usize,
    /// Node LPs that failed numerically.
    pub failures: usize,
    /// The root's cut rounds and the cuts they left in the LP; rounds at
    /// single nodes, and their cuts.
    pub cut_rounds: usize,
    pub root_cuts: usize,
    pub node_cut_rounds: usize,
    pub node_cuts: usize,
    pub root_seconds: f64,
    pub strong_seconds: f64,
    /// Nodes the conflict rows closed, their seconds, and the rows held.
    pub conflict_pruned: usize,
    pub conflict_seconds: f64,
    pub conflicts: usize,
    /// Heuristics run in the tree, those that found a better point, and their
    /// seconds.
    pub heuristics: usize,
    pub heuristic_wins: usize,
    pub heuristic_seconds: f64,
}

pub struct Outcome {
    /// `"optimal"`, `"infeasible"`, `"cutoff"` (nothing is below
    /// `Options::cutoff`, or the model is infeasible), `"unbounded_or_infeasible"`,
    /// `"time_limit"`, `"node_limit"`, `"interrupted"` or `"unresolved"`: the
    /// tree ended, but for nodes whose LPs failed.
    pub status: &'static str,
    pub x: Option<Vec<f64>>,
    pub objective: f64,
    /// The bound proved, and the one the search pruned on: the same unless a
    /// bound rests on reduced costs dropped within the LP's tolerance.
    pub bound: f64,
    pub search_bound: f64,
    pub nodes: usize,
    pub open_nodes: usize,
    pub unresolved: usize,
    pub root_bound: f64,
    pub counters: Counters,
    /// Points that held on the presolved model and not on the given one.
    pub refused: usize,
    pub start_accepted: bool,
    /// Rows, columns and entries of the presolved model, and its seconds.
    pub presolved: (usize, usize, usize, f64),
    /// Presolve's end: `"reduced"`, `"infeasible"`, `"empty"`, `"failed"` (the
    /// model was solved as given after all) or `"none"`.
    pub presolve: &'static str,
    pub seconds: f64,
}

pub struct RootBox {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

pub struct State {
    pub queue: Queue,
    /// The bound and the rigorous bound of each worker's node.
    pub active: Vec<Option<(f64, f64)>>,
    /// The lowest bound, and rigorous bound, a region was closed at.
    pub closed: f64,
    pub closed_proven: f64,
    /// The value (without the offset) and point of the incumbent.
    pub incumbent: Option<(f64, Vec<f64>)>,
    /// Every point so far came from a jump.
    only_jumps: bool,
    /// The incumbent in the given columns.
    pub lifted: Option<Vec<f64>>,
    /// Regions whose bound reaches this hold nothing worth finding, and the
    /// bound of one shown to hold nothing below it.
    pub cutoff: f64,
    pub cutoff_bound: f64,
    /// A cutoff from elsewhere than this search's points.
    initial_cutoff: f64,
    pub root: Arc<RootBox>,
    /// The cutoff has tightened the root's box: what is derived from it holds
    /// only for better points.
    pub root_cut_off: bool,
    pub root_basis: Option<CompactBasis>,
    /// The root LP's point.
    pub root_x: Option<Vec<f64>>,
    /// Duals of a root LP, for reduced-cost fixing.
    root_duals: Option<(Arc<TreeLp>, Vec<f64>)>,
    pub lp: Arc<TreeLp>,
    pub nodes: usize,
    pub takes: usize,
    pub counters: Counters,
    pub unresolved: usize,
    pub unresolved_bound: f64,
    pub refused: usize,
    pub root_bound: f64,
    pub status: &'static str,
    pub done: bool,
    /// Number of free integers at the start of B&B (for restart trigger).
    pub root_free_ints: usize,
    logged: Option<Instant>,
}

pub struct Search<'a> {
    pub problem: &'a Problem,
    given: &'a Given,
    pub options: &'a Options,
    allow_restart: bool,
    /// The caller's: an interrupt.
    pub stop: Arc<AtomicBool>,
    /// The tree's own: it has ended, or is out of time.
    pub halt: Arc<AtomicBool>,
    pub crashed: AtomicBool,
    started: Instant,
    events: Option<&'a Sender<Event>>,
    link: Option<&'a Link>,
    pub live: LiveCutoff,
    pub history: Mutex<History>,
    /// Cuts for the nodes' own rounds.
    pub pool: Mutex<Pool>,
    pub conflicts: Mutex<ConflictPool>,
    pub ledger: Mutex<Ledger>,
    pub jump_model: OnceLock<JumpModel>,
    columns: OnceLock<Columns>,
    locks: OnceLock<Vec<(usize, usize)>>,
    state: Mutex<State>,
    pub wake: Condvar,
}

/// The model as given, and the way back to it.
pub struct Given {
    arrays: Arrays,
    presolved: Option<Presolved>,
    lp: OnceLock<Arc<TreeLp>>,
}

/// `x`'s integers rounded, and its continuous columns solved for over `lp`
/// with them fixed.
fn complete(
    arrays: &Arrays,
    lp: &Arc<TreeLp>,
    x: &[f64],
    seconds: f64,
    stop: &Arc<AtomicBool>,
) -> Option<Vec<f64>> {
    let (mut lower, mut upper) = (arrays.lower.clone(), arrays.upper.clone());
    for j in (0..x.len()).filter(|&j| arrays.integer[j]) {
        let v = x[j].round();
        if v < lower[j] || v > upper[j] {
            return None;
        }
        (lower[j], upper[j]) = (v, v);
    }
    let mut solver = SimplexSolver::new(Arc::clone(lp));
    solver.stop = Some(Arc::clone(stop));
    let solved = solve_cold(
        &mut solver, &lower, &upper, &arrays.integer, 1_000_000, seconds.min(COMPLETE_SECONDS),
    );
    let mut x = solved.x?;
    for (j, v) in x.iter_mut().enumerate() {
        *v = v.max(lower[j]).min(upper[j]);
    }
    Some(x)
}

/// `x` with its integers rounded, within the bounds.
fn rounded(arrays: &Arrays, x: &[f64]) -> Vec<f64> {
    x.iter()
        .enumerate()
        .map(|(j, &v)| {
            let v = if arrays.integer[j] { v.round() } else { v };
            v.max(arrays.lower[j]).min(arrays.upper[j])
        })
        .collect()
}

impl Given {
    /// A point of the searched model in the given columns, if it holds there.
    fn lift(&self, x: &[f64], tol: f64, seconds: f64, stop: &Arc<AtomicBool>) -> Option<Vec<f64>> {
        let Some(presolved) = &self.presolved else { return Some(x.to_vec()) };
        let full = rounded(&self.arrays, &presolved.postsolve(x));
        if is_feasible(&self.arrays, &full, tol) {
            return Some(full);
        }
        if self.arrays.integer.iter().all(|&int| int) {
            return None;
        }
        // Postsolve can magnify what the point was off by.
        let held = objective(&self.arrays, &full);
        let lp = self.lp.get_or_init(|| Arc::new(super::model::standard_form(&self.arrays)));
        let full = complete(&self.arrays, lp, &full, seconds, stop)?;
        let value = objective(&self.arrays, &full);
        (is_feasible(&self.arrays, &full, tol) && value <= held + 1e-6 * (1.0 + held.abs()))
            .then_some(full)
    }
}

/// Tightens the box by `c·x <= cutoff`, and adds the columns that moved to
/// `moved`. Returns whether nothing is left. Unbounded columns get bounds from
/// it, and duals with a tiny wrong-sign cost on one then prove a bound.
fn objective_bounds(
    c: &[f64],
    cutoff: f64,
    is_int: &[bool],
    lower: &mut [f64],
    upper: &mut [f64],
    moved: &mut Vec<usize>,
) -> bool {
    let least = |j: usize, l: &[f64], u: &[f64]| if c[j] > 0.0 { c[j] * l[j] } else { c[j] * u[j] };
    let (mut sum, mut free) = (0.0, 0);
    for j in (0..c.len()).filter(|&j| c[j] != 0.0) {
        let v = least(j, lower, upper);
        if v.is_finite() { sum += v } else { free += 1 }
    }
    let side = cutoff + 1e-6 * (1.0 + cutoff.abs());
    if free == 0 && sum > side {
        return true;
    }
    if free > 1 {
        return false;
    }
    for j in (0..c.len()).filter(|&j| c[j] != 0.0) {
        let v = least(j, lower, upper);
        let rest = match (free, v.is_finite()) {
            (0, _) => sum - v,
            (_, false) => sum,
            _ => continue,
        };
        let at = (side - rest) / c[j];
        if at.abs() >= MAX_FIXED_BOUND {
            continue;
        }
        let whole = is_int[j];
        if c[j] > 0.0 {
            let at = if whole { (at + 1e-6).floor() } else { at };
            if at < upper[j] - 1e-6 * (1.0 + at.abs()) {
                upper[j] = at;
                moved.push(j);
            }
        } else {
            let at = if whole { (at - 1e-6).ceil() } else { at };
            if at > lower[j] + 1e-6 * (1.0 + at.abs()) {
                lower[j] = at;
                moved.push(j);
            }
        }
    }
    false
}

impl State {
    /// A region is done with at `bound`, of which `proven` is rigorous. It
    /// may have lost points between the cutoff and the incumbent to
    /// reduced-cost fixing, so it counts for no more than the cutoff.
    pub fn close(&mut self, bound: f64, proven: f64) {
        let bound = if self.incumbent.is_some() { bound.min(self.cutoff_bound) } else { bound };
        self.closed = self.closed.min(bound);
        self.closed_proven = self.closed_proven.min(proven.min(bound));
    }

    /// Depth first, for a first point. One from a jump is often poor, and the
    /// tree looks for its own a while longer.
    pub fn diving(&self) -> bool {
        self.initial_cutoff == INF
            && (self.incumbent.is_none() || self.only_jumps && self.nodes < JUMP_DIVE_NODES)
    }

    /// The bound of every region there is, capped by the incumbent.
    pub fn bound(&self) -> f64 {
        let active = self.active.iter().flatten().map(|a| a.0.max(a.1)).fold(INF, f64::min);
        let bound = self.queue.bound().min(active).min(self.closed);
        self.incumbent.as_ref().map_or(bound, |held| bound.min(held.0))
    }

    /// `bound` from rigorous bounds alone.
    fn proven(&self) -> f64 {
        let active = self.active.iter().flatten().map(|a| a.1).fold(INF, f64::min);
        let bound = self.queue.proven().min(active).min(self.closed_proven);
        self.incumbent.as_ref().map_or(bound, |held| bound.min(held.0))
    }

    pub fn gap_closed(&self, search: &Search) -> bool {
        let Some((value, _)) = &self.incumbent else { return false };
        let slack = GAP_ROUNDOFF * (1.0 + (value + search.problem.arrays.offset).abs());
        self.bound() >= self.cutoff - slack
    }

    /// Reduced-cost fixing of the root box at the cutoff. Every region is
    /// closed when nothing is left of it.
    fn tighten_root(&mut self, search: &Search) {
        let Some((lp, y)) = self.root_duals.clone() else { return };
        if !self.cutoff.is_finite() {
            return;
        }
        let (mut lower, mut upper) = (self.root.lower.clone(), self.root.upper.clone());
        let is_int = &search.problem.arrays.integer;
        let (mut r, mut moved) = (vec![0.0; lower.len()], Vec::new());
        let (constant, bound, rigorous) = lp.exact_bound_and_rc_fix(
            &y, &mut lower, &mut upper, is_int, ROUNDOFF, RC_TOL, self.cutoff, &mut r, &mut moved,
        );
        let proven_cutoff = search.proof_cutoff(self.cutoff);
        search.conflicts.lock().unwrap().set_root(
            constant, &r, &self.root.lower, &self.root.upper, proven_cutoff,
        );
        let tol = search.options.feas_tol;
        let empty = rigorous && bound >= self.cutoff
            || objective_bounds(&lp.c, self.cutoff, is_int, &mut lower, &mut upper, &mut moved)
            || !moved.is_empty()
                && PropEngine::new(lp.m)
                    .propagate_changed(&lp, is_int, &mut lower, &mut upper, &moved, tol);
        if empty {
            while let Some(node) = self.queue.take(super::queue::Order::Newest) {
                let floor = node.bound.max(self.cutoff_bound);
                self.close(floor, floor);
            }
        } else if !moved.is_empty() {
            self.root = Arc::new(RootBox { lower, upper });
            self.root_cut_off = true;
        }
    }
}

impl<'a> Search<'a> {
    fn new(
        problem: &'a Problem,
        given: &'a Given,
        options: &'a Options,
        allow_restart: bool,
        stop: &Arc<AtomicBool>,
        started: Instant,
        events: Option<&'a Sender<Event>>,
        link: Option<&'a Link>,
    ) -> Self {
        let a = &problem.arrays;
        // No point costs more than this: an infeasible LP ends at it.
        let top: f64 = (0..a.cost.len())
            .filter(|&j| a.cost[j] != 0.0)
            .map(|j| (a.cost[j] * a.lower[j]).max(a.cost[j] * a.upper[j]))
            .sum();
        let top = if top.is_finite() { top + 1e-6 * (1.0 + top.abs()) + 1e-9 } else { INF };
        let live = LiveCutoff::default();
        live.lower(top, top);
        Search {
            problem,
            given,
            options,
            allow_restart,
            stop: Arc::clone(stop),
            halt: Arc::new(AtomicBool::new(false)),
            crashed: AtomicBool::new(false),
            started,
            events,
            link,
            live,
            history: Mutex::new(History::new(problem.n())),
            pool: Mutex::new(Pool::default()),
            conflicts: Mutex::new(ConflictPool::new(&problem.lp.c)),
            ledger: Mutex::new(Ledger::default()),
            jump_model: OnceLock::new(),
            columns: OnceLock::new(),
            locks: OnceLock::new(),
            state: Mutex::new(State {
                queue: Queue::default(),
                active: vec![None; options.threads],
                closed: INF,
                closed_proven: INF,
                incumbent: None,
                only_jumps: true,
                lifted: None,
                cutoff: top,
                cutoff_bound: top,
                initial_cutoff: INF,
                root: Arc::new(RootBox { lower: a.lower.clone(), upper: a.upper.clone() }),
                root_cut_off: false,
                root_basis: None,
                root_x: None,
                root_duals: None,
                lp: Arc::clone(&problem.lp),
                nodes: 0,
                takes: 0,
                counters: Counters::default(),
                unresolved: 0,
                unresolved_bound: INF,
                refused: 0,
                root_bound: -INF,
                status: "optimal",
                done: false,
                root_free_ints: 0,
                logged: None,
            }),
            wake: Condvar::new(),
        }
    }

    /// Whether enough integers have been globally fixed in `state.root` to
    /// justify restarting from scratch (re-presolving the tightened box).
    pub fn should_restart(&self, state: &State) -> bool {
        if !self.allow_restart
            || state.done
            || state.nodes < RESTART_MIN_NODES
            || state.nodes > RESTART_MAX_NODES
            || state.queue.len() <= 4
            || state.root_free_ints < RESTART_MIN_FIXES
        {
            return false;
        }
        let left = self.seconds_left();
        if state.counters.root_seconds >= 15.0 || state.counters.root_seconds >= 0.15 * left {
            return false;
        }
        let is_int = &self.problem.arrays.integer;
        let now_free = (0..is_int.len())
            .filter(|&j| is_int[j] && state.root.lower[j] < state.root.upper[j])
            .count();
        let newly_fixed = state.root_free_ints.saturating_sub(now_free);
        newly_fixed >= RESTART_MIN_FIXES
            && (newly_fixed as f64) >= RESTART_MIN_FIX_SHARE * (state.root_free_ints as f64)
    }

    /// The workers at work.
    pub fn threads(&self) -> usize {
        match self.link.map_or(0, |link| link.threads.load(Ordering::Relaxed)) {
            0 => self.options.threads,
            threads => threads.min(self.options.threads),
        }
    }

    pub fn parked(&self) -> bool {
        self.link.is_some_and(|link| link.parked.load(Ordering::Relaxed))
    }

    /// Takes the points and cuts that have come by the link.
    pub fn service(&self) {
        let Some((points, cuts)) = self.link.and_then(Link::take) else { return };
        let n = self.problem.n();
        for x in points.iter().filter(|x| x.len() == n) {
            self.offer(x, 'A');
        }
        if !self.options.cuts {
            return;
        }
        let best = self.lock().incumbent.as_ref().map(|held| held.1.clone());
        let (most, _) = cuts::max_nnz(n);
        let mut pool = self.pool.lock().unwrap();
        for cut in cuts {
            let sound = cut.idx.len() == cut.coef.len()
                && cut.idx.windows(2).all(|w| w[0] < w[1])
                && cut.idx.first().is_some_and(|&j| j >= 0)
                && cut.idx.last().is_some_and(|&j| (j as usize) < n)
                && cut.coef.iter().all(|v| v.is_finite())
                && cut.rhs.is_finite()
                && best.as_ref().is_none_or(|x| cut.dot(x) <= cut.rhs + 1e-6 * (1.0 + cut.rhs.abs()));
            if sound {
                pool.add(&cut, most);
            }
        }
    }

    /// Tells a linked caller the bound so far.
    pub fn report(&self, state: &State) {
        let (Some(events), Some(_)) = (self.events, self.link) else { return };
        // With no region on the books the bound would be the incumbent's.
        if state.queue.len() > 0 || state.active.iter().any(Option::is_some) {
            let _ = events.send(Event::Progress {
                bound: state.proven() + self.problem.arrays.offset,
                nodes: state.nodes,
                open: state.queue.len(),
                leaves: state.counters.leaves,
            });
        }
    }

    /// Sends cuts out, if the caller is linked. They must hold for every point.
    pub fn share(&self, cuts: Vec<Cut>) {
        if let (Some(events), Some(_), false) = (self.events, self.link, cuts.is_empty()) {
            let _ = events.send(Event::Cuts(cuts));
        }
    }

    pub fn columns(&self) -> &Columns {
        self.columns.get_or_init(|| Columns::of(&self.problem.arrays))
    }

    /// The rows that keep each column from going down, and from going up.
    pub fn locks(&self) -> &[(usize, usize)] {
        self.locks.get_or_init(|| {
            let a = &self.problem.arrays;
            let mut locks = vec![(0, 0); a.cost.len()];
            for i in 0..a.row_lower.len() {
                for k in a.ptr[i]..a.ptr[i + 1] {
                    let (down, up) = &mut locks[a.idx[k] as usize];
                    let (falls, rises) = if a.val[k] > 0.0 { (down, up) } else { (up, down) };
                    *falls += (a.row_lower[i] > -INF) as usize;
                    *rises += (a.row_upper[i] < INF) as usize;
                }
            }
            locks
        })
    }

    pub fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap()
    }

    pub fn seconds_left(&self) -> f64 {
        (self.options.seconds - self.started.elapsed().as_secs_f64()).max(0.0)
    }

    pub fn out_of_time(&self) -> bool {
        self.seconds_left() <= 0.0
    }

    /// Whether the search is to end: the caller's stop, or the time.
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed) || self.out_of_time()
    }

    /// The root's bound while it is worked on, from its LP's.
    pub fn raise_root(&self, state: &mut State, bound: f64, rigorous: bool) {
        let bound = self.round_bound(bound);
        state.root_bound = state.root_bound.max(bound);
        let held = state.active[0].get_or_insert((-INF, -INF));
        held.0 = held.0.max(bound);
        if rigorous {
            held.1 = held.1.max(bound);
        }
    }

    /// `c·x >= bound` as a row with whole coefficients, where the objective
    /// has a step.
    pub fn objective_row(&self, bound: f64) -> Option<Cut> {
        let step = self.problem.step;
        let bound = self.round_bound(bound);
        if step <= 0.0 || !bound.is_finite() {
            return None;
        }
        let c = &self.problem.lp.c;
        let idx: Vec<i64> = (0..c.len()).filter(|&j| c[j] != 0.0).map(|j| j as i64).collect();
        let coef = idx.iter().map(|&j| -(c[j as usize] / step).round()).collect();
        Some(Cut { idx, coef, rhs: -(bound / step).round() })
    }

    /// Takes the cutoff that `value`, a point's, leaves.
    fn lower_cutoff(&self, state: &mut State, value: f64) {
        let offset = self.problem.arrays.offset;
        let gap = self.options.abs_gap.max(self.options.rel_gap * (value + offset).abs());
        // A better point is at least one step better.
        let mut cutoff = (value - gap).min(value - 0.5 * self.problem.step);
        cutoff = cutoff.min(state.cutoff);
        state.cutoff = cutoff;
        state.cutoff_bound = self.round_bound(cutoff);
        self.live.lower(state.cutoff, state.cutoff_bound);
    }

    /// The most a point below `cutoff` can cost: with an objective step, the
    /// multiple of it at or below the cutoff, a hair up.
    pub fn proof_cutoff(&self, cutoff: f64) -> f64 {
        let step = self.problem.step;
        if step <= 0.0 || !cutoff.is_finite() {
            return cutoff;
        }
        step * (cutoff / step + 1e-9).floor()
    }

    /// `bound` rounded up to a multiple of the objective's step, less a
    /// little for its rounding error.
    fn round_bound(&self, bound: f64) -> f64 {
        let step = self.problem.step;
        if step <= 0.0 || !bound.is_finite() {
            return bound;
        }
        let q = bound / step;
        let margin = 1e-6 + 1e-9 * q.abs();
        if margin >= 1.0 { bound } else { step * (q - margin).ceil() }
    }

    /// Offers `x`, its integers rounded and, where that misses a row, its
    /// continuous columns solved for again. Returns the value of the point
    /// that holds, whether or not it beats the incumbent and the cutoff the
    /// search was given. Takes the lock.
    pub fn offer(&self, x: &[f64], source: char) -> Option<f64> {
        let a = &self.problem.arrays;
        let tol = self.options.feas_tol;
        let mut point = rounded(a, x);
        let pure = a.integer.iter().all(|&int| int);
        // A jump puts continuous columns anywhere within the tolerance, which
        // can buy a cost no exact point has.
        if !is_feasible(a, &point, tol) || source == 'J' && !pure {
            if pure {
                return None;
            }
            point = complete(a, &self.problem.lp, &point, self.seconds_left(), &self.stop)?;
            if !is_feasible(a, &point, tol) {
                return None;
            }
        }
        let found = self.problem.value(&point);
        if self.lock().incumbent.as_ref().is_none_or(|held| found < held.0) {
            let mut better = point.clone();
            if one_opt(a, self.columns(), &mut better) && is_feasible(a, &better, tol) {
                point = better;
            }
        }
        let value = self.problem.value(&point);
        let worse = |state: &State| {
            value >= state.initial_cutoff || state.incumbent.as_ref().is_some_and(|h| value >= h.0 - 1e-12 * (1.0 + h.0.abs()))
        };
        if worse(&self.lock()) {
            return Some(found);
        }
        let lifted = self.given.lift(&point, tol, self.seconds_left().max(1.0), &self.stop);
        let mut state = self.lock();
        let Some(lifted) = lifted else {
            state.refused += 1;
            return None;
        };
        if worse(&state) {
            return Some(found);
        }
        state.incumbent = Some((value, point));
        state.only_jumps &= source == 'J';
        state.lifted = Some(lifted.clone());
        self.lower_cutoff(&mut state, value);
        let cutoff = state.cutoff;
        while let Some(node) = state.queue.take_pruned(cutoff) {
            state.close(node.bound, node.proven);
        }
        state.tighten_root(self);
        self.log(&mut state, source, true);
        if let Some(link) = self.link {
            link.pass_on(&lifted);
        }
        if let Some(events) = self.events {
            let _ = events.send(Event::Incumbent {
                objective: objective(&self.given.arrays, &lifted),
                x: lifted,
                bound: state.bound() + a.offset,
                nodes: state.nodes,
                seconds: self.started.elapsed().as_secs_f64(),
                source,
            });
        }
        drop(state);
        self.wake.notify_all();
        Some(found)
    }

    pub fn say(&self, line: String) {
        if let (true, Some(events)) = (self.options.verbose, self.events) {
            let _ = events.send(Event::Line(line));
        }
    }

    /// A line of progress, once a second unless `force`.
    pub fn log(&self, state: &mut State, source: char, force: bool) {
        let due = state.logged.is_none_or(|at| at.elapsed() >= Duration::from_secs(1));
        if !self.options.verbose || !(due || force) {
            return;
        }
        state.logged = Some(Instant::now());
        let offset = self.problem.arrays.offset;
        let bound = state.bound() + offset;
        let (best, gap) = match &state.incumbent {
            None => ("-".to_string(), "-".to_string()),
            Some((value, _)) => {
                let value = value + offset;
                let gap = (value - bound).abs() / value.abs().max(1e-10);
                (format!("{value:.10}"), format!("{:.2}%", 100.0 * gap))
            }
        };
        self.say(format!(
            " {source} {:>9} {:>9}  {bound:>18.8}  {best:>22}  {gap:>8}  {:>7.1}s",
            state.nodes,
            state.queue.len(),
            self.started.elapsed().as_secs_f64(),
        ));
    }

    /// Fast binary probing on the root box before the root LP: tightens bounds
    /// and collects binary conflicts + continuous variable bounds for cuts.
    /// Returns `None` if probing proves the model infeasible.
    fn probe_root(&self, lower: &mut [f64], upper: &mut [f64]) -> Option<ProbingInfo> {
        let a = &self.problem.arrays;
        let lp = &self.problem.lp;
        let n = lp.n;
        let mut order: Vec<i64> = (0..n)
            .filter(|&j| {
                a.integer[j]
                    && lower[j] == 0.0
                    && upper[j] == 1.0
                    && lp.csc_ptr[j + 1] > lp.csc_ptr[j]
            })
            .map(|j| j as i64)
            .collect();
        if order.is_empty() || self.stopped() {
            return Some(ProbingInfo::default());
        }
        order.sort_by_key(|&j| lp.csc_ptr[j as usize + 1] - lp.csc_ptr[j as usize]);
        let row_ptr: Vec<i64> = lp.csr_ptr.iter().map(|&p| p as i64).collect();
        let row_col: Vec<i64> = lp.csr_idx.iter().map(|&j| j as i64).collect();
        let col_ptr: Vec<i64> = lp.csc_ptr.iter().map(|&p| p as i64).collect();
        let col_row: Vec<i64> = lp.csc_idx.iter().map(|&i| i as i64).collect();
        let row_lower: Vec<f64> =
            (0..lp.m).map(|i| if i < lp.n_eq { lp.b[i] } else { -INF }).collect();
        let limit = ROOT_PROBE_SECONDS.min(0.05 * self.seconds_left());
        let deadline = Instant::now() + Duration::from_secs_f64(limit.max(0.0));
        let stop = &self.stop;
        let found = probe_binaries(
            Lists {
                row_ptr: &row_ptr,
                row_col: &row_col,
                row_val: &lp.csr_val,
                col_ptr: &col_ptr,
                col_row: &col_row,
                row_lower: &row_lower,
                row_upper: &lp.b,
                is_int: &a.integer,
            },
            &order,
            lower,
            upper,
            6,
            ROOT_PROBE_WORK,
            || stop.load(Ordering::Relaxed) || Instant::now() >= deadline,
        );
        if found.infeasible {
            return None;
        }
        Some(ProbingInfo { conflicts: found.conflicts, vbounds: found.vbounds })
    }

    /// Budgeted root strong-branching pass right after cut rounds:
    /// - seeds pseudocosts before parallel workers fan out
    /// - lifts the root bound rigorously when both sides have valid dual bounds
    /// - fixes variables whose one side is infeasible or exceeds the cutoff
    /// Returns `false` if strong branching closes the entire root.
    fn root_strong_branch(
        &self,
        lp: &Arc<TreeLp>,
        vertex: &mut Vertex,
        lower: &mut [f64],
        upper: &mut [f64],
    ) -> bool {
        let a = &self.problem.arrays;
        let n = lp.n;
        let int_tol = self.options.int_tol;
        let mut frac: Vec<(f64, usize)> = (0..n)
            .filter(|&j| {
                a.integer[j]
                    && lower[j] < upper[j]
                    && (vertex.x[j] - vertex.x[j].round()).abs() > int_tol
            })
            .map(|j| {
                let f = vertex.x[j] - vertex.x[j].floor();
                let dist = (f - 0.5).abs();
                let deg = (lp.csc_ptr[j + 1] - lp.csc_ptr[j]) as f64;
                // Closest to 0.5 first, breaking ties by higher cost / degree.
                (dist - 1e-4 * (1.0 + deg).ln() - 1e-5 * lp.c[j].abs().min(1e6).ln_1p(), j)
            })
            .collect();
        if frac.is_empty() || self.stopped() {
            return true;
        }
        frac.sort_by(|x, y| x.0.total_cmp(&y.0));
        let chosen: Vec<usize> =
            frac.into_iter().take(ROOT_STRONG_CANDIDATES).map(|(_, j)| j).collect();
        let (cutoff, cutoff_bound) = self.live.get();
        let sb_sec = ROOT_STRONG_SECONDS.min(0.05 * self.seconds_left());
        if sb_sec <= 1e-3 {
            return true;
        }
        let started = Instant::now();
        let mut solver = SimplexSolver::new(Arc::clone(lp));
        solver.stop = Some(Arc::clone(&self.stop));
        let obj_cut = cutoff.is_finite().then_some(cutoff);
        let mut prop = PropEngine::new(lp.m);
        let Ok((sides, pivots)) = strong_branch_with_prop(
            &mut solver,
            Some(&vertex.basis),
            lower,
            upper,
            &vertex.x,
            &chosen,
            &a.integer,
            ROOT_STRONG_ITERS,
            Some(sb_sec),
            Some(ROOT_STRONG_LOOKAHEAD),
            obj_cut,
            false,
            true,
            ROUNDOFF,
            RC_TOL,
            Some((&mut prop, self.options.feas_tol)),
        ) else {
            return true;
        };
        let elapsed = started.elapsed().as_secs_f64();

        // Collect per-candidate (down_bound, down_rig, down_infeas, up_bound, up_rig, up_infeas).
        let mut side_info: std::collections::HashMap<usize, [(Option<(f64, bool)>, bool); 2]> =
            std::collections::HashMap::new();
        let mut pc_obs: Vec<(u8, usize, f64)> = Vec::new();
        for s in &sides {
            let slot = side_info.entry(s.var).or_insert([(None, false), (None, false)]);
            let idx = if s.is_down { 0 } else { 1 };
            if s.status == "infeasible" {
                slot[idx] = (Some((INF, true)), true);
                continue;
            }
            if s.status == "optimal" || s.status == "partial" {
                slot[idx] = (s.bound, false);
                let dist = if s.is_down {
                    vertex.x[s.var] - vertex.x[s.var].floor()
                } else {
                    vertex.x[s.var].ceil() - vertex.x[s.var]
                };
                if dist > 0.0 {
                    let est = if s.status == "optimal" {
                        s.x.as_ref().map_or(vertex.value, |sx| {
                            (0..n).map(|j| lp.c[j] * sx[j]).sum()
                        })
                    } else {
                        s.bound.map_or(vertex.value, |(b, _)| b)
                    };
                    if est.is_finite() {
                        let gain = (est - vertex.value).max(0.0) / dist;
                        pc_obs.push((idx as u8, s.var, gain));
                    }
                }
            }
        }
        if !pc_obs.is_empty() {
            let mut history = self.history.lock().unwrap();
            for (side, var, gain) in pc_obs {
                history.pc_sum[side as usize][var] += gain;
                history.pc_count[side as usize][var] += 1.0;
            }
            history.invalidate();
        }

        let mut moved: Vec<usize> = Vec::new();
        let mut lifted = -INF;
        let mut used_cutoff = false;
        let mut closed_sides: Vec<(f64, f64)> = Vec::new();
        let mut both_closed = false;
        for (&v, sides_v) in &side_info {
            let [(bd_d, inf_d), (bd_u, inf_u)] = *sides_v;
            let closed_d = inf_d || bd_d.is_some_and(|(b, rig)| rig && b >= cutoff);
            let closed_u = inf_u || bd_u.is_some_and(|(b, rig)| rig && b >= cutoff);
            if closed_d && closed_u {
                both_closed = true;
                if !inf_d {
                    used_cutoff = true;
                }
                if !inf_u {
                    used_cutoff = true;
                }
                break;
            }
            if let (Some((d, true)), Some((u, true))) = (bd_d, bd_u) {
                let both = d.min(u);
                if both.is_finite() {
                    lifted = lifted.max(both);
                }
            }
            if closed_d {
                let nl = vertex.x[v].ceil();
                if nl > lower[v] {
                    lower[v] = nl;
                    moved.push(v);
                }
                if !inf_d {
                    used_cutoff = true;
                    if let Some((b, _)) = bd_d {
                        let rb = self.round_bound(b);
                        closed_sides.push((rb, rb));
                    }
                }
            }
            if closed_u {
                let nu = vertex.x[v].floor();
                if nu < upper[v] {
                    upper[v] = nu;
                    moved.push(v);
                }
                if !inf_u {
                    used_cutoff = true;
                    if let Some((b, _)) = bd_u {
                        let rb = self.round_bound(b);
                        closed_sides.push((rb, rb));
                    }
                }
            }
            if lower[v] > upper[v] {
                both_closed = true;
                break;
            }
        }

        let mut prop_infeas = false;
        if !both_closed && !moved.is_empty() {
            prop_infeas = PropEngine::new(lp.m).propagate_changed(
                lp, &a.integer, lower, upper, &moved, self.options.feas_tol,
            );
        }

        {
            let mut state = self.lock();
            state.counters.strong_lps += sides.len();
            state.counters.strong_pivots += pivots;
            state.counters.strong_seconds += elapsed;
            if lifted.is_finite() {
                self.raise_root(&mut state, lifted, true);
            }
            for (b, p) in closed_sides {
                state.close(b, p);
            }
            if used_cutoff {
                state.root_cut_off = true;
            }
            if both_closed || prop_infeas {
                state.active[0] = None;
                if used_cutoff || state.incumbent.is_some() {
                    let floor = state.root_bound.max(cutoff_bound);
                    state.close(floor, floor);
                }
                return false;
            }
            if !moved.is_empty() {
                state.root = Arc::new(RootBox { lower: lower.to_vec(), upper: upper.to_vec() });
            }
        }

        if !moved.is_empty() && !self.stopped() {
            let solved = solve_node(
                &mut solver,
                Some(&vertex.basis),
                lower,
                upper,
                &a.integer,
                1_000_000,
                self.seconds_left(),
                None,
            );
            let mut state = self.lock();
            state.counters.pivots += solved.pivots;
            state.counters.lps += 1;
            if solved.status == "infeasible" {
                state.active[0] = None;
                if used_cutoff || state.incumbent.is_some() {
                    let floor = state.root_bound.max(cutoff_bound);
                    state.close(floor, floor);
                }
                return false;
            }
            if let Some(next_vertex) = Vertex::of(solved) {
                let (bound, rigorous) = lp.exact_side_bound(
                    &next_vertex.y, lower, upper, &a.integer, ROUNDOFF, RC_TOL,
                );
                self.raise_root(&mut state, bound, rigorous);
                state.root_duals = Some((Arc::clone(lp), next_vertex.y.clone()));
                *vertex = next_vertex;
                state.tighten_root(self);
            }
        }
        if !sides.is_empty() {
            self.say(format!(
                "Root strong branching: {} probes, {pivots} pivots, {} fixings, bound {:.8}, {elapsed:.2}s",
                sides.len(),
                moved.len(),
                self.lock().root_bound + a.offset,
            ));
        }
        true
    }

    /// The root: its box propagated and its LP solved. Returns whether there
    /// is a tree to search.
    fn root(&self) -> bool {
        let a = &self.problem.arrays;
        let lp = &self.problem.lp;
        let (mut lower, mut upper) = (a.lower.clone(), a.upper.clone());
        if lower.iter().zip(&upper).any(|(l, u)| l > u)
            || PropEngine::new(lp.m).propagate_rows(
                &RowsView::of_lp(lp), &a.integer, &mut lower, &mut upper, &[], true, 20,
                self.options.feas_tol,
            )
        {
            return false;
        }
        let Some(probing) = self.probe_root(&mut lower, &mut upper) else {
            return false;
        };
        let mut node = Node::root();
        let mut solved = None;
        let basis = self.link.and_then(Link::take_basis);
        if let Some(basis) =
            basis.filter(|b| b.col_status.len() == lp.n && b.row_status.len() == lp.m)
        {
            let mut solver = SimplexSolver::new(Arc::clone(lp));
            solver.stop = Some(Arc::clone(&self.stop));
            let held = solve_node(
                &mut solver, Some(&basis), &lower, &upper, &a.integer, 10_000_000,
                self.seconds_left(), None,
            );
            if held.status == "optimal" {
                solved = Some((solver, held));
            }
        }
        for seed in 0..if solved.is_some() { 0 } else { 3 } {
            let mut solver = SimplexSolver::new(Arc::clone(lp));
            solver.stop = Some(Arc::clone(&self.stop));
            solver.reseed(seed + 0x51A9);
            let held = solve_cold(
                &mut solver, &lower, &upper, &a.integer, 10_000_000, self.seconds_left(),
            );
            match held.status {
                "infeasible" => return false,
                "failed" => {
                    if solver.stats.last_fail == Some(FailReason::Phase1DualInfeasible) {
                        self.lock().status = "unbounded_or_infeasible";
                        return false;
                    }
                }
                _ => {
                    solved = Some((solver, held));
                    break;
                }
            }
        }
        let mut state = self.lock();
        state.root = Arc::new(RootBox { lower, upper });
        let solved = solved.and_then(|(solver, held)| {
            let pivots = held.pivots;
            Vertex::of(held).map(|vertex| (solver, vertex, pivots))
        });
        if let Some((solver, mut vertex, pivots)) = solved {
            let (bound, rigorous) = lp.exact_side_bound(
                &vertex.y, &state.root.lower, &state.root.upper, &a.integer, ROUNDOFF, RC_TOL,
            );
            self.raise_root(&mut state, bound, rigorous);
            state.root_duals = Some((Arc::clone(lp), vertex.y.clone()));
            state.counters.pivots += pivots;
            state.counters.lps += 1;
            state.tighten_root(self);
            self.say(format!(
                "Root LP: {:.8}, {pivots} pivots, {:.1}s",
                state.root_bound + a.offset,
                self.started.elapsed().as_secs_f64(),
            ));
            if self.options.cuts && !state.gap_closed(self) && !self.stopped() {
                let (root, whole) = (Arc::clone(&state.root), !state.root_cut_off);
                self.report(&state);
                let before = state.root_bound;
                drop(state);
                let (mut base, mut solver) = (Arc::clone(lp), solver);
                if let Some(found) = cuts::network_rows(self, lp, &vertex, &root.lower, &root.upper) {
                    let rows;
                    (base, vertex, rows) = found;
                    self.say(format!(
                        "Network rows: {rows}, LP {:.8}, {:.1}s",
                        vertex.value + a.offset,
                        self.started.elapsed().as_secs_f64(),
                    ));
                    solver.set_lp(Arc::clone(&base));
                    // Its tableau is read next.
                    solve_node(
                        &mut solver, Some(&vertex.basis), &root.lower, &root.upper, &a.integer, 1_000_000,
                        self.seconds_left(), None,
                    );
                }
                let done = cuts::rounds(
                    self, &base, solver, vertex, &root.lower, &root.upper, Some(&probing),
                );
                if whole {
                    self.share(done.cuts.clone());
                }
                state = self.lock();
                state.counters.cut_rounds = done.rounds;
                state.counters.root_cuts = done.cuts.len();
                let [lps, gomory, separation, moves] = done.seconds;
                self.say(format!(
                    "Cut rounds ({}): bound {:.8} -> {:.8}, {} cuts kept, LPs {lps:.2}s, Gomory \
                     cuts {gomory:.2}s, separation {separation:.2}s, face moves {moves:.2}s, {:.1}s",
                    done.rounds,
                    before + a.offset,
                    state.root_bound + a.offset,
                    done.cuts.len(),
                    self.started.elapsed().as_secs_f64(),
                ));
                vertex = done.vertex;
                state.root_duals = Some((Arc::clone(&done.lp), vertex.y.clone()));
                state.lp = done.lp;
                state.tighten_root(self);
            }
            if !state.gap_closed(self) && !self.stopped() {
                let lp_cur = Arc::clone(&state.lp);
                let (mut rlo, mut rup) = (state.root.lower.clone(), state.root.upper.clone());
                drop(state);
                if !self.root_strong_branch(&lp_cur, &mut vertex, &mut rlo, &mut rup) {
                    return false;
                }
                state = self.lock();
            }
            let whole: Vec<usize> = (0..a.integer.len()).filter(|&j| a.integer[j]).collect();
            let fixed = whole.iter().filter(|&&j| state.root.lower[j] >= state.root.upper[j]).count();
            state.root_free_ints = whole.len().saturating_sub(fixed);
            self.say(format!("Root: {fixed} of {} integers fixed", whole.len()));
            state.counters.root_seconds = self.started.elapsed().as_secs_f64();
            if let Some((bound, proven)) = state.active[0].take() {
                (node.bound, node.proven) = (bound, proven);
            }
            node.basis = Some(vertex.basis);
            state.root_x = Some(vertex.x);
            state.root_basis = node.basis.clone();
        } else if self.out_of_time() {
            state.status = "time_limit";
        }
        state.file(node);
        true
    }

    /// Searches, and puts what it found into an `Outcome`, along with the
    /// final root box and cutoff for an optional restart.
    fn run(&self) -> (Outcome, Arc<RootBox>, f64, bool) {
        // The jump has the threads that the root does not use.
        self.service();
        let over = AtomicBool::new(false);
        let jumps = if self.options.heuristics { (self.threads() - 1).min(2) } else { 0 };
        let tree = std::thread::scope(|scope| {
            for seed in 0..jumps {
                let over = &over;
                scope.spawn(move || heuristics::jump_root(self, seed as u64, INF, over));
            }
            let tree = self.root();
            over.store(true, Ordering::Relaxed);
            tree
        });
        if tree && self.options.heuristics && jumps == 0 {
            heuristics::jump_after_root(self);
        }
        if tree && !self.out_of_time() {
            tree::run(self);
        } else if tree {
            self.lock().status = "time_limit";
        }
        let mut state = self.lock();
        self.log(&mut state, ' ', true);
        if self.stop.load(Ordering::Relaxed) && !state.done && state.status == "optimal" {
            state.status = "interrupted";
        }
        // No region is open. One that closed below the cutoff is no proof.
        let low = state.incumbent.is_some() && tree::short(state.bound(), state.cutoff);
        if state.status == "optimal" && (state.unresolved_bound < state.cutoff || low) {
            state.status = "unresolved";
        }
        if state.status == "optimal" && state.incumbent.is_none() {
            state.status = "infeasible";
        }
        if self.crashed.load(Ordering::Relaxed) {
            state.status = "error";
        }
        if state.status == "unbounded_or_infeasible" {
            state.lifted = None; // a point says nothing of the best one
        }
        let offset = self.problem.arrays.offset;
        let ledger = self.ledger.lock().unwrap();
        let bound = if self.crashed.load(Ordering::Relaxed) { -INF } else { state.proven() };
        let out = Outcome {
            status: state.status,
            x: state.lifted.clone(),
            objective: state.lifted.as_ref().map_or(INF, |x| objective(&self.given.arrays, x)),
            bound: bound + offset,
            search_bound: state.bound() + offset,
            nodes: state.nodes,
            open_nodes: state.queue.len(),
            unresolved: state.unresolved,
            root_bound: state.root_bound + offset,
            counters: Counters {
                conflicts: self.conflicts.lock().unwrap().len(),
                heuristics: ledger.calls,
                heuristic_wins: ledger.wins,
                heuristic_seconds: ledger.seconds,
                ..state.counters.clone()
            },
            refused: state.refused,
            start_accepted: false,
            presolved: (0, 0, 0, 0.0),
            presolve: "none",
            seconds: self.started.elapsed().as_secs_f64(),
        };
        let restart_cutoff = if state.cutoff.is_finite() { state.cutoff + offset } else { INF };
        (out, Arc::clone(&state.root), restart_cutoff, state.root_cut_off)
    }
}

fn add_counters(dst: &mut Counters, src: &Counters) {
    dst.lps += src.lps;
    dst.pivots += src.pivots;
    dst.lp_seconds += src.lp_seconds;
    dst.strong_lps += src.strong_lps;
    dst.strong_pivots += src.strong_pivots;
    dst.infeasible += src.infeasible;
    dst.leaves += src.leaves;
    dst.failures += src.failures;
    dst.cut_rounds += src.cut_rounds;
    dst.root_cuts += src.root_cuts;
    dst.node_cut_rounds += src.node_cut_rounds;
    dst.node_cuts += src.node_cuts;
    dst.root_seconds += src.root_seconds;
    dst.strong_seconds += src.strong_seconds;
    dst.conflict_pruned += src.conflict_pruned;
    dst.conflict_seconds += src.conflict_seconds;
    dst.conflicts = dst.conflicts.max(src.conflicts);
    dst.heuristics += src.heuristics;
    dst.heuristic_wins += src.heuristic_wins;
    dst.heuristic_seconds += src.heuristic_seconds;
}

/// Solves `min cost·x + offset` over `given`. `stop`, once set, ends it as an
/// interrupt does; `link` speaks to it while it runs. An error says what is wrong with the arrays.
pub fn solve(
    given: Arrays,
    options: &Options,
    stop: &Arc<AtomicBool>,
    events: Option<&Sender<Event>>,
    link: Option<&Link>,
) -> Result<Outcome, &'static str> {
    if link.is_some() && options.presolve != 0 {
        return Err("a linked search has no presolve"); // its columns are the caller's
    }
    let started = Instant::now();
    let given = cleaned(given);
    let shape = (given.row_lower.len(), given.cost.len(), given.val.len(), 0.0);
    // A start that holds on the given model, completed if need be.
    let mut start = options.start.clone();
    if let Some(x) = &start {
        if x.len() != given.cost.len() {
            return Err("the start has the wrong length");
        }
        let whole = (0..x.len()).all(|j| !given.integer[j] || (x[j] - x[j].round()).abs() <= 1e-4);
        let mut point = rounded(&given, x);
        if !whole {
            start = None;
        } else if !is_feasible(&given, &point, options.feas_tol) {
            let lp = Arc::new(super::model::standard_form(&given));
            start = complete(&given, &lp, &point, options.seconds, stop)
                .filter(|x| is_feasible(&given, x, options.feas_tol));
        } else {
            start = Some(std::mem::take(&mut point));
        }
    }
    let accepted = start.is_some();
    let finish = |mut out: Outcome, presolve, presolved, best_x: Option<Vec<f64>>, best_bound: f64, best_search_bound: f64| {
        (out.presolve, out.presolved) = (presolve, presolved);
        out.start_accepted = accepted;
        out.seconds = started.elapsed().as_secs_f64();
        out.bound = out.bound.max(best_bound);
        out.search_bound = out.search_bound.max(best_search_bound);
        // The cutoff stands for a point it does not have.
        if let (Some(cutoff), "infeasible", true) = (options.cutoff, out.status, presolve != "infeasible") {
            out.status = "cutoff";
            out.bound = out.bound.min(cutoff);
            out.search_bound = out.search_bound.min(cutoff);
        }
        // Any incumbent found (start or earlier restart) stands where the last
        // search found nothing better.
        let held = best_x.or_else(|| start.clone());
        if let Some(x) = held {
            let value = objective(&given, &x);
            if out.x.is_none() || value < out.objective {
                out.x = Some(x);
                out.objective = value;
                if matches!(out.status, "infeasible" | "cutoff") {
                    out.status = "optimal";
                }
                let gap = options.abs_gap.max(options.rel_gap * value.abs());
                if out.status == "optimal" {
                    out.bound = out.bound.min(value).max(value - gap);
                }
            }
        }
        out.bound = out.bound.min(out.objective);
        out.search_bound = out.search_bound.min(out.objective).max(out.bound);
        out
    };
    let search_given = |presolved: Option<Presolved>,
                        arrays: Arrays,
                        run_opts: &Options,
                        allow_restart: bool,
                        from: Option<&Vec<f64>>| {
        let problem = Problem::new(arrays);
        let held = Given { arrays: given.clone(), presolved, lp: OnceLock::new() };
        let search = Search::new(
            &problem, &held, run_opts, allow_restart, stop, started, events, link,
        );
        search.say(format!(
            "MIP: {} variables ({} integer), {} rows, {} nonzeros, {} threads",
            problem.n(),
            problem.arrays.integer.iter().filter(|&&int| int).count(),
            problem.arrays.row_lower.len(),
            problem.arrays.val.len(),
            search.threads(),
        ));
        search.say(format!(
            " {:>11} {:>9}  {:>18}  {:>22}  {:>8}  {:>8}",
            "Nodes", "Open", "Bound", "Best", "Gap", "Time"
        ));
        if let Some(cutoff) = run_opts.cutoff {
            let mut state = search.lock();
            state.cutoff = state.cutoff.min(cutoff - problem.arrays.offset);
            state.cutoff_bound = search.round_bound(state.cutoff);
            state.initial_cutoff = state.cutoff;
            search.live.lower(state.cutoff, state.cutoff_bound);
        }
        if let Some(x) = from {
            let crushed = match &held.presolved {
                None => x.clone(),
                Some(presolved) => presolved.crush(x),
            };
            if search.offer(&crushed, 'S').is_none() {
                // Presolve left the point out: only better ones are searched.
                let mut state = search.lock();
                search.lower_cutoff(&mut state, objective(&given, x) - problem.arrays.offset);
                state.initial_cutoff = state.cutoff;
                state.refused = 0;
            }
        }
        let (out, root_box, restart_cutoff, root_cut_off) = search.run();
        let lifted_box = held.presolved.as_ref().map(|p| {
            p.box_of(&root_box.lower, &root_box.upper, &given.lower, &given.upper)
        });
        (out, lifted_box, restart_cutoff, root_cut_off)
    };
    if options.presolve == 0 || given.cost.is_empty() {
        let (out, _, _, _) = search_given(None, given.clone(), options, false, start.as_ref());
        return Ok(finish(out, "none", shape, None, -INF, -INF));
    }

    let mut cur_arrays = given.clone();
    let mut best_x = start.clone();
    let mut best_obj = best_x.as_ref().map_or(INF, |x| objective(&given, x));
    let mut best_bound = -INF;
    let mut best_search_bound = -INF;
    let mut cur_cutoff = options.cutoff;
    let mut total_nodes = 0usize;
    let mut total_counters = Counters::default();
    let mut first_held = shape;

    for restart_idx in 0..=MAX_RESTARTS {
        let remaining_secs = (options.seconds - started.elapsed().as_secs_f64()).max(0.0);
        let work = PRESOLVE_MIN_WORK.max(PRESOLVE_WORK * cur_arrays.val.len() as u64);
        let p_secs = PRESOLVE_SECONDS.min(0.1 * remaining_secs);
        let presolved = presolve_model(&cur_arrays, options.presolve, work, p_secs)?;
        let took = presolved.seconds;
        if presolved.status == "infeasible" {
            let mut empty = Outcome {
                status: if best_x.is_some() || cur_cutoff.is_some() { "cutoff" } else { "infeasible" },
                x: best_x.clone(),
                objective: best_obj,
                bound: if best_x.is_some() {
                    best_bound.max(cur_cutoff.unwrap_or(best_obj))
                } else {
                    INF
                },
                search_bound: if best_x.is_some() {
                    best_search_bound.max(cur_cutoff.unwrap_or(best_obj))
                } else {
                    INF
                },
                nodes: total_nodes,
                open_nodes: 0,
                unresolved: 0,
                root_bound: INF,
                counters: total_counters,
                refused: 0,
                start_accepted: false,
                presolved: first_held,
                presolve: if restart_idx == 0 { "infeasible" } else { "reduced" },
                seconds: 0.0,
            };
            if best_x.is_some() {
                empty.status = "optimal";
            }
            let pname = if restart_idx == 0 { "infeasible" } else { "reduced" };
            let pheld = if restart_idx == 0 { (0, 0, 0, took) } else { first_held };
            return Ok(finish(empty, pname, pheld, best_x, best_bound, best_search_bound));
        }
        let arrays = cleaned(presolved.arrays());
        let held = (arrays.row_lower.len(), arrays.cost.len(), arrays.val.len(), took);
        if restart_idx == 0 {
            first_held = held;
        }
        if let (true, Some(events)) = (options.verbose, events) {
            let tag = if restart_idx == 0 { "Presolve" } else { "Restart presolve" };
            let _ = events.send(Event::Line(format!(
                "{tag}: {} rows, {} columns, {} nonzeros -> {}, {}, {} ({took:.2}s)",
                cur_arrays.row_lower.len(), cur_arrays.cost.len(), cur_arrays.val.len(),
                held.0, held.1, held.2
            )));
        }
        let name = if arrays.cost.is_empty() { "empty" } else { "reduced" };
        let run_opts = Options {
            max_nodes: options.max_nodes.saturating_sub(total_nodes),
            cutoff: cur_cutoff,
            ..options.clone()
        };
        let allow_restart = link.is_none() && restart_idx < MAX_RESTARTS;
        let (mut out, lifted_box, restart_cutoff, root_cut_off) =
            search_given(Some(presolved), arrays, &run_opts, allow_restart, best_x.as_ref());

        if let Some(ref x) = out.x {
            let v = objective(&given, x);
            if best_x.is_none() || v < best_obj {
                best_obj = v;
                best_x = Some(x.clone());
            }
        }
        let cap = cur_cutoff.unwrap_or(INF);
        if out.bound.is_finite() {
            best_bound = best_bound.max(out.bound.min(cap));
        }
        if out.search_bound.is_finite() {
            best_search_bound = best_search_bound.max(out.search_bound.min(cap));
        }
        total_nodes += out.nodes;
        add_counters(&mut total_counters, &out.counters);

        if out.refused > 0 && matches!(out.status, "optimal" | "infeasible" | "cutoff") {
            // A point was lost on the way back, so the end proves nothing.
            let fallback_opts = Options {
                max_nodes: options.max_nodes.saturating_sub(total_nodes),
                ..options.clone()
            };
            let (mut out2, _, _, _) =
                search_given(None, given.clone(), &fallback_opts, false, best_x.as_ref());
            out2.nodes += total_nodes;
            add_counters(&mut total_counters, &out2.counters);
            out2.counters = total_counters;
            return Ok(finish(out2, "failed", first_held, best_x, best_bound, best_search_bound));
        }

        if out.status == "restart" {
            if let Some((nl, nu)) = lifted_box {
                for j in 0..cur_arrays.lower.len() {
                    cur_arrays.lower[j] = cur_arrays.lower[j].max(nl[j]);
                    cur_arrays.upper[j] = cur_arrays.upper[j].min(nu[j]);
                }
                if root_cut_off && restart_cutoff.is_finite() {
                    cur_cutoff = Some(cur_cutoff.map_or(restart_cutoff, |c| c.min(restart_cutoff)));
                }
                if let (true, Some(events)) = (options.verbose, events) {
                    let _ = events.send(Event::Line(format!(
                        "Restart {} at {} nodes, bound {:.8}, {:.1}s",
                        restart_idx + 1,
                        total_nodes,
                        best_bound,
                        started.elapsed().as_secs_f64(),
                    )));
                }
                continue;
            }
        }

        out.nodes = total_nodes;
        out.counters = total_counters;
        return Ok(finish(out, name, first_held, best_x, best_bound, best_search_bound));
    }
    unreachable!("restart loop always returns")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_objective_bounds_an_unbounded_column() {
        let (mut lower, mut upper, mut moved) = (vec![0.0, 1.0], vec![INF, 4.0], Vec::new());
        let c = [2.0, 3.0];
        assert!(!objective_bounds(&c, 10.0, &[true; 2], &mut lower, &mut upper, &mut moved));
        assert_eq!((upper.clone(), moved.clone()), (vec![3.0, 3.0], vec![0, 1]));
        assert!(objective_bounds(&c, 2.0, &[true; 2], &mut lower, &mut upper, &mut moved));
    }

    fn knapsack(threads: usize) -> Outcome {
        let given = Arrays {
            ptr: vec![0, 4],
            idx: vec![0, 1, 2, 3],
            val: vec![5.0, 7.0, 4.0, 3.0],
            row_lower: vec![-INF],
            row_upper: vec![14.0],
            lower: vec![0.0; 4],
            upper: vec![1.0; 4],
            cost: vec![-8.0, -11.0, -6.0, -4.0],
            integer: vec![true; 4],
            offset: 0.0,
        };
        let options = Options { threads, rel_gap: 0.0, ..Options::default() };
        solve(given, &options, &Arc::new(AtomicBool::new(false)), None, None).unwrap()
    }

    #[test]
    fn a_knapsack_without_python() {
        for threads in [1, 3] {
            let out = knapsack(threads);
            assert_eq!((out.status, out.objective, out.bound), ("optimal", -21.0, -21.0));
            assert_eq!(out.x.unwrap(), [0.0, 1.0, 1.0, 1.0]);
        }
    }
}
