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
use super::separators::Cut;
use super::tree::{self, History, RC_TOL, ROUNDOFF};
use crate::bound::MAX_FIXED_BOUND;
use crate::presolve::{Arrays, Presolved, presolve_model};
use crate::simplex::dual::{CompactBasis, FailReason, SimplexSolver};
use crate::simplex::matrix::TreeLp;
use crate::simplex::plunge::{LiveCutoff, PropEngine, RowsView};
use crate::simplex::tree::{solve_cold, solve_node};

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
            presolve: (1 << 11) - 1,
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
    logged: Option<Instant>,
}

pub struct Search<'a> {
    pub problem: &'a Problem,
    given: &'a Given,
    pub options: &'a Options,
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
                logged: None,
            }),
            wake: Condvar::new(),
        }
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
                let done = cuts::rounds(self, &base, solver, vertex, &root.lower, &root.upper);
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
            let whole: Vec<usize> = (0..a.integer.len()).filter(|&j| a.integer[j]).collect();
            let fixed = whole.iter().filter(|&&j| state.root.lower[j] >= state.root.upper[j]).count();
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

    /// Searches, and puts what it found into an `Outcome`.
    fn run(&self) -> Outcome {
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
        Outcome {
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
        }
    }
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
    let finish = |mut out: Outcome, presolve, presolved| {
        (out.presolve, out.presolved) = (presolve, presolved);
        out.start_accepted = accepted;
        out.seconds = started.elapsed().as_secs_f64();
        // The cutoff stands for a point it does not have.
        if let (Some(cutoff), "infeasible", true) = (options.cutoff, out.status, presolve != "infeasible") {
            out.status = "cutoff";
            out.bound = out.bound.min(cutoff);
            out.search_bound = out.search_bound.min(cutoff);
        }
        // The start stands where the search found nothing better.
        if let Some(x) = &start {
            let value = objective(&given, x);
            if out.x.is_none() || value < out.objective {
                out.x = Some(x.clone());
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
    let search_given = |presolved: Option<Presolved>, arrays: Arrays, from: Option<&Vec<f64>>| {
        let problem = Problem::new(arrays);
        let held = Given { arrays: given.clone(), presolved, lp: OnceLock::new() };
        let search = Search::new(&problem, &held, options, stop, started, events, link);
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
        if let Some(cutoff) = options.cutoff {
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
        search.run()
    };
    if options.presolve == 0 || given.cost.is_empty() {
        return Ok(finish(search_given(None, given.clone(), start.as_ref()), "none", shape));
    }
    let work = PRESOLVE_MIN_WORK.max(PRESOLVE_WORK * given.val.len() as u64);
    let seconds = PRESOLVE_SECONDS.min(0.1 * options.seconds);
    let presolved = presolve_model(&given, options.presolve, work, seconds)?;
    let took = presolved.seconds;
    if presolved.status == "infeasible" {
        let empty = Outcome {
            status: "infeasible",
            x: None,
            objective: INF,
            bound: INF,
            search_bound: INF,
            nodes: 0,
            open_nodes: 0,
            unresolved: 0,
            root_bound: INF,
            counters: Counters::default(),
            refused: 0,
            start_accepted: false,
            presolved: shape,
            presolve: "infeasible",
            seconds: 0.0,
        };
        return Ok(finish(empty, "infeasible", (0, 0, 0, took)));
    }
    let arrays = cleaned(presolved.arrays());
    let held = (arrays.row_lower.len(), arrays.cost.len(), arrays.val.len(), took);
    if let (true, Some(events)) = (options.verbose, events) {
        let _ = events.send(Event::Line(format!(
            "Presolve: {} rows, {} columns, {} nonzeros -> {}, {}, {} ({took:.2}s)",
            shape.0, shape.1, shape.2, held.0, held.1, held.2
        )));
    }
    let name = if arrays.cost.is_empty() { "empty" } else { "reduced" };
    let out = search_given(Some(presolved), arrays, start.as_ref());
    if out.refused > 0 && matches!(out.status, "optimal" | "infeasible") {
        // A point was lost on the way back, so the end proves nothing.
        let from = out.x.or(start.clone());
        return Ok(finish(search_given(None, given.clone(), from.as_ref()), "failed", held));
    }
    Ok(finish(out, name, held))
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
