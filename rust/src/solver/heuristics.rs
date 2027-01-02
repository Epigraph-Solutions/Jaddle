//! The search for points: a feasibility jump beside the root, 1-opt on every
//! new point, and between the tree's nodes, within a share of its time, dives
//! from the root's LP and sub-MIPs of a neighbourhood, which this solver
//! solves too.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::model::Problem;
use super::search::{Options, Search, solve};
use super::tree::{RC_TOL, ROUNDOFF};
use crate::common::{Ix, Rng};
use crate::jump::{self, Sparse};
use crate::presolve::Arrays;
use crate::simplex::dual::SimplexSolver;
use crate::simplex::matrix::TreeLp;
use crate::simplex::plunge::PropEngine;
use crate::simplex::tree::solve_node;

const INF: f64 = f64::INFINITY;
/// The heuristics' share of the tree's thread seconds, without a point and
/// with one. What they find raises the second, and what they miss lowers it.
const SHARE_WITHOUT: f64 = 0.25;
const SHARE: f64 = 0.1;
const LEAST_SHARE: f64 = 0.03;
/// A jump's most seconds: after the root on one thread, and in the tree.
const JUMP_SECONDS: f64 = 0.5;
const JUMP_GAIN: f64 = 1e-3;
const SUB_NODES: usize = 500;
/// The most seconds of one sub-MIP or dive.
const MOST_SECONDS: f64 = 20.0;
const SUB_GAP: f64 = 1e-3;
/// How near an integer an LP's value counts as whole.
const WHOLE: f64 = 1e-6;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Jump,
    /// Dives: to the nearest integer, along the fewest locks, by
    /// pseudocosts, to the incumbent.
    Fractional,
    Locks,
    Pseudocost,
    Guided,
    /// Sub-MIPs: whole LP values fixed; those the incumbent shares; the
    /// incumbent but for random columns, or for columns that share rows.
    Rens,
    Rins,
    Random,
    Near,
}

const KINDS: [Kind; 9] = [
    Kind::Fractional, Kind::Rens, Kind::Jump, Kind::Locks, Kind::Pseudocost, Kind::Rins,
    Kind::Near, Kind::Guided, Kind::Random,
];

impl Kind {
    fn needs_point(self) -> bool {
        matches!(self, Kind::Guided | Kind::Rins | Kind::Random | Kind::Near)
    }

    fn letter(self) -> char {
        match self {
            Kind::Jump => 'J',
            Kind::Rens => 'E',
            Kind::Rins => 'R',
            Kind::Random | Kind::Near => 'N',
            _ => 'D',
        }
    }
}

struct Arm {
    calls: usize,
    wins: f64,
    /// The part of the free integers a sub-MIP fixes.
    rate: f64,
}

/// What the heuristics have had and done.
pub struct Ledger {
    arms: Vec<Arm>,
    began: Option<Instant>,
    running: usize,
    pub calls: usize,
    pub wins: usize,
    pub seconds: f64,
}

impl Default for Ledger {
    fn default() -> Self {
        Ledger {
            arms: KINDS.iter().map(|_| Arm { calls: 0, wins: 0.0, rate: 0.8 }).collect(),
            began: None,
            running: 0,
            calls: 0,
            wins: 0,
            seconds: 0.0,
        }
    }
}

/// A turn given to a worker.
pub struct Turn {
    arm: usize,
    seconds: f64,
    rate: f64,
    seed: u64,
}

/// The model's columns.
pub struct Columns {
    ptr: Vec<i64>,
    row: Vec<i64>,
    val: Vec<f64>,
}

impl Columns {
    pub fn of(a: &Arrays) -> Self {
        let n = a.cost.len();
        let mut ptr = vec![0i64; n + 1];
        for &j in &a.idx {
            ptr[j as usize + 1] += 1;
        }
        for j in 0..n {
            ptr[j + 1] += ptr[j];
        }
        let mut next = ptr.clone();
        let (mut row, mut val) = (vec![0i64; a.val.len()], vec![0.0; a.val.len()]);
        for i in 0..a.row_lower.len() {
            for k in a.ptr[i]..a.ptr[i + 1] {
                let at = &mut next[a.idx[k] as usize];
                (row[*at as usize], val[*at as usize]) = (i as i64, a.val[k]);
                *at += 1;
            }
        }
        Columns { ptr, row, val }
    }

    fn of_column(&self, j: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        (self.ptr[j] as usize..self.ptr[j + 1] as usize).map(|k| (self.row[k] as usize, self.val[k]))
    }
}

/// Moves `x`'s integers one at a time as far as the rows let them go in the
/// direction that costs less, the dearest first. Returns whether any moved.
pub fn one_opt(a: &Arrays, columns: &Columns, x: &mut [f64]) -> bool {
    let mut order: Vec<usize> = (0..x.len())
        .filter(|&j| a.integer[j] && a.cost[j] != 0.0 && a.lower[j] < a.upper[j])
        .collect();
    order.sort_by(|&i, &j| a.cost[j].abs().total_cmp(&a.cost[i].abs()));
    let mut act: Vec<f64> = (0..a.row_lower.len())
        .map(|i| (a.ptr[i]..a.ptr[i + 1]).map(|k| a.val[k] * x[a.idx[k] as usize]).sum())
        .collect();
    let mut any = false;
    for _ in 0..3 {
        let mut moved = false;
        for &j in &order {
            let way = -a.cost[j].signum();
            let mut room = if way > 0.0 { a.upper[j] - x[j] } else { x[j] - a.lower[j] };
            for (i, v) in columns.of_column(j) {
                if room < 1.0 {
                    break;
                }
                let d = v * way;
                let side = if d > 0.0 { a.row_upper[i] - act[i] } else { act[i] - a.row_lower[i] };
                room = room.min((side + 1e-9 * (1.0 + act[i].abs())) / d.abs());
            }
            let step = room.floor();
            if step >= 1.0 && step.is_finite() {
                x[j] += way * step;
                for (i, v) in columns.of_column(j) {
                    act[i] += v * way * step;
                }
                moved = true;
            }
        }
        any |= moved;
        if !moved {
            break;
        }
    }
    any
}

/// The model as the jump takes it: each row scaled to a largest entry of 1,
/// and the objective as the last row.
pub struct JumpModel {
    ptr: Vec<i64>,
    idx: Vec<i64>,
    val: Vec<f64>,
    columns: Columns,
    lower: Vec<f64>,
    upper: Vec<f64>,
    tol: Vec<f64>,
    scale: f64,
}

impl JumpModel {
    fn of(problem: &Problem, feas_tol: f64) -> Self {
        let a = &problem.arrays;
        let mut all = a.clone();
        let m = a.row_lower.len();
        for j in (0..a.cost.len()).filter(|&j| a.cost[j] != 0.0) {
            all.idx.push(j as u32);
            all.val.push(a.cost[j]);
        }
        all.ptr.push(all.idx.len());
        all.row_lower.push(-INF);
        all.row_upper.push(INF);
        let (mut tol, mut scale) = (Vec::with_capacity(m + 1), 1.0);
        for i in 0..=m {
            let at = all.ptr[i]..all.ptr[i + 1];
            let most = all.val[at.clone()].iter().fold(0.0_f64, |s, v| s.max(v.abs()));
            scale = if most > 0.0 { 1.0 / most } else { 1.0 };
            all.val[at].iter_mut().for_each(|v| *v *= scale);
            let side = [all.row_lower[i], all.row_upper[i]]
                .iter()
                .filter(|v| v.is_finite())
                .fold(INF, |s, v| s.min(v.abs()));
            let side = if side.is_finite() { side } else { 0.0 };
            tol.push(0.5 * feas_tol * (1.0 + side) * scale);
            all.row_lower[i] *= scale;
            all.row_upper[i] *= scale;
        }
        JumpModel {
            columns: Columns::of(&all),
            ptr: all.ptr.iter().map(|&p| p as i64).collect(),
            idx: all.idx.iter().map(|&j| j as i64).collect(),
            val: all.val,
            lower: all.row_lower,
            upper: all.row_upper,
            tol,
            scale,
        }
    }
}

/// Jumps from `x` (rounded) until `over`, the time, or its moves are spent,
/// and offers the best point reached. Returns its value.
fn jump_from(search: &Search, model: &JumpModel, x: &[f64], seed: u64, seconds: f64, over: &AtomicBool) -> Option<f64> {
    let a = &search.problem.arrays;
    let mut x: Vec<f64> = (0..x.len())
        .map(|j| {
            let v = if a.integer[j] { x[j].round() } else { x[j] };
            v.max(a.lower[j]).min(a.upper[j])
        })
        .collect();
    let m = model.lower.len();
    let (mut weights, mut upper, mut best) = (vec![1.0; m], model.upper.clone(), x.clone());
    let (cutoff, _) = search.live.get();
    if cutoff.is_finite() {
        upper[m - 1] = cutoff * model.scale;
    }
    let md = jump::Model {
        rows: Sparse { ptr: Ix::I64(&model.ptr), idx: Ix::I64(&model.idx), val: &model.val },
        cols: Sparse {
            ptr: Ix::I64(&model.columns.ptr),
            idx: Ix::I64(&model.columns.row),
            val: &model.columns.val,
        },
        row_lower: &model.lower,
        tol: &model.tol,
        lower: &a.lower,
        upper: &a.upper,
        is_int: &a.integer,
    };
    let until = Instant::now() + Duration::from_secs_f64(seconds.min(search.seconds_left()).max(0.0));
    let halt = || over.load(Ordering::Relaxed) || search.stop.load(Ordering::Relaxed) || Instant::now() >= until;
    let step = if search.problem.step > 0.0 { search.problem.step } else { 1e-6 };
    // Beside the root it costs nothing; alone it holds the root up.
    let moves = if search.threads() > 1 { 20_000 } else { 4_000 } + 20 * x.len() as i64;
    let out = jump::run_k(
        md, &mut x, &mut weights, &mut upper, moves, seed, m as i64 - 1, step * model.scale,
        JUMP_GAIN, &mut best, halt,
    );
    // It offers even a point found as the root ended.
    if out.found { search.offer(&best, 'J') } else { None }
}

/// The jump before the tree, until `over`: from the bound nearest to zero,
/// then from the cheapest, then from random points.
pub fn jump_root(search: &Search, seed: u64, seconds: f64, over: &AtomicBool) {
    let a = &search.problem.arrays;
    let model = JumpModel::of(search.problem, search.options.feas_tol);
    let began = Instant::now();
    let mut rng = Rng::new(seed);
    for turn in seed.. {
        let left = seconds - began.elapsed().as_secs_f64();
        if over.load(Ordering::Relaxed) || left <= 0.0 || search.stopped() {
            return;
        }
        let x: Vec<f64> = (0..a.cost.len())
            .map(|j| {
                let (lo, up) = (a.lower[j], a.upper[j]);
                let near = 0.0_f64.max(lo).min(up);
                let cheap = if a.cost[j] > 0.0 { lo } else if a.cost[j] < 0.0 { up } else { near };
                match turn {
                    0 => near,
                    1 if cheap.is_finite() => cheap,
                    1 => near,
                    _ if lo.is_finite() && up.is_finite() => lo + (up - lo) * rng.random(),
                    _ => near,
                }
            })
            .collect();
        let found = jump_from(search, &model, &x, turn, left.min(1e6), over).is_some();
        if search.threads() == 1 && (found || turn >= 1) || turn >= seed + 20 {
            return;
        }
    }
}

/// On one thread the jump would hold up the root, so it has its turn after
/// it, for as long as the root took, when there is no point yet.
pub fn jump_after_root(search: &Search) {
    let root_seconds = {
        let state = search.lock();
        if state.done || state.incumbent.is_some() {
            return;
        }
        state.counters.root_seconds
    };
    jump_root(search, 0, root_seconds.clamp(0.02, JUMP_SECONDS), &AtomicBool::new(false));
}

/// A turn for a heuristic, if their share of the time allows one.
pub fn turn(search: &Search, root_seconds: f64, with_point: bool) -> Option<Turn> {
    let mut ledger = search.ledger.lock().unwrap();
    let threads = search.threads();
    if !search.options.heuristics || ledger.running >= (threads / 2).max(1) {
        return None;
    }
    let tree = ledger.began.get_or_insert_with(Instant::now).elapsed().as_secs_f64();
    let share = if with_point {
        let (wins, calls) = (ledger.wins as f64, ledger.calls as f64);
        (SHARE * (1.0 + 3.0 * wins) / (1.0 + 0.2 * calls)).clamp(LEAST_SHARE, SHARE)
    } else {
        SHARE_WITHOUT
    };
    if ledger.seconds >= root_seconds + share * threads as f64 * tree {
        return None;
    }
    // Each in turn, then mostly the ones that found something.
    let calls = ledger.calls;
    let mut rng = Rng::new(0xD1CE + calls as u64);
    let able = (0..KINDS.len()).filter(|&k| with_point || !KINDS[k].needs_point());
    let arm = able.max_by(|&i, &j| {
        let worth = |k: usize| {
            let arm = &ledger.arms[k];
            if arm.calls == 0 {
                return 10.0 - k as f64;
            }
            (arm.wins + 0.5) / (arm.calls as f64 + 1.0)
                + (0.3 * (1.0 + calls as f64).ln() / arm.calls as f64).sqrt()
        };
        worth(i).total_cmp(&worth(j))
    })?;
    ledger.running += 1;
    ledger.calls += 1;
    ledger.arms[arm].calls += 1;
    Some(Turn {
        arm,
        seconds: (root_seconds + 0.05 * tree).clamp(0.02, MOST_SECONDS),
        rate: ledger.arms[arm].rate,
        seed: rng.next_u64(),
    })
}

/// How a sub-MIP went, for its next fixing rate.
enum Went {
    /// It was searched through: too much was fixed.
    Through,
    /// It ran out of nodes or time: too little was.
    Out,
    Other,
}

/// A worker's turn, with its own solver and propagation. The solver's basis is
/// gone after it.
pub fn run(search: &Search, turn: Turn, solver: &mut SimplexSolver, prop: &mut PropEngine, lp: &Arc<TreeLp>) {
    let began = Instant::now();
    let kind = KINDS[turn.arm];
    let before = search.live.get().0;
    let mut rng = Rng::new(turn.seed);
    let (value, went) = match kind {
        Kind::Jump => {
            let x = search.lock().root_x.clone();
            let value = x.and_then(|x| {
                let model = search.jump_model.get_or_init(|| {
                    JumpModel::of(search.problem, search.options.feas_tol)
                });
                let seconds = turn.seconds.min(JUMP_SECONDS);
                jump_from(search, model, &x, turn.seed, seconds, &search.halt)
            });
            (value, Went::Other)
        }
        Kind::Rens | Kind::Rins | Kind::Random | Kind::Near => sub_mip(search, kind, &turn, &mut rng),
        _ => {
            (dive(search, kind, &turn, solver, prop, lp), Went::Other)
        }
    };
    let won = value.is_some_and(|value| value < before);
    let mut ledger = search.ledger.lock().unwrap();
    ledger.running -= 1;
    ledger.seconds += began.elapsed().as_secs_f64();
    ledger.wins += won as usize;
    let arm = &mut ledger.arms[turn.arm];
    arm.wins += won as usize as f64;
    match went {
        Went::Through => arm.rate = (arm.rate - 0.1).max(0.1),
        Went::Out => arm.rate = (arm.rate + 0.1).min(0.95),
        _ => {}
    }
}

/// The model with some of its integers fixed, for `solve`.
fn sub_mip(search: &Search, kind: Kind, turn: &Turn, rng: &mut Rng) -> (Option<f64>, Went) {
    let (root, root_x, best, cutoff) = {
        let state = search.lock();
        let best = state.incumbent.as_ref().map(|held| held.1.clone());
        (Arc::clone(&state.root), state.root_x.clone(), best, state.cutoff)
    };
    let Some(x) = root_x else { return (None, Went::Other) };
    let mut arrays = search.problem.arrays.clone();
    arrays.lower.copy_from_slice(&root.lower);
    arrays.upper.copy_from_slice(&root.upper);
    let free: Vec<usize> =
        (0..x.len()).filter(|&j| arrays.integer[j] && root.lower[j] < root.upper[j]).collect();
    if free.is_empty() {
        return (None, Went::Other);
    }
    let whole = |j: usize| (x[j] - x[j].round()).abs() <= WHOLE;
    let target = ((turn.rate * free.len() as f64) as usize).max(1);
    // The columns to fix, first to last.
    let mut order: Vec<(f64, usize)> = free.iter().map(|&j| (rng.random(), j)).collect();
    let from = match kind {
        Kind::Rens => {
            order.retain(|&(_, j)| whole(j));
            &x
        }
        Kind::Rins => {
            let Some(best) = &best else { return (None, Went::Other) };
            for (key, j) in &mut order {
                *key += (x[*j] - best[*j]).abs().min(1.0) * 2.0;
            }
            best
        }
        Kind::Near => {
            let Some(best) = &best else { return (None, Went::Other) };
            let near = neighbours(search, &free, free.len() - target.min(free.len()), rng);
            order.retain(|&(_, j)| !near[j]);
            best
        }
        _ => {
            let Some(best) = &best else { return (None, Went::Other) };
            best
        }
    };
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    for &(_, j) in order.iter().take(target) {
        let v = from[j].round().max(root.lower[j]).min(root.upper[j]);
        (arrays.lower[j], arrays.upper[j]) = (v, v);
    }
    if kind == Kind::Rens {
        for &j in free.iter().filter(|&&j| !whole(j)) {
            arrays.lower[j] = arrays.lower[j].max(x[j].floor());
            arrays.upper[j] = arrays.upper[j].min(x[j].ceil());
        }
    }
    let own = search.options;
    let options = Options {
        threads: 1,
        seconds: turn.seconds.min(search.seconds_left()),
        max_nodes: SUB_NODES,
        rel_gap: own.rel_gap.max(SUB_GAP),
        cutoff: cutoff.is_finite().then_some(cutoff + search.problem.arrays.offset),
        heuristics: false,
        verbose: false,
        start: None,
        ..own.clone()
    };
    let Ok(out) = solve(arrays, &options, &search.halt, None, None) else { return (None, Went::Other) };
    if let Some(x) = &out.x {
        return (search.offer(x, kind.letter()), Went::Other);
    }
    let went = match out.status {
        "infeasible" | "cutoff" | "optimal" => Went::Through,
        "node_limit" | "time_limit" => Went::Out,
        _ => Went::Other,
    };
    (None, went)
}

/// `count` of the `free` columns, by rows they share from a random one on.
fn neighbours(search: &Search, free: &[usize], count: usize, rng: &mut Rng) -> Vec<bool> {
    let a = &search.problem.arrays;
    let columns = search.columns();
    let (mut is_free, mut near) = (vec![false; a.cost.len()], vec![false; a.cost.len()]);
    free.iter().for_each(|&j| is_free[j] = true);
    let mut seen = vec![false; a.row_lower.len()];
    let mut queue = std::collections::VecDeque::new();
    let mut left = count;
    while left > 0 {
        let Some(j) = queue.pop_front() else {
            let j = free[rng.below(free.len())];
            if !near[j] {
                near[j] = true;
                left -= 1;
                queue.push_back(j);
            }
            continue;
        };
        for (i, _) in columns.of_column(j) {
            let at = a.ptr[i]..a.ptr[i + 1];
            // Rows over much of the model join everything.
            if std::mem::replace(&mut seen[i], true) || at.len() > 50.max(count) {
                continue;
            }
            for k in at {
                let j = a.idx[k] as usize;
                if left > 0 && !near[j] {
                    near[j] = true;
                    left -= is_free[j] as usize;
                    queue.push_back(j);
                }
            }
        }
    }
    near
}

/// Rounds the root LP's fractional integers a few at a time, propagating and
/// solving again. A box that closes is tried once with the first rounded the
/// other way. Returns the value of the point it ends at.
fn dive(
    search: &Search, kind: Kind, turn: &Turn, solver: &mut SimplexSolver, prop: &mut PropEngine,
    lp: &Arc<TreeLp>,
) -> Option<f64> {
    let (root, x, basis, best) = {
        let state = search.lock();
        let best = state.incumbent.as_ref().map(|held| held.1.clone());
        (Arc::clone(&state.root), state.root_x.clone(), state.root_basis.clone(), best)
    };
    let (Some(mut x), Some(basis)) = (x, basis) else { return None };
    let until = Instant::now() + Duration::from_secs_f64(turn.seconds);
    let is_int = &search.problem.arrays.integer;
    let tol = search.options.feas_tol;
    let history = (kind == Kind::Pseudocost).then(|| search.history.lock().unwrap().snapshot());
    solver.set_cuts(None);
    let (mut lower, mut upper) = (root.lower.clone(), root.upper.clone());
    let mut loaded = false;
    loop {
        let mut open: Vec<(f64, usize, bool)> = (0..x.len())
            .filter(|&j| is_int[j] && lower[j] < upper[j] && (x[j] - x[j].round()).abs() > WHOLE)
            .map(|j| {
                let part = x[j] - x[j].floor();
                let (key, up) = match kind {
                    Kind::Guided => {
                        let to = best.as_ref().map_or(x[j].round(), |b| b[j]);
                        ((x[j] - to).abs(), to > x[j])
                    }
                    Kind::Locks => {
                        let (down, up) = search.locks()[j];
                        match (down, up) {
                            // Free to go one way: last, it costs nothing.
                            (0, _) => (1e9 + part, false),
                            (_, 0) => (1e9 + 1.0 - part, true),
                            _ if down == up => (down as f64 + part.min(1.0 - part), part > 0.5),
                            _ => (down.min(up) as f64 + part.min(1.0 - part), up < down),
                        }
                    }
                    Kind::Pseudocost => {
                        let h = history.as_ref().expect("read above");
                        let rate = |d: usize| h.pc_sum[d][j] / (h.pc_count[d][j] as f64).max(1.0);
                        let (down, up) = (rate(0) * part, rate(1) * (1.0 - part));
                        let to_up = if (down - up).abs() > 1e-9 { up < down } else { part > 0.5 };
                        let gain = (1.0 + down.max(up)) / (1.0 + down.min(up));
                        (-gain + part.min(1.0 - part), to_up)
                    }
                    _ => (part.min(1.0 - part), part > 0.5),
                };
                (key, j, up)
            })
            .collect();
        if open.is_empty() {
            return search.offer(&x, kind.letter());
        }
        open.sort_by(|a, b| a.0.total_cmp(&b.0));
        let held = (lower.clone(), upper.clone());
        let most = (open.len() / 8).max(1);
        let mut solved = None;
        for flip in [false, true] {
            let mut empty = false;
            for (k, &(_, j, up)) in open.iter().take(if flip { 1 } else { most }).enumerate() {
                let (floor, up) = (x[j].floor(), up != flip);
                let before = (k > 0).then(|| (lower.clone(), upper.clone()));
                if up { lower[j] = lower[j].max(floor + 1.0) } else { upper[j] = upper[j].min(floor) }
                empty = lower[j] > upper[j]
                    || prop.propagate_changed(lp, is_int, &mut lower, &mut upper, &[j], tol);
                if empty {
                    // The ones before it stand.
                    if let Some(before) = before {
                        (lower, upper) = before;
                        empty = false;
                    }
                    break;
                }
            }
            if !empty {
                let left = (until - Instant::now().min(until)).as_secs_f64().min(search.seconds_left());
                if left <= 0.0 || search.halt.load(Ordering::Relaxed) {
                    return None;
                }
                let cutoff = search.live.get().0;
                let limit = cutoff.is_finite().then_some((cutoff, ROUNDOFF, RC_TOL));
                let from = if loaded && solver.has_basis { None } else { Some(&basis) };
                let out = solve_node(solver, from, &lower, &upper, is_int, 1_000_000, left, limit);
                loaded = true;
                match out.status {
                    "optimal" if out.obj < cutoff => {
                        solved = out.x;
                        break;
                    }
                    "optimal" | "infeasible" | "cutoff" => {}
                    _ => return None,
                }
            }
            (lower, upper) = held.clone();
        }
        let Some(next) = solved else { return None };
        x = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_opt_takes_the_dearest_first() {
        // max 3a + 2b + c, 2a + 2b + c <= 3: a, then c.
        let a = Arrays {
            ptr: vec![0, 3],
            idx: vec![0, 1, 2],
            val: vec![2.0, 2.0, 1.0],
            row_lower: vec![-INF],
            row_upper: vec![3.0],
            lower: vec![0.0; 3],
            upper: vec![1.0; 3],
            cost: vec![-3.0, -2.0, -1.0],
            integer: vec![true; 3],
            offset: 0.0,
        };
        let mut x = vec![0.0; 3];
        assert!(one_opt(&a, &Columns::of(&a), &mut x));
        assert_eq!(x, [1.0, 0.0, 1.0]);
        assert!(!one_opt(&a, &Columns::of(&a), &mut x));
    }
}
