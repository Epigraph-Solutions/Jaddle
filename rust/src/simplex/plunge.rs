//! GIL-free multi-step plunge engine (`run_plunge`) and lazy-activity
//! incremental bound propagator (`PropEngine`) operating directly on `TreeLp`.
//!
//! Executes up to `max_steps` consecutive lean-tree plunge nodes purely in
//! Rust (LP solve -> fused exact_side_bound + local RC fixing -> lazy
//! incremental propagation -> warm-DSE strong branching -> hybrid variable
//! selection -> child propagation -> plunge), touching Python and the global
//! search lock only once per plunge batch instead of 4-5 times per node.

use std::sync::Mutex;
use std::time::Instant;

use crate::simplex::dual::{CompactBasis, SimplexSolver, HS_BASIC};
use crate::simplex::matrix::TreeLp;
use crate::simplex::node_cuts::{self, CutPace, CutRows};
use crate::simplex::tree;

const INF: f64 = f64::INFINITY;
const ROUND_SLACK: f64 = 1e-6;
const CONFL_W: f64 = 1e-2;
const CUTOFF_W: f64 = 1e-4;
const INFER_W: f64 = 1e-4;

#[inline(always)]
fn contributions(a: f64, lo: f64, up: f64) -> (f64, f64) {
    if a > 0.0 {
        (a * lo, a * up)
    } else {
        (a * up, a * lo)
    }
}

#[inline(always)]
fn round_bound(bound: f64, step: f64) -> f64 {
    if step <= 0.0 || !bound.is_finite() {
        return bound;
    }
    let q = bound / step;
    let margin = 1e-6 + 1e-9 * q.abs();
    // A margin of a step or more: rounding could only lower the bound.
    if margin >= 1.0 { bound } else { step * (q - margin).ceil() }
}

/// Rows `a_i x <= ub_i` (the first `n_eq` are equalities) in both orders:
/// what `PropEngine` propagates.
#[derive(Clone, Copy)]
pub struct RowsView<'a> {
    pub m: usize,
    pub n_eq: usize,
    pub ub: &'a [f64],
    pub csr_ptr: &'a [usize],
    pub csr_idx: &'a [u32],
    pub csr_val: &'a [f64],
    pub csc_ptr: &'a [usize],
    pub csc_idx: &'a [u32],
    pub csc_val: &'a [f64],
}

impl<'a> RowsView<'a> {
    pub fn of_lp(lp: &'a TreeLp) -> Self {
        RowsView {
            m: lp.m,
            n_eq: lp.n_eq,
            ub: &lp.b,
            csr_ptr: &lp.csr_ptr,
            csr_idx: &lp.csr_idx,
            csr_val: &lp.csr_val,
            csc_ptr: &lp.csc_ptr,
            csc_idx: &lp.csc_idx,
            csc_val: &lp.csc_val,
        }
    }
}

/// The conflict pool's rows `coef x <= offset (+ cutoff if objective)`
/// (`ConflictPool`), immutable and shared by the worker threads.
pub struct ConflictRows {
    pub n: usize,
    pub offset: Vec<f64>,
    pub objective: Vec<bool>,
    csr_ptr: Vec<usize>,
    csr_idx: Vec<u32>,
    csr_val: Vec<f64>,
    csc_ptr: Vec<usize>,
    csc_idx: Vec<u32>,
    csc_val: Vec<f64>,
}

impl ConflictRows {
    /// From CSR; `None` when the arrays do not fit together.
    pub fn new(
        n: usize,
        csr_ptr: Vec<usize>,
        csr_idx: Vec<u32>,
        csr_val: Vec<f64>,
        offset: Vec<f64>,
        objective: Vec<bool>,
    ) -> Option<Self> {
        let m = offset.len();
        let nnz = csr_val.len();
        if csr_ptr.len() != m + 1
            || csr_ptr[0] != 0
            || csr_ptr[m] != nnz
            || csr_ptr.windows(2).any(|w| w[0] > w[1])
            || csr_idx.len() != nnz
            || objective.len() != m
            || csr_idx.iter().any(|&j| j as usize >= n)
        {
            return None;
        }
        let mut csc_ptr = vec![0usize; n + 1];
        for &j in &csr_idx {
            csc_ptr[j as usize + 1] += 1;
        }
        for j in 0..n {
            csc_ptr[j + 1] += csc_ptr[j];
        }
        let mut next = csc_ptr.clone();
        let mut csc_idx = vec![0u32; nnz];
        let mut csc_val = vec![0.0; nnz];
        for i in 0..m {
            for k in csr_ptr[i]..csr_ptr[i + 1] {
                let slot = &mut next[csr_idx[k] as usize];
                csc_idx[*slot] = i as u32;
                csc_val[*slot] = csr_val[k];
                *slot += 1;
            }
        }
        Some(ConflictRows {
            n, offset, objective, csr_ptr, csr_idx, csr_val, csc_ptr, csc_idx, csc_val,
        })
    }

    /// The right-hand sides under `cutoff`.
    pub fn upper(&self, cutoff: f64) -> Vec<f64> {
        self.offset
            .iter()
            .zip(&self.objective)
            .map(|(&o, &obj)| if obj { o + cutoff } else { o })
            .collect()
    }

    pub fn view<'a>(&'a self, ub: &'a [f64]) -> RowsView<'a> {
        RowsView {
            m: self.offset.len(),
            n_eq: 0,
            ub,
            csr_ptr: &self.csr_ptr,
            csr_idx: &self.csr_idx,
            csr_val: &self.csr_val,
            csc_ptr: &self.csc_ptr,
            csc_idx: &self.csc_idx,
            csc_val: &self.csc_val,
        }
    }
}

/// A single bound deduction recorded by `PropEngine` for 1-UIP / cut-based
/// conflict analysis.
#[derive(Clone, Copy, Debug)]
pub struct Deduction {
    pub var: usize,
    pub is_lower: bool,
    pub row: usize,
    pub row_is_upper: bool,
}

/// Snapshot of a propagation conflict (initial box before propagation plus the
/// deduction trail and failing row).
#[derive(Clone, Debug)]
pub struct PropConflict {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub trail: Vec<Deduction>,
    pub conflict_row: usize,
    pub conflict_is_upper: bool,
    pub wipeout_var: Option<usize>,
}

/// Reusable lazy-activity incremental bound propagator over a `RowsView`.
/// Only computes row activities for rows actually touched by changed variables
/// (timestamp-guarded), avoiding full O(nnz) scans on sparse branchings.
pub struct PropEngine {
    min_act: Vec<f64>,
    max_act: Vec<f64>,
    n_min_inf: Vec<i32>,
    n_max_inf: Vec<i32>,
    /// The row's largest `|a| (up - lo)` when its activity was summed. Boxes
    /// only shrink within a call, so it stays an upper bound.
    span: Vec<f64>,
    act_stamp: Vec<u32>,
    cur_stamp: u32,
    queued: Vec<u32>,
    q_stamp: u32,
    ring: Vec<usize>,
    /// The columns the last call tightened and the rows that did it (or
    /// closed the box), in order, with repeats.
    pub moved: Vec<usize>,
    pub acted: Vec<usize>,
    /// Ordered reason trail of bound deductions from the last call.
    pub trail: Vec<Deduction>,
    /// `(row, row_is_upper, wipeout_var)` when the last call returned infeasible.
    pub conflict_row: Option<(usize, bool, Option<usize>)>,
    /// Since the engine was made: the nonzeros visited, and the seconds in
    /// `propagate_changed`.
    pub work: usize,
    pub seconds: f64,
}

impl PropEngine {
    pub fn new(m: usize) -> Self {
        PropEngine {
            min_act: vec![0.0; m],
            max_act: vec![0.0; m],
            n_min_inf: vec![0; m],
            n_max_inf: vec![0; m],
            span: vec![0.0; m],
            act_stamp: vec![0; m],
            cur_stamp: 1,
            queued: vec![0; m],
            q_stamp: 1,
            ring: vec![0; m.max(1)],
            moved: Vec::new(),
            acted: Vec::new(),
            trail: Vec::new(),
            conflict_row: None,
            work: 0,
            seconds: 0.0,
        }
    }

    pub fn resize(&mut self, m: usize) {
        if self.min_act.len() != m {
            self.min_act.resize(m, 0.0);
            self.max_act.resize(m, 0.0);
            self.n_min_inf.resize(m, 0);
            self.n_max_inf.resize(m, 0);
            self.span.resize(m, 0.0);
            self.act_stamp.resize(m, 0);
            self.act_stamp.fill(0);
            self.cur_stamp = 1;
            self.queued.resize(m, 0);
            self.queued.fill(0);
            self.q_stamp = 1;
            self.ring.resize(m.max(1), 0);
        }
    }

    #[inline]
    fn compute_row_act(&mut self, lp: &RowsView<'_>, i: usize, lower: &[f64], upper: &[f64]) {
        let mut mn = 0.0_f64;
        let mut mx = 0.0_f64;
        let mut nmn = 0i32;
        let mut nmx = 0i32;
        let mut span = 0.0_f64;
        for k in lp.csr_ptr[i]..lp.csr_ptr[i + 1] {
            let a = lp.csr_val[k];
            let j = lp.csr_idx[k] as usize;
            let (cmin, cmax) = contributions(a, lower[j], upper[j]);
            span = span.max(cmax - cmin);
            if cmin.is_finite() {
                mn += cmin;
            } else {
                nmn += 1;
            }
            if cmax.is_finite() {
                mx += cmax;
            } else {
                nmx += 1;
            }
        }
        self.min_act[i] = mn;
        self.max_act[i] = mx;
        self.n_min_inf[i] = nmn;
        self.n_max_inf[i] = nmx;
        self.span[i] = span;
        self.act_stamp[i] = self.cur_stamp;
    }

    /// Incrementally propagate `lp`'s rows starting from `changed` columns.
    /// Mutates `lower`/`upper` in place. Returns `true` if infeasible.
    #[allow(clippy::too_many_arguments)]
    pub fn propagate_changed(
        &mut self,
        lp: &TreeLp,
        is_int: &[bool],
        lower: &mut [f64],
        upper: &mut [f64],
        changed: &[usize],
        tol: f64,
    ) -> bool {
        let t0 = Instant::now();
        let closed =
            self.propagate_rows(&RowsView::of_lp(lp), is_int, lower, upper, changed, false, 20, tol);
        self.seconds += t0.elapsed().as_secs_f64();
        closed
    }

    /// `propagate_changed` over any rows; `all_rows` starts from every row
    /// instead of those of the `changed` columns. Stops after about
    /// `passes` visits of every nonzero.
    #[allow(clippy::too_many_arguments)]
    pub fn propagate_rows(
        &mut self,
        lp: &RowsView<'_>,
        is_int: &[bool],
        lower: &mut [f64],
        upper: &mut [f64],
        changed: &[usize],
        all_rows: bool,
        passes: usize,
        tol: f64,
    ) -> bool {
        self.moved.clear();
        self.acted.clear();
        self.trail.clear();
        self.conflict_row = None;
        let m = lp.m;
        if m == 0 || (changed.is_empty() && !all_rows) {
            for &j in changed {
                if lower[j] > upper[j] + tol * (1.0 + upper[j].abs()) {
                    return true;
                }
            }
            return false;
        }
        self.resize(m);

        for &j in changed {
            if lower[j] > upper[j] && is_int[j] {
                return true;
            }
            if lower[j] > upper[j] + tol * (1.0 + upper[j].abs()) {
                return true;
            }
        }

        // Advance stamps (O(1) reset of lazy activity cache and queue flags).
        self.cur_stamp = self.cur_stamp.wrapping_add(1);
        if self.cur_stamp == 0 {
            self.act_stamp.fill(0);
            self.cur_stamp = 1;
        }
        self.q_stamp = self.q_stamp.wrapping_add(1);
        if self.q_stamp == 0 {
            self.queued.fill(0);
            self.q_stamp = 1;
        }

        let mut head = 0usize;
        let mut tail = 0usize;
        let rlen = self.ring.len();
        if all_rows {
            for i in 0..m {
                self.queued[i] = self.q_stamp;
                self.ring[i] = i;
            }
            tail = m;
        }
        for &j in changed {
            for k in lp.csc_ptr[j]..lp.csc_ptr[j + 1] {
                let i = lp.csc_idx[k] as usize;
                if self.queued[i] != self.q_stamp {
                    self.queued[i] = self.q_stamp;
                    self.ring[tail % rlen] = i;
                    tail += 1;
                }
            }
        }

        let max_work = (passes * lp.csc_val.len()).max(1024);
        let mut work = 0usize;

        while head < tail && work < max_work {
            let i = self.ring[head % rlen];
            head += 1;
            self.queued[i] = 0;

            if self.act_stamp[i] != self.cur_stamp {
                self.compute_row_act(lp, i, lower, upper);
            }

            let ru = lp.ub[i];
            let rl = if i < lp.n_eq { ru } else { -INF };
            if self.n_min_inf[i] == 0 && self.min_act[i] > ru + tol * (1.0 + ru.abs()) {
                self.acted.push(i);
                self.conflict_row = Some((i, true, None));
                return true;
            }
            if self.n_max_inf[i] == 0 && self.max_act[i] < rl - tol * (1.0 + rl.abs()) {
                self.acted.push(i);
                self.conflict_row = Some((i, false, None));
                return true;
            }

            // No column can move when each fits in the row's room: the scan
            // and its divisions are most of the cost on dense rows.
            if self.n_min_inf[i] == 0
                && self.span[i] <= ru - self.min_act[i]
                && (rl == -INF
                    || (self.n_max_inf[i] == 0 && self.span[i] <= self.max_act[i] - rl))
            {
                continue;
            }

            self.work += lp.csr_ptr[i + 1] - lp.csr_ptr[i];
            for q in lp.csr_ptr[i]..lp.csr_ptr[i + 1] {
                work += 1;
                let j = lp.csr_idx[q] as usize;
                let a = lp.csr_val[q];
                if a == 0.0 {
                    continue;
                }
                let lo = lower[j];
                let up = upper[j];
                let (min_c, max_c) = contributions(a, lo, up);
                let nmin = self.n_min_inf[i];
                let nmax = self.n_max_inf[i];
                let rest_min = if !min_c.is_finite() {
                    if nmin == 1 { self.min_act[i] } else { -INF }
                } else if nmin == 0 {
                    self.min_act[i] - min_c
                } else {
                    -INF
                };
                let rest_max = if !max_c.is_finite() {
                    if nmax == 1 { self.max_act[i] } else { INF }
                } else if nmax == 0 {
                    self.max_act[i] - max_c
                } else {
                    INF
                };
                let mut from_upper = (ru - rest_min) / a;
                let mut from_lower = (rl - rest_max) / a;
                let sign = if a > 0.0 { 1.0 } else { -1.0 };
                if from_upper.is_nan() {
                    from_upper = INF * sign;
                }
                if from_lower.is_nan() {
                    from_lower = -INF * sign;
                }
                let (mut ub, mut lb) = if a > 0.0 {
                    (from_upper, from_lower)
                } else {
                    (from_lower, from_upper)
                };
                if is_int[j] {
                    ub = (ub + ROUND_SLACK).floor();
                    lb = (lb - ROUND_SLACK).ceil();
                }
                let mut new_lo = lo;
                let mut new_up = up;
                if ub.abs() < 1e12 && (!up.is_finite() || ub < up - tol * (1.0 + up.abs())) {
                    new_up = ub;
                }
                if lb.abs() < 1e12 && (!lo.is_finite() || lb > lo + tol * (1.0 + lo.abs())) {
                    new_lo = lb;
                }
                if new_lo == lo && new_up == up {
                    continue;
                }
                self.acted.push(i);
                self.moved.push(j);
                let lo_moved = new_lo > lo;
                let up_moved = new_up < up;
                if new_lo > new_up {
                    if is_int[j] || new_lo > new_up + tol * (1.0 + new_up.abs()) {
                        let cis_up = if lo_moved { a < 0.0 } else { a > 0.0 };
                        self.conflict_row = Some((i, cis_up, Some(j)));
                        lower[j] = new_lo;
                        upper[j] = new_up;
                        return true;
                    }
                    let mid = 0.5 * (new_lo + new_up);
                    new_lo = mid;
                    new_up = mid;
                }
                if lo_moved {
                    self.trail.push(Deduction {
                        var: j,
                        is_lower: true,
                        row: i,
                        row_is_upper: a < 0.0,
                    });
                }
                if up_moved {
                    self.trail.push(Deduction {
                        var: j,
                        is_lower: false,
                        row: i,
                        row_is_upper: a > 0.0,
                    });
                }

                // Update lower/upper and incrementally update any already-computed row activities.
                lower[j] = new_lo;
                upper[j] = new_up;
                for ck in lp.csc_ptr[j]..lp.csc_ptr[j + 1] {
                    let ri = lp.csc_idx[ck] as usize;
                    if self.act_stamp[ri] == self.cur_stamp {
                        let ca = lp.csc_val[ck];
                        let (o_min, o_max) = contributions(ca, lo, up);
                        let (c_min, c_max) = contributions(ca, new_lo, new_up);
                        if o_min.is_finite() {
                            self.min_act[ri] -= o_min;
                        } else {
                            self.n_min_inf[ri] -= 1;
                        }
                        if c_min.is_finite() {
                            self.min_act[ri] += c_min;
                        } else {
                            self.n_min_inf[ri] += 1;
                        }
                        if o_max.is_finite() {
                            self.max_act[ri] -= o_max;
                        } else {
                            self.n_max_inf[ri] -= 1;
                        }
                        if c_max.is_finite() {
                            self.max_act[ri] += c_max;
                        } else {
                            self.n_max_inf[ri] += 1;
                        }
                    }
                    if self.queued[ri] != self.q_stamp {
                        self.queued[ri] = self.q_stamp;
                        self.ring[tail % rlen] = ri;
                        tail += 1;
                    }
                }
            }
        }
        false
    }
}

/// Conflict propagation inside one plunge, within a budget of seconds.
struct ConflictRun<'a> {
    rows: &'a ConflictRows,
    ub: Vec<f64>,
    engine: &'a mut PropEngine,
    budget: f64,
}

impl ConflictRun<'_> {
    /// Propagates the conflict rows over a box: every row, or those of the
    /// `changed` columns. What they tighten goes on through the LP's rows
    /// once. Returns whether the box holds no solution below the cutoff.
    #[allow(clippy::too_many_arguments)]
    fn apply(
        &mut self,
        prop: &mut PropEngine,
        lp: &TreeLp,
        cfg: &PlungeConfig<'_>,
        lower: &mut [f64],
        upper: &mut [f64],
        changed: Option<&[usize]>,
        out: &mut PlungeOutput,
    ) -> bool {
        if out.conflict_seconds >= self.budget {
            return false;
        }
        let t0 = Instant::now();
        let mut closed = self.engine.propagate_rows(
            &self.rows.view(&self.ub),
            cfg.is_int,
            lower,
            upper,
            changed.unwrap_or(&[]),
            changed.is_none(),
            2,
            cfg.prop_tol,
        );
        out.conflict_acted.extend_from_slice(&self.engine.acted);
        out.conflict_tightened += self.engine.moved.len();
        if !closed && cfg.do_propagate && !self.engine.moved.is_empty() {
            closed =
                prop.propagate_changed(lp, cfg.is_int, lower, upper, &self.engine.moved, cfg.prop_tol);
        }
        out.conflict_pruned += closed as usize;
        out.conflict_seconds += t0.elapsed().as_secs_f64();
        closed
    }
}

/// The observations a side a pseudocost needs to go unprobed, once `used` of
/// `quota` strong-branching pivots are spent: `reliable` up to half of them,
/// then falling to one, and one past them. So a column is probed once before
/// it is trusted, however dear the probes: with none past the quota, half of
/// rococoC10's branchings fell to columns no one had tried, and its bound
/// stood still. None without a quota, nor past it while `hunting` for a first
/// point, which wants depth, not a bound.
pub fn strong_reliable(reliable: usize, used: f64, quota: f64, hunting: bool) -> usize {
    if reliable == 0 || quota.is_nan() || quota <= 0.0 || (hunting && used >= quota) {
        return 0;
    }
    let cut = ((used / quota - 0.5) * 2.0).clamp(0.0, 1.0);
    (reliable as f64 - cut * (reliable as f64 - 1.0)).round() as usize
}

pub type BranchInfo = (usize, bool, f64, f64); // (var, down, distance, parent_value)

pub struct PlungeChild {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub bound: f64,
    pub proven: f64,
    pub estimate: f64,
    pub depth: usize,
    pub branch: Option<BranchInfo>,
    pub basis: Option<CompactBasis>,
}

pub struct PlungeFallback {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub bound: f64,
    pub proven: f64,
    pub depth: usize,
    pub branch: Option<BranchInfo>,
    pub basis: Option<CompactBasis>,
    pub is_timeout: bool,
    pub lp_seconds: f64,
}

#[allow(clippy::type_complexity)]
pub struct PlungeOutput {
    pub nodes: usize,
    pub leaves: usize,
    pub plunges: usize,
    pub lps: usize,
    pub lp_seconds: f64,
    pub pivots: usize,
    /// Node LPs that stopped once their duals proved the cutoff.
    pub cutoff_stops: usize,
    /// Rounds of cuts at single nodes (`node_cuts`), and the cuts they added.
    pub node_cut_rounds: usize,
    pub node_cuts: usize,
    pub strong_lps: usize,
    pub strong_seconds: f64,
    pub strong_pivots: usize,
    /// Nodes with unreliable candidates and no budget to strong-branch them.
    pub strong_skipped: usize,
    pub conflict_pruned: usize,
    pub conflict_tightened: usize,
    pub conflict_seconds: f64,
    /// The conflict rows that tightened or closed a box, with repeats.
    pub conflict_acted: Vec<usize>,
    pub infeasible: usize,
    pub prop_infeasible: usize,
    pub rc_fixings: usize,
    pub fixings: usize,

    pub closed_leaves: Vec<(f64, bool, f64)>,
    /// An integral LP point: `(x, bound, rigorous, proven)`, and its node,
    /// for when rounding `x` costs too much to close it.
    pub incumbent: Option<(Vec<f64>, f64, bool, f64)>,
    pub incumbent_node: Option<PlungeChild>,
    pub siblings: Vec<PlungeChild>,
    pub continuation: Option<(PlungeChild, bool)>,
    pub fallback: Option<PlungeFallback>,
    pub last_x: Option<Vec<f64>>,

    pub pc_obs: Vec<(u8, usize, f64)>,
    pub branch_stats: Vec<(usize, u32, u32, u32, u32)>,
    pub farkas_proofs: Vec<(Vec<f64>, Vec<f64>, f64, Vec<f64>)>,
    pub obj_proofs: Vec<(Vec<f64>, Vec<f64>, f64, Vec<f64>)>,
    pub prop_nogoods: Vec<(Vec<f64>, Vec<f64>)>,
    pub prop_conflicts: Vec<PropConflict>,
    pub conflict_boxes: Vec<(Vec<f64>, Vec<f64>)>,
    pub active_cuts: Vec<usize>,
    pub cut_points: Vec<(f64, Vec<f64>)>,
    pub gmi_cuts: Vec<(f64, Vec<(Vec<i64>, Vec<f64>, f64, f64)>)>,
}

/// The search's cutoff, and the bound of a region shown to hold nothing below
/// it, as a pair: threads lower it while others' plunges run. It never rises.
pub struct LiveCutoff(Mutex<(f64, f64)>);

impl Default for LiveCutoff {
    fn default() -> Self {
        LiveCutoff(Mutex::new((INF, INF)))
    }
}

impl LiveCutoff {
    pub fn lower(&self, cutoff: f64, bound: f64) {
        let mut held = self.0.lock().unwrap();
        if cutoff < held.0 {
            *held = (cutoff, bound);
        }
    }

    pub fn get(&self) -> (f64, f64) {
        *self.0.lock().unwrap()
    }
}

#[derive(Clone, Copy)]
pub struct PlungeConfig<'a> {
    pub is_int: &'a [bool],
    pub root_lower: &'a [f64],
    pub root_upper: &'a [f64],
    pub pc_sum_down: &'a [f64],
    pub pc_sum_up: &'a [f64],
    pub pc_cnt_down: &'a [f64],
    pub pc_cnt_up: &'a [f64],
    pub conflict_score: &'a [f64],
    pub branch_cutoffs_down: &'a [f64],
    pub branch_cutoffs_up: &'a [f64],
    pub branch_children_down: &'a [f64],
    pub branch_children_up: &'a [f64],
    pub inference_sum_down: &'a [f64],
    pub inference_sum_up: &'a [f64],
    pub inference_cnt_down: &'a [f64],
    pub inference_cnt_up: &'a [f64],

    pub cutoff: f64,
    pub cutoff_bound: f64,
    pub objective_step: f64,
    pub int_tol: f64,
    pub roundoff: f64,
    pub rc_tol: f64,
    pub prop_tol: f64,
    pub base_ineq: usize,

    pub max_steps: usize,
    pub strong_candidates: usize,
    pub strong_iters: usize,
    pub reliable: usize,
    pub strong_lookahead: usize,
    pub strong_cutoff: bool,
    pub plunge_child_mode: u8, // 0=score, 1=estimate, 2=rounding
    pub do_propagate: bool,
    pub do_conflicts: bool,
    pub want_cuts: bool,
    pub gmi_max_nnz: usize,
    pub gmi_max_cuts: usize,
    pub gmi_min_eff: f64,
    pub node_seconds: f64,
    pub total_seconds: f64,

    /// The conflict pool, the cutoff its objective rows use, and the
    /// seconds this call may spend on it.
    pub conflicts: Option<&'a ConflictRows>,
    pub conflict_cutoff: f64,
    pub conflict_budget: f64,
    /// Strong branching's budget (`strong_reliable`): the search's pivots
    /// so far in node LPs and in strong branching, and the quota
    /// `strong_share * node pivots + strong_free`.
    pub node_pivots: f64,
    pub strong_pivots: f64,
    pub strong_share: f64,
    pub strong_free: f64,
    /// The search has no point yet.
    pub hunting: bool,

    /// Whether nodes are given cuts of their own (`node_cuts`), the pool to
    /// take them from, and the incumbent, which every cut must keep.
    pub node_cuts: bool,
    pub cut_pool: Option<&'a CutRows>,
    pub incumbent: Option<&'a [f64]>,

    /// The cutoff as other threads lower it, read before every node.
    pub live: Option<&'a LiveCutoff>,
    /// The plunge ends after this many seconds (at a whole node), so that
    /// its siblings reach the other threads.
    pub batch_seconds: f64,
}

fn mapped_scores(vals: &[f64], out: &mut [f64]) {
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for &v in vals {
        if v.is_finite() && v > 0.0 {
            sum += v;
            cnt += 1;
        }
    }
    if cnt == 0 {
        out.fill(0.0);
        return;
    }
    let inv_mean = (cnt as f64) / sum;
    for (o, &v) in out.iter_mut().zip(vals.iter()) {
        let p = if v.is_finite() && v > 0.0 { v } else { 0.0 };
        *o = 1.0 - 1.0 / (1.0 + p * inv_mean);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_plunge(
    solver: &mut SimplexSolver,
    prop: &mut PropEngine,
    conflict_prop: &mut PropEngine,
    cut_pace: &mut CutPace,
    init_lower: &[f64],
    init_upper: &[f64],
    init_bound: f64,
    init_proven: f64,
    init_depth: usize,
    init_branch: Option<BranchInfo>,
    init_basis: Option<CompactBasis>,
    init_hot: bool,
    cfg: &PlungeConfig<'_>,
) -> PlungeOutput {
    let started = Instant::now();
    let mut cfg = *cfg;
    let empty = init_lower.iter().zip(init_upper).any(|(l, u)| l > u);
    // The LP a queued basis was made for: the shared one and its own cuts,
    // without those that went slack once they are half of them.
    let init_basis = init_basis.map(|basis| {
        let base_m = solver.base_m();
        let slack = basis.cuts.as_ref().map_or(0, |cuts| {
            let status = &basis.row_status[base_m..base_m + cuts.len()];
            status.iter().filter(|&&s| s == HS_BASIC).count()
        });
        if slack > 0 && 2 * slack >= basis.cuts.as_ref().map_or(0, |cuts| cuts.len()) {
            node_cuts::without_slack_cuts(&basis, base_m)
        } else {
            basis
        }
    });
    if let (Some(basis), false) = (&init_basis, init_hot) {
        if solver.set_cuts(basis.cuts.clone()) {
            prop.resize(solver.lp.m);
        }
    }
    let n = solver.lp.n;
    let m = solver.base_m();
    let n_eq = solver.lp.n_eq;
    let deadline = tree::deadline_in(cfg.total_seconds);

    let mut out = PlungeOutput {
        nodes: 0,
        leaves: 0,
        plunges: 0,
        lps: 0,
        lp_seconds: 0.0,
        pivots: 0,
        cutoff_stops: 0,
        node_cut_rounds: 0,
        node_cuts: 0,
        strong_lps: 0,
        strong_seconds: 0.0,
        strong_pivots: 0,
        strong_skipped: 0,
        conflict_pruned: 0,
        conflict_tightened: 0,
        conflict_seconds: 0.0,
        conflict_acted: Vec::new(),
        infeasible: 0,
        prop_infeasible: 0,
        rc_fixings: 0,
        fixings: 0,
        closed_leaves: Vec::new(),
        incumbent: None,
        incumbent_node: None,
        siblings: Vec::new(),
        continuation: None,
        fallback: None,
        last_x: None,
        pc_obs: Vec::new(),
        branch_stats: Vec::new(),
        farkas_proofs: Vec::new(),
        obj_proofs: Vec::new(),
        prop_nogoods: Vec::new(),
        prop_conflicts: Vec::new(),
        conflict_boxes: Vec::new(),
        active_cuts: Vec::new(),
        cut_points: Vec::new(),
        gmi_cuts: Vec::new(),
    };

    // The root box has closed in on the node since it was queued.
    if empty {
        out.leaves += 1;
        out.closed_leaves.push((
            init_bound.max(cfg.cutoff_bound),
            true,
            init_proven.max(cfg.cutoff_bound),
        ));
        return out;
    }

    // Local mutable copies of pseudocosts so observations made during this
    // plunge immediately improve variable selection on deeper steps.
    let mut pc_sum_d = cfg.pc_sum_down.to_vec();
    let mut pc_sum_u = cfg.pc_sum_up.to_vec();
    let mut pc_cnt_d = cfg.pc_cnt_down.to_vec();
    let mut pc_cnt_u = cfg.pc_cnt_up.to_vec();
    let mut conflicts = cfg.conflicts.map(|rows| ConflictRun {
        rows,
        ub: rows.upper(cfg.conflict_cutoff),
        engine: conflict_prop,
        budget: cfg.conflict_budget,
    });

    let mut cur_lo = init_lower.to_vec();
    let mut cur_up = init_upper.to_vec();
    let mut cur_bound = init_bound;
    let mut cur_proven = init_proven;
    let mut cur_depth = init_depth;
    let mut cur_branch = init_branch;
    let mut cur_basis = init_basis;
    let mut cur_hot = init_hot;

    // Reusable scratch buffers for the plunge loop.
    let mut y_full = vec![0.0_f64; m];
    let mut r_buf = vec![0.0_f64; n];
    let mut rc_moved: Vec<usize> = Vec::with_capacity(64);
    let mut frac_vars: Vec<usize> = Vec::with_capacity(128);
    let mut active_cut_seen = vec![false; m.saturating_sub(n_eq + cfg.base_ineq)];

    let max_steps = cfg.max_steps.max(1);

    // A node from the queue meets the conflicts learned since it was made.
    if let (Some(run), false) = (conflicts.as_mut(), init_hot || init_bound >= cfg.cutoff) {
        if run.apply(prop, &solver.lp, &cfg, &mut cur_lo, &mut cur_up, None, &mut out) {
            out.leaves += 1;
            out.infeasible += 1;
            let floor = cur_bound.max(cfg.cutoff_bound);
            out.closed_leaves.push((floor, true, cur_proven.max(floor)));
            if cfg.do_conflicts {
                out.conflict_boxes.push((init_lower.to_vec(), init_upper.to_vec()));
            }
            return out;
        }
    }

    // The cut rounds the current node has had, and its bound before them.
    let (mut cut_round, mut cut_start) = (0usize, 0.0_f64);
    let mut next_step = 0usize;
    while next_step < max_steps {
        let step = next_step;
        next_step += 1;
        if let Some((cutoff, bound)) = cfg.live.map(|live| live.get()) {
            if cutoff < cfg.cutoff {
                (cfg.cutoff, cfg.cutoff_bound) = (cutoff, bound);
            }
        }
        if cur_bound >= cfg.cutoff {
            out.leaves += 1;
            out.closed_leaves.push((cur_bound, true, cur_proven));
            break;
        }
        if solver.past(deadline) {
            out.fallback = Some(PlungeFallback {
                lower: cur_lo,
                upper: cur_up,
                bound: cur_bound,
                proven: cur_proven,
                depth: cur_depth,
                branch: cur_branch,
                basis: cur_basis,
                is_timeout: true,
                lp_seconds: 0.0,
            });
            break;
        }

        // 1. Solve node LP (reusing hot LU when plunging from parent!).
        let node_sec = match deadline {
            Some(dl) => {
                let rem = dl.saturating_duration_since(Instant::now()).as_secs_f64();
                cfg.node_seconds.min(rem).max(1e-3)
            }
            None => cfg.node_seconds.max(1e-3),
        };
        let t0 = Instant::now();
        let b_arg = if cur_hot { None } else { cur_basis.as_ref() };
        let stop = cfg.cutoff.is_finite().then_some((cfg.cutoff, cfg.roundoff, cfg.rc_tol));
        let res =
            tree::solve_node(solver, b_arg, &cur_lo, &cur_up, cfg.is_int, 100_000, node_sec, stop);
        let lp_dt = t0.elapsed().as_secs_f64();

        let stopped = res.status == "cutoff";
        if stopped || matches!(res.status, "optimal" | "infeasible" | "time_limit") {
            out.lps += 1;
            out.lp_seconds += lp_dt;
            out.pivots += res.pivots;
        }

        if res.status == "infeasible" {
            out.nodes += (cut_round == 0) as usize;
            out.leaves += 1;
            out.infeasible += 1;
            if cfg.do_conflicts {
                if !solver.has_local_cuts() {
                    if let Some((fc, fr)) = solver.last_farkas.take() {
                        out.farkas_proofs.push((cur_lo.clone(), cur_up.clone(), fc, fr));
                    }
                }
                out.conflict_boxes.push((cur_lo, cur_up));
            }
            if let Some((bv, bd, _, _)) = cur_branch {
                out.branch_stats.push((bv, 0, 0, if bd { 1 } else { 0 }, if bd { 0 } else { 1 }));
            }
            let floor = cur_bound.max(cfg.cutoff_bound);
            out.closed_leaves.push((floor, true, cur_proven.max(floor)));
            break;
        }

        if res.status != "optimal" && !stopped {
            out.fallback = Some(PlungeFallback {
                lower: cur_lo,
                upper: cur_up,
                bound: cur_bound,
                proven: cur_proven,
                depth: cur_depth,
                branch: cur_branch,
                basis: if res.status == "time_limit" { res.basis } else { cur_basis },
                is_timeout: res.status == "time_limit",
                lp_seconds: lp_dt,
            });
            break;
        }

        // Optimal, or stopped at the cutoff: then there is no point, and the
        // node closes below on the bound the simplex proved, after its
        // pseudocost (from the dual objective so far, a lower estimate).
        out.cutoff_stops += stopped as usize;
        let x = res.x.unwrap_or_default();
        let y_eq = res.y_eq.unwrap();
        let y_ineq = res.y_ineq.unwrap();
        let node_basis = res.basis;
        let value = res.obj;

        y_full.resize(n_eq + y_ineq.len(), 0.0);
        y_full[..n_eq].copy_from_slice(&y_eq);
        y_full[n_eq..].copy_from_slice(&y_ineq);

        // Track active cut rows for cut aging.
        if !active_cut_seen.is_empty() && y_ineq.len() > cfg.base_ineq {
            for (k, &yv) in y_ineq[cfg.base_ineq..].iter().enumerate() {
                if yv > 1e-9 && k < active_cut_seen.len() && !active_cut_seen[k] {
                    active_cut_seen[k] = true;
                    out.active_cuts.push(k);
                }
            }
        }

        // Fused exact_side_bound + reduced costs + local RC fixing in ONE pass!
        let (constant, raw, rigorous) = solver.lp.exact_bound_and_rc_fix(
            &y_full,
            &mut cur_lo,
            &mut cur_up,
            cfg.is_int,
            cfg.roundoff,
            cfg.rc_tol,
            cfg.cutoff,
            &mut r_buf,
            &mut rc_moved,
        );

        out.nodes += (cut_round == 0) as usize;
        let bound = round_bound(raw, cfg.objective_step)
            .max(cur_bound)
            .max(res.bound.unwrap_or(-INF));
        let proven = if rigorous && raw.is_finite() {
            cur_proven.max(round_bound(raw, cfg.objective_step))
        } else {
            cur_proven
        };

        if let Some((bv, bd, dist, pval)) = cur_branch {
            if cut_round == 0 && dist > 0.0 && pval.is_finite() {
                let gain = (value - pval).max(0.0) / dist;
                if bd {
                    pc_sum_d[bv] += gain;
                    pc_cnt_d[bv] += 1.0;
                    out.pc_obs.push((0, bv, gain));
                } else {
                    pc_sum_u[bv] += gain;
                    pc_cnt_u[bv] += 1.0;
                    out.pc_obs.push((1, bv, gain));
                }
            }
        }

        // Cutoff pruning -> leaf!
        if bound >= cfg.cutoff {
            out.leaves += 1;
            if cfg.do_conflicts {
                if rigorous && !solver.local_cut_active(&y_full) {
                    out.obj_proofs.push((cur_lo.clone(), cur_up.clone(), constant, r_buf.clone()));
                }
                out.conflict_boxes.push((cur_lo, cur_up));
            }
            if let Some((bv, bd, _, _)) = cur_branch {
                out.branch_stats.push((bv, 0, 0, if bd { 1 } else { 0 }, if bd { 0 } else { 1 }));
            }
            out.closed_leaves.push((bound, rigorous || stopped, proven.max(res.bound.unwrap_or(-INF))));
            if !stopped {
                out.last_x = Some(x);
            }
            break;
        }

        // Check integrality.
        frac_vars.clear();
        for j in 0..n {
            if cfg.is_int[j] {
                let f = x[j] - x[j].round();
                if f.abs() > cfg.int_tol {
                    frac_vars.push(j);
                }
            }
        }
        if frac_vars.is_empty() {
            out.leaves += 1;
            // The point is the box's best, and the node closes if its value
            // reaches the bound: one without the widening's slack. Reduced-cost
            // fixing may have taken points at the cutoff or above off the box.
            let (mut bound, mut proven) = (bound, proven);
            if let Some(tight) = solver.lp.box_side_bound(&y_full, &cur_lo, &cur_up, cfg.roundoff) {
                let tight = tight.min(cfg.cutoff_bound);
                bound = bound.max(tight);
                proven = proven.max(tight);
            }
            out.incumbent_node = Some(PlungeChild {
                lower: cur_lo,
                upper: cur_up,
                bound,
                proven,
                estimate: bound,
                depth: cur_depth,
                branch: cur_branch,
                basis: node_basis,
            });
            out.incumbent = Some((x, bound, rigorous, proven));
            break;
        }

        // Cuts for this node alone: the violated ones of the pool, global GMI
        // cuts, and (at shallow depths) local-bound GMI cuts valid in this
        // subtree; then solve its LP again while that moves the bound.
        if cfg.node_cuts {
            let progress_scale = if cfg.cutoff.is_finite() {
                (cfg.cutoff - cur_bound.max(if cut_round > 0 { cut_start } else { bound })).max(1e-9)
            } else {
                bound.abs().max(1.0)
            };
            let min_gain = if cfg.cutoff.is_finite() {
                0.02 * progress_scale
            } else {
                1e-4 * progress_scale
            };
            let go = if cut_round == 0 {
                cut_start = bound;
                cut_pace.due(cur_depth)
            } else {
                cut_round < node_cuts::MAX_ROUNDS && bound - cur_bound > min_gain
            };
            let room = node_cuts::max_rows(m).saturating_sub(solver.cut_count());
            if go && room > 0 {
                let gmi = solver.gomory_cuts(
                    cfg.root_lower,
                    cfg.root_upper,
                    cfg.is_int,
                    cfg.gmi_max_cuts,
                    cfg.gmi_max_nnz,
                    cfg.gmi_min_eff,
                );
                let mut fresh = CutRows::new();
                for (idx, val, rhs, _) in &gmi {
                    let idx: Vec<usize> = idx.iter().map(|&j| j as usize).collect();
                    let keeps = cfg.incumbent.is_none_or(|best| {
                        let act: f64 = idx.iter().zip(val).map(|(&j, a)| a * best[j]).sum();
                        act <= rhs + 1e-6 * (1.0 + rhs.abs())
                    });
                    if keeps {
                        fresh.push_marked(&idx, val, *rhs, false);
                    }
                }
                // Local-bound GMI cuts at shallow nodes using exact local bounds
                // on integer columns only (continuous columns stay at root bounds
                // so propagation tolerances cannot be amplified by 1/f0).
                if cur_depth > 0 && cur_depth <= 8 && cut_round == 0 {
                    let tighter_int = (0..n).any(|j| {
                        cfg.is_int[j]
                            && (cur_lo[j] > cfg.root_lower[j] || cur_up[j] < cfg.root_upper[j])
                    });
                    if tighter_int {
                        let local_lo: Vec<f64> = (0..n)
                            .map(|j| if cfg.is_int[j] { cur_lo[j] } else { cfg.root_lower[j] })
                            .collect();
                        let local_up: Vec<f64> = (0..n)
                            .map(|j| if cfg.is_int[j] { cur_up[j] } else { cfg.root_upper[j] })
                            .collect();
                        let local_gmi = solver.gomory_cuts(
                            &local_lo,
                            &local_up,
                            cfg.is_int,
                            cfg.gmi_max_cuts / 2 + 4,
                            cfg.gmi_max_nnz,
                            cfg.gmi_min_eff,
                        );
                        for (idx, val, rhs, _) in &local_gmi {
                            let idx: Vec<usize> = idx.iter().map(|&j| j as usize).collect();
                            fresh.push_marked(&idx, val, *rhs, true);
                        }
                    }
                }
                let new = node_cuts::select(cfg.cut_pool, &fresh, &x, room);
                if cut_round == 0 && !gmi.is_empty() && out.gmi_cuts.len() < 2 {
                    out.gmi_cuts.push((bound, gmi));
                }
                if new.len() > 0 {
                    cur_basis = Some(node_cuts::exchange(solver, &new));
                    prop.resize(solver.lp.m);
                    cur_hot = false;
                    cur_bound = bound;
                    cur_proven = proven;
                    cut_round += 1;
                    out.node_cut_rounds += 1;
                    out.node_cuts += new.len();
                    next_step -= 1; // the same node
                    continue;
                }
            }
            if cut_round > 0 {
                let helped = if cfg.cutoff.is_finite() {
                    bound - cut_start >= 0.05 * (cfg.cutoff - cut_start)
                } else {
                    bound - cut_start >= 1e-3 * cut_start.abs().max(1.0)
                };
                cut_pace.record(helped);
                cut_round = 0;
            }
        }

        // Collect cut point & globally-valid Rust GMI cuts (at most 2 per plunge).
        if cfg.want_cuts && out.cut_points.len() < 2 {
            out.cut_points.push((bound, x.clone()));
            let gmi = solver.gomory_cuts(
                cfg.root_lower,
                cfg.root_upper,
                cfg.is_int,
                cfg.gmi_max_cuts,
                cfg.gmi_max_nnz,
                cfg.gmi_min_eff,
            );
            if !gmi.is_empty() {
                out.gmi_cuts.push((bound, gmi));
            }
        }

        out.last_x = Some(x.clone());

        // Local RC fixing propagation.
        if !rc_moved.is_empty() {
            out.rc_fixings += rc_moved.len();
            if cfg.do_propagate
                && prop.propagate_changed(
                    &solver.lp,
                    cfg.is_int,
                    &mut cur_lo,
                    &mut cur_up,
                    &rc_moved,
                    cfg.prop_tol,
                )
            {
                out.leaves += 1;
                out.prop_infeasible += 1;
                out.infeasible += 1;
                if cfg.do_conflicts {
                    if rigorous && !solver.local_cut_active(&y_full) {
                        out.obj_proofs.push((cur_lo.clone(), cur_up.clone(), constant, r_buf.clone()));
                    }
                    out.conflict_boxes.push((cur_lo, cur_up));
                }
                if let Some((bv, bd, _, _)) = cur_branch {
                    out.branch_stats.push((bv, 0, 0, if bd { 1 } else { 0 }, if bd { 0 } else { 1 }));
                }
                let floor = bound.max(cfg.cutoff_bound);
                out.closed_leaves.push((floor, true, proven.max(floor)));
                break;
            }
            // Filter frac_vars to those still free.
            frac_vars.retain(|&j| cur_lo[j] < cur_up[j]);
            if frac_vars.is_empty() {
                cur_bound = bound;
                cur_proven = proven;
                cur_basis = node_basis;
                cur_hot = true;
                out.plunges += 1;
                if step + 1 == max_steps {
                    out.continuation = Some((
                        PlungeChild {
                            lower: cur_lo,
                            upper: cur_up,
                            bound: cur_bound,
                            proven: cur_proven,
                            estimate: cur_bound,
                            depth: cur_depth,
                            branch: cur_branch,
                            basis: cur_basis,
                        },
                        true,
                    ));
                    break;
                }
                continue;
            }
        }

        // Compute pseudocost estimates for all free fractional variables once!
        let (mean_d, mean_u) = {
            let (mut sd, mut cd, mut su, mut cu) = (0.0, 0usize, 0.0, 0usize);
            for j in 0..n {
                if pc_cnt_d[j] > 0.0 {
                    sd += pc_sum_d[j] / pc_cnt_d[j];
                    cd += 1;
                }
                if pc_cnt_u[j] > 0.0 {
                    su += pc_sum_u[j] / pc_cnt_u[j];
                    cu += 1;
                }
            }
            (
                if cd > 0 { sd / cd as f64 } else { 1.0 },
                if cu > 0 { su / cu as f64 } else { 1.0 },
            )
        };

        let reliable = strong_reliable(
            cfg.reliable,
            cfg.strong_pivots + out.strong_pivots as f64,
            cfg.strong_share * (cfg.node_pivots + out.pivots as f64) + cfg.strong_free,
            cfg.hunting,
        );
        out.strong_skipped += (cfg.strong_candidates > 0 && reliable < cfg.reliable.min(1)) as usize;
        let nf = frac_vars.len();
        let mut gains_down = Vec::with_capacity(nf);
        let mut gains_up = Vec::with_capacity(nf);
        let mut unreliable: Vec<(f64, usize)> = Vec::new();
        let max_conf = frac_vars
            .iter()
            .map(|&j| cfg.conflict_score[j])
            .fold(0.0_f64, f64::max);
        for &j in &frac_vars {
            let f = x[j] - x[j].floor();
            let pd = if pc_cnt_d[j] > 0.0 { pc_sum_d[j] / pc_cnt_d[j] } else { mean_d };
            let pu = if pc_cnt_u[j] > 0.0 { pc_sum_u[j] / pc_cnt_u[j] } else { mean_u };
            let gd = (f * pd).max(0.0);
            let gu = ((1.0 - f) * pu).max(0.0);
            gains_down.push(gd);
            gains_up.push(gu);
            if pc_cnt_d[j].min(pc_cnt_u[j]) < reliable as f64 {
                let prod = gd.max(1e-6) * gu.max(1e-6);
                let conf_boost = if max_conf > 0.0 { cfg.conflict_score[j] / max_conf } else { 0.0 };
                let cut_boost = cfg.branch_cutoffs_down[j] / cfg.branch_children_down[j].max(1.0)
                    + cfg.branch_cutoffs_up[j] / cfg.branch_children_up[j].max(1.0);
                let rank_score = prod * (1.0 + 0.15 * conf_boost + 0.15 * cut_boost);
                unreliable.push((rank_score, j));
            }
        }

        // 2. Strong branching on unreliable candidates (warm DSE, lazy bounds!).
        // Store per-var strong results indexed by frac_vars position.
        // Each side: Option<(bound_est, exact_bound_opt, side_basis_opt, y_eq_opt, y_ineq_opt)>
        let mut sb_down: Vec<Option<(f64, Option<(f64, bool)>, Option<CompactBasis>, Option<Vec<f64>>, Option<Vec<f64>>)>> =
            vec![None; nf];
        let mut sb_up: Vec<Option<(f64, Option<(f64, bool)>, Option<CompactBasis>, Option<Vec<f64>>, Option<Vec<f64>>)>> =
            vec![None; nf];

        if cfg.strong_candidates > 0 && !unreliable.is_empty() {
            unreliable.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let chosen: Vec<usize> = unreliable
                .iter()
                .take(cfg.strong_candidates)
                .map(|&(_, j)| j)
                .collect();

            let sb_t0 = Instant::now();
            let sb_sec = deadline.map(|dl| dl.saturating_duration_since(Instant::now()).as_secs_f64());
            let obj_cut = if cfg.strong_cutoff && cfg.cutoff.is_finite() {
                Some(cfg.cutoff)
            } else {
                None
            };
            let look = if cfg.strong_lookahead > 0 {
                Some(cfg.strong_lookahead)
            } else {
                None
            };

            if let Ok((sides, sb_pivots)) = tree::strong_branch_with_prop(
                solver,
                None,
                &cur_lo,
                &cur_up,
                &x,
                &chosen,
                cfg.is_int,
                cfg.strong_iters,
                sb_sec,
                look,
                obj_cut,
                true,
                false, // lazy bounds: only evaluate exact_side_bound on cutoff or winning var!
                cfg.roundoff,
                cfg.rc_tol,
                cfg.do_propagate.then_some((&mut *prop, cfg.prop_tol)),
            ) {
                out.strong_lps += sides.len();
                out.strong_seconds += sb_t0.elapsed().as_secs_f64();
                out.strong_pivots += sb_pivots;

                for s in sides {
                    let fi = match frac_vars.iter().position(|&v| v == s.var) {
                        Some(idx) => idx,
                        None => continue,
                    };
                    if s.status == "infeasible" {
                        if cfg.do_conflicts && !solver.has_local_cuts() {
                            if let Some((fc, fr)) = s.farkas {
                                let (mut slo, mut sup) = (cur_lo.clone(), cur_up.clone());
                                if s.is_down {
                                    sup[s.var] = x[s.var].floor();
                                } else {
                                    slo[s.var] = x[s.var].ceil();
                                }
                                out.farkas_proofs.push((slo.clone(), sup.clone(), fc, fr));
                                out.conflict_boxes.push((slo, sup));
                            }
                        }
                        if s.is_down {
                            sb_down[fi] = Some((INF, Some((INF, true)), None, None, None));
                        } else {
                            sb_up[fi] = Some((INF, Some((INF, true)), None, None, None));
                        }
                        continue;
                    }
                    if s.status != "optimal" && s.status != "partial" {
                        continue;
                    }
                    let sx = s.x.unwrap();
                    let sy_eq = s.y_eq.unwrap();
                    let sy_ineq = s.y_ineq.unwrap();
                    let obj_est = if s.status == "optimal" {
                        let mut acc = 0.0_f64;
                        for j in 0..n {
                            acc += solver.lp.c[j] * sx[j];
                        }
                        acc
                    } else if s.obj.is_finite() {
                        s.obj
                    } else {
                        value
                    };
                    // Record pseudocost observations from optimal solves AND
                    // valid dual lower-bound gains from partial (iter-limited) solves.
                    let use_obs = s.status == "optimal"
                        || (obj_est > value + 1e-9)
                        || (if s.is_down { pc_cnt_d[s.var] } else { pc_cnt_u[s.var] }) == 0.0;
                    if use_obs {
                        let dist = if s.is_down {
                            x[s.var] - x[s.var].floor()
                        } else {
                            x[s.var].ceil() - x[s.var]
                        };
                        if dist > 0.0 {
                            let gain = (obj_est - value).max(0.0) / dist;
                            if s.is_down {
                                pc_sum_d[s.var] += gain;
                                pc_cnt_d[s.var] += 1.0;
                                out.pc_obs.push((0, s.var, gain));
                            } else {
                                pc_sum_u[s.var] += gain;
                                pc_cnt_u[s.var] += 1.0;
                                out.pc_obs.push((1, s.var, gain));
                            }
                        }
                    }

                    // Only run exact_side_bound eagerly if the side appears to pass cutoff!
                    let mut exact_bnd = s.bound;
                    if exact_bnd.is_none() && cfg.cutoff.is_finite() && obj_est >= cfg.cutoff - 1e-4 {
                        y_full[..n_eq].copy_from_slice(&sy_eq);
                        y_full[n_eq..].copy_from_slice(&sy_ineq);
                        let (old_lo, old_up) = (cur_lo[s.var], cur_up[s.var]);
                        if s.is_down {
                            cur_up[s.var] = x[s.var].floor();
                        } else {
                            cur_lo[s.var] = x[s.var].ceil();
                        }
                        let b = solver.lp.exact_side_bound(
                            &y_full, &cur_lo, &cur_up, cfg.is_int, cfg.roundoff, cfg.rc_tol,
                        );
                        cur_lo[s.var] = old_lo;
                        cur_up[s.var] = old_up;
                        exact_bnd = Some(b);
                    }
                    if let Some((eb, erig)) = exact_bnd {
                        if erig && eb >= cfg.cutoff && cfg.do_conflicts {
                            y_full[..n_eq].copy_from_slice(&sy_eq);
                            y_full[n_eq..].copy_from_slice(&sy_ineq);
                            if !solver.local_cut_active(&y_full) {
                                let (mut slo, mut sup) = (cur_lo.clone(), cur_up.clone());
                                if s.is_down {
                                    sup[s.var] = x[s.var].floor();
                                } else {
                                    slo[s.var] = x[s.var].ceil();
                                }
                                let (sc, _, _) = solver.lp.exact_bound_and_rc_fix(
                                    &y_full,
                                    &mut slo,
                                    &mut sup,
                                    cfg.is_int,
                                    cfg.roundoff,
                                    cfg.rc_tol,
                                    INF, // don't rc-fix, just get constant & r
                                    &mut r_buf,
                                    &mut rc_moved,
                                );
                                out.obj_proofs.push((slo.clone(), sup.clone(), sc, r_buf.clone()));
                                out.conflict_boxes.push((slo, sup));
                            }
                        }
                    }

                    let entry = Some((obj_est, exact_bnd, s.basis, Some(sy_eq), Some(sy_ineq)));
                    if s.is_down {
                        sb_down[fi] = entry;
                    } else {
                        sb_up[fi] = entry;
                    }
                }
            }
        }

        // Apply strong-branching cutoff fixings.
        let mut sb_moved: Vec<usize> = Vec::new();
        let mut both_closed = false;
        for fi in 0..nf {
            let v = frac_vars[fi];
            let (old_lo, old_up) = (cur_lo[v], cur_up[v]);
            if let Some((_, Some((eb, erig)), _, _, _)) = &sb_down[fi] {
                if *eb >= cfg.cutoff && (*erig || !eb.is_finite()) {
                    out.fixings += 1;
                    let floor = round_bound(*eb, cfg.objective_step).max(bound);
                    out.closed_leaves.push((floor, *erig, if *erig { proven.max(floor) } else { proven }));
                    cur_lo[v] = cur_lo[v].max(x[v].ceil());
                }
            }
            if let Some((_, Some((eb, erig)), _, _, _)) = &sb_up[fi] {
                if *eb >= cfg.cutoff && (*erig || !eb.is_finite()) {
                    out.fixings += 1;
                    let floor = round_bound(*eb, cfg.objective_step).max(bound);
                    out.closed_leaves.push((floor, *erig, if *erig { proven.max(floor) } else { proven }));
                    cur_up[v] = cur_up[v].min(x[v].floor());
                }
            }
            if cur_lo[v] > cur_up[v] {
                both_closed = true;
                break;
            }
            if cur_lo[v] > old_lo || cur_up[v] < old_up {
                sb_moved.push(v);
            }
        }
        if both_closed {
            out.leaves += 1;
            if cfg.do_conflicts {
                out.conflict_boxes.push((cur_lo, cur_up));
            }
            if let Some((bv, bd, _, _)) = cur_branch {
                out.branch_stats.push((bv, 0, 0, if bd { 1 } else { 0 }, if bd { 0 } else { 1 }));
            }
            break;
        }
        if !sb_moved.is_empty() {
            if cfg.do_propagate
                && prop.propagate_changed(
                    &solver.lp,
                    cfg.is_int,
                    &mut cur_lo,
                    &mut cur_up,
                    &sb_moved,
                    cfg.prop_tol,
                )
            {
                out.leaves += 1;
                out.prop_infeasible += 1;
                out.infeasible += 1;
                if cfg.do_conflicts {
                    out.conflict_boxes.push((cur_lo, cur_up));
                }
                if let Some((bv, bd, _, _)) = cur_branch {
                    out.branch_stats.push((bv, 0, 0, if bd { 1 } else { 0 }, if bd { 0 } else { 1 }));
                }
                let floor = bound.max(cfg.cutoff_bound);
                out.closed_leaves.push((floor, true, proven.max(floor)));
                break;
            }
            let mut still_free = false;
            for &v in &frac_vars {
                if cur_lo[v] < cur_up[v] {
                    still_free = true;
                    break;
                }
            }
            if !still_free {
                cur_bound = bound;
                cur_proven = proven;
                cur_basis = node_basis;
                cur_hot = true;
                out.plunges += 1;
                if step + 1 == max_steps {
                    out.continuation = Some((
                        PlungeChild {
                            lower: cur_lo,
                            upper: cur_up,
                            bound: cur_bound,
                            proven: cur_proven,
                            estimate: cur_bound,
                            depth: cur_depth,
                            branch: cur_branch,
                            basis: cur_basis,
                        },
                        true,
                    ));
                    break;
                }
                continue;
            }
        }

        // 3. Hybrid branching variable selection (matching branching_scores).
        let mut prod = vec![-INF; nf];
        let mut cscore = vec![0.0; nf];
        let mut cut_rate = vec![0.0; nf];
        let mut inf_prod = vec![0.0; nf];
        for fi in 0..nf {
            let v = frac_vars[fi];
            if cur_lo[v] >= cur_up[v] {
                continue;
            }
            if let (Some((ed, ebd, _, _, _)), Some((eu, ebu, _, _, _))) = (&sb_down[fi], &sb_up[fi]) {
                // From the LP's value, as the pseudocosts are: the bound may
                // be a lifted one.
                let gd = ebd.map(|b| b.0).unwrap_or(*ed) - value;
                let gu = ebu.map(|b| b.0).unwrap_or(*eu) - value;
                gains_down[fi] = gd.max(0.0);
                gains_up[fi] = gu.max(0.0);
            }
            prod[fi] = gains_down[fi].max(1e-6) * gains_up[fi].max(1e-6);
            cscore[fi] = cfg.conflict_score[v];
            let md = cfg.branch_children_down[v].max(1.0);
            let mu = cfg.branch_children_up[v].max(1.0);
            cut_rate[fi] = cfg.branch_cutoffs_down[v] / md + cfg.branch_cutoffs_up[v] / mu;
            let id = if cfg.inference_cnt_down[v] > 0.0 {
                (cfg.inference_sum_down[v] / cfg.inference_cnt_down[v]).max(1e-6)
            } else {
                1e-6
            };
            let iu = if cfg.inference_cnt_up[v] > 0.0 {
                (cfg.inference_sum_up[v] / cfg.inference_cnt_up[v]).max(1e-6)
            } else {
                1e-6
            };
            inf_prod[fi] = id * iu;
        }
        let mut m_prod = vec![0.0; nf];
        let mut m_conf = vec![0.0; nf];
        let mut m_cut = vec![0.0; nf];
        let mut m_inf = vec![0.0; nf];
        mapped_scores(&prod, &mut m_prod);
        mapped_scores(&cscore, &mut m_conf);
        mapped_scores(&cut_rate, &mut m_cut);
        mapped_scores(&inf_prod, &mut m_inf);

        let mut best_fi = 0usize;
        let mut best_sc = -INF;
        for fi in 0..nf {
            if !prod[fi].is_finite() {
                continue;
            }
            let sc = m_prod[fi] + CONFL_W * m_conf[fi] + CUTOFF_W * m_cut[fi] + INFER_W * m_inf[fi];
            if sc > best_sc {
                best_sc = sc;
                best_fi = fi;
            }
        }
        let var = frac_vars[best_fi];

        let mut est_rest = 0.0_f64;
        for fi in 0..nf {
            if fi != best_fi && cur_lo[frac_vars[fi]] < cur_up[frac_vars[fi]] {
                est_rest += gains_down[fi].min(gains_up[fi]);
            }
        }

        // Compute rigorous exact_side_bound ONLY for the 2 children of the winning `var`!
        let mut win_side: [(f64, bool, Option<CompactBasis>); 2] =
            [(bound, rigorous, None), (bound, rigorous, None)]; // [0]=down, [1]=up
        for (side_i, sb_slot) in [sb_down[best_fi].take(), sb_up[best_fi].take()].into_iter().enumerate() {
            if let Some((_, exact_opt, sbasis, sy_eq_opt, sy_ineq_opt)) = sb_slot {
                if let Some((eb, erig)) = exact_opt {
                    win_side[side_i] = (eb, erig, sbasis);
                } else if let (Some(sye), Some(syi)) = (sy_eq_opt, sy_ineq_opt) {
                    y_full[..n_eq].copy_from_slice(&sye);
                    y_full[n_eq..].copy_from_slice(&syi);
                    let (old_lo, old_up) = (cur_lo[var], cur_up[var]);
                    if side_i == 0 {
                        cur_up[var] = x[var].floor();
                    } else {
                        cur_lo[var] = x[var].ceil();
                    }
                    let (eb, erig) = solver.lp.exact_side_bound(
                        &y_full, &cur_lo, &cur_up, cfg.is_int, cfg.roundoff, cfg.rc_tol,
                    );
                    cur_lo[var] = old_lo;
                    cur_up[var] = old_up;
                    if eb.is_finite() {
                        win_side[side_i] = (eb, erig, sbasis);
                    } else {
                        win_side[side_i] = (bound, rigorous, sbasis);
                    }
                }
            }
        }

        // 4. Child incremental Rust propagation (both sides of `var`).
        let mut live: Vec<(bool, PlungeChild, bool)> = Vec::with_capacity(2); // (down, child, had_side_basis)
        let mut inf_counts = [0u32; 2];
        let mut cut_counts = [0u32; 2];
        for (side_i, &down) in [true, false].iter().enumerate() {
            let mut lo = cur_lo.clone();
            let mut up = cur_up.clone();
            if down {
                up[var] = up[var].min(x[var].floor());
            } else {
                lo[var] = lo[var].max(x[var].ceil());
            }
            if lo[var] > up[var] {
                continue;
            }
            let (side_b, side_rig, side_basis) = win_side[side_i].clone();
            let child_bound = round_bound(side_b, cfg.objective_step).max(bound);
            let child_proven = if side_rig && side_b.is_finite() {
                proven.max(round_bound(side_b, cfg.objective_step))
            } else {
                proven
            };
            if child_bound >= cfg.cutoff {
                out.leaves += 1;
                cut_counts[side_i] += 1;
                out.closed_leaves.push((child_bound, side_rig, child_proven));
                continue;
            }

            if cfg.do_propagate {
                let (lo0, up0) = (lo.clone(), up.clone());
                if prop.propagate_changed(&solver.lp, cfg.is_int, &mut lo, &mut up, &[var], cfg.prop_tol) {
                    out.prop_infeasible += 1;
                    out.infeasible += 1;
                    out.leaves += 1;
                    cut_counts[side_i] += 1;
                    if cfg.do_conflicts {
                        let base_m = solver.base_m();
                        let global_trail = prop.conflict_row.and_then(|(crow, cis_up, wvar)| {
                            let ok = crow < base_m && prop.trail.iter().all(|d| d.row < base_m);
                            ok.then(|| PropConflict {
                                lower: lo0.clone(),
                                upper: up0.clone(),
                                trail: prop.trail.clone(),
                                conflict_row: crow,
                                conflict_is_upper: cis_up,
                                wipeout_var: wvar,
                            })
                        });
                        if let Some(pc) = global_trail {
                            out.prop_conflicts.push(pc);
                        } else {
                            out.prop_nogoods.push((lo0.clone(), up0.clone()));
                        }
                        out.conflict_boxes.push((lo0, up0));
                    }
                    // The box may have lost solutions at the cutoff or above
                    // to reduced-cost fixing and conflicts.
                    if cfg.cutoff_bound.is_finite() {
                        let floor = child_bound.max(cfg.cutoff_bound);
                        out.closed_leaves.push((floor, true, child_proven.max(floor)));
                    }
                    continue;
                }
                if let Some(run) = conflicts.as_mut() {
                    let mut changed = std::mem::take(&mut prop.moved);
                    changed.push(var);
                    let closed =
                        run.apply(prop, &solver.lp, &cfg, &mut lo, &mut up, Some(&changed), &mut out);
                    if closed {
                        out.infeasible += 1;
                        out.leaves += 1;
                        cut_counts[side_i] += 1;
                        let floor = child_bound.max(cfg.cutoff_bound);
                        out.closed_leaves.push((floor, true, child_proven.max(floor)));
                        if cfg.do_conflicts {
                            out.conflict_boxes.push((lo0, up0));
                        }
                        continue;
                    }
                }
                let mut inf_n = 0u32;
                for j in 0..n {
                    if lo[j] > lo0[j] || up[j] < up0[j] {
                        inf_n += 1;
                    }
                }
                inf_counts[side_i] = inf_n;
            }

            let dist = if down {
                x[var] - x[var].floor()
            } else {
                x[var].ceil() - x[var]
            };
            let had_sb = side_basis.is_some();
            let child_basis = side_basis.or_else(|| node_basis.clone());
            live.push((
                down,
                PlungeChild {
                    lower: lo,
                    upper: up,
                    bound: child_bound,
                    proven: child_proven,
                    estimate: child_bound + est_rest,
                    depth: cur_depth + 1,
                    branch: Some((var, down, dist, value)),
                    basis: child_basis,
                },
                had_sb,
            ));
        }

        out.branch_stats
            .push((var, inf_counts[0], inf_counts[1], cut_counts[0], cut_counts[1]));

        if live.is_empty() {
            break;
        }

        // Order preferred plunge child last.
        if live.len() == 2 {
            let pref_down = (x[var] - x[var].floor()) <= 0.5;
            let want_second = match cfg.plunge_child_mode {
                2 => live[1].0 == pref_down, // rounding
                1 => {
                    (live[1].1.estimate, live[1].1.bound) <= (live[0].1.estimate, live[0].1.bound)
                }
                _ => {
                    // score: lower bound first, ties broken by closer rounding
                    let r1 = if live[1].0 == pref_down { 0 } else { 1 };
                    let r0 = if live[0].0 == pref_down { 0 } else { 1 };
                    (live[1].1.bound, r1) <= (live[0].1.bound, r0)
                }
            };
            if !want_second {
                live.swap(0, 1);
            }
            let (_, sib, _) = live.remove(0);
            out.siblings.push(sib);
        }

        let (_, pref, had_sb) = live.pop().unwrap();
        let pref_hot = !had_sb;
        out.plunges += 1;

        if step + 1 == max_steps || started.elapsed().as_secs_f64() >= cfg.batch_seconds {
            out.continuation = Some((pref, pref_hot));
            break;
        }

        // Continue plunging directly into `pref` in Rust (ZERO Python/GIL/lock)!
        cur_lo = pref.lower;
        cur_up = pref.upper;
        cur_bound = pref.bound;
        cur_proven = pref.proven;
        cur_depth = pref.depth;
        cur_branch = pref.branch;
        cur_basis = pref.basis;
        cur_hot = pref_hot;
    }
    if cut_round > 0 {
        cut_pace.record(out.fallback.is_none()); // closed by its cuts
    }

    out
}

#[cfg(test)]
mod tests {
    use super::{strong_reliable, PropEngine, RowsView, INF};

    /// Random boxes over rows with equalities, continuous columns and
    /// infinite bounds: skipping rows with room (`span`) leaves no row that
    /// could still tighten an integer column, and loses no integer point.
    #[test]
    fn rows_with_room_are_skipped_only_when_nothing_can_move() {
        let mut state = 12345u64;
        let mut draw = |k: u64| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 33) % k
        };
        let (n, m, n_eq) = (6usize, 4usize, 1usize);
        let (mut skipped_all, mut tightened) = (0, 0);
        for _ in 0..3000 {
            let a: Vec<Vec<f64>> = (0..m)
                .map(|_| (0..n).map(|_| draw(9) as f64 - 4.0).collect())
                .collect();
            let is_int: Vec<bool> = (0..n).map(|j| j != 0).collect();
            let point: Vec<f64> = (0..n).map(|_| draw(4) as f64).collect();
            let act = |i: usize, x: &[f64]| (0..n).map(|j| a[i][j] * x[j]).sum::<f64>();
            let ub: Vec<f64> = (0..m)
                .map(|i| act(i, &point) + if i < n_eq { 0.0 } else { draw(12) as f64 })
                .collect();
            let (mut ptr, mut idx, mut val) = (vec![0], vec![], vec![]);
            for row in &a {
                for (j, &v) in row.iter().enumerate().filter(|(_, v)| **v != 0.0) {
                    idx.push(j as u32);
                    val.push(v);
                }
                ptr.push(idx.len());
            }
            let (mut cptr, mut cidx, mut cval) = (vec![0], vec![], vec![]);
            for j in 0..n {
                for (i, row) in a.iter().enumerate().filter(|(_, r)| r[j] != 0.0) {
                    cidx.push(i as u32);
                    cval.push(row[j]);
                }
                cptr.push(cidx.len());
            }
            let view = RowsView {
                m, n_eq, ub: &ub, csr_ptr: &ptr, csr_idx: &idx, csr_val: &val,
                csc_ptr: &cptr, csc_idx: &cidx, csc_val: &cval,
            };
            let mut lower = vec![0.0; n];
            let mut upper: Vec<f64> = (0..n)
                .map(|_| if draw(8) == 0 { INF } else { 3.0 })
                .collect();
            let fixed = draw(n as u64) as usize;
            lower[fixed] = point[fixed];
            upper[fixed] = point[fixed];
            let mut engine = PropEngine::new(m);
            let run = |e: &mut PropEngine, lo: &mut [f64], up: &mut [f64]| {
                e.propagate_rows(&view, &is_int, lo, up, &[], true, 100_000, 1e-6)
            };
            assert!(!run(&mut engine, &mut lower, &mut upper));
            assert!((0..n).all(|j| lower[j] <= point[j] + 1e-6 && point[j] <= upper[j] + 1e-6));
            tightened += engine.moved.len();
            skipped_all += (engine.work == 0) as usize;
            // No integer column can still be tightened, by brute force.
            for i in 0..m {
                let low = |j: usize| if a[i][j] > 0.0 { a[i][j] * lower[j] } else if a[i][j] < 0.0 { a[i][j] * upper[j] } else { 0.0 };
                let high = |j: usize| if a[i][j] > 0.0 { a[i][j] * upper[j] } else if a[i][j] < 0.0 { a[i][j] * lower[j] } else { 0.0 };
                for j in (1..n).filter(|&j| a[i][j] != 0.0) {
                    let rest_low: f64 = (0..n).filter(|&k| k != j).map(low).sum();
                    let rest_high: f64 = (0..n).filter(|&k| k != j).map(high).sum();
                    let end = (ub[i] - rest_low) / a[i][j];
                    let other = if i < n_eq { (ub[i] - rest_high) / a[i][j] } else { f64::NAN };
                    let (up, lo) = if a[i][j] > 0.0 { (end, other) } else { (other, end) };
                    if up.is_finite() {
                        assert!((up + 1e-5).floor() >= upper[j], "missed an upper bound");
                    }
                    if lo.is_finite() {
                        assert!((lo - 1e-5).ceil() <= lower[j], "missed a lower bound");
                    }
                }
            }
        }
        assert!(skipped_all > 0 && tightened > 0);
    }

    #[test]
    fn live_cutoff_only_falls_and_keeps_its_bound() {
        let live = super::LiveCutoff::default();
        assert_eq!(live.get(), (INF, INF));
        live.lower(5.0, 6.0);
        live.lower(7.0, 8.0);
        assert_eq!(live.get(), (5.0, 6.0));
        live.lower(3.5, 4.0);
        assert_eq!(live.get(), (3.5, 4.0));
    }

    #[test]
    fn strong_reliable_falls_to_one_and_stays() {
        assert_eq!(strong_reliable(8, 0.0, 100.0, false), 8);
        assert_eq!(strong_reliable(8, 50.0, 100.0, false), 8);
        assert_eq!(strong_reliable(4, 75.0, 100.0, false), 3);
        assert_eq!(strong_reliable(4, 100.0, 100.0, false), 1);
        assert_eq!(strong_reliable(4, 1e9, 100.0, false), 1);
        assert_eq!(strong_reliable(0, 0.0, 100.0, false), 0);
        assert_eq!(strong_reliable(4, 0.0, 0.0, false), 0);
        assert_eq!(strong_reliable(4, 1e9, f64::INFINITY, false), 4);
        assert_eq!(strong_reliable(4, 75.0, 100.0, true), 3);
        assert_eq!(strong_reliable(4, 100.0, 100.0, true), 0);
    }
}
