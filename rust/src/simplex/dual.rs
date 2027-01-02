//! Core hyper-sparse Dual Revised Simplex engine with:
//! - Dual Steepest Edge (DSE) pricing + exact Forrest–Goldfarb updates
//! - Bound-Flipping Ratio Test (BFRT) + Harris two-pass stability selection
//! - Dual cost perturbation (at once on cold solves, else when pivots turn
//!   degenerate) + primal simplex cleanup on the true costs
//! - O(1) snapshot/rollback for strong branching and cutoff probing
//! - Rigorous Farkas infeasibility verification & in-loop Lagrangian cutoff

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::common::Rng;
use crate::simplex::lu::{FtranKind, LuFactor, LuWorkspace, SparseVec};
use crate::simplex::matrix::TreeLp;
use crate::simplex::node_cuts::CutRows;

const INF: f64 = f64::INFINITY;
const NONE: usize = usize::MAX;
const NONE_U32: u32 = u32::MAX;

// HiGHS basis status integer codes (matching highspy.HighsBasisStatus).
pub const HS_LOWER: u8 = 0;
pub const HS_BASIC: u8 = 1;
pub const HS_UPPER: u8 = 2;
pub const HS_ZERO: u8 = 3;

// Simplex tolerances.
const PRIMAL_TOL: f64 = 1e-7;
/// The violation `check_unscaled_solution_ok` allows, unscaled, and the share
/// of it the pivots aim for once a vertex has failed there (`primal_tol`).
const UNSCALED_TOL: f64 = 1e-5;
const UNSCALED_SHARE: f64 = 0.5;
const MIN_PRIMAL_TOL: f64 = 1e-9;
const DUAL_TOL: f64 = 1e-7;
const MIN_PIVOT_TOL: f64 = 1e-9;
const MIN_DSE: f64 = 1e-4;
/// Relative size of cost perturbations. Much smaller ones leave very degenerate
/// LPs stalling; the primal cleanup repairs what this size leaves behind.
const PERTURB_SCALE: f64 = 2.5e-5;
/// Once perturbed, perturb again this much more strongly while more than half
/// of recent pivots are still degenerate, up to `MAX_PERTURB_LEVEL`.
const PERTURB_AGAIN_SHARE: f64 = 0.5;
const PERTURB_GROWTH: f64 = 4.0;
const MAX_PERTURB_LEVEL: f64 = 64.0;
const PERTURB_TRIGGER_STALL: usize = 16;
/// Perturb once this share of recent pivots was degenerate, even if none of
/// them came in long runs.
const PERTURB_TRIGGER_SHARE: f64 = 0.3;
/// Weight of the newest pivot in that share.
const DEGENERATE_DECAY: f64 = 1.0 / 32.0;
/// Reject a leaving row whose stored DSE weight is below this share of the
/// exact one.
const DSE_ACCEPT: f64 = 0.25;
const MAX_DSE_REJECTS: usize = 8;
const MAX_CLEANUP_ROUNDS: usize = 4;
/// Restart the Devex weights once an entering column's passes this.
const MAX_DEVEX: f64 = 1e7;
const MAX_ETA_DEFAULT: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum VarStatus {
    Basic = 0,
    AtLower = 1,
    AtUpper = 2,
    Fixed = 3,
    Free = 4,
}

/// Compact basis representation (1 byte per column + 1 byte per row, in
/// HiGHS status codes so conversion in either direction is trivial).
#[derive(Clone, Debug)]
pub struct CompactBasis {
    pub col_status: Vec<u8>,
    pub row_status: Vec<u8>,
    /// Steepest-edge weights of the basic variables, columns then rows in
    /// index order (rows appended since have none: 1). Shared by clones.
    pub weights: Option<Arc<Vec<f32>>>,
    /// The cuts of `node_cuts` in its LP: its last rows are theirs.
    pub cuts: Option<Arc<CutRows>>,
}

/// Whether bounds leave a box empty: crossed by more than the rounding error
/// propagation can leave between two continuous bounds. (Crossed integer
/// bounds are at least 1 apart.)
#[inline]
fn bounds_cross(lo: f64, up: f64) -> bool {
    lo > up + (1e-6 * (1.0 + up.abs())).min(0.5)
}

impl CompactBasis {
    pub fn nbytes(&self) -> usize {
        let weights = self.weights.as_ref().map_or(0, |w| 4 * w.len());
        let cuts = self.cuts.as_ref().map_or(0, |c| 16 * (c.val.len() + c.len()));
        self.col_status.len() + self.row_status.len() + weights + cuts
    }

    /// Extend a basis from an older row count (`row_status.len() < new_m`)
    /// by marking appended cut rows basic (slack basic, `y_new = 0`).
    pub fn widened(&self, new_m: usize) -> Self {
        let mut row_status = self.row_status.clone();
        if row_status.len() < new_m {
            row_status.resize(new_m, HS_BASIC);
        }
        CompactBasis {
            col_status: self.col_status.clone(),
            row_status,
            weights: self.weights.clone(),
            cuts: self.cuts.clone(),
        }
    }

    /// Remap a basis after compacting tree-cut rows above `base_m`.
    /// `keep_cuts` lists the old cut indices (`0..old_cuts`) retained in order,
    /// and `new_m = base_m + new_cuts` is the new total row count.
    ///
    /// Returns `Some(new_basis)` if every dropped cut row present in this basis
    /// was basic (slack basic -> removing row + basic slack keeps an exact
    /// nonsingular basis of size `new_m`), or `None` if any dropped row was
    /// nonbasic in this basis.
    pub fn compacted(&self, base_m: usize, keep_cuts: &[usize], new_m: usize) -> Option<Self> {
        let old_m = self.row_status.len();
        if old_m < base_m || new_m < base_m + keep_cuts.len() {
            return None;
        }
        let old_cuts = old_m - base_m;
        // Mark kept cut indices so we can check all dropped rows in O(old_cuts).
        let mut kept = vec![false; old_cuts];
        for &k in keep_cuts {
            if k < old_cuts {
                kept[k] = true;
            }
        }
        for (k, &is_kept) in kept.iter().enumerate() {
            if !is_kept && self.row_status[base_m + k] != HS_BASIC {
                return None;
            }
        }
        let mut new_row_status = Vec::with_capacity(new_m);
        new_row_status.extend_from_slice(&self.row_status[..base_m]);
        for &k in keep_cuts {
            if k < old_cuts {
                new_row_status.push(self.row_status[base_m + k]);
            } else {
                new_row_status.push(HS_BASIC);
            }
        }
        new_row_status.resize(new_m, HS_BASIC);
        // A dropped row was basic: the other basic variables keep their
        // weights, but the kept rows may come in another order.
        let weights = self.weights.as_ref().map(|w| {
            let basic = |status: &[u8]| status.iter().filter(|&&s| s == HS_BASIC).count();
            let base = basic(&self.col_status) + basic(&self.row_status[..base_m]);
            let mut at = base;
            let of_cut: Vec<f32> = self.row_status[base_m..]
                .iter()
                .map(|&s| {
                    let weight = w.get(at).copied().unwrap_or(1.0);
                    at += (s == HS_BASIC) as usize;
                    weight
                })
                .collect();
            let mut new = w[..base.min(w.len())].to_vec();
            new.resize(base, 1.0);
            for &k in keep_cuts {
                if k >= old_cuts {
                    new.push(1.0);
                } else if self.row_status[base_m + k] == HS_BASIC {
                    new.push(of_cut[k]);
                }
            }
            Arc::new(new)
        });
        Some(CompactBasis {
            col_status: self.col_status.clone(),
            row_status: new_row_status,
            weights,
            cuts: None,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SolveStatus {
    Optimal,
    Infeasible,
    Cutoff,
    IterationLimit,
    TimeLimit,
    Failed,
}

#[derive(Clone, Copy)]
pub struct SolveOptions {
    pub max_iters: usize,
    pub deadline: Option<Instant>,
    /// Optional dual objective cutoff (unscaled `cᵀx`). When set and the dual
    /// objective passes `obj_cutoff`, we verify via `TreeLp::exact_side_bound`
    /// if `verify_cutoff` is provided, or stop immediately.
    pub obj_cutoff: Option<f64>,
    /// If true, check `exact_side_bound` before stopping on `obj_cutoff`
    /// (requires `is_int`, `roundoff`, `rc_tol`).
    pub exact_cutoff: Option<(f64, f64, f64)>, // (limit, roundoff, rc_tol)
    /// Allow LU refactorization during the solve (if false, stops/falls back
    /// only if refactor is forced; if true, sets `mutated_lu = true`).
    pub allow_refactor: bool,
    /// When true, enforce full unperturbed primal/dual residual check at Optimal.
    pub strict_optimal: bool,
    /// Perturb costs before the first pivot (for solves far from optimal).
    pub perturb_first: bool,
    /// Fail with `CleanupBudget` once the primal cleanup has made this many
    /// pivots, for callers that have another way to solve the LP.
    pub cleanup_budget: Option<usize>,
}

/// Whether `deadline` has passed or `stop` is set.
fn past(deadline: Option<Instant>, stop: &Option<Arc<AtomicBool>>) -> bool {
    stop.as_ref().is_some_and(|s| s.load(Ordering::Relaxed))
        || deadline.is_some_and(|dl| Instant::now() >= dl)
}

impl Default for SolveOptions {
    fn default() -> Self {
        SolveOptions {
            max_iters: 100_000,
            deadline: None,
            obj_cutoff: None,
            exact_cutoff: None,
            allow_refactor: true,
            strict_optimal: true,
            perturb_first: false,
            cleanup_budget: None,
        }
    }
}

/// Why a solve returned `SolveStatus::Failed` (the caller then falls back to HiGHS).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FailReason {
    BadInput,
    SingularBasis,
    SingularRefactor,
    Phase1NotOptimal,
    Phase1DualInfeasible,
    CleanupDualInfeasible,
    CleanupRounds,
    CleanupBudget,
    Residual,
    BadRho,
    FarkasUnverified,
    RatioNumerical,
    PivotMismatch,
}

impl FailReason {
    pub fn as_str(self) -> &'static str {
        match self {
            FailReason::BadInput => "bad_input",
            FailReason::SingularBasis => "singular_basis",
            FailReason::SingularRefactor => "singular_refactor",
            FailReason::Phase1NotOptimal => "phase1_not_optimal",
            FailReason::Phase1DualInfeasible => "phase1_dual_infeasible",
            FailReason::CleanupDualInfeasible => "cleanup_dual_infeasible",
            FailReason::CleanupRounds => "cleanup_rounds",
            FailReason::CleanupBudget => "cleanup_budget",
            FailReason::Residual => "residual",
            FailReason::BadRho => "bad_rho",
            FailReason::FarkasUnverified => "farkas_unverified",
            FailReason::RatioNumerical => "ratio_numerical",
            FailReason::PivotMismatch => "pivot_mismatch",
        }
    }
}

/// Work counters accumulated over a session's lifetime.
#[derive(Clone, Copy, Default)]
pub struct SolveStats {
    pub pivots: u64,
    pub degenerate: u64,
    pub flips: u64,
    pub refactors: u64,
    pub perturbations: u64,
    pub dse_rejects: u64,
    pub primal_pivots: u64,
    pub backtracks: u64,
    /// Crossover's pivots before its final simplex solve (also in `pivots`).
    pub push_pivots: u64,
    /// Crossovers that gave up and solved the LP from cold instead.
    pub fallbacks: u64,
    /// Largest relative error of the updated `x_B` that a recomputation found
    /// during the last crossover's pushes.
    pub push_drift: f64,
    pub last_fail: Option<FailReason>,
}

pub struct SolveOutcome {
    pub status: SolveStatus,
    pub pivots: usize,
    pub obj: f64,
    pub rigorous_bound: Option<(f64, bool)>,
}

/// Snapshot of a freshly factored node state for O(1) rollback across
/// strong branching sides and cutoff-probing columns.
pub struct NodeSnapshot {
    basic_var: Vec<usize>,
    var_pos: Vec<usize>,
    status: Vec<VarStatus>,
    sc_lo: Vec<f64>,
    sc_up: Vec<f64>,
    orig_lo: Vec<f64>,
    orig_up: Vec<f64>,
    xb: Vec<f64>,
    pi: Vec<f64>,
    rc: Vec<f64>,
    dse: Vec<f64>,
    infeas_rows: Vec<u32>,
    basic_lo: Vec<f64>,
    basic_up: Vec<f64>,
    infeas_sq: Vec<f64>,
    eta_snap: (usize, usize, usize),
    obj: f64,
}

impl NodeSnapshot {
    #[inline]
    pub fn obj_value(&self) -> f64 {
        self.obj
    }
}

#[derive(Clone, Copy)]
struct RatioCand {
    var: usize,
    alpha_bar: f64,
    ratio: f64,
    harris_ratio: f64,
    span: f64,
}

/// Per-worker hyper-sparse Dual Revised Simplex session.
pub struct SimplexSolver {
    pub lp: Arc<TreeLp>,
    /// `lp` without the `cuts` of `node_cuts` (the same one if there are none).
    base_lp: Arc<TreeLp>,
    cuts: Option<Arc<CutRows>>,
    /// Once set, every solve ends as at its deadline.
    pub stop: Option<Arc<AtomicBool>>,
    pub lu: LuFactor,
    ws: LuWorkspace,

    // Basis & variable state (size n + m, or m for basic arrays).
    pub basic_var: Vec<usize>,
    pub var_pos: Vec<usize>,
    pub status: Vec<VarStatus>,

    pub sc_lo: Vec<f64>,
    pub sc_up: Vec<f64>,
    pub orig_lo: Vec<f64>,
    pub orig_up: Vec<f64>,
    work_cost: Vec<f64>,
    /// `work_cost` differs from the LP's costs (perturbed or shifted).
    perturbed: bool,
    /// `perturb_costs` has run since costs were last reset.
    perturb_done: bool,
    /// Basis and statuses at the last refactorization of the current solve, to
    /// return to should a later basis turn out singular (empty if none yet).
    good_basis: Vec<usize>,
    good_status: Vec<VarStatus>,

    pub xb: Vec<f64>,
    pub pi: Vec<f64>,
    pub rc: Vec<f64>,
    pub dse: Vec<f64>,
    pub obj: f64,

    // Sparse list of currently primal-infeasible basic rows for O(|infeas|) DSE pricing.
    infeas_rows: Vec<u32>,
    infeas_pos: Vec<u32>,
    // By basis position: the basic variable's bounds and squared violation.
    basic_lo: Vec<f64>,
    basic_up: Vec<f64>,
    infeas_sq: Vec<f64>,

    /// Verified normalized Farkas terms `(constant, r)` from the most recent
    /// `SolveStatus::Infeasible` result, ready for `ConflictPool.add(..., "farkas")`.
    pub last_farkas: Option<(f64, Vec<f64>)>,

    /// Set to true if `lu.factorize` was called after a snapshot was taken.
    mutated_lu: bool,
    pub stats: SolveStats,
    pub has_basis: bool,
    primal_verified: bool,
    /// Whether `primal_tol` heeds the scaling: set for good by the first vertex
    /// within `PRIMAL_TOL` scaled, but too far off its bounds unscaled.
    unscaled_tol: bool,
    phase1_zero_rhs: bool,
    rng: Rng,

    // Reusable pivot scratch buffers (zero allocations during pivots!).
    rho: SparseVec,        // size m: B^{-T} e_p
    alpha_q: SparseVec,    // size m: B^{-1} a_q
    tau: SparseVec,        // size m: B^{-1} rho (for DSE update)
    rhs_sparse: SparseVec, // size m: sparse RHS for FTRAN
    piv_row: SparseVec,    // size n + m: pivot row alpha_j = rho^T a_j
    cands: Vec<RatioCand>,
    flips: Vec<(usize, f64)>, // (var, scaled_delta_x)
    changed_cols: Vec<usize>, // changed columns in update_bounds_in_place
    dense_tmp: Vec<f64>,      // size m
    devex: Vec<f64>,          // size n + m: primal cleanup's pricing weights
    held: Vec<bool>,          // nonbasics `face_moves` may not enter (empty: none)
    y_buf: Vec<f64>,          // size m: unscaled Jaddle duals
    x_buf: Vec<f64>,          // size n: unscaled primal for zero-alloc verification
}

impl SimplexSolver {
    /// Whether a solve with this deadline should end now (`stop`, `past`).
    pub fn past(&self, deadline: Option<Instant>) -> bool {
        past(deadline, &self.stop)
    }

    pub fn new(lp: Arc<TreeLp>) -> Self {
        let m = lp.m;
        let n = lp.n;
        let total = n + m;
        let mut work_cost = vec![0.0; total];
        work_cost[..n].copy_from_slice(&lp.sc_c);

        SimplexSolver {
            base_lp: Arc::clone(&lp),
            cuts: None,
            lp,
            lu: LuFactor::empty(),
            ws: LuWorkspace::new(m),
            basic_var: vec![0; m],
            var_pos: vec![NONE; total],
            status: vec![VarStatus::AtLower; total],
            sc_lo: vec![0.0; total],
            sc_up: vec![INF; total],
            orig_lo: vec![0.0; n],
            orig_up: vec![INF; n],
            work_cost,
            perturbed: false,
            perturb_done: false,
            good_basis: Vec::new(),
            good_status: Vec::new(),
            xb: vec![0.0; m],
            pi: vec![0.0; m],
            rc: vec![0.0; total],
            dse: vec![1.0; m],
            obj: 0.0,
            infeas_rows: Vec::with_capacity(64),
            infeas_pos: vec![NONE_U32; m],
            basic_lo: vec![0.0; m],
            basic_up: vec![0.0; m],
            infeas_sq: vec![0.0; m],
            last_farkas: None,
            stop: None,
            mutated_lu: false,
            stats: SolveStats::default(),
            has_basis: false,
            primal_verified: false,
            unscaled_tol: false,
            phase1_zero_rhs: false,
            rng: Rng::new(0x51A9_1E05_CAFE_BABE),
            rho: SparseVec::new(m),
            alpha_q: SparseVec::new(m),
            tau: SparseVec::new(m),
            rhs_sparse: SparseVec::new(m),
            piv_row: SparseVec::new(total),
            cands: Vec::with_capacity(256),
            flips: Vec::with_capacity(32),
            changed_cols: Vec::with_capacity(64),
            dense_tmp: vec![0.0; m],
            devex: Vec::new(),
            held: Vec::new(),
            y_buf: vec![0.0; m],
            x_buf: vec![0.0; n],
        }
    }

    pub fn reseed(&mut self, seed: u64) {
        self.rng = Rng::new(seed);
    }

    /// Update the solver's LP (e.g., when tree cuts are appended), resizing
    /// scratch buffers while discarding the old LU.
    pub fn set_lp(&mut self, lp: Arc<TreeLp>) {
        self.base_lp = Arc::clone(&lp);
        self.cuts = None;
        self.replace_lp(lp);
    }

    /// The rows of the LP before its node cuts.
    pub fn base_m(&self) -> usize {
        self.base_lp.m
    }

    pub fn cut_count(&self) -> usize {
        self.cuts.as_ref().map_or(0, |c| c.len())
    }

    pub fn has_local_cuts(&self) -> bool {
        self.cuts.as_ref().is_some_and(|c| c.has_local())
    }

    pub fn local_cut_active(&self, y_full: &[f64]) -> bool {
        let Some(cuts) = &self.cuts else { return false };
        if !cuts.has_local() {
            return false;
        }
        let base_m = self.base_m();
        (0..cuts.len()).any(|k| {
            cuts.is_local(k) && y_full.get(base_m + k).is_some_and(|&y| y.abs() > 1e-12)
        })
    }

    /// Make the LP the shared one plus `cuts`. Returns whether it changed (it
    /// then has no basis).
    pub fn set_cuts(&mut self, cuts: Option<Arc<CutRows>>) -> bool {
        let same = match (&self.cuts, &cuts) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        if same {
            return false;
        }
        let lp = match &cuts {
            None => Arc::clone(&self.base_lp),
            Some(c) => Arc::new(self.base_lp.with_appended_ineq_rows(&c.rhs, &c.ptr, &c.idx, &c.val)),
        };
        self.cuts = cuts;
        self.replace_lp(lp);
        true
    }

    fn replace_lp(&mut self, lp: Arc<TreeLp>) {
        let m = lp.m;
        let n = lp.n;
        let total = n + m;
        self.lp = lp;
        self.ws.resize(m);
        self.basic_var.resize(m, 0);
        self.var_pos.resize(total, NONE);
        self.status.resize(total, VarStatus::AtLower);
        self.sc_lo.resize(total, 0.0);
        self.sc_up.resize(total, INF);
        self.orig_lo.resize(n, 0.0);
        self.orig_up.resize(n, INF);
        self.work_cost.resize(total, 0.0);
        self.work_cost[..n].copy_from_slice(&self.lp.sc_c);
        self.work_cost[n..].fill(0.0);
        self.perturbed = false;
        self.perturb_done = false;
        self.xb.resize(m, 0.0);
        self.pi.resize(m, 0.0);
        self.rc.resize(total, 0.0);
        self.dse.resize(m, 1.0);
        self.infeas_rows.clear();
        self.infeas_pos.clear();
        self.infeas_pos.resize(m, NONE_U32);
        self.basic_lo.resize(m, 0.0);
        self.basic_up.resize(m, 0.0);
        self.infeas_sq.resize(m, 0.0);
        self.rho.resize(m);
        self.alpha_q.resize(m);
        self.tau.resize(m);
        self.rhs_sparse.resize(m);
        self.piv_row.resize(total);
        self.dense_tmp.resize(m, 0.0);
        self.y_buf.resize(m, 0.0);
        self.x_buf.resize(n, 0.0);
        self.has_basis = false;
        self.primal_verified = false;
        self.phase1_zero_rhs = false;
    }

    /// Export current basis in HiGHS integer status codes.
    pub fn get_basis(&self) -> CompactBasis {
        let n = self.lp.n;
        let m = self.lp.m;
        let mut col_status = vec![HS_LOWER; n];
        for j in 0..n {
            col_status[j] = match self.status[j] {
                VarStatus::Basic => HS_BASIC,
                VarStatus::AtLower => HS_LOWER,
                VarStatus::AtUpper => HS_UPPER,
                VarStatus::Fixed => HS_LOWER,
                VarStatus::Free => HS_ZERO,
            };
        }
        let mut row_status = vec![HS_BASIC; m];
        for i in 0..m {
            row_status[i] = match self.status[n + i] {
                VarStatus::Basic => HS_BASIC,
                // Slack s_i = 0 corresponds to a_i^T x = b_i (HiGHS kUpper).
                _ => HS_UPPER,
            };
        }
        let weights = (0..n + m)
            .filter(|&v| self.status[v] == VarStatus::Basic)
            .map(|v| self.dse[self.var_pos[v]] as f32)
            .collect();
        CompactBasis {
            col_status,
            row_status,
            weights: Some(Arc::new(weights)),
            cuts: self.cuts.clone(),
        }
    }

    /// Extract unscaled primal solution `x` (len `n`).
    pub fn get_primal(&self) -> Vec<f64> {
        let n = self.lp.n;
        let mut x = vec![0.0; n];
        for j in 0..n {
            let v_sc = match self.status[j] {
                VarStatus::Basic => self.xb[self.var_pos[j]],
                VarStatus::AtLower | VarStatus::Fixed => self.sc_lo[j],
                VarStatus::AtUpper => self.sc_up[j],
                VarStatus::Free => 0.0,
            };
            x[j] = v_sc * self.lp.col_scale[j];
        }
        x
    }

    /// Extract unscaled Jaddle-convention duals `(y_eq, y_ineq)` where
    /// `y = -D_r * pi_sc` and `y_ineq = max(y[n_eq..], 0)`.
    pub fn get_jaddle_duals(&self) -> (Vec<f64>, Vec<f64>) {
        let m = self.lp.m;
        let n_eq = self.lp.n_eq;
        let mut y_eq = vec![0.0; n_eq];
        let mut y_ineq = vec![0.0; m - n_eq];
        for i in 0..n_eq {
            y_eq[i] = -self.lp.row_scale[i] * self.pi[i];
        }
        for i in n_eq..m {
            let yi = -self.lp.row_scale[i] * self.pi[i];
            y_ineq[i - n_eq] = if yi > 0.0 { yi } else { 0.0 };
        }
        (y_eq, y_ineq)
    }

    /// Fill `self.y_buf` with unscaled Jaddle duals (for in-loop `exact_side_bound`).
    #[inline]
    fn fill_jaddle_duals(&mut self) {
        let m = self.lp.m;
        let n_eq = self.lp.n_eq;
        for i in 0..n_eq {
            self.y_buf[i] = -self.lp.row_scale[i] * self.pi[i];
        }
        for i in n_eq..m {
            let yi = -self.lp.row_scale[i] * self.pi[i];
            self.y_buf[i] = if yi > 0.0 { yi } else { 0.0 };
        }
    }

    /// Load a basis and variable box `[lower, upper]`, factorize `B`, compute
    /// duals/reduced costs, repair bounded dual-infeasible nonbasics, and
    /// compute `x_B`. Returns `Ok(true)` if ready for Dual Phase II,
    /// `Ok(false)` if the box is trivially empty (`l_j > u_j`), or `Err` if
    /// the basis is invalid, singular, or dual-infeasible on an unbounded var.
    pub fn load_basis(
        &mut self,
        basis: &CompactBasis,
        lower: &[f64],
        upper: &[f64],
        init_exact_dse: bool,
    ) -> Result<bool, &'static str> {
        let n = self.lp.n;
        let m = self.lp.m;
        let total = n + m;
        // Until this succeeds there is no usable basis or factorization.
        self.has_basis = false;
        if basis.col_status.len() != n || basis.row_status.len() > m {
            return Err("basis size mismatch");
        }
        if lower.len() != n || upper.len() != n {
            return Err("bound size mismatch");
        }

        // Load bounds and check trivial infeasibility.
        self.orig_lo.copy_from_slice(lower);
        self.orig_up.copy_from_slice(upper);
        for j in 0..n {
            let (lo, up) = (lower[j], upper[j]);
            if bounds_cross(lo, up) {
                return Ok(false);
            }
            let (lo, up) = if lo > up { (lo, lo) } else { (lo, up) };
            self.orig_up[j] = up;
            let inv_cs = self.lp.inv_col_scale[j];
            self.sc_lo[j] = if lo.is_finite() { lo * inv_cs } else { -INF };
            self.sc_up[j] = if up.is_finite() { up * inv_cs } else { INF };
        }
        for i in 0..m {
            self.sc_lo[n + i] = 0.0;
            self.sc_up[n + i] = if i < self.lp.n_eq { 0.0 } else { INF };
        }

        // Reset costs (unperturbed).
        self.work_cost[..n].copy_from_slice(&self.lp.sc_c);
        self.work_cost[n..total].fill(0.0);
        self.perturbed = false;
        self.perturb_done = false;
        self.phase1_zero_rhs = false;

        // Decode basis status into basic_var / var_pos / status.
        self.var_pos.fill(NONE);
        let mut nb_basic = 0usize;
        for j in 0..n {
            let cs = basis.col_status[j];
            if cs == HS_BASIC {
                if nb_basic >= m {
                    return Err("too many basic variables");
                }
                self.basic_var[nb_basic] = j;
                self.var_pos[j] = nb_basic;
                self.status[j] = VarStatus::Basic;
                nb_basic += 1;
            } else {
                let (lo, up) = (self.sc_lo[j], self.sc_up[j]);
                self.status[j] = if lo == up && lo.is_finite() {
                    VarStatus::Fixed
                } else {
                    match cs {
                        HS_LOWER => {
                            if lo.is_finite() {
                                VarStatus::AtLower
                            } else if up.is_finite() {
                                VarStatus::AtUpper
                            } else {
                                VarStatus::Free
                            }
                        }
                        HS_UPPER => {
                            if up.is_finite() {
                                VarStatus::AtUpper
                            } else if lo.is_finite() {
                                VarStatus::AtLower
                            } else {
                                VarStatus::Free
                            }
                        }
                        HS_ZERO => {
                            if !lo.is_finite() && !up.is_finite() {
                                VarStatus::Free
                            } else if lo.is_finite() {
                                VarStatus::AtLower
                            } else {
                                VarStatus::AtUpper
                            }
                        }
                        _ => {
                            if lo.is_finite() {
                                VarStatus::AtLower
                            } else if up.is_finite() {
                                VarStatus::AtUpper
                            } else {
                                VarStatus::Free
                            }
                        }
                    }
                };
            }
        }
        let stored_rows = basis.row_status.len();
        for i in 0..m {
            let rs = if i < stored_rows {
                basis.row_status[i]
            } else {
                HS_BASIC // newly appended cut rows start basic
            };
            let v = n + i;
            if rs == HS_BASIC {
                if nb_basic >= m {
                    return Err("too many basic variables");
                }
                self.basic_var[nb_basic] = v;
                self.var_pos[v] = nb_basic;
                self.status[v] = VarStatus::Basic;
                nb_basic += 1;
            } else {
                self.status[v] = if i < self.lp.n_eq {
                    VarStatus::Fixed
                } else {
                    VarStatus::AtLower
                };
            }
        }
        if nb_basic != m {
            return Err("basis does not have m basic variables");
        }

        // Factorize B.
        self.lu
            .factorize(&self.lp, &self.basic_var)
            .map_err(|_| "singular basis")?;
        self.mutated_lu = false;

        // Compute duals pi = B^{-T} c_B and reduced costs rc.
        self.recompute_duals_and_rc();

        // Repair dual feasibility on bounded nonbasics by flipping them to the
        // opposite bound before computing x_B; fail if an unbounded nonbasic is
        // dual-infeasible.
        for j in 0..total {
            match self.status[j] {
                VarStatus::Basic | VarStatus::Fixed => {}
                VarStatus::AtLower => {
                    if self.rc[j] < -DUAL_TOL {
                        if self.sc_up[j].is_finite() {
                            self.status[j] = VarStatus::AtUpper;
                        } else if self.rc[j] < -1e-5 {
                            return Err("dual infeasible at lower");
                        }
                    }
                }
                VarStatus::AtUpper => {
                    if self.rc[j] > DUAL_TOL {
                        if self.sc_lo[j].is_finite() {
                            self.status[j] = VarStatus::AtLower;
                        } else if self.rc[j] > 1e-5 {
                            return Err("dual infeasible at upper");
                        }
                    }
                }
                VarStatus::Free => {
                    if self.rc[j].abs() > 1e-5 {
                        return Err("dual infeasible free variable");
                    }
                }
            }
        }

        // Compute basic primal values x_B = B^{-1} (b - N x_N) and objective.
        self.recompute_primal_and_obj();

        // Initialize DSE weights.
        if init_exact_dse && m <= 6000 {
            self.compute_exact_dse();
        } else {
            self.dse.fill(1.0);
            if let Some(weights) = &basis.weights {
                // `basic_var` was filled in the weights' order.
                for (d, &w) in self.dse.iter_mut().zip(weights.iter()) {
                    if w.is_finite() {
                        *d = (w as f64).max(MIN_DSE);
                    }
                }
            }
        }
        self.has_basis = true;
        Ok(true)
    }

    /// Re-solve over a new box `[lower, upper]` reusing the CURRENT basis and
    /// LU factorization (if already loaded) without re-factorizing `B`!
    /// Ideal when jumping between sibling/child nodes on the same thread.
    pub fn update_bounds_in_place(&mut self, lower: &[f64], upper: &[f64]) -> Result<bool, &'static str> {
        if !self.has_basis {
            return Err("no basis loaded");
        }
        let n = self.lp.n;
        let was_perturbed = self.perturbed;

        // Single read-only pass to find changed columns and reject empty boxes atomically.
        self.changed_cols.clear();
        if was_perturbed {
            for j in 0..n {
                if bounds_cross(lower[j], upper[j]) {
                    return Ok(false);
                }
                self.changed_cols.push(j);
            }
        } else {
            for j in 0..n {
                let lo = lower[j];
                let up = upper[j];
                if lo == self.orig_lo[j] && up == self.orig_up[j] {
                    continue;
                }
                if bounds_cross(lo, up) {
                    return Ok(false);
                }
                self.changed_cols.push(j);
            }
        }

        let mut force_dense_primal = false;
        if was_perturbed {
            self.unperturb_costs();
            self.recompute_duals_and_rc();
            for i in self.lp.n_eq..self.lp.m {
                let s = n + i;
                if self.status[s] == VarStatus::AtLower && self.rc[s] < -1e-5 {
                    self.has_basis = false;
                    self.primal_verified = false;
                    return Err("dual infeasible");
                }
            }
            force_dense_primal = true;
            self.primal_verified = false;
        }

        self.flips.clear();
        for c_idx in 0..self.changed_cols.len() {
            let j = self.changed_cols[c_idx];
            let (lo, up) = (lower[j], upper[j]);
            let (lo, up) = if lo > up { (lo, lo) } else { (lo, up) };
            self.orig_lo[j] = lo;
            self.orig_up[j] = up;
            let inv_cs = self.lp.inv_col_scale[j];
            let new_lo = if lo.is_finite() { lo * inv_cs } else { -INF };
            let new_up = if up.is_finite() { up * inv_cs } else { INF };
            let old_lo = self.sc_lo[j];
            let old_up = self.sc_up[j];
            let st = self.status[j];
            self.sc_lo[j] = new_lo;
            self.sc_up[j] = new_up;
            if st == VarStatus::Basic {
                if !force_dense_primal {
                    let p = self.var_pos[j];
                    self.refresh_basic(p);
                }
            } else {
                let old_val = match st {
                    VarStatus::AtLower | VarStatus::Fixed => old_lo,
                    VarStatus::AtUpper => old_up,
                    VarStatus::Free => 0.0,
                    VarStatus::Basic => unreachable!(),
                };
                let was_fixed = st == VarStatus::Fixed;
                if was_fixed {
                    // Fixed columns are skipped from piv_row during pivots, so
                    // refresh rc[j] from pi in O(nnz(A_j)) before unfixing or shifting.
                    let mut dot = 0.0_f64;
                    for k in self.lp.csc_ptr[j]..self.lp.csc_ptr[j + 1] {
                        dot += self.lp.sc_csc_val[k] * self.pi[self.lp.csc_idx[k] as usize];
                    }
                    self.rc[j] = self.work_cost[j] - dot;
                }
                if new_lo == new_up && new_lo.is_finite() {
                    self.status[j] = VarStatus::Fixed;
                } else if was_fixed
                    || st == VarStatus::Free
                    || (st == VarStatus::AtLower && !new_lo.is_finite())
                    || (st == VarStatus::AtUpper && !new_up.is_finite())
                {
                    // Pick dual-feasible bound.
                    self.status[j] = if self.rc[j] >= 0.0 && new_lo.is_finite() {
                        VarStatus::AtLower
                    } else if self.rc[j] <= 0.0 && new_up.is_finite() {
                        VarStatus::AtUpper
                    } else if new_lo.is_finite() {
                        VarStatus::AtLower
                    } else if new_up.is_finite() {
                        VarStatus::AtUpper
                    } else {
                        VarStatus::Free
                    };
                }
                // Check dual feasibility of nonbasic j.
                match self.status[j] {
                    VarStatus::AtLower if self.rc[j] < -DUAL_TOL => {
                        if new_up.is_finite() {
                            self.status[j] = VarStatus::AtUpper;
                        } else if self.rc[j] < -1e-5 {
                            self.has_basis = false;
                            self.primal_verified = false;
                            return Err("dual infeasible");
                        }
                    }
                    VarStatus::AtUpper if self.rc[j] > DUAL_TOL => {
                        if new_lo.is_finite() {
                            self.status[j] = VarStatus::AtLower;
                        } else if self.rc[j] > 1e-5 {
                            self.has_basis = false;
                            self.primal_verified = false;
                            return Err("dual infeasible");
                        }
                    }
                    VarStatus::Free if self.rc[j].abs() > 1e-5 => {
                        self.has_basis = false;
                        self.primal_verified = false;
                        return Err("dual infeasible");
                    }
                    _ => {}
                }
                let new_val = match self.status[j] {
                    VarStatus::AtLower | VarStatus::Fixed => new_lo,
                    VarStatus::AtUpper => new_up,
                    VarStatus::Free => 0.0,
                    VarStatus::Basic => unreachable!(),
                };
                let dx = new_val - old_val;
                if !dx.is_finite() {
                    force_dense_primal = true;
                } else if dx != 0.0 && !force_dense_primal {
                    if self.flips.len() < 32 {
                        self.flips.push((j, dx));
                    } else {
                        force_dense_primal = true;
                    }
                }
            }
        }
        if force_dense_primal {
            self.recompute_primal_and_obj();
            self.primal_verified = false;
        } else if !self.flips.is_empty() {
            // Apply all <= 32 nonbasic shifts in a single sparse FTRAN!
            self.primal_verified = false;
            self.rhs_sparse.clear();
            for idx in 0..self.flips.len() {
                let (j, dx) = self.flips[idx];
                self.obj += self.rc[j] * dx;
                for k in self.lp.csc_ptr[j]..self.lp.csc_ptr[j + 1] {
                    self.rhs_sparse
                        .add(self.lp.csc_idx[k] as usize, self.lp.sc_csc_val[k] * dx);
                }
            }
            self.lu.ftran(&self.rhs_sparse, FtranKind::Flips, &mut self.alpha_q, &mut self.ws);
            for &i in &self.alpha_q.indices {
                self.xb[i] -= self.alpha_q.values[i];
            }
            for k in 0..self.alpha_q.indices.len() {
                let i = self.alpha_q.indices[k];
                self.update_infeas(i);
            }
        }
        Ok(true)
    }

    /// Take an O(1)-rollback snapshot of the current factored node state.
    /// Refactorizes first if `lu.eta_count() > 0` so the snapshot sits cleanly
    /// at 0 etas.
    pub fn snapshot(&mut self, exact_dse: bool) -> Result<NodeSnapshot, &'static str> {
        if self.perturbed {
            self.unperturb_costs();
            self.recompute_duals_and_rc();
        }
        if self.lu.eta_count() > 0 {
            self.has_basis = false;
            // Should this fail, restoring an older snapshot has to refactorize.
            self.mutated_lu = true;
            self.lu
                .factorize(&self.lp, &self.basic_var)
                .map_err(|_| "singular basis on snapshot")?;
            self.has_basis = true;
            self.recompute_duals_and_rc();
            self.recompute_primal_and_obj();
        }
        if exact_dse && self.lp.m <= 6000 {
            self.compute_exact_dse();
        }
        self.mutated_lu = false;
        Ok(NodeSnapshot {
            basic_var: self.basic_var.clone(),
            var_pos: self.var_pos.clone(),
            status: self.status.clone(),
            sc_lo: self.sc_lo.clone(),
            sc_up: self.sc_up.clone(),
            orig_lo: self.orig_lo.clone(),
            orig_up: self.orig_up.clone(),
            xb: self.xb.clone(),
            pi: self.pi.clone(),
            rc: self.rc.clone(),
            dse: self.dse.clone(),
            infeas_rows: self.infeas_rows.clone(),
            basic_lo: self.basic_lo.clone(),
            basic_up: self.basic_up.clone(),
            infeas_sq: self.infeas_sq.clone(),
            eta_snap: self.lu.snapshot_etas(),
            obj: self.obj,
        })
    }

    /// Restore the solver to `snap`. If LU was not refactorized since the
    /// snapshot (the 95%+ common case), this does ZERO refactorizations!
    pub fn restore(&mut self, snap: &NodeSnapshot) -> Result<(), &'static str> {
        self.basic_var.copy_from_slice(&snap.basic_var);
        self.var_pos.copy_from_slice(&snap.var_pos);
        self.status.copy_from_slice(&snap.status);
        self.sc_lo.copy_from_slice(&snap.sc_lo);
        self.sc_up.copy_from_slice(&snap.sc_up);
        self.orig_lo.copy_from_slice(&snap.orig_lo);
        self.orig_up.copy_from_slice(&snap.orig_up);
        self.xb.copy_from_slice(&snap.xb);
        self.pi.copy_from_slice(&snap.pi);
        self.rc.copy_from_slice(&snap.rc);
        self.dse.copy_from_slice(&snap.dse);
        self.basic_lo.copy_from_slice(&snap.basic_lo);
        self.basic_up.copy_from_slice(&snap.basic_up);
        self.infeas_sq.copy_from_slice(&snap.infeas_sq);
        for &p32 in &self.infeas_rows {
            self.infeas_pos[p32 as usize] = NONE_U32;
        }
        self.infeas_rows.clear();
        self.infeas_rows.extend_from_slice(&snap.infeas_rows);
        for (idx, &p32) in self.infeas_rows.iter().enumerate() {
            self.infeas_pos[p32 as usize] = idx as u32;
        }
        self.obj = snap.obj;
        self.primal_verified = false;
        if self.perturbed {
            self.unperturb_costs();
        }
        self.has_basis = true;
        if self.mutated_lu {
            self.has_basis = false;
            self.lu
                .factorize(&self.lp, &self.basic_var)
                .map_err(|_| "singular on restore")?;
            self.has_basis = true;
            self.mutated_lu = false;
        } else {
            self.lu.rollback_etas(snap.eta_snap);
        }
        Ok(())
    }

    /// Fast single-column bound tightening on top of a snapshot (or optimal
    /// node). For a basic column: O(1). For a nonbasic column: 1 sparse FTRAN
    /// + immediate dual objective lift! Returns `false` if `[new_lo, new_up]`
    /// is empty.
    pub fn tighten_col_bound(&mut self, col: usize, new_lo: f64, new_up: f64) -> bool {
        if bounds_cross(new_lo, new_up) {
            return false;
        }
        let (new_lo, new_up) = if new_lo > new_up {
            (new_lo, new_lo)
        } else {
            (new_lo, new_up)
        };
        let inv_cs = self.lp.inv_col_scale[col];
        let sc_new_lo = if new_lo.is_finite() { new_lo * inv_cs } else { -INF };
        let sc_new_up = if new_up.is_finite() { new_up * inv_cs } else { INF };

        self.orig_lo[col] = new_lo;
        self.orig_up[col] = new_up;

        match self.status[col] {
            VarStatus::Basic => {
                self.sc_lo[col] = sc_new_lo;
                self.sc_up[col] = sc_new_up;
                let p = self.var_pos[col];
                self.refresh_basic(p);
                true
            }
            VarStatus::Fixed => {
                let old_val = self.sc_lo[col];
                self.sc_lo[col] = sc_new_lo;
                self.sc_up[col] = sc_new_up;
                let dx = sc_new_lo - old_val;
                if dx != 0.0 {
                    let mut dot = 0.0_f64;
                    for k in self.lp.csc_ptr[col]..self.lp.csc_ptr[col + 1] {
                        dot += self.lp.sc_csc_val[k] * self.pi[self.lp.csc_idx[k] as usize];
                    }
                    self.rc[col] = self.work_cost[col] - dot;
                    self.shift_nonbasic_col(col, dx);
                }
                true
            }
            VarStatus::AtLower => {
                let old_val = self.sc_lo[col];
                self.sc_lo[col] = sc_new_lo;
                self.sc_up[col] = sc_new_up;
                let new_val = sc_new_lo;
                if sc_new_lo == sc_new_up && sc_new_lo.is_finite() {
                    self.status[col] = VarStatus::Fixed;
                }
                let dx = new_val - old_val;
                if dx != 0.0 {
                    self.shift_nonbasic_col(col, dx);
                }
                true
            }
            VarStatus::AtUpper => {
                let old_val = self.sc_up[col];
                self.sc_lo[col] = sc_new_lo;
                self.sc_up[col] = sc_new_up;
                let new_val = sc_new_up;
                if sc_new_lo == sc_new_up && sc_new_lo.is_finite() {
                    self.status[col] = VarStatus::Fixed;
                }
                let dx = new_val - old_val;
                if dx != 0.0 {
                    self.shift_nonbasic_col(col, dx);
                }
                true
            }
            VarStatus::Free => {
                self.sc_lo[col] = sc_new_lo;
                self.sc_up[col] = sc_new_up;
                if sc_new_lo == sc_new_up && sc_new_lo.is_finite() {
                    self.status[col] = VarStatus::Fixed;
                    if sc_new_lo != 0.0 {
                        self.shift_nonbasic_col(col, sc_new_lo);
                    }
                } else if sc_new_lo.is_finite() && (sc_new_lo > 0.0 || !sc_new_up.is_finite() || self.rc[col] >= 0.0) {
                    self.status[col] = VarStatus::AtLower;
                    if sc_new_lo != 0.0 {
                        self.shift_nonbasic_col(col, sc_new_lo);
                    }
                } else if sc_new_up.is_finite() {
                    self.status[col] = VarStatus::AtUpper;
                    if sc_new_up != 0.0 {
                        self.shift_nonbasic_col(col, sc_new_up);
                    }
                }
                true
            }
        }
    }

    /// Update `x_B` and `obj` when nonbasic structural column `col` moves by
    /// scaled amount `dx`: `x_B -= (B^{-1} A_col) * dx`, `obj += rc[col] * dx`.
    fn shift_nonbasic_col(&mut self, col: usize, dx: f64) {
        self.primal_verified = false;
        self.rhs_sparse.clear();
        for k in self.lp.csc_ptr[col]..self.lp.csc_ptr[col + 1] {
            let v = self.lp.sc_csc_val[k];
            if v != 0.0 {
                self.rhs_sparse.set(self.lp.csc_idx[k] as usize, v);
            }
        }
        self.lu.ftran(&self.rhs_sparse, FtranKind::Column, &mut self.alpha_q, &mut self.ws);
        for &i in &self.alpha_q.indices {
            self.xb[i] -= self.alpha_q.values[i] * dx;
        }
        for k in 0..self.alpha_q.indices.len() {
            let i = self.alpha_q.indices[k];
            self.update_infeas(i);
        }
        self.obj += self.rc[col] * dx;
    }

    /// How far scaled variable `v` may be past a bound.
    #[inline(always)]
    fn primal_tol(&self, v: usize) -> f64 {
        if !self.unscaled_tol {
            return PRIMAL_TOL;
        }
        let n = self.lp.n;
        let scale = if v < n { self.lp.inv_col_scale[v] } else { self.lp.row_scale[v - n] };
        (UNSCALED_SHARE * UNSCALED_TOL * scale).clamp(MIN_PRIMAL_TOL, PRIMAL_TOL)
    }

    /// Maintain the sparse primal-infeasible row list in O(1) when row `p`
    /// changes its value, basic variable, or bounds.
    #[inline(always)]
    fn update_infeas(&mut self, p: usize) {
        let x = self.xb[p];
        let viol = (self.basic_lo[p] - x).max(x - self.basic_up[p]);
        let bad = viol > self.primal_tol(self.basic_var[p]);
        self.infeas_sq[p] = viol * viol;
        let pos = self.infeas_pos[p];
        if bad {
            if pos == NONE_U32 {
                self.infeas_pos[p] = self.infeas_rows.len() as u32;
                self.infeas_rows.push(p as u32);
            }
        } else if pos != NONE_U32 {
            let idx = pos as usize;
            let last_p = self.infeas_rows.pop().unwrap();
            if idx < self.infeas_rows.len() {
                self.infeas_rows[idx] = last_p;
                self.infeas_pos[last_p as usize] = idx as u32;
            }
            self.infeas_pos[p] = NONE_U32;
        }
    }

    /// Reread the bounds of the variable basic in position `p`.
    #[inline]
    fn refresh_basic(&mut self, p: usize) {
        let v = self.basic_var[p];
        self.basic_lo[p] = self.sc_lo[v];
        self.basic_up[p] = self.sc_up[v];
        self.update_infeas(p);
    }

    /// Rebuild `infeas_rows` and the basic bounds from scratch in O(m) after a
    /// dense primal recompute.
    fn rebuild_infeas(&mut self) {
        for &p32 in &self.infeas_rows {
            self.infeas_pos[p32 as usize] = NONE_U32;
        }
        self.infeas_rows.clear();
        for p in 0..self.lp.m {
            self.refresh_basic(p);
        }
    }

    /// Compute exact DSE weights `dse[p] = ||B^{-T} e_p||_2^2` for all `p`.
    pub fn compute_exact_dse(&mut self) {
        let m = self.lp.m;
        for p in 0..m {
            self.lu.btran_unit(p, &mut self.rho, &mut self.ws);
            let mut norm2 = 0.0_f64;
            for &i in &self.rho.indices {
                let v = self.rho.values[i];
                norm2 += v * v;
            }
            self.dse[p] = norm2.max(MIN_DSE);
        }
    }

    fn recompute_duals_and_rc(&mut self) {
        let m = self.lp.m;
        let n = self.lp.n;
        let total = n + m;
        for p in 0..m {
            self.dense_tmp[p] = self.work_cost[self.basic_var[p]];
        }
        self.lu.btran_dense(&self.dense_tmp, &mut self.pi, &mut self.ws);

        for j in 0..n {
            if self.status[j] == VarStatus::Basic {
                self.rc[j] = 0.0;
            } else {
                let mut dot = 0.0_f64;
                for k in self.lp.csc_ptr[j]..self.lp.csc_ptr[j + 1] {
                    dot += self.lp.sc_csc_val[k] * self.pi[self.lp.csc_idx[k] as usize];
                }
                self.rc[j] = self.work_cost[j] - dot;
            }
        }
        for i in 0..m {
            let v = n + i;
            if self.status[v] == VarStatus::Basic {
                self.rc[v] = 0.0;
            } else {
                self.rc[v] = self.work_cost[v] - self.pi[i];
            }
        }
        let _ = total;
    }

    fn recompute_primal_and_obj(&mut self) {
        let m = self.lp.m;
        let n = self.lp.n;
        if self.phase1_zero_rhs {
            self.dense_tmp.fill(0.0);
        } else {
            self.dense_tmp.copy_from_slice(&self.lp.sc_b);
        }
        let mut obj = 0.0_f64;
        for j in 0..n {
            let xj = match self.status[j] {
                VarStatus::Basic | VarStatus::Free => continue,
                VarStatus::AtLower | VarStatus::Fixed => self.sc_lo[j],
                VarStatus::AtUpper => self.sc_up[j],
            };
            if xj != 0.0 {
                obj += self.work_cost[j] * xj;
                for k in self.lp.csc_ptr[j]..self.lp.csc_ptr[j + 1] {
                    self.dense_tmp[self.lp.csc_idx[k] as usize] -= self.lp.sc_csc_val[k] * xj;
                }
            }
        }
        // In Phase II nonbasic slacks sit at 0.0; in Phase I inequality slacks
        // have bounds [0, 1] and may sit at AtUpper (1.0).
        if self.phase1_zero_rhs {
            for i in self.lp.n_eq..m {
                let s = n + i;
                if self.status[s] == VarStatus::AtUpper {
                    let xs = self.sc_up[s];
                    if xs != 0.0 {
                        obj += self.work_cost[s] * xs;
                        self.dense_tmp[i] -= xs;
                    }
                }
            }
        }
        self.lu.ftran_dense(&self.dense_tmp, &mut self.xb, &mut self.ws);
        for p in 0..m {
            obj += self.work_cost[self.basic_var[p]] * self.xb[p];
        }
        self.obj = obj;
        self.primal_verified = false;
        self.rebuild_infeas();
    }

    /// Move nonbasic costs away from their bounds' break-even point by random
    /// amounts proportional to `1 + |c_j|`, to break dual degeneracy.
    fn perturb_costs(&mut self, level: f64) {
        if self.perturb_done {
            return;
        }
        let n = self.lp.n;
        let c_max = self.lp.sc_c.iter().fold(0.0_f64, |a, &c| a.max(c.abs()));
        let magnitude = if c_max > 100.0 {
            c_max.sqrt().sqrt()
        } else if c_max > 0.0 {
            c_max
        } else {
            1.0
        };
        let base = PERTURB_SCALE * magnitude * level;
        for j in 0..n + self.lp.m {
            let sign = match self.status[j] {
                VarStatus::AtLower => 1.0,
                VarStatus::AtUpper => -1.0,
                _ => continue,
            };
            let size = if j < n { 1.0 + self.lp.sc_c[j].abs() } else { 1.0 };
            let delta = sign * base * size * (1.0 + self.rng.random());
            self.shift_cost(j, delta);
        }
        self.perturb_done = true;
        self.stats.perturbations += 1;
    }

    /// Change the working cost of nonbasic `j`, keeping `rc` and `obj` exact.
    #[inline]
    fn shift_cost(&mut self, j: usize, delta: f64) {
        self.work_cost[j] += delta;
        self.rc[j] += delta;
        let x = match self.status[j] {
            VarStatus::AtLower | VarStatus::Fixed => self.sc_lo[j],
            VarStatus::AtUpper => self.sc_up[j],
            VarStatus::Free | VarStatus::Basic => 0.0,
        };
        self.obj += delta * x;
        self.perturbed = true;
    }

    fn unperturb_costs(&mut self) {
        if !self.perturbed {
            return;
        }
        let n = self.lp.n;
        self.work_cost[..n].copy_from_slice(&self.lp.sc_c);
        self.work_cost[n..].fill(0.0);
        self.perturbed = false;
        self.perturb_done = false;
    }

    /// Cold-start Dual Revised Simplex (triangular equality crash + Dual Phase I
    /// for unbounded/free variables + Dual Phase II) requiring NO initial basis.
    pub fn solve_cold(
        &mut self,
        lower: &[f64],
        upper: &[f64],
        is_int: &[bool],
        opts: &SolveOptions,
    ) -> SolveOutcome {
        let n = self.lp.n;
        let m = self.lp.m;
        let total = n + m;
        if lower.len() != n || upper.len() != n {
            return self.fail(FailReason::BadInput, 0);
        }

        // 1. Load bounds and check trivial empty box.
        self.has_basis = false;
        self.primal_verified = false;
        self.phase1_zero_rhs = false;
        self.last_farkas = None;
        for j in 0..n {
            let (lo, up) = (lower[j], upper[j]);
            if bounds_cross(lo, up) {
                return SolveOutcome {
                    status: SolveStatus::Infeasible,
                    pivots: 0,
                    obj: INF,
                    rigorous_bound: Some((INF, true)),
                };
            }
            let (lo, up) = if lo > up { (lo, lo) } else { (lo, up) };
            self.orig_lo[j] = lo;
            self.orig_up[j] = up;
            let inv_cs = self.lp.inv_col_scale[j];
            self.sc_lo[j] = if lo.is_finite() { lo * inv_cs } else { -INF };
            self.sc_up[j] = if up.is_finite() { up * inv_cs } else { INF };
        }
        for i in 0..m {
            self.sc_lo[n + i] = 0.0;
            self.sc_up[n + i] = if i < self.lp.n_eq { 0.0 } else { INF };
        }

        // Reset costs (unperturbed).
        self.work_cost[..n].copy_from_slice(&self.lp.sc_c);
        self.work_cost[n..total].fill(0.0);
        self.perturbed = false;
        self.perturb_done = false;

        // 2. Build all-slack basis + strictly lower-triangular equality crash.
        self.var_pos.fill(NONE);
        for j in 0..n {
            self.status[j] = VarStatus::AtLower;
        }
        for i in 0..m {
            let s = n + i;
            self.basic_var[i] = s;
            self.var_pos[s] = i;
            self.status[s] = VarStatus::Basic;
        }

        if self.lp.n_eq > 0 {
            let mut eq_rows: Vec<(usize, usize)> = Vec::with_capacity(self.lp.n_eq);
            for i in 0..self.lp.n_eq {
                let deg = self.lp.csr_ptr[i + 1] - self.lp.csr_ptr[i];
                if deg > 0 {
                    eq_rows.push((deg, i));
                }
            }
            eq_rows.sort_unstable();
            let mut col_blocked = vec![false; n];
            for &(_, i) in &eq_rows {
                let start = self.lp.csr_ptr[i];
                let end = self.lp.csr_ptr[i + 1];
                let mut row_max = 0.0_f64;
                for k in start..end {
                    let j = self.lp.csr_idx[k] as usize;
                    if !col_blocked[j] && self.sc_lo[j] < self.sc_up[j] {
                        let av = self.lp.sc_csr_val[k].abs();
                        if av > row_max {
                            row_max = av;
                        }
                    }
                }
                if row_max < 1e-9 {
                    continue;
                }
                let thresh = 0.1 * row_max;
                let mut best_j = NONE;
                let mut best_key = (u8::MAX, usize::MAX);
                for k in start..end {
                    let j = self.lp.csr_idx[k] as usize;
                    if col_blocked[j] || self.sc_lo[j] >= self.sc_up[j] {
                        continue;
                    }
                    if self.lp.sc_csr_val[k].abs() < thresh {
                        continue;
                    }
                    let lo_fin = self.sc_lo[j].is_finite();
                    let up_fin = self.sc_up[j].is_finite();
                    // Prefer free vars, then half-bounded, then double-bounded; tie-break by col nnz.
                    let tier = match (lo_fin, up_fin) {
                        (false, false) => 0u8,
                        (true, false) | (false, true) => 1u8,
                        (true, true) => 2u8,
                    };
                    let col_nnz = self.lp.csc_ptr[j + 1] - self.lp.csc_ptr[j];
                    let key = (tier, col_nnz);
                    if key < best_key {
                        best_key = key;
                        best_j = j;
                    }
                }
                if best_j != NONE {
                    let s = n + i;
                    self.status[s] = VarStatus::Fixed;
                    self.var_pos[s] = NONE;
                    self.basic_var[i] = best_j;
                    self.var_pos[best_j] = i;
                    self.status[best_j] = VarStatus::Basic;
                    for k in start..end {
                        col_blocked[self.lp.csr_idx[k] as usize] = true;
                    }
                }
            }
        }

        // Factorize initial basis (fallback to pure all-slack if crash ever fails).
        if self.lu.factorize(&self.lp, &self.basic_var).is_err() {
            self.var_pos.fill(NONE);
            for j in 0..n {
                self.status[j] = VarStatus::AtLower;
            }
            for i in 0..m {
                let s = n + i;
                self.basic_var[i] = s;
                self.var_pos[s] = i;
                self.status[s] = VarStatus::Basic;
            }
            if self.lu.factorize(&self.lp, &self.basic_var).is_err() {
                return self.fail(FailReason::SingularBasis, 0);
            }
        }
        self.mutated_lu = false;
        self.recompute_duals_and_rc();

        // 3. Assign nonbasic statuses and count dual infeasibilities.
        let mut dual_infeas = 0usize;
        for j in 0..total {
            if self.status[j] == VarStatus::Basic {
                continue;
            }
            let lo = self.sc_lo[j];
            let up = self.sc_up[j];
            let rc = self.rc[j];
            if lo == up && lo.is_finite() {
                self.status[j] = VarStatus::Fixed;
            } else if lo.is_finite() && up.is_finite() {
                self.status[j] = if rc >= 0.0 {
                    VarStatus::AtLower
                } else {
                    VarStatus::AtUpper
                };
            } else if lo.is_finite() {
                self.status[j] = VarStatus::AtLower;
                if rc < -DUAL_TOL {
                    dual_infeas += 1;
                }
            } else if up.is_finite() {
                self.status[j] = VarStatus::AtUpper;
                if rc > DUAL_TOL {
                    dual_infeas += 1;
                }
            } else {
                self.status[j] = VarStatus::Free;
                if rc.abs() > DUAL_TOL {
                    dual_infeas += 1;
                }
            }
        }

        self.dse.fill(1.0);
        // The weights are 1 only for an all-slack basis, not the crash's.
        if self.basic_var.iter().any(|&v| v < n) {
            self.compute_exact_dse();
        }
        let mut phase1_pivots = 0usize;

        // 4. Dual Phase I (auxiliary primal bounds in [-1, 1] with zero RHS) if needed.
        if dual_infeas > 0 {
            let saved_lo = self.sc_lo.clone();
            let saved_up = self.sc_up.clone();
            for j in 0..total {
                let lo_fin = saved_lo[j].is_finite();
                let up_fin = saved_up[j].is_finite();
                let (p1_lo, p1_up) = match (lo_fin, up_fin) {
                    (true, true) => (0.0, 0.0),
                    (true, false) => (0.0, 1.0),
                    (false, true) => (-1.0, 0.0),
                    (false, false) => (-1.0, 1.0),
                };
                self.sc_lo[j] = p1_lo;
                self.sc_up[j] = p1_up;
                if self.status[j] != VarStatus::Basic {
                    if p1_lo == p1_up {
                        self.status[j] = VarStatus::Fixed;
                    } else if self.rc[j] >= 0.0 {
                        self.status[j] = VarStatus::AtLower;
                    } else {
                        self.status[j] = VarStatus::AtUpper;
                    }
                }
            }
            self.phase1_zero_rhs = true;
            self.recompute_primal_and_obj();

            let p1_opts = SolveOptions {
                max_iters: (opts.max_iters / 2).max(1),
                deadline: opts.deadline,
                obj_cutoff: None,
                exact_cutoff: None,
                allow_refactor: opts.allow_refactor,
                strict_optimal: false,
                perturb_first: true,
                cleanup_budget: None,
            };
            let p1_out = self.solve(&p1_opts, is_int);
            phase1_pivots = p1_out.pivots;

            // Always restore original bounds & RHS mode before proceeding or returning.
            self.phase1_zero_rhs = false;
            self.sc_lo.copy_from_slice(&saved_lo);
            self.sc_up.copy_from_slice(&saved_up);
            if self.perturbed {
                self.unperturb_costs();
            }

            if p1_out.status != SolveStatus::Optimal {
                if p1_out.status == SolveStatus::TimeLimit {
                    return SolveOutcome {
                        status: SolveStatus::TimeLimit,
                        pivots: phase1_pivots,
                        obj: 0.0,
                        rigorous_bound: None,
                    };
                }
                // Keep the specific reason when Phase I itself failed.
                let reason = match p1_out.status {
                    SolveStatus::Failed => self.stats.last_fail.unwrap_or(FailReason::Phase1NotOptimal),
                    _ => FailReason::Phase1NotOptimal,
                };
                return self.fail(reason, phase1_pivots);
            }

            // Refresh LU & reduced costs cleanly at the end of Phase I.
            if self.lu.eta_count() > 0 {
                if self.lu.factorize(&self.lp, &self.basic_var).is_err() {
                    return self.fail(FailReason::SingularBasis, phase1_pivots);
                }
            }
            self.recompute_duals_and_rc();

            // Re-assign nonbasic statuses on original bounds & verify dual feasibility.
            let dual_check_tol = 1e-5 * (1.0 + self.lp.c_max_abs);
            for j in 0..total {
                if self.status[j] == VarStatus::Basic {
                    continue;
                }
                let lo = self.sc_lo[j];
                let up = self.sc_up[j];
                let rc = self.rc[j];
                if lo == up && lo.is_finite() {
                    self.status[j] = VarStatus::Fixed;
                } else if lo.is_finite() && up.is_finite() {
                    self.status[j] = if rc >= 0.0 {
                        VarStatus::AtLower
                    } else {
                        VarStatus::AtUpper
                    };
                } else if lo.is_finite() {
                    self.status[j] = VarStatus::AtLower;
                    if rc < -dual_check_tol {
                        return self.fail(FailReason::Phase1DualInfeasible, phase1_pivots);
                    }
                } else if up.is_finite() {
                    self.status[j] = VarStatus::AtUpper;
                    if rc > dual_check_tol {
                        return self.fail(FailReason::Phase1DualInfeasible, phase1_pivots);
                    }
                } else {
                    self.status[j] = VarStatus::Free;
                    if rc.abs() > dual_check_tol {
                        return self.fail(FailReason::Phase1DualInfeasible, phase1_pivots);
                    }
                }
            }
            // The DSE weights depend only on the basis, so Phase I's carry over.
        }

        // 5. Dual Phase II on original bounds and RHS.
        self.recompute_primal_and_obj();
        self.has_basis = true;
        let mut p2_opts = *opts;
        p2_opts.perturb_first = true;
        p2_opts.max_iters = opts.max_iters.saturating_sub(phase1_pivots);
        let mut out = self.solve(&p2_opts, is_int);
        out.pivots += phase1_pivots;
        if out.status != SolveStatus::Optimal {
            self.has_basis = false;
        }
        out
    }

    /// Crossover: an optimal basic solution from an approximate primal-dual
    /// point `x`, `(y_eq, y_ineq)` (Jaddle sign convention, unscaled), such as
    /// a first-order solver's.
    ///
    /// Megiddo's two pushes from the all-slack basis, which cannot be
    /// singular. The dual push starts from the point's reduced costs and, for
    /// each basic variable that has one, drives it to zero or swaps the
    /// variable out, never turning another's sign. The primal push then moves
    /// every variable still between its bounds to one, or into the basis;
    /// basic reduced costs are all zero by then, so the duals stand. What the
    /// point's errors leave dual infeasible is shifted away and the dual
    /// simplex run, whose primal cleanup removes the shifts. Accuracy only
    /// affects the number of pivots; `outcome.pivots` counts them all. Should
    /// any of this fail, or the cleanup pass `opts.cleanup_budget`, the LP is
    /// solved from cold with what is left of the limits.
    #[allow(clippy::too_many_arguments)]
    pub fn crossover(
        &mut self,
        lower: &[f64],
        upper: &[f64],
        x: &[f64],
        y_eq: &[f64],
        y_ineq: &[f64],
        opts: &SolveOptions,
        is_int: &[bool],
    ) -> SolveOutcome {
        let out = self.push_and_solve(lower, upper, x, y_eq, y_ineq, opts, is_int);
        if out.status != SolveStatus::Failed
            || self.stats.last_fail == Some(FailReason::BadInput)
            || out.pivots >= opts.max_iters
        {
            return out;
        }
        self.stats.fallbacks += 1;
        let mut rest = *opts;
        rest.max_iters = opts.max_iters - out.pivots;
        rest.cleanup_budget = None;
        let mut cold = self.solve_cold(lower, upper, is_int, &rest);
        cold.pivots += out.pivots;
        cold
    }

    /// `crossover` without its fallback.
    #[allow(clippy::too_many_arguments)]
    fn push_and_solve(
        &mut self,
        lower: &[f64],
        upper: &[f64],
        x: &[f64],
        y_eq: &[f64],
        y_ineq: &[f64],
        opts: &SolveOptions,
        is_int: &[bool],
    ) -> SolveOutcome {
        let (n, m) = (self.lp.n, self.lp.m);
        if lower.len() != n
            || upper.len() != n
            || x.len() != n
            || y_eq.len() != self.lp.n_eq
            || y_ineq.len() != m - self.lp.n_eq
        {
            return self.fail(FailReason::BadInput, 0);
        }
        self.has_basis = false;
        self.primal_verified = false;
        self.phase1_zero_rhs = false;
        self.last_farkas = None;
        self.stats.last_fail = None;
        self.stats.push_drift = 0.0;
        self.good_basis.clear();
        for j in 0..n {
            let (lo, up) = (lower[j], upper[j]);
            if bounds_cross(lo, up) {
                return SolveOutcome {
                    status: SolveStatus::Infeasible,
                    pivots: 0,
                    obj: INF,
                    rigorous_bound: Some((INF, true)),
                };
            }
            let up = up.max(lo);
            self.orig_lo[j] = lo;
            self.orig_up[j] = up;
            let inv_cs = self.lp.inv_col_scale[j];
            self.sc_lo[j] = if lo.is_finite() { lo * inv_cs } else { -INF };
            self.sc_up[j] = if up.is_finite() { up * inv_cs } else { INF };
        }
        for i in 0..m {
            self.sc_lo[n + i] = 0.0;
            self.sc_up[n + i] = if i < self.lp.n_eq { 0.0 } else { INF };
        }
        self.work_cost[..n].copy_from_slice(&self.lp.sc_c);
        self.work_cost[n..].fill(0.0);
        self.perturbed = false;
        self.perturb_done = false;

        self.var_pos.fill(NONE);
        for i in 0..m {
            self.basic_var[i] = n + i;
            self.var_pos[n + i] = i;
            self.status[n + i] = VarStatus::Basic;
        }
        // Place each column on a bound, or leave it to be pushed: `value` and
        // `queue` hold the scaled value and target of those in between.
        let mut value = vec![0.0; n];
        let mut queue: Vec<(usize, f64)> = Vec::new();
        // The point's reduced costs.
        let mut reduced = vec![0.0; n];
        for j in 0..n {
            let (lo, up) = (lower[j], upper[j].max(lower[j]));
            let mut d = self.lp.sc_c[j] * self.lp.inv_col_scale[j];
            for k in self.lp.csc_ptr[j]..self.lp.csc_ptr[j + 1] {
                let i = self.lp.csc_idx[k] as usize;
                let y = if i < self.lp.n_eq { y_eq[i] } else { y_ineq[i - self.lp.n_eq] };
                let a = self.lp.sc_csc_val[k] * self.lp.inv_row_scale[i] * self.lp.inv_col_scale[j];
                d += a * y;
            }
            reduced[j] = d;
            let v = x[j].max(lo).min(up);
            let (sc_lo, sc_up) = (self.sc_lo[j], self.sc_up[j]);
            // The bound the reduced cost points at, else the nearer one.
            let to_lower = if lo.is_finite() && up.is_finite() {
                d > 0.0 || (d == 0.0 && v - lo <= up - v)
            } else {
                lo.is_finite()
            };
            let (target, status) = if lo == up {
                (sc_lo, VarStatus::Fixed)
            } else if to_lower && lo.is_finite() {
                (sc_lo, VarStatus::AtLower)
            } else if up.is_finite() {
                (sc_up, VarStatus::AtUpper)
            } else {
                (0.0, VarStatus::Free)
            };
            self.status[j] = status;
            let snapped = lo == up
                || (lo.is_finite() && d > 0.0 && v - lo <= d)
                || (up.is_finite() && d < 0.0 && up - v <= -d);
            let sc_v = v * self.lp.inv_col_scale[j];
            if !snapped && sc_v != target {
                value[j] = sc_v;
                queue.push((j, target));
            }
        }
        if self.lu.factorize(&self.lp, &self.basic_var).is_err() {
            return self.fail(FailReason::SingularBasis, 0);
        }
        self.mutated_lu = false;
        // Which columns are still between their bounds.
        let mut between = vec![false; n];
        for &(j, _) in &queue {
            between[j] = true;
        }
        // Columns on a bound keep that value until they enter.
        for j in 0..n {
            if !between[j] {
                value[j] = match self.status[j] {
                    VarStatus::AtLower | VarStatus::Fixed => self.sc_lo[j],
                    VarStatus::AtUpper => self.sc_up[j],
                    _ => 0.0,
                };
            }
        }
        self.push_primal(&value, &between);
        self.save_good_basis();

        // Scaled reduced costs of the point. A column between its bounds has
        // none: it will be basic, or end on whichever bound it is pushed to.
        for j in 0..n {
            self.rc[j] = if between[j] { 0.0 } else { reduced[j] * self.lp.col_scale[j] };
        }
        for i in 0..m {
            let y = if i < self.lp.n_eq { y_eq[i] } else { y_ineq[i - self.lp.n_eq] };
            self.rc[n + i] = y * self.lp.inv_row_scale[i];
        }

        let mut pivots = 0usize;
        match self.push_to_vertex(&mut value, &mut between, &queue, opts, &mut pivots) {
            Ok(()) => {
                self.stats.refactors += 1;
                if self.lu.factorize(&self.lp, &self.basic_var).is_ok() {
                    self.resync_primal(&value, &between);
                } else if self.return_to_good_basis().is_err() {
                    return self.fail(FailReason::SingularRefactor, pivots);
                }
            }
            // Pushing on would meet the same singular basis again: leave the
            // rest to the simplex.
            Err(SolveStatus::Failed) => {
                if self.return_to_good_basis().is_err() {
                    return self.fail(FailReason::SingularRefactor, pivots);
                }
            }
            Err(status) => {
                return SolveOutcome {
                    status,
                    pivots,
                    obj: 0.0,
                    rigorous_bound: None,
                }
            }
        }
        self.recompute_duals_and_rc();
        // The wrong slack bound cannot be flipped to, and flipping a column
        // would throw away the point, so shift every wrong-signed cost.
        for j in 0..n + m {
            let d = self.dual_infeasibility(j);
            if d > DUAL_TOL {
                let delta = -self.rc[j];
                self.shift_cost(j, delta);
            }
        }
        self.dse.fill(1.0);
        self.recompute_primal_and_obj();
        self.has_basis = true;
        let mut rest = *opts;
        rest.max_iters = opts.max_iters.saturating_sub(pivots);
        rest.perturb_first = false;
        let mut out = self.solve(&rest, is_int);
        out.pivots += pivots;
        if out.status != SolveStatus::Optimal {
            self.has_basis = false;
        }
        out
    }

    /// Crossover's dual push, then its primal push of `queue`'s `(column,
    /// target)` pairs. `Err` gives the limit that stopped them, or `Failed` if
    /// a basis turned out singular (`good_basis` then holds the last good one).
    fn push_to_vertex(
        &mut self,
        value: &mut [f64],
        between: &mut [bool],
        queue: &[(usize, f64)],
        opts: &SolveOptions,
        pivots: &mut usize,
    ) -> Result<(), SolveStatus> {
        let (n, m) = (self.lp.n, self.lp.m);
        let stop = self.stop.clone();
        let stopped = |round: usize, pivots: usize| {
            if pivots >= opts.max_iters {
                Some(SolveStatus::IterationLimit)
            } else if round & 63 == 0 && past(opts.deadline, &stop) {
                Some(SolveStatus::TimeLimit)
            } else {
                None
            }
        };

        // Dual push.
        for p in 0..m {
            if let Some(status) = stopped(p, *pivots) {
                return Err(status);
            }
            let v = self.basic_var[p];
            let d = self.rc[v];
            self.rc[v] = 0.0;
            // Only a reduced cost outweighing the distance to its bound means
            // the variable belongs there (in unscaled terms).
            let (lo, up) = (self.sc_lo[v], self.sc_up[v]);
            let scale = if v < n {
                self.lp.col_scale[v]
            } else {
                self.lp.inv_row_scale[v - n]
            };
            let leaves = if lo == up {
                d.abs() > DUAL_TOL
            } else if d > DUAL_TOL {
                lo.is_finite() && (self.xb[p] - lo) * scale <= d / scale
            } else if d < -DUAL_TOL {
                up.is_finite() && (up - self.xb[p]) * scale <= -d / scale
            } else {
                false
            };
            if !leaves {
                continue;
            }
            let dir = d.signum();
            // `Some((q, step, pivot))`, or `None` if nothing may enter.
            let entering = loop {
                self.lu.btran_unit_save_ft(p, &mut self.rho, &mut self.ws);
                self.compute_pivot_row();
                let (q, t) = self.dual_push_ratio(dir, d.abs(), between);
                if q == NONE {
                    break Some((NONE, dir * t, 0.0));
                }
                self.load_column(q);
                self.lu
                    .ftran_save_ft(&self.rhs_sparse, p, &mut self.alpha_q, &mut self.ws);
                let apq = self.alpha_q.values[p];
                if self.pivot_agrees(apq, self.piv_row.values[q]) {
                    break Some((q, dir * t, apq));
                }
                if self.lu.eta_count() == 0 {
                    break None; // left for the cost shifts
                }
                self.push_refactor(value, between)?;
            };
            let Some((q, step, apq)) = entering else {
                continue;
            };
            for &j in &self.piv_row.indices {
                self.rc[j] -= step * self.piv_row.values[j];
            }
            if q == NONE {
                continue; // its reduced cost reached zero: it stays
            }
            // The leaving variable moves onto its bound, the entering one
            // takes up the difference.
            let at_lower = lo == up || d > 0.0;
            let bound = if at_lower { lo } else { up };
            let delta = (self.xb[p] - bound) / apq;
            let start = if q < n { value[q] } else { 0.0 };
            self.push_pivot(p, q, at_lower, delta, start + delta, value, between);
            self.rc[q] = 0.0;
            self.rc[v] = d - step;
            *pivots += 1;
            if self.lu.push_ft(p, apq, &self.ws).is_err() || self.wants_refactor(MAX_ETA_DEFAULT) {
                self.push_refactor(value, between)?;
            }
        }

        // Primal push.
        for (round, &(q, target)) in queue.iter().enumerate() {
            if let Some(status) = stopped(round, *pivots) {
                return Err(status);
            }
            if !between[q] {
                continue; // it entered in the dual push (and may have left since)
            }
            let dist = target - value[q];
            let dir = if dist > 0.0 { 1.0 } else { -1.0 };
            // `Some((p, step, pivot))`, or `None` to go all the way to `target`.
            let blocking = loop {
                self.load_column(q);
                self.lu
                    .ftran(&self.rhs_sparse, FtranKind::Column, &mut self.alpha_q, &mut self.ws);
                let (p, t) = self.primal_push_ratio(dir);
                if dist.abs() <= t {
                    break None;
                }
                self.lu
                    .ftran_save_ft(&self.rhs_sparse, p, &mut self.alpha_q, &mut self.ws);
                self.lu.btran_unit_save_ft(p, &mut self.rho, &mut self.ws);
                let apq = self.alpha_q.values[p];
                let from_row: f64 = self
                    .rhs_sparse
                    .indices
                    .iter()
                    .map(|&i| self.rhs_sparse.values[i] * self.rho.values[i])
                    .sum();
                if self.pivot_agrees(apq, from_row) {
                    break Some((p, dir * t, apq));
                }
                if self.lu.eta_count() == 0 {
                    break None; // the simplex repairs what this violates
                }
                self.push_refactor(value, between)?;
            };
            let Some((p, step, apq)) = blocking else {
                self.step_basics(NONE, dist);
                between[q] = false;
                value[q] = target;
                continue;
            };
            self.push_pivot(p, q, dir * apq > 0.0, step, value[q] + step, value, between);
            *pivots += 1;
            if self.lu.push_ft(p, apq, &self.ws).is_err() || self.wants_refactor(MAX_ETA_DEFAULT) {
                self.push_refactor(value, between)?;
            }
        }
        Ok(())
    }

    /// Whether a pivot is large enough and FTRAN and BTRAN agree on it.
    fn pivot_agrees(&self, from_column: f64, from_row: f64) -> bool {
        from_column.abs() > self.pivot_tol()
            && (from_column - from_row).abs() <= 1e-4 * (1.0 + from_column.abs())
    }

    /// Harris ratio test of the dual push on `rc - t * dir * piv_row` for
    /// `t <= limit`: the entering variable (`NONE` if `limit` is reached
    /// first) and `t`. Columns still `between` their bounds enter first.
    fn dual_push_ratio(&self, dir: f64, limit: f64, between: &[bool]) -> (usize, f64) {
        let n = self.lp.n;
        let tol = self.pivot_tol();
        let room = |j: usize, a: f64| -> Option<f64> {
            if j < n && between[j] {
                return Some(0.0);
            }
            match self.status[j] {
                VarStatus::AtLower if a > 0.0 => Some(self.rc[j].max(0.0)),
                VarStatus::AtUpper if a < 0.0 => Some((-self.rc[j]).max(0.0)),
                VarStatus::Free => Some(0.0),
                _ => None,
            }
        };
        let mut t_max = INF;
        for &j in &self.piv_row.indices {
            let a = dir * self.piv_row.values[j];
            if a.abs() > tol {
                if let Some(gap) = room(j, a) {
                    t_max = t_max.min((gap + DUAL_TOL) / a.abs());
                }
            }
        }
        if t_max >= limit {
            return (NONE, limit);
        }
        let (mut q, mut t, mut best) = (NONE, limit, 0.0_f64);
        for &j in &self.piv_row.indices {
            let a = dir * self.piv_row.values[j];
            if a.abs() > tol && a.abs() > best {
                if let Some(gap) = room(j, a) {
                    if gap / a.abs() <= t_max {
                        best = a.abs();
                        q = j;
                        t = gap / a.abs();
                    }
                }
            }
        }
        (q, t)
    }

    /// Harris ratio test of the primal push on `x_B - t * dir * alpha_q`: the
    /// blocking position (`NONE` if there is none) and `t`. A basic variable
    /// already past the bound it moves towards does not block: it could only
    /// leave by jumping back there, which would break `Ax = b`.
    fn primal_push_ratio(&self, dir: f64) -> (usize, f64) {
        let tol = self.pivot_tol();
        let room = |i: usize, a: f64| {
            let gap = if a > 0.0 {
                self.xb[i] - self.basic_lo[i]
            } else {
                self.basic_up[i] - self.xb[i]
            };
            (a.abs() > tol && gap >= -self.primal_tol(self.basic_var[i])).then(|| gap.max(0.0))
        };
        let mut t_max = INF;
        for &i in &self.alpha_q.indices {
            let a = dir * self.alpha_q.values[i];
            if let Some(gap) = room(i, a) {
                t_max = t_max.min((gap + self.primal_tol(self.basic_var[i])) / a.abs());
            }
        }
        let (mut p, mut t, mut best) = (NONE, INF, 0.0_f64);
        for &i in &self.alpha_q.indices {
            let a = dir * self.alpha_q.values[i];
            if a.abs() > best {
                if let Some(gap) = room(i, a) {
                    if gap / a.abs() <= t_max {
                        best = a.abs();
                        p = i;
                        t = gap / a.abs();
                    }
                }
            }
        }
        (p, t)
    }

    /// Basis change of a push: `q` enters in position `p` at `entering` after
    /// moving by `step`, and the leaving variable goes to a bound.
    #[allow(clippy::too_many_arguments)]
    fn push_pivot(
        &mut self,
        p: usize,
        q: usize,
        at_lower: bool,
        step: f64,
        entering: f64,
        value: &mut [f64],
        between: &mut [bool],
    ) {
        let n = self.lp.n;
        let leave = self.basic_var[p];
        if leave < n {
            value[leave] = if at_lower { self.sc_lo[leave] } else { self.sc_up[leave] };
        }
        if q < n {
            between[q] = false;
        }
        self.change_basis(p, q, at_lower);
        self.step_basics(p, step);
        self.xb[p] = entering;
        self.refresh_basic(p);
        self.stats.pivots += 1;
        self.stats.push_pivots += 1;
    }

    /// Refactorize during a push and recompute `x_B`.
    fn push_refactor(&mut self, value: &[f64], between: &[bool]) -> Result<(), SolveStatus> {
        self.stats.refactors += 1;
        self.mutated_lu = true;
        if self.lu.factorize(&self.lp, &self.basic_var).is_err() {
            return Err(SolveStatus::Failed);
        }
        self.save_good_basis();
        self.resync_primal(value, between);
        Ok(())
    }

    /// `x_B` during crossover's pushes, where the columns marked `between` sit
    /// at `value` and not on a bound.
    fn push_primal(&mut self, value: &[f64], between: &[bool]) {
        let (n, m) = (self.lp.n, self.lp.m);
        self.dense_tmp.copy_from_slice(&self.lp.sc_b);
        for j in 0..n {
            let xj = match self.status[j] {
                VarStatus::Basic => continue,
                _ if between[j] => value[j],
                VarStatus::AtLower | VarStatus::Fixed => self.sc_lo[j],
                VarStatus::AtUpper => self.sc_up[j],
                VarStatus::Free => 0.0,
            };
            if xj != 0.0 {
                for k in self.lp.csc_ptr[j]..self.lp.csc_ptr[j + 1] {
                    self.dense_tmp[self.lp.csc_idx[k] as usize] -= self.lp.sc_csc_val[k] * xj;
                }
            }
        }
        self.lu.ftran_dense(&self.dense_tmp, &mut self.xb, &mut self.ws);
        debug_assert_eq!(self.xb.len(), m);
        self.rebuild_infeas();
    }

    /// `push_primal`, recording in `stats.push_drift` how far off the updated
    /// `x_B` was.
    fn resync_primal(&mut self, value: &[f64], between: &[bool]) {
        self.y_buf.copy_from_slice(&self.xb);
        self.push_primal(value, between);
        let drift = self
            .y_buf
            .iter()
            .zip(&self.xb)
            .fold(0.0_f64, |d, (old, new)| d.max((old - new).abs() / (1.0 + new.abs())));
        self.stats.push_drift = self.stats.push_drift.max(drift);
    }

    /// Run Dual Revised Simplex (Phase II) from the currently loaded dual-feasible
    /// basis. `is_int` is needed only when `opts.exact_cutoff` or rigorous
    /// Farkas verification is requested.
    pub fn solve(&mut self, opts: &SolveOptions, is_int: &[bool]) -> SolveOutcome {
        let m = self.lp.m;
        let n = self.lp.n;
        let max_etas = if opts.allow_refactor {
            MAX_ETA_DEFAULT.min(m.max(48))
        } else {
            opts.max_iters.clamp(64, 256)
        };
        let mut pivots = 0usize;
        let mut degenerate_streak = 0usize;
        let mut consecutive_refactors = 0usize;
        let mut cleanup_rounds = 0usize;
        let mut cleanup_pivots = 0usize;
        let mut degenerate_share = 0.0_f64;
        let mut perturb_level = 1.0_f64;
        let mut dse_rejects = 0usize;
        let mut next_exact = 0usize;
        if opts.perturb_first {
            self.perturb_costs(1.0);
        }
        self.last_farkas = None;
        self.stats.last_fail = None;
        self.good_basis.clear();
        if self.lu.eta_count() == 0 {
            self.save_good_basis();
        }
        // True costs were restored mid-solve, so dual feasibility is in doubt.
        let mut costs_reset = false;

        // Quick pre-pivot cutoff check (nonbasic shift may already exceed cutoff!).
        if let Some(cut) = opts.obj_cutoff {
            if self.obj > cut {
                if let Some((limit, roundoff, rc_tol)) = opts.exact_cutoff {
                    self.fill_jaddle_duals();
                    let (b, rig) = self.lp.exact_side_bound(
                        &self.y_buf,
                        &self.orig_lo,
                        &self.orig_up,
                        is_int,
                        roundoff,
                        rc_tol,
                    );
                    if rig && b > limit {
                        return SolveOutcome {
                            status: SolveStatus::Cutoff,
                            pivots: 0,
                            obj: self.obj,
                            rigorous_bound: Some((b, rig)),
                        };
                    }
                } else {
                    return SolveOutcome {
                        status: SolveStatus::Cutoff,
                        pivots: 0,
                        obj: self.obj,
                        rigorous_bound: None,
                    };
                }
            }
        }

        loop {
            if pivots >= opts.max_iters {
                return SolveOutcome {
                    status: SolveStatus::IterationLimit,
                    pivots,
                    obj: self.obj,
                    rigorous_bound: None,
                };
            }
            if pivots & 15 == 0 {
                if self.past(opts.deadline) {
                    return SolveOutcome {
                        status: SolveStatus::TimeLimit,
                        pivots,
                        obj: self.obj,
                        rigorous_bound: None,
                    };
                }
            }

            // 1. Sparse DSE Pricing: pick leaving row `p` in O(|infeas|) maximizing viol^2 / dse[p].
            let mut best_p = NONE;
            let mut best_score = 0.0_f64;
            for &p in &self.infeas_rows {
                let p = p as usize;
                let score = self.infeas_sq[p] / self.dse[p];
                if score > best_score {
                    best_score = score;
                    best_p = p;
                }
            }

            // 2. No primal violation -> check optimality / unperturb / verify residuals!
            if best_p == NONE {
                if self.perturbed || costs_reset {
                    costs_reset = false;
                    self.unperturb_costs();
                    self.recompute_duals_and_rc();
                    self.recompute_primal_and_obj();
                    // The basis is optimal for the moved costs only. Repair
                    // what the true costs make dual infeasible by primal
                    // pivots, which keep it primal feasible.
                    if self.count_dual_infeasible() > 0 {
                        cleanup_rounds += 1;
                        if cleanup_rounds > MAX_CLEANUP_ROUNDS {
                            return self.fail(FailReason::CleanupRounds, pivots);
                        }
                        let mut room = opts.max_iters - pivots;
                        let budget = opts.cleanup_budget.map(|b| b.saturating_sub(cleanup_pivots));
                        let budgeted = budget.is_some_and(|b| b < room);
                        if budgeted {
                            room = budget.unwrap_or(room);
                        }
                        match self.primal_cleanup(room, opts.deadline, opts.allow_refactor) {
                            Ok(k) => {
                                pivots += k;
                                cleanup_pivots += k;
                            }
                            Err((k, SolveStatus::IterationLimit)) if budgeted => {
                                return self.fail(FailReason::CleanupBudget, pivots + k)
                            }
                            Err((k, SolveStatus::Failed)) => {
                                return self.fail(FailReason::CleanupDualInfeasible, pivots + k)
                            }
                            Err((k, status)) => {
                                return SolveOutcome {
                                    status,
                                    pivots: pivots + k,
                                    obj: self.obj,
                                    rigorous_bound: None,
                                }
                            }
                        }
                        continue;
                    }
                    if !self.infeas_rows.is_empty() {
                        continue;
                    }
                }

                // If strict_optimal and residuals are off, refresh from fresh LU
                // (or recompute primal/dual if accumulated sparse bound updates drifted).
                if opts.strict_optimal && !(self.primal_verified && pivots == 0) {
                    if !self.check_unscaled_solution_ok() {
                        if !self.unscaled_tol {
                            // A large column scale hides a violation from
                            // the pivots: they go on with it in view.
                            self.unscaled_tol = true;
                            self.rebuild_infeas();
                            if !self.infeas_rows.is_empty() {
                                continue;
                            }
                        }
                        if opts.allow_refactor && self.lu.eta_count() > 0 && consecutive_refactors < 3 {
                            consecutive_refactors += 1;
                            if self.refactorize_and_recompute().is_ok() {
                                continue;
                            }
                        } else if consecutive_refactors == 0 {
                            consecutive_refactors += 1;
                            self.recompute_duals_and_rc();
                            self.recompute_primal_and_obj();
                            continue;
                        }
                        return self.fail(FailReason::Residual, pivots);
                    }
                    self.primal_verified = true;
                }
                return SolveOutcome {
                    status: SolveStatus::Optimal,
                    pivots,
                    obj: self.obj,
                    rigorous_bound: None,
                };
            }

            // Violation, and -1.0 when it is of the lower bound, +1.0 of the upper.
            let below = self.basic_lo[best_p] - self.xb[best_p];
            let above = self.xb[best_p] - self.basic_up[best_p];
            let (best_viol, best_s) = if below > above { (below, -1.0) } else { (above, 1.0) };

            // 3. BTRAN: solve B^T rho = e_{best_p} and capture FT row-eta.
            self.lu.btran_unit_save_ft(best_p, &mut self.rho, &mut self.ws);

            // Compute exact ||rho||^2 for DSE self-correction.
            let mut rho_norm2 = 0.0_f64;
            for &i in &self.rho.indices {
                let v = self.rho.values[i];
                rho_norm2 += v * v;
            }
            if !rho_norm2.is_finite() || rho_norm2 <= 0.0 {
                if opts.allow_refactor && self.lu.eta_count() > 0 && consecutive_refactors < 2 {
                    consecutive_refactors += 1;
                    if self.refactorize_and_recompute().is_ok() {
                        continue;
                    }
                }
                return self.fail(FailReason::BadRho, pivots);
            }
            let stored = self.dse[best_p];
            self.dse[best_p] = rho_norm2.max(MIN_DSE);
            if stored < DSE_ACCEPT * rho_norm2 && dse_rejects < MAX_DSE_REJECTS {
                // The row looked better than it is; price again with its true weight.
                dse_rejects += 1;
                self.stats.dse_rejects += 1;
                continue;
            }
            dse_rejects = 0;

            // 4. Form pivot row alpha_j = rho^T a_j over nonbasics.
            self.compute_pivot_row();

            // 5. BFRT + Harris two-pass dual ratio test.
            let ratio_res = self.dual_ratio_test(best_s, best_viol);
            let (enter_q, bp_flips_len, alpha_q_btran) = match ratio_res {
                RatioOutcome::Pivot(q, nflips, ab_btran) => (q, nflips, ab_btran),
                RatioOutcome::Infeasible => {
                    // Verify Farkas ray rigorously before declaring primal infeasible!
                    // Unscaled Jaddle Farkas ray: y_ray[i] = -s * row_scale[i] * rho[i].
                    self.y_buf.fill(0.0);
                    for &i in &self.rho.indices {
                        let yi = -best_s * self.lp.row_scale[i] * self.rho.values[i];
                        self.y_buf[i] = if i >= self.lp.n_eq && yi < 0.0 { 0.0 } else { yi };
                    }
                    if self.lp.verify_farkas(&self.y_buf, &self.orig_lo, &self.orig_up, is_int) {
                        self.last_farkas = self.lp.farkas_terms(&self.y_buf);
                        return SolveOutcome {
                            status: SolveStatus::Infeasible,
                            pivots,
                            obj: INF,
                            rigorous_bound: Some((INF, true)),
                        };
                    }
                    // If perturbed or stale etas, unperturb/refactorize and retry once!
                    if self.perturbed {
                        self.unperturb_costs();
                        costs_reset = true;
                        if opts.allow_refactor && self.lu.eta_count() > 0 {
                            let _ = self.refactorize_and_recompute();
                        } else {
                            self.recompute_duals_and_rc();
                            self.recompute_primal_and_obj();
                        }
                        continue;
                    }
                    if opts.allow_refactor && self.lu.eta_count() > 0 && consecutive_refactors < 2 {
                        consecutive_refactors += 1;
                        if self.refactorize_and_recompute().is_ok() {
                            continue;
                        }
                    }
                    // Could not certify infeasibility rigorously -> fall back to HiGHS!
                    return self.fail(FailReason::FarkasUnverified, pivots);
                }
                RatioOutcome::Numerical => {
                    if opts.allow_refactor && self.lu.eta_count() > 0 && consecutive_refactors < 2 {
                        consecutive_refactors += 1;
                        if self.refactorize_and_recompute().is_ok() {
                            continue;
                        }
                    }
                    return self.fail(FailReason::RatioNumerical, pivots);
                }
            };

            // 6. FTRAN for entering column q: B alpha_q = A_q (capturing FT spike).
            self.load_column(enter_q);
            self.lu
                .ftran_save_ft(&self.rhs_sparse, best_p, &mut self.alpha_q, &mut self.ws);

            let apq = self.alpha_q.values[best_p];
            let expected_apq = best_s * alpha_q_btran;
            let piv_err = (apq - expected_apq).abs() / (1.0 + apq.abs().max(expected_apq.abs()));
            if !apq.is_finite() || apq.abs() < MIN_PIVOT_TOL || piv_err > 1e-4 {
                if opts.allow_refactor && self.lu.eta_count() > 0 && consecutive_refactors < 2 {
                    consecutive_refactors += 1;
                    if self.refactorize_and_recompute().is_ok() {
                        continue;
                    }
                }
                return self.fail(FailReason::PivotMismatch, pivots);
            }
            consecutive_refactors = 0;

            // 7. Apply BFRT bound flips to x_B (if any) in one single FTRAN!
            if bp_flips_len > 0 {
                self.rhs_sparse.clear();
                for idx in 0..bp_flips_len {
                    let (fvar, dx) = self.flips[idx];
                    self.status[fvar] = match self.status[fvar] {
                        VarStatus::AtLower => VarStatus::AtUpper,
                        VarStatus::AtUpper => VarStatus::AtLower,
                        other => other,
                    };
                    self.obj += self.rc[fvar] * dx;
                    if fvar >= n {
                        self.rhs_sparse.add(fvar - n, dx);
                    } else {
                        for k in self.lp.csc_ptr[fvar]..self.lp.csc_ptr[fvar + 1] {
                            self.rhs_sparse.add(self.lp.csc_idx[k] as usize, self.lp.sc_csc_val[k] * dx);
                        }
                    }
                }
                self.lu.ftran(&self.rhs_sparse, FtranKind::Flips, &mut self.tau, &mut self.ws);
                for &i in &self.tau.indices {
                    self.xb[i] -= self.tau.values[i];
                }
                for k in 0..self.tau.indices.len() {
                    let i = self.tau.indices[k];
                    self.update_infeas(i);
                }
            }

            // 8. Compute FTRAN tau = B^{-1} rho for exact Forrest–Goldfarb DSE update.
            self.lu.ftran(&self.rho, FtranKind::Dse, &mut self.tau, &mut self.ws);

            // 9. Primal update.
            let leave_v = self.basic_var[best_p];
            let leave_bound = if best_s < 0.0 {
                self.sc_lo[leave_v]
            } else {
                self.sc_up[leave_v]
            };
            // Remaining primal violation at row `best_p` after any BFRT flips.
            let rem_viol = best_s * (self.xb[best_p] - leave_bound);
            let enter_old_val = match self.status[enter_q] {
                VarStatus::AtLower | VarStatus::Fixed => self.sc_lo[enter_q],
                VarStatus::AtUpper => self.sc_up[enter_q],
                VarStatus::Free | VarStatus::Basic => 0.0,
            };
            let delta_xq = (self.xb[best_p] - leave_bound) / apq;
            for &i in &self.alpha_q.indices {
                if i != best_p {
                    self.xb[i] -= self.alpha_q.values[i] * delta_xq;
                }
            }
            self.xb[best_p] = enter_old_val + delta_xq;

            // 10. Dual & reduced cost update.
            let raw_theta = self.rc[enter_q] / (best_s * apq);
            let theta = if self.status[enter_q] == VarStatus::Free {
                raw_theta
            } else {
                raw_theta.max(0.0)
            };
            let step = best_s * theta;
            // Slipped reduced costs are put back at up to twice the tolerance
            // (below), so a step from one that small makes no real progress.
            // Neither do the bound flips it passes: counting either as
            // progress lets boxed LPs with many ties cycle unperturbed.
            let degenerate = self.rc[enter_q].abs() <= 2.0 * DUAL_TOL;
            if step != 0.0 {
                for &i in &self.rho.indices {
                    self.pi[i] += step * self.rho.values[i];
                }
                // The Harris test lets reduced costs slip past zero by the
                // tolerance. Absorb more than that in the cost, or it would
                // build up over the pivots, and land at a small random value:
                // exactly zero would be a new tie.
                self.changed_cols.clear();
                for &j in &self.piv_row.indices {
                    let d = self.rc[j] - step * self.piv_row.values[j];
                    self.rc[j] = d;
                    let slipped = match self.status[j] {
                        VarStatus::AtLower => d < -DUAL_TOL,
                        VarStatus::AtUpper => d > DUAL_TOL,
                        _ => false,
                    };
                    if slipped && j != enter_q {
                        self.changed_cols.push(j);
                    }
                }
                for k in 0..self.changed_cols.len() {
                    let j = self.changed_cols[k];
                    let d = self.rc[j];
                    let size = DUAL_TOL * (1.0 + self.rng.random());
                    self.shift_cost(j, -d - d.signum() * size);
                }
            }
            self.rc[enter_q] = 0.0;
            self.rc[leave_v] = -step;

            // Update dual objective estimate (exact including BFRT flips).
            if theta > 0.0 && rem_viol > 0.0 {
                self.obj += theta * rem_viol;
            }
            degenerate_streak = if degenerate { degenerate_streak + 1 } else { 0 };

            // 11. Forrest–Goldfarb exact DSE weight update.
            self.update_dse(best_p, apq, rho_norm2);

            // 12. Update basis bookkeeping & sparse primal-infeasible row list.
            self.change_basis(best_p, enter_q, best_s < 0.0);
            for k in 0..self.alpha_q.indices.len() {
                let i = self.alpha_q.indices[k];
                if i != best_p {
                    self.update_infeas(i);
                }
            }
            self.refresh_basic(best_p);

            // 13. Push Forrest–Tomlin update onto LU.
            self.primal_verified = false;
            if self.lu.push_ft(best_p, apq, &self.ws).is_err() {
                if opts.allow_refactor && self.refactorize_and_recompute().is_ok() {
                    // recovered
                } else {
                    return self.fail(FailReason::SingularRefactor, pivots);
                }
            }

            pivots += 1;
            self.stats.pivots += 1;
            self.stats.flips += bp_flips_len as u64;
            self.stats.degenerate += u64::from(degenerate);

            // 14. Adaptive anti-cycling cost perturbation.
            let newest = f64::from(u8::from(degenerate));
            degenerate_share += DEGENERATE_DECAY * (newest - degenerate_share);
            if !self.perturb_done {
                if degenerate_streak >= PERTURB_TRIGGER_STALL
                    || degenerate_share > PERTURB_TRIGGER_SHARE
                {
                    self.perturb_costs(perturb_level);
                    degenerate_share = 0.0;
                }
            } else if degenerate_share > PERTURB_AGAIN_SHARE && perturb_level < MAX_PERTURB_LEVEL {
                perturb_level *= PERTURB_GROWTH;
                self.perturb_done = false;
                self.perturb_costs(perturb_level);
                degenerate_share = 0.0;
            }

            // 15. Periodic refactorization if eta stack gets deep.
            if self.wants_refactor(max_etas) {
                if opts.allow_refactor {
                    if self.refactorize_and_recompute().is_err() {
                        return self.fail(FailReason::SingularRefactor, pivots);
                    }
                }
            }

            // 16. In-loop cutoff check (early exit once dual bound passes cutoff!).
            if let Some(cut) = opts.obj_cutoff {
                if self.obj > cut && pivots >= next_exact {
                    if let Some((limit, roundoff, rc_tol)) = opts.exact_cutoff {
                        // A check reads every nonzero: after one that proved
                        // too little, the next waits a few pivots.
                        next_exact = pivots + 4;
                        self.fill_jaddle_duals();
                        let (b, rig) = self.lp.exact_side_bound(
                            &self.y_buf,
                            &self.orig_lo,
                            &self.orig_up,
                            is_int,
                            roundoff,
                            rc_tol,
                        );
                        if rig && b > limit {
                            return SolveOutcome {
                                status: SolveStatus::Cutoff,
                                pivots,
                                obj: self.obj,
                                rigorous_bound: Some((b, rig)),
                            };
                        }
                    } else {
                        return SolveOutcome {
                            status: SolveStatus::Cutoff,
                            pivots,
                            obj: self.obj,
                            rigorous_bound: None,
                        };
                    }
                }
            }
        }
    }

    /// Pivot row `alpha_j = rho^T a_j` over nonbasic, non-fixed columns into
    /// `piv_row` (dense accumulation when `rho` is dense).
    fn compute_pivot_row(&mut self) {
        let (n, m) = (self.lp.n, self.lp.m);
        let lp = &*self.lp;
        let status = &self.status[..];
        let prices = |j: usize| !matches!(status[j], VarStatus::Basic | VarStatus::Fixed);
        let row = &mut self.piv_row;
        row.clear();
        if self.rho.indices.len() * 8 > m {
            // Add up whole rows and drop basic and fixed columns afterwards.
            let sums = &mut row.values[..n];
            for &i in &self.rho.indices {
                let ri = self.rho.values[i];
                let range = lp.csr_ptr[i]..lp.csr_ptr[i + 1];
                for (&j, &a) in lp.csr_idx[range.clone()].iter().zip(&lp.sc_csr_val[range]) {
                    sums[j as usize] += ri * a;
                }
            }
            row.indices.resize(n, 0);
            let mut found = 0usize;
            for j in 0..n {
                let keep = prices(j) & (row.values[j].abs() > 1e-15);
                row.indices[found] = j;
                found += usize::from(keep);
                row.values[j] = if keep { row.values[j] } else { 0.0 };
            }
            row.indices.truncate(found);
            for &i in &self.rho.indices {
                if prices(n + i) {
                    row.values[n + i] = self.rho.values[i];
                    row.indices.push(n + i);
                }
            }
        } else {
            for &i in &self.rho.indices {
                let ri = self.rho.values[i];
                // Slack column n + i is e_i, so alpha_{n+i} = ri.
                if prices(n + i) {
                    row.set(n + i, ri);
                }
                let range = lp.csr_ptr[i]..lp.csr_ptr[i + 1];
                for (&j, &a) in lp.csr_idx[range.clone()].iter().zip(&lp.sc_csr_val[range]) {
                    if prices(j as usize) {
                        row.add(j as usize, ri * a);
                    }
                }
            }
        }
    }

    /// Scaled column of `var` (structural or slack) into `rhs_sparse`.
    fn load_column(&mut self, var: usize) {
        let n = self.lp.n;
        self.rhs_sparse.clear();
        if var >= n {
            self.rhs_sparse.set(var - n, 1.0);
        } else {
            for k in self.lp.csc_ptr[var]..self.lp.csc_ptr[var + 1] {
                self.rhs_sparse.set(self.lp.csc_idx[k] as usize, self.lp.sc_csc_val[k]);
            }
        }
    }

    /// Forrest–Goldfarb update of the DSE weights for a pivot on row `p`, from
    /// `alpha_q`, `tau = B^{-1} rho` and `||rho||^2`.
    fn update_dse(&mut self, p: usize, apq: f64, rho_norm2: f64) {
        let inv_apq = 1.0 / apq;
        self.dse[p] = (rho_norm2 * inv_apq * inv_apq).max(MIN_DSE);
        for &i in &self.alpha_q.indices {
            if i != p {
                let gamma = self.alpha_q.values[i] * inv_apq;
                let updated = self.dse[i] - 2.0 * gamma * self.tau.values[i] + gamma * gamma * rho_norm2;
                let floor = (gamma * gamma * rho_norm2 * 1e-4).max(MIN_DSE);
                self.dse[i] = if updated > floor { updated } else { floor };
            }
        }
    }

    /// Smallest pivot to accept. A tiny one is trusted only straight after a
    /// factorization; later it may be nothing but accumulated error, and the
    /// ratio test's `Numerical` outcome refactorizes and tries again.
    #[inline]
    fn pivot_tol(&self) -> f64 {
        match self.lu.eta_count() {
            0 => MIN_PIVOT_TOL,
            _ => 1e-7,
        }
    }

    fn wants_refactor(&self, max_etas: usize) -> bool {
        self.lu.eta_count() >= max_etas || self.lu.eta_nnz() > self.lu.lu_nnz().max(2048) * 2
    }

    /// How far nonbasic `j`'s reduced cost is on the wrong side of zero.
    #[inline]
    fn dual_infeasibility(&self, j: usize) -> f64 {
        if self.held.get(j).is_some_and(|&held| held) {
            return 0.0;
        }
        match self.status[j] {
            VarStatus::AtLower => -self.rc[j],
            VarStatus::AtUpper => self.rc[j],
            VarStatus::Free => self.rc[j].abs(),
            VarStatus::Basic | VarStatus::Fixed => 0.0,
        }
    }

    fn count_dual_infeasible(&self) -> usize {
        (0..self.rc.len()).filter(|&j| self.dual_infeasibility(j) > DUAL_TOL).count()
    }

    /// Primal simplex from a primal feasible basis until no reduced cost has
    /// the wrong sign, for the few pivots left once perturbed costs are reset.
    /// Prices by Devex and keeps the DSE weights exact.
    /// Returns the pivots made, as `Err` with the reason if it did not finish.
    fn primal_cleanup(
        &mut self,
        max_pivots: usize,
        deadline: Option<Instant>,
        allow_refactor: bool,
    ) -> Result<usize, (usize, SolveStatus)> {
        let mut pivots = 0usize;
        let mut retried = false;
        self.devex.clear();
        self.devex.resize(self.rc.len(), 1.0);
        for round in 0usize.. {
            if pivots >= max_pivots {
                return Err((pivots, SolveStatus::IterationLimit));
            }
            if round & 15 == 0 && self.past(deadline) {
                return Err((pivots, SolveStatus::TimeLimit));
            }
            let mut q = NONE;
            let mut best_score = 0.0_f64;
            for j in 0..self.rc.len() {
                let d = self.dual_infeasibility(j);
                if d > DUAL_TOL && d * d > best_score * self.devex[j] {
                    best_score = d * d / self.devex[j];
                    q = j;
                }
            }
            if q == NONE {
                return Ok(pivots);
            }
            let dir = if self.rc[q] < 0.0 { 1.0 } else { -1.0 };
            self.load_column(q);
            self.lu
                .ftran(&self.rhs_sparse, FtranKind::Column, &mut self.alpha_q, &mut self.ws);

            let pivot_tol = self.pivot_tol();

            // Harris ratio test on `x_B - t * dir * alpha_q`.
            let gap = |s: &Self, i: usize, a: f64| {
                let v = s.basic_var[i];
                if a > 0.0 { s.xb[i] - s.sc_lo[v] } else { s.sc_up[v] - s.xb[i] }
            };
            let mut t_max = INF;
            for &i in &self.alpha_q.indices {
                let a = dir * self.alpha_q.values[i];
                if a.abs() > pivot_tol {
                    t_max = t_max.min((gap(self, i, a).max(0.0) + self.primal_tol(self.basic_var[i])) / a.abs());
                }
            }
            let mut p = NONE;
            let mut best = 0.0_f64;
            let mut t = INF;
            for &i in &self.alpha_q.indices {
                let a = dir * self.alpha_q.values[i];
                if a.abs() > pivot_tol && a.abs() > best {
                    let ratio = gap(self, i, a).max(0.0) / a.abs();
                    if ratio <= t_max {
                        best = a.abs();
                        p = i;
                        t = ratio;
                    }
                }
            }

            let span = self.sc_up[q] - self.sc_lo[q];
            if span <= t {
                if !span.is_finite() {
                    return Err((pivots, SolveStatus::Failed)); // no blocking row: unbounded direction
                }
                // The entering column reaches its other bound first.
                self.obj += self.rc[q] * dir * span;
                self.status[q] = if dir > 0.0 { VarStatus::AtUpper } else { VarStatus::AtLower };
                self.step_basics(NONE, dir * span);
                continue;
            }

            // The spike has to leave out row `p`, known only now.
            self.lu
                .ftran_save_ft(&self.rhs_sparse, p, &mut self.alpha_q, &mut self.ws);
            self.lu.btran_unit_save_ft(p, &mut self.rho, &mut self.ws);
            self.compute_pivot_row();
            let apq = self.alpha_q.values[p];
            let from_row = self.piv_row.values[q];
            if (apq - from_row).abs() > 1e-4 * (1.0 + apq.abs()) {
                if retried || !allow_refactor || self.refactorize_and_recompute().is_err() {
                    return Err((pivots, SolveStatus::Failed));
                }
                retried = true;
                continue;
            }
            retried = false;
            let rho_norm2: f64 = self.rho.indices.iter().map(|&i| self.rho.values[i].powi(2)).sum();
            self.lu
                .ftran(&self.rho, FtranKind::Dse, &mut self.tau, &mut self.ws);

            let at_lower = dir * apq > 0.0;
            let leave = self.basic_var[p];
            let start = match self.status[q] {
                VarStatus::AtLower => self.sc_lo[q],
                VarStatus::AtUpper => self.sc_up[q],
                _ => 0.0,
            };
            self.obj += self.rc[q] * dir * t;
            let step = self.rc[q] / apq;
            for &i in &self.rho.indices {
                self.pi[i] += step * self.rho.values[i];
            }
            for &j in &self.piv_row.indices {
                self.rc[j] -= step * self.piv_row.values[j];
            }
            self.rc[q] = 0.0;
            self.rc[leave] = -step;
            let weight = self.devex[q] / (apq * apq);
            if weight > MAX_DEVEX {
                self.devex.fill(1.0); // a new reference framework
            } else {
                for &j in &self.piv_row.indices {
                    let a = self.piv_row.values[j];
                    self.devex[j] = self.devex[j].max(a * a * weight);
                }
                self.devex[leave] = weight.max(1.0);
            }
            self.update_dse(p, apq, rho_norm2);
            self.xb[p] = start + dir * t;
            self.change_basis(p, q, at_lower);
            self.step_basics(p, dir * t);
            self.refresh_basic(p);
            pivots += 1;
            self.stats.pivots += 1;
            self.stats.primal_pivots += 1;

            let pushed = self.lu.push_ft(p, apq, &self.ws).is_ok();
            if (!pushed || (allow_refactor && self.wants_refactor(MAX_ETA_DEFAULT)))
                && (!allow_refactor || self.refactorize_and_recompute().is_err())
            {
                return Err((pivots, SolveStatus::Failed));
            }
        }
        unreachable!()
    }

    /// From an optimal basis, primal pivots inside the optimal face that move
    /// the integer columns of range 1 towards their rounding: only nonbasics
    /// with a zero reduced cost enter, so the LP's value stays and the basis
    /// stays optimal. At a very degenerate root the solve ends at a vertex
    /// that says little about the integers; this one is far less fractional.
    /// Returns the pivots made.
    pub fn face_moves(
        &mut self,
        is_int: &[bool],
        max_pivots: usize,
        deadline: Option<Instant>,
    ) -> Result<usize, &'static str> {
        if !self.has_basis {
            return Err("no basis");
        }
        let n = self.lp.n;
        self.unperturb_costs();
        self.refactorize_and_recompute()?;
        if !self.infeas_rows.is_empty() || self.count_dual_infeasible() > 0 {
            return Err("not optimal");
        }
        let x = self.get_primal();
        let held = (0..self.rc.len())
            .map(|j| self.status[j] != VarStatus::Basic && self.rc[j].abs() > DUAL_TOL)
            .collect();
        self.held = held;
        self.work_cost.fill(0.0);
        for j in 0..n {
            if is_int[j] && self.orig_up[j] - self.orig_lo[j] == 1.0 {
                let down = x[j] - self.orig_lo[j] < 0.5;
                self.work_cost[j] = if down { self.lp.col_scale[j] } else { -self.lp.col_scale[j] };
            }
        }
        self.perturbed = true; // the costs are not the LP's
        self.perturb_done = true;
        self.recompute_duals_and_rc();
        self.recompute_primal_and_obj();
        let moved = self.primal_cleanup(max_pivots, deadline, true);
        self.held.clear();
        self.unperturb_costs();
        self.refactorize_and_recompute()?;
        match moved {
            Ok(k) | Err((k, SolveStatus::IterationLimit | SolveStatus::TimeLimit)) => Ok(k),
            Err(_) => Err("moves failed"),
        }
    }

    /// `x_B -= t * alpha_q` for every row but `skip`.
    fn step_basics(&mut self, skip: usize, t: f64) {
        self.primal_verified = false;
        for k in 0..self.alpha_q.indices.len() {
            let i = self.alpha_q.indices[k];
            if i != skip {
                self.xb[i] -= t * self.alpha_q.values[i];
                self.update_infeas(i);
            }
        }
    }

    /// Swap `enter` into basis position `p`; the leaving variable goes to its
    /// lower or upper bound.
    fn change_basis(&mut self, p: usize, enter: usize, at_lower: bool) {
        let leave = self.basic_var[p];
        self.basic_var[p] = enter;
        self.var_pos[enter] = p;
        self.var_pos[leave] = NONE;
        self.status[enter] = VarStatus::Basic;
        let (lo, up) = (self.sc_lo[leave], self.sc_up[leave]);
        self.status[leave] = if lo == up && lo.is_finite() {
            VarStatus::Fixed
        } else if at_lower {
            VarStatus::AtLower
        } else {
            VarStatus::AtUpper
        };
    }

    /// `Failed` outcome with its reason recorded in `stats.last_fail`.
    #[cold]
    fn fail(&mut self, reason: FailReason, pivots: usize) -> SolveOutcome {
        self.stats.last_fail = Some(reason);
        SolveOutcome {
            status: SolveStatus::Failed,
            pivots,
            obj: self.obj,
            rigorous_bound: None,
        }
    }

    /// Remember the current basis, which has just been factorized.
    fn save_good_basis(&mut self) {
        self.good_basis.clear();
        self.good_basis.extend_from_slice(&self.basic_var);
        self.good_status.clear();
        self.good_status.extend_from_slice(&self.status);
    }

    /// Reload and factorize the basis `save_good_basis` stored. There is only
    /// one way back, so a repeated failure ends the solve.
    fn return_to_good_basis(&mut self) -> Result<(), &'static str> {
        if self.good_basis.is_empty() {
            return Err("singular on refactor");
        }
        self.stats.backtracks += 1;
        self.basic_var.copy_from_slice(&self.good_basis);
        self.status.copy_from_slice(&self.good_status);
        self.var_pos.fill(NONE);
        for (p, &v) in self.basic_var.iter().enumerate() {
            self.var_pos[v] = p;
        }
        self.good_basis.clear();
        self.lu
            .factorize(&self.lp, &self.basic_var)
            .map_err(|_| "singular on refactor")
    }

    /// Refactorize the current basis, or go back to the last good one if it
    /// is singular, then recompute duals, reduced costs and `x_B`.
    fn refactorize_and_recompute(&mut self) -> Result<(), &'static str> {
        self.stats.refactors += 1;
        self.mutated_lu = true;
        let backtrack = self.lu.factorize(&self.lp, &self.basic_var).is_err();
        if backtrack {
            self.has_basis = false;
            self.return_to_good_basis()?;
            self.has_basis = true;
            self.dse.fill(1.0);
        } else {
            self.save_good_basis();
        }
        self.recompute_duals_and_rc();
        if backtrack {
            // Fresh costs steer the pivots away from the singular basis.
            self.perturb_done = false;
            self.perturb_costs(1.0);
        }
        self.recompute_primal_and_obj();
        Ok(())
    }

    /// Check unscaled primal constraint, bound, and dual residuals at optimality
    /// using reusable `self.x_buf` (zero heap allocations).
    fn check_unscaled_solution_ok(&mut self) -> bool {
        let n = self.lp.n;
        let m = self.lp.m;
        let n_eq = self.lp.n_eq;
        let d_tol = 1e-5 * (1.0 + self.lp.c_max_abs);
        for j in 0..n {
            let st = self.status[j];
            let xj = match st {
                VarStatus::Basic => self.xb[self.var_pos[j]] * self.lp.col_scale[j],
                VarStatus::AtLower | VarStatus::Fixed => self.orig_lo[j],
                VarStatus::AtUpper => self.orig_up[j],
                VarStatus::Free => 0.0,
            };
            self.x_buf[j] = xj;
            if !xj.is_finite() {
                return false;
            }
            if st == VarStatus::Basic {
                let tol = UNSCALED_TOL * (1.0 + xj.abs());
                if xj < self.orig_lo[j] - tol || xj > self.orig_up[j] + tol {
                    return false;
                }
            } else {
                let d = self.rc[j] * self.lp.inv_col_scale[j];
                if !d.is_finite() {
                    return false;
                }
                match st {
                    VarStatus::AtLower if d < -d_tol => return false,
                    VarStatus::AtUpper if d > d_tol => return false,
                    VarStatus::Free if d.abs() > d_tol => return false,
                    _ => {}
                }
            }
        }
        for i in 0..m {
            let mut ax = 0.0_f64;
            for k in self.lp.csr_ptr[i]..self.lp.csr_ptr[i + 1] {
                ax += self.lp.csr_val[k] * self.x_buf[self.lp.csr_idx[k] as usize];
            }
            let bi = self.lp.b[i];
            let tol = UNSCALED_TOL * (1.0 + bi.abs() + ax.abs());
            if i < n_eq {
                if (ax - bi).abs() > tol {
                    return false;
                }
            } else if ax > bi + tol {
                return false;
            }
        }
        true
    }

    /// Extract globally-valid Gomory Mixed-Integer (GMI) cuts directly from
    /// this session's already-factored LU basis, shifted to the **root box**
    /// `[root_lower, root_upper]` so every cut is valid across the entire B&B
    /// tree (even when generated at deep nodes).
    ///
    /// Returns `Vec<(idx, coef, rhs, efficacy)>` in `coef · x[idx] <= rhs` form.
    pub fn gomory_cuts(
        &mut self,
        root_lower: &[f64],
        root_upper: &[f64],
        is_int: &[bool],
        max_cuts: usize,
        max_nnz: usize,
        min_efficacy: f64,
    ) -> Vec<(Vec<i64>, Vec<f64>, f64, f64)> {
        if !self.has_basis || max_cuts == 0 || max_nnz == 0 || self.lp.m == 0 {
            return Vec::new();
        }
        let n = self.lp.n;
        let m = self.lp.m;
        let n_eq = self.lp.n_eq;
        if root_lower.len() != n || root_upper.len() != n || is_int.len() != n {
            return Vec::new();
        }

        let x = self.get_primal();

        // Collect basic integer variables with fractional part in [0.01, 0.99],
        // nearest 0.5 first.
        let mut cands: Vec<(f64, usize, usize)> = Vec::new();
        for p in 0..m {
            let k = self.basic_var[p];
            if k < n && is_int[k] {
                let xk = x[k];
                if !xk.is_finite() {
                    continue;
                }
                let f = xk - xk.floor();
                if (0.01..=0.99).contains(&f) {
                    cands.push(((f - 0.5).abs(), p, k));
                }
            }
        }
        if cands.is_empty() {
            return Vec::new();
        }
        cands.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        let mut u_vec = SparseVec::new(m);
        let mut abar = SparseVec::new(n);
        let mut cut_coef = SparseVec::new(n);
        let mut shifted: Vec<(usize, f64, f64, f64, bool)> = Vec::with_capacity(64);
        let mut out = Vec::with_capacity(max_cuts.min(cands.len()));
        let mut tried = 0usize;
        let max_try = (max_cuts * 3).max(64);
        // Identify inequality rows whose slack `s_i = b_i - a_i · x` is
        // guaranteed integral for every integer-feasible point: integer GMI
        // coefficients on those slacks are strictly stronger than continuous.
        let base_m = self.base_m();
        let is_exact_int = |v: f64| v.abs() < 1e12 && v == v.round();
        let int_slack: Vec<bool> = (0..m)
            .map(|i| {
                if i < n_eq || i >= base_m || !is_exact_int(self.lp.b[i]) {
                    return false;
                }
                (self.lp.csr_ptr[i]..self.lp.csr_ptr[i + 1]).all(|t| {
                    let j = self.lp.csr_idx[t] as usize;
                    is_int[j] && is_exact_int(self.lp.csr_val[t])
                })
            })
            .collect();

        for &(_, p, k) in &cands {
            if out.len() >= max_cuts || tried >= max_try {
                break;
            }
            tried += 1;

            // 1. Hyper-sparse BTRAN: B_sc^T rho_sc = e_p.
            self.lu.btran_unit(p, &mut self.rho, &mut self.ws);

            // 2. Unscale row multiplier: u_i = col_scale[k] * row_scale[i] * rho_sc[i].
            let ck = self.lp.col_scale[k];
            u_vec.clear();
            let mut reliable = true;
            for &i in &self.rho.indices {
                let ui = ck * self.lp.row_scale[i] * self.rho.values[i];
                if !ui.is_finite() {
                    reliable = false;
                    break;
                }
                if self.status[n + i] == VarStatus::Basic {
                    if ui.abs() > 1e-7 {
                        reliable = false;
                        break;
                    }
                    continue;
                }
                if ui.abs() > 1e-13 {
                    u_vec.set(i, ui);
                }
            }
            if !reliable || u_vec.indices.is_empty() {
                continue;
            }

            // 3. Unscaled tableau row: abar_j = (A^T u)_j via CSR rows of A.
            abar.clear();
            let mut rhs_row = 0.0_f64;
            for &i in &u_vec.indices {
                let ui = u_vec.values[i];
                rhs_row += ui * self.lp.b[i];
                for t in self.lp.csr_ptr[i]..self.lp.csr_ptr[i + 1] {
                    abar.add(self.lp.csr_idx[t] as usize, ui * self.lp.csr_val[t]);
                }
            }

            // 4. Verify basic columns form a unit vector e_p.
            if (abar.values[k] - 1.0).abs() > 1e-7 {
                continue;
            }
            for &j in &abar.indices {
                if j != k && self.status[j] == VarStatus::Basic && abar.values[j].abs() > 1e-7 {
                    reliable = false;
                    break;
                }
            }
            if !reliable || !rhs_row.is_finite() {
                continue;
            }

            // Verify tableau identity at the current vertex x.
            let mut lhs_check = x[k];
            for &j in &abar.indices {
                if self.status[j] != VarStatus::Basic {
                    lhs_check += abar.values[j] * x[j];
                }
            }
            if (lhs_check - rhs_row).abs() > 1e-5 * (1.0 + rhs_row.abs() + lhs_check.abs()) {
                continue;
            }

            // 5. Shift nonbasic structurals to finite ROOT bounds for global validity!
            let mut tilde_b = rhs_row;
            shifted.clear();
            // The row must hold exactly, so rounding error left on the basic
            // columns is shifted too (as continuous, `x_k`'s past its 1):
            // taken for 0 it made cuts that cut points off by up to 5e-8.
            for &j in &abar.indices {
                let basic = self.status[j] == VarStatus::Basic;
                let aj = if j == k { abar.values[j] - 1.0 } else { abar.values[j] };
                if aj == 0.0 {
                    continue;
                }
                let (rlo, rup) = (root_lower[j], root_upper[j]);
                if !rlo.is_finite() && !rup.is_finite() {
                    reliable = false;
                    break;
                }
                let use_upper = match self.status[j] {
                    VarStatus::AtUpper => rup.is_finite(),
                    VarStatus::AtLower => !rlo.is_finite(),
                    _ => {
                        if rlo.is_finite() && rup.is_finite() {
                            (x[j] - rup).abs() < (x[j] - rlo).abs()
                        } else {
                            rup.is_finite()
                        }
                    }
                };
                let (bound, sign, a_tilde) = if use_upper {
                    (rup, -1.0_f64, -aj)
                } else {
                    (rlo, 1.0_f64, aj)
                };
                tilde_b -= aj * bound;
                let t_is_int = !basic && is_int[j] && (bound - bound.round()).abs() <= 1e-9;
                shifted.push((j, a_tilde, bound, sign, t_is_int));
            }
            if !reliable || !tilde_b.is_finite() {
                continue;
            }

            let f0_base = tilde_b - tilde_b.floor();
            if !(0.01..=0.99).contains(&f0_base) {
                continue;
            }
            // Try multiplier 1.0, and when `f0` is far from 0.5 also try 2.0
            // (a rank-1 split cut that doubles `f0` mod 1 and can sharpen
            // continuous coefficients by up to 2x).
            let mults: &[f64] = if (0.35..=0.65).contains(&f0_base) { &[1.0] } else { &[1.0, 2.0] };
            let mut best_row_cut: Option<(Vec<i64>, Vec<f64>, f64, f64)> = None;

            for &mult in mults {
                let tb = mult * tilde_b;
                let f0 = tb - tb.floor();
                if !(0.01..=0.99).contains(&f0) {
                    continue;
                }
                let inv_f0 = 1.0 / f0;
                let inv_1mf0 = 1.0 / (1.0 - f0);

                // 6. Compute GMI coefficients and map back to x-space: cut_coef · x <= cut_rhs.
                cut_coef.clear();
                let mut cut_rhs = -1.0_f64;
                for &(j, a_tilde, bound, sign, t_is_int) in &shifted {
                    let at = mult * a_tilde;
                    let pi_j = if t_is_int {
                        let fj = at - at.floor();
                        if fj <= f0 {
                            fj * inv_f0
                        } else {
                            (1.0 - fj) * inv_1mf0
                        }
                    } else if at >= 0.0 {
                        at * inv_f0
                    } else {
                        -at * inv_1mf0
                    };
                    if pi_j > 0.0 {
                        cut_coef.add(j, -sign * pi_j);
                        cut_rhs -= sign * pi_j * bound;
                    }
                }
                for &i in &u_vec.indices {
                    // Equality slacks (i < n_eq) are fixed at 0 globally and drop out.
                    if i < n_eq {
                        continue;
                    }
                    let ui = mult * u_vec.values[i];
                    let pi_s = if int_slack[i] {
                        let fs = ui - ui.floor();
                        if fs <= f0 {
                            fs * inv_f0
                        } else {
                            (1.0 - fs) * inv_1mf0
                        }
                    } else if ui >= 0.0 {
                        ui * inv_f0
                    } else {
                        -ui * inv_1mf0
                    };
                    if pi_s > 0.0 {
                        cut_rhs += pi_s * self.lp.b[i];
                        for t in self.lp.csr_ptr[i]..self.lp.csr_ptr[i + 1] {
                            cut_coef.add(self.lp.csr_idx[t] as usize, pi_s * self.lp.csr_val[t]);
                        }
                    }
                }

                // 7. Numerical hygiene: drop tiny coefficients with safe bound
                // relaxation, check sparsity, dynamism, and efficacy at x.
                let mut max_abs = 0.0_f64;
                for &j in &cut_coef.indices {
                    let av = cut_coef.values[j].abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                if !max_abs.is_finite() || max_abs <= 1e-12 || !cut_rhs.is_finite() {
                    continue;
                }
                let tiny = (1e-6 * max_abs).max(1e-12);
                let mut idx_vec: Vec<i64> = Vec::with_capacity(cut_coef.indices.len());
                let mut val_vec: Vec<f64> = Vec::with_capacity(cut_coef.indices.len());
                let mut min_abs = INF;
                let mut ok = true;
                for &j in &cut_coef.indices {
                    let cj = cut_coef.values[j];
                    if cj.abs() <= tiny {
                        if cj > 0.0 {
                            if root_lower[j].is_finite() {
                                cut_rhs -= cj * root_lower[j];
                            } else {
                                ok = false;
                                break;
                            }
                        } else if cj < 0.0 {
                            if root_upper[j].is_finite() {
                                cut_rhs -= cj * root_upper[j];
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        continue;
                    }
                    if cj.abs() < min_abs {
                        min_abs = cj.abs();
                    }
                    idx_vec.push(j as i64);
                    val_vec.push(cj);
                }
                if !ok || idx_vec.is_empty() || idx_vec.len() > max_nnz {
                    continue;
                }
                if max_abs / min_abs > 1e6 {
                    continue;
                }
                // Tiny safety margin on RHS against floating-point roundoff.
                cut_rhs += 1e-9 * (1.0 + cut_rhs.abs());

                let mut lhs = 0.0_f64;
                let mut norm2 = 0.0_f64;
                for t in 0..idx_vec.len() {
                    let c = val_vec[t];
                    lhs += c * x[idx_vec[t] as usize];
                    norm2 += c * c;
                }
                let norm = norm2.sqrt();
                if norm <= 0.0 || !norm.is_finite() {
                    continue;
                }
                let eff = (lhs - cut_rhs) / norm;
                if !eff.is_finite() || eff < min_efficacy {
                    continue;
                }
                if best_row_cut.as_ref().is_none_or(|b| eff > b.3) {
                    let inv_norm = 1.0 / norm;
                    for v in &mut val_vec {
                        *v *= inv_norm;
                    }
                    best_row_cut = Some((idx_vec, val_vec, cut_rhs * inv_norm, eff));
                }
            }
            let Some((idx_vec, val_vec, cut_rhs_norm, eff)) = best_row_cut else {
                continue;
            };
            // Sort indices canonically (already normalized to unit L2 norm).
            let mut pairs: Vec<(i64, f64)> = idx_vec.into_iter().zip(val_vec).collect();
            pairs.sort_unstable_by_key(|&(j, _)| j);
            let (s_idx, s_val): (Vec<i64>, Vec<f64>) = pairs.into_iter().unzip();
            out.push((s_idx, s_val, cut_rhs_norm, eff));
        }

        out
    }

    /// BFRT + Harris two-pass dual ratio test.
    /// Populates `self.flips[..nflips]` with variables that flip bounds.
    fn dual_ratio_test(&mut self, s: f64, viol: f64) -> RatioOutcome {
        self.cands.clear();
        self.flips.clear();
        let mut saw_tiny_blocker = false;
        let pivot_tol = self.pivot_tol();

        for &j in &self.piv_row.indices {
            let alpha_bar = s * self.piv_row.values[j];
            let abs_ab = alpha_bar.abs();
            if abs_ab < pivot_tol {
                if abs_ab > 1e-12 {
                    match self.status[j] {
                        VarStatus::AtLower if alpha_bar > 0.0 => saw_tiny_blocker = true,
                        VarStatus::AtUpper if alpha_bar < 0.0 => saw_tiny_blocker = true,
                        VarStatus::Free => saw_tiny_blocker = true,
                        _ => {}
                    }
                }
                continue;
            }

            match self.status[j] {
                VarStatus::AtLower => {
                    if alpha_bar > 0.0 {
                        let rc = self.rc[j].max(0.0);
                        let span = if self.sc_up[j].is_finite() {
                            self.sc_up[j] - self.sc_lo[j]
                        } else {
                            INF
                        };
                        self.cands.push(RatioCand {
                            var: j,
                            alpha_bar,
                            ratio: rc / alpha_bar,
                            harris_ratio: (rc + DUAL_TOL) / alpha_bar,
                            span,
                        });
                    }
                }
                VarStatus::AtUpper => {
                    if alpha_bar < 0.0 {
                        let rc = (-self.rc[j]).max(0.0);
                        let denom = -alpha_bar;
                        let span = if self.sc_lo[j].is_finite() {
                            self.sc_up[j] - self.sc_lo[j]
                        } else {
                            INF
                        };
                        self.cands.push(RatioCand {
                            var: j,
                            alpha_bar,
                            ratio: rc / denom,
                            harris_ratio: (rc + DUAL_TOL) / denom,
                            span,
                        });
                    }
                }
                VarStatus::Free => {
                    self.cands.push(RatioCand {
                        var: j,
                        alpha_bar,
                        ratio: 0.0,
                        harris_ratio: 0.0,
                        span: INF,
                    });
                }
                VarStatus::Basic | VarStatus::Fixed => {}
            }
        }

        if self.cands.is_empty() {
            return if saw_tiny_blocker {
                RatioOutcome::Numerical
            } else {
                RatioOutcome::Infeasible
            };
        }

        // Fast O(k) Harris path (no sort): find tightest harris_ratio across all
        // candidates and pick the largest |alpha_bar| inside that band. If it
        // covers `viol` (or has infinite opposite bound), we need zero flips!
        let mut min_harris = INF;
        for c in &self.cands {
            if c.harris_ratio < min_harris {
                min_harris = c.harris_ratio;
            }
        }
        let mut fast_best: Option<RatioCand> = None;
        let mut fast_abs = -1.0_f64;
        for &c in &self.cands {
            if c.ratio <= min_harris {
                let av = c.alpha_bar.abs();
                if av > fast_abs {
                    fast_abs = av;
                    fast_best = Some(c);
                }
            }
        }
        if let Some(chosen) = fast_best {
            let covers = !chosen.span.is_finite() || chosen.alpha_bar.abs() * chosen.span >= viol;
            if covers && chosen.alpha_bar.abs() >= pivot_tol {
                return RatioOutcome::Pivot(chosen.var, 0, chosen.alpha_bar);
            }
        }

        // General multi-breakpoint BFRT + Harris pass 2 in O(k) via partial
        // selection (only sorts the tiny final window containing bp_idx).
        let stop_tol = 1e-11 * (1.0 + viol);
        let mut lo = 0usize;
        let mut hi = self.cands.len();
        let mut slope = viol;
        let mut step = 16usize;
        while hi - lo > 32 {
            let mid = (lo + step).min(hi - 1);
            self.cands[lo..hi].select_nth_unstable_by(mid - lo, |a, b| a.ratio.total_cmp(&b.ratio));
            let mut sum_drop = 0.0_f64;
            let mut has_inf = false;
            for c in &self.cands[lo..=mid] {
                if c.span.is_finite() {
                    sum_drop += c.alpha_bar.abs() * c.span;
                } else {
                    has_inf = true;
                    break;
                }
            }
            if has_inf || slope - sum_drop <= stop_tol {
                hi = mid + 1;
                step = ((hi - lo) / 2).max(16);
            } else {
                slope -= sum_drop;
                lo = mid + 1;
                step = (step * 2).min((hi - lo) / 2).max(16);
            }
        }

        self.cands[lo..hi].sort_unstable_by(|a, b| a.ratio.total_cmp(&b.ratio));

        // Pass 1 (BFRT) inside the final <=32-element window [lo..hi].
        let mut bp_idx = self.cands.len();
        for idx in lo..hi {
            let c = self.cands[idx];
            let drop = if c.span.is_finite() {
                c.alpha_bar.abs() * c.span
            } else {
                INF
            };
            if slope - drop <= stop_tol {
                bp_idx = idx;
                break;
            }
            slope -= drop;
        }

        if bp_idx == self.cands.len() && (hi < self.cands.len() || slope <= 0.5 * PRIMAL_TOL) {
            // Exact-zero cancellation / floating-point non-associativity on last breakpoint.
            bp_idx = hi - 1;
        }
        if bp_idx == self.cands.len() {
            // Even flipping every blocking nonbasic doesn't remove the violation!
            return if saw_tiny_blocker {
                RatioOutcome::Numerical
            } else {
                RatioOutcome::Infeasible
            };
        }

        // Pass 2 (Harris): find tightest Harris ratio among k >= bp_idx, then
        // pick the largest |alpha_bar| with ratio <= theta_max.
        let mut theta_max = INF;
        for c in &self.cands[bp_idx..] {
            if c.harris_ratio < theta_max {
                theta_max = c.harris_ratio;
            }
        }

        let mut best_k = bp_idx;
        let mut best_abs = -1.0_f64;
        for (k, c) in self.cands[bp_idx..].iter().enumerate() {
            if c.ratio <= theta_max {
                let av = c.alpha_bar.abs();
                if av > best_abs {
                    best_abs = av;
                    best_k = bp_idx + k;
                }
            }
        }

        let chosen = self.cands[best_k];
        if chosen.alpha_bar.abs() < pivot_tol {
            return RatioOutcome::Numerical;
        }

        // Record flips for all candidates strictly before bp_idx.
        for c in &self.cands[..bp_idx] {
            let dx = match self.status[c.var] {
                VarStatus::AtLower => c.span,
                VarStatus::AtUpper => -c.span,
                _ => 0.0,
            };
            if dx != 0.0 {
                self.flips.push((c.var, dx));
            }
        }

        RatioOutcome::Pivot(chosen.var, self.flips.len(), chosen.alpha_bar)
    }
}

enum RatioOutcome {
    Pivot(usize, usize, f64), // (enter_var, num_flips, signed alpha_bar from BTRAN)
    Infeasible,
    Numerical,
}
