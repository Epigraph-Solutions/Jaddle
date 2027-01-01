//! Parallel CPU batch kernels for `tree="jaddle"` (`jaddle._native.batch`).
//!
//! Replaces the single-threaded per-node / per-child Python host loop in
//! `_process_batch`, `_evaluate`, and `branch` with two GIL-released,
//! multi-threaded (`std::thread::scope`) Rust stages:
//!
//! 1. `eval_batch`: for all `B` solved nodes in a batch in parallel, computes
//!    exact Lagrangian terms + widened box bound, optional `DualPolish`
//!    (`dual_sign_fix` + `dual_ascent` + re-evaluation), local reduced-cost
//!    tightening + lazy incremental propagation, and single-pass pseudocost /
//!    hybrid `branching_scores` variable selection + `est_rest`.
//! 2. `process_children_batch`: for all `2K` children of `K` branching nodes
//!    in parallel, performs box splitting, lazy incremental (or full) row
//!    propagation, alternating conflict-pool propagation (up to 3 rounds),
//!    inference counting, child widened box bound, optional parallel
//!    `DualPolish`, and sparse diff compression against `(root_lower, root_upper)`.

#[cfg(feature = "python")]
use numpy::PyArray1;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::bound::{
    clip_duals, constant_of, dual_ascent_k, dual_sign_fix_k, reduced_cost, widened_box_bound_k,
};
use crate::common::*;
use crate::propagate::{contributions, implied, propagate_k, Csc};

const INF: f64 = f64::INFINITY;
const CONFL_W: f64 = 1e-2;
const CUTOFF_W: f64 = 1e-4;
const INFER_W: f64 = 1e-4;
const SIGN_FIX_CHUNK: usize = 10;
const SIGN_FIX_SQUARE_SWEEPS: usize = 1000;
const SIGN_FIX_MILLIS: u128 = 250;

#[inline(always)]
fn round_bound(bound: f64, step: f64) -> f64 {
    if step <= 0.0 || !bound.is_finite() {
        return bound;
    }
    let q = bound / step;
    step * (q - 1e-6 - 1e-9 * q.abs()).ceil()
}

/// Read-only view of a `BoundPropagator` (CSC + CSR + row bounds + seed rows).
#[derive(Clone, Copy)]
struct PropView<'a> {
    csc: Csc<'a>,
    row_ptr: Ix<'a>,
    row_cols: Ix<'a>,
    row_vals: &'a [f64],
    seed_rows: &'a [usize],
    tol: f64,
    round_slack: f64,
    max_work: i64,
}

/// Reusable per-thread lazy-activity propagator (O(touched rows), zero per-call
/// heap allocation).
struct LazyProp {
    min_act: Vec<f64>,
    max_act: Vec<f64>,
    n_min_inf: Vec<i64>,
    n_max_inf: Vec<i64>,
    act_stamp: Vec<u32>,
    cur_stamp: u32,
    queued: Vec<u32>,
    q_stamp: u32,
    ring: Vec<usize>,
}

impl LazyProp {
    fn new(m: usize) -> Self {
        LazyProp {
            min_act: vec![0.0; m],
            max_act: vec![0.0; m],
            n_min_inf: vec![0; m],
            n_max_inf: vec![0; m],
            act_stamp: vec![0; m],
            cur_stamp: 1,
            queued: vec![0; m],
            q_stamp: 1,
            ring: vec![0; m.max(1)],
        }
    }

    #[inline]
    fn compute_row(&mut self, pv: &PropView, i: usize, lower: &[f64], upper: &[f64]) {
        let mut mn = 0.0_f64;
        let mut mx = 0.0_f64;
        let mut nmn = 0i64;
        let mut nmx = 0i64;
        for q in pv.row_ptr.at(i)..pv.row_ptr.at(i + 1) {
            let a = pv.row_vals[q];
            let j = pv.row_cols.at(q);
            let (cmin, cmax) = contributions(a, a > 0.0, lower[j], upper[j]);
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
        self.act_stamp[i] = self.cur_stamp;
    }

    fn propagate_changed(
        &mut self,
        pv: &PropView,
        lower: &mut [f64],
        upper: &mut [f64],
        changed: &[usize],
    ) -> bool {
        let m = pv.csc.row_lower.len();
        if m == 0 {
            return false;
        }
        let tol = pv.tol;
        for j in 0..lower.len() {
            if lower[j] > upper[j] + tol * (1.0 + upper[j].abs()) {
                return true;
            }
        }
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
        for &j in changed {
            for k in pv.csc.col_ptr.at(j)..pv.csc.col_ptr.at(j + 1) {
                let i = pv.csc.rows.at(k);
                if self.queued[i] != self.q_stamp {
                    self.queued[i] = self.q_stamp;
                    self.ring[tail % rlen] = i;
                    tail += 1;
                }
            }
        }
        for &i in pv.seed_rows {
            if i < m && self.queued[i] != self.q_stamp {
                self.queued[i] = self.q_stamp;
                self.ring[tail % rlen] = i;
                tail += 1;
            }
        }

        let mut work = 0i64;
        while head < tail && work < pv.max_work {
            let i = self.ring[head % rlen];
            head += 1;
            self.queued[i] = 0;
            if self.act_stamp[i] != self.cur_stamp {
                self.compute_row(pv, i, lower, upper);
            }
            let (ru, rl) = (pv.csc.row_upper[i], pv.csc.row_lower[i]);
            if self.n_min_inf[i] == 0 && self.min_act[i] > ru + tol * (1.0 + ru.abs()) {
                return true;
            }
            if self.n_max_inf[i] == 0 && self.max_act[i] < rl - tol * (1.0 + rl.abs()) {
                return true;
            }
            for q in pv.row_ptr.at(i)..pv.row_ptr.at(i + 1) {
                work += 1;
                let j = pv.row_cols.at(q);
                let a = pv.row_vals[q];
                if a == 0.0 {
                    continue;
                }
                let pos = a > 0.0;
                let (lo, up) = (lower[j], upper[j]);
                let (min_c, max_c) = contributions(a, pos, lo, up);
                let (mut ub, mut lb) = implied(
                    a,
                    pos,
                    min_c,
                    max_c,
                    self.min_act[i],
                    self.max_act[i],
                    self.n_min_inf[i],
                    self.n_max_inf[i],
                    rl,
                    ru,
                    -1.0,
                );
                if pv.csc.is_int[j] {
                    ub = (ub + pv.round_slack).floor();
                    lb = (lb - pv.round_slack).ceil();
                }
                let (mut new_lo, mut new_up) = (lo, up);
                if ub.abs() < 1e12 && (!up.is_finite() || ub < up - tol * (1.0 + up.abs())) {
                    new_up = ub;
                }
                if lb.abs() < 1e12 && (!lo.is_finite() || lb > lo + tol * (1.0 + lo.abs())) {
                    new_lo = lb;
                }
                if new_lo == lo && new_up == up {
                    continue;
                }
                if new_lo > new_up {
                    if pv.csc.is_int[j] || new_lo > new_up + tol * (1.0 + new_up.abs()) {
                        lower[j] = new_lo;
                        upper[j] = new_up;
                        return true;
                    }
                    let mid = 0.5 * (new_lo + new_up);
                    new_lo = mid;
                    new_up = mid;
                }
                lower[j] = new_lo;
                upper[j] = new_up;
                for k in pv.csc.col_ptr.at(j)..pv.csc.col_ptr.at(j + 1) {
                    let r_i = pv.csc.rows.at(k);
                    if self.act_stamp[r_i] == self.cur_stamp {
                        let (o_min, o_max) = contributions(pv.csc.vals[k], pv.csc.positive[k], lo, up);
                        let (c_min, c_max) =
                            contributions(pv.csc.vals[k], pv.csc.positive[k], new_lo, new_up);
                        if o_min.is_finite() {
                            self.min_act[r_i] -= o_min;
                        } else {
                            self.n_min_inf[r_i] -= 1;
                        }
                        if c_min.is_finite() {
                            self.min_act[r_i] += c_min;
                        } else {
                            self.n_min_inf[r_i] += 1;
                        }
                        if o_max.is_finite() {
                            self.max_act[r_i] -= o_max;
                        } else {
                            self.n_max_inf[r_i] -= 1;
                        }
                        if c_max.is_finite() {
                            self.max_act[r_i] += c_max;
                        } else {
                            self.n_max_inf[r_i] += 1;
                        }
                    }
                    if self.queued[r_i] != self.q_stamp {
                        self.queued[r_i] = self.q_stamp;
                        self.ring[tail % rlen] = r_i;
                        tail += 1;
                    }
                }
            }
        }
        false
    }
}

/// `1 - 1 / (1 + max(v, 0) / mean)` over positive finite values (matches `branching_scores.mapped`).
#[inline]
fn mapped_scores(vals: &[f64], out: &mut [f64]) {
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for &v in vals {
        if v.is_finite() && v > 0.0 {
            sum += v;
            cnt += 1;
        }
    }
    if cnt == 0 || sum <= 0.0 {
        out.fill(0.0);
        return;
    }
    let inv_mean = (cnt as f64) / sum;
    for (o, &v) in out.iter_mut().zip(vals.iter()) {
        *o = 1.0 - 1.0 / (1.0 + v.max(0.0) * inv_mean);
    }
}

#[inline]
fn rc_tighten_inplace(
    r: &[f64],
    bound: f64,
    cutoff: f64,
    lo: &mut [f64],
    up: &mut [f64],
    is_int: &[bool],
    moved: &mut Vec<usize>,
) -> bool {
    moved.clear();
    let room = crate::bound::reduced_cost_room(cutoff, bound);
    if !(room.is_finite() && room >= 0.0) {
        return false;
    }
    for j in 0..r.len() {
        if !is_int[j] {
            continue;
        }
        let rj = r[j];
        if rj > 0.0 {
            let nu = (lo[j] + room / rj + 1e-6).floor();
            if nu.abs() < crate::bound::MAX_FIXED_BOUND && nu < up[j] {
                up[j] = nu;
                moved.push(j);
            }
        } else if rj < 0.0 {
            let nl = (up[j] - room / (-rj) - 1e-6).ceil();
            if nl.abs() < crate::bound::MAX_FIXED_BOUND && nl > lo[j] {
                lo[j] = nl;
                moved.push(j);
            }
        }
    }
    !moved.is_empty()
}

/// Compute `lagrangian_terms` + `widened_box_bound` for one dual vector `y`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_terms_and_bound(
    c: &[f64],
    at_ptr: Ix,
    at_idx: Ix,
    at_val: &[f64],
    b: &[f64],
    n_eq: usize,
    y_in: &[f64],
    lo: &[f64],
    up: &[f64],
    is_int: &[bool],
    rc_tol: f64,
    y_scratch: &mut [f64],
    r_out: &mut [f64],
) -> (f64, f64, bool) {
    y_scratch.copy_from_slice(y_in);
    clip_duals(y_scratch, n_eq);
    let constant = constant_of(b, y_scratch);
    let n = c.len();
    for j in 0..n {
        r_out[j] = reduced_cost(c, at_ptr, at_idx, at_val, y_scratch, j);
    }
    let (raw, rigorous) = widened_box_bound_k(constant, r_out, lo, up, is_int, rc_tol);
    (constant, raw, rigorous)
}

/// Optional `DualPolish` arrays (CSR + CSC + sign-fix margin).
#[derive(Clone, Copy)]
struct PolishView<'a> {
    ptr: Ix<'a>,
    idx: Ix<'a>,
    val: &'a [f64],
    cptr: Ix<'a>,
    cidx: Ix<'a>,
    margin: &'a [f64],
    sweeps: usize,
    sign_fix_sweeps: usize,
    target: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_dual_polish_one(
    pv: &PolishView,
    c: &[f64],
    b: &[f64],
    n_eq: usize,
    y_in: &[f64],
    lo: &[f64],
    up: &[f64],
    is_int: &[bool],
    need_sign_fix: bool,
) -> Option<Vec<f64>> {
    if y_in.len() + 1 != pv.ptr.len() || !y_in.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut y_cur = y_in.to_vec();
    let mut moved_sf = false;
    if need_sign_fix && pv.sign_fix_sweeps > 0 {
        let started = std::time::Instant::now();
        let (mut fixed, mut wrong) = dual_sign_fix_k(
            c,
            pv.ptr,
            pv.idx,
            pv.val,
            pv.cptr,
            pv.cidx,
            n_eq,
            &y_cur,
            lo,
            up,
            pv.margin,
            pv.sign_fix_sweeps,
            SIGN_FIX_CHUNK,
            SIGN_FIX_CHUNK,
        );
        let mut passes = SIGN_FIX_CHUNK;
        while wrong > 0
            && passes < SIGN_FIX_SQUARE_SWEEPS
            && started.elapsed().as_millis() < SIGN_FIX_MILLIS
        {
            let (nxt, w) = dual_sign_fix_k(
                c,
                pv.ptr,
                pv.idx,
                pv.val,
                pv.cptr,
                pv.cidx,
                n_eq,
                &fixed,
                lo,
                up,
                pv.margin,
                0,
                SIGN_FIX_CHUNK,
                SIGN_FIX_CHUNK,
            );
            fixed = nxt;
            wrong = w;
            passes += SIGN_FIX_CHUNK;
        }
        if fixed != y_cur {
            moved_sf = true;
            y_cur = fixed;
        }
    }
    let (y_out, moves) = dual_ascent_k(
        c,
        pv.ptr,
        pv.idx,
        pv.val,
        b,
        n_eq,
        &y_cur,
        lo,
        up,
        is_int,
        pv.sweeps,
        pv.target,
        Some((pv.cptr, pv.cidx)),
    );
    if moves > 0 || moved_sf {
        Some(y_out)
    } else {
        None
    }
}

struct EvalItemOut {
    constant: f64,
    r: Vec<f64>,
    raw: f64,
    rigorous: bool,
    adopted_y: Option<Vec<f64>>,
    polish_tried: bool,
    polish_improved: bool,
    polish_made_rigorous: bool,
    polish_gain: f64,
    polish_closed: bool,
    rc_lo: Option<Vec<f64>>,
    rc_up: Option<Vec<f64>>,
    rc_infeasible: bool,
    rc_inc_props: u32,
    best_var: i32,
    est_rest: f64,
}

/// Parallel batch Stage 1: evaluates Lagrangian terms, widened box bounds,
/// optional `DualPolish`, optional local reduced-cost fixing + incremental
/// propagation, and single-pass hybrid `branching_scores` + `est_rest` for all
/// `B` nodes in parallel across CPU cores with the GIL released.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn eval_batch<'py>(
    py: Python<'py>,
    // Problem matrices (A_T CSR, c, b, n_eq, is_int)
    c: &Bound<'py, PyAny>,
    at_ptr: &Bound<'py, PyAny>,
    at_idx: &Bound<'py, PyAny>,
    at_val: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    n_eq: usize,
    is_int: &Bound<'py, PyAny>,
    // Per-node arrays (B, m), (B, n), (B, n), (B, n), (B,), (B,)
    y_all: &Bound<'py, PyAny>,
    x_all: &Bound<'py, PyAny>,
    lo_all: &Bound<'py, PyAny>,
    up_all: &Bound<'py, PyAny>,
    node_bounds: &Bound<'py, PyAny>,
    eligible_polish: &Bound<'py, PyAny>,
    eligible_branch: &Bound<'py, PyAny>,
    // Optional DualPolish arrays (None if disabled)
    pol_ptr: Option<&Bound<'py, PyAny>>,
    pol_idx: Option<&Bound<'py, PyAny>>,
    pol_val: Option<&Bound<'py, PyAny>>,
    pol_cptr: Option<&Bound<'py, PyAny>>,
    pol_cidx: Option<&Bound<'py, PyAny>>,
    pol_margin: Option<&Bound<'py, PyAny>>,
    pol_sweeps: usize,
    pol_sign_fix_sweeps: usize,
    pol_target: f64,
    // Optional propagator arrays for RC-fix propagation
    prop_rows: Option<&Bound<'py, PyAny>>,
    prop_vals: Option<&Bound<'py, PyAny>>,
    prop_pos: Option<&Bound<'py, PyAny>>,
    prop_col_ptr: Option<&Bound<'py, PyAny>>,
    prop_row_ptr: Option<&Bound<'py, PyAny>>,
    prop_row_cols: Option<&Bound<'py, PyAny>>,
    prop_row_vals: Option<&Bound<'py, PyAny>>,
    prop_row_lo: Option<&Bound<'py, PyAny>>,
    prop_row_up: Option<&Bound<'py, PyAny>>,
    prop_seed_rows: Option<&Bound<'py, PyAny>>,
    prop_incremental: bool,
    prop_tol: f64,
    prop_round_slack: f64,
    // Branching state
    pc_sum_d: &Bound<'py, PyAny>,
    pc_sum_u: &Bound<'py, PyAny>,
    pc_cnt_d: &Bound<'py, PyAny>,
    pc_cnt_u: &Bound<'py, PyAny>,
    conflict_score: &Bound<'py, PyAny>,
    bc_d: &Bound<'py, PyAny>,
    bc_u: &Bound<'py, PyAny>,
    bch_d: &Bound<'py, PyAny>,
    bch_u: &Bound<'py, PyAny>,
    inf_sum_d: &Bound<'py, PyAny>,
    inf_sum_u: &Bound<'py, PyAny>,
    inf_cnt_d: &Bound<'py, PyAny>,
    inf_cnt_u: &Bound<'py, PyAny>,
    branch_implied: Option<&Bound<'py, PyAny>>,
    // Scalars
    cutoff: f64,
    proof_cutoff: f64,
    obj_step: f64,
    rc_tol: f64,
    int_tol: f64,
    do_rc_fix: bool,
    n_threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let c_a = f64s(c)?;
    let at_ptr_a = ixs(at_ptr)?;
    let at_idx_a = ixs(at_idx)?;
    let at_val_a = f64s(at_val)?;
    let b_a = f64s(b)?;
    let is_int_a = bools(is_int)?;

    let y_a = f64s(y_all)?;
    let x_a = f64s(x_all)?;
    let lo_a = f64s(lo_all)?;
    let up_a = f64s(up_all)?;
    let nb_a = f64s(node_bounds)?;
    let epol_a = bools(eligible_polish)?;
    let ebr_a = bools(eligible_branch)?;

    let psd_a = f64s(pc_sum_d)?;
    let psu_a = f64s(pc_sum_u)?;
    let pcd_a = f64s(pc_cnt_d)?;
    let pcu_a = f64s(pc_cnt_u)?;
    let csc_a = f64s(conflict_score)?;
    let bcd_a = f64s(bc_d)?;
    let bcu_a = f64s(bc_u)?;
    let bchd_a = f64s(bch_d)?;
    let bchu_a = f64s(bch_u)?;
    let isd_a = f64s(inf_sum_d)?;
    let isu_a = f64s(inf_sum_u)?;
    let icd_a = f64s(inf_cnt_d)?;
    let icu_a = f64s(inf_cnt_u)?;
    let br_imp_a = match branch_implied {
        Some(obj) => Some(ixs(obj)?),
        None => None,
    };

    // Optional DualPolish arrays
    let pol_holder = match (pol_ptr, pol_idx, pol_val, pol_cptr, pol_cidx, pol_margin) {
        (Some(p), Some(i), Some(v), Some(cp), Some(ci), Some(mg)) if pol_sweeps > 0 => {
            Some((ixs(p)?, ixs(i)?, f64s(v)?, ixs(cp)?, ixs(ci)?, f64s(mg)?))
        }
        _ => None,
    };

    // Optional Propagator arrays
    let prop_holder = match (
        prop_rows,
        prop_vals,
        prop_pos,
        prop_col_ptr,
        prop_row_ptr,
        prop_row_cols,
        prop_row_vals,
        prop_row_lo,
        prop_row_up,
    ) {
        (
            Some(r),
            Some(v),
            Some(po),
            Some(cp),
            Some(rp),
            Some(rc),
            Some(rv),
            Some(rl),
            Some(ru),
        ) => {
            let sr = match prop_seed_rows {
                Some(s) => {
                    let sv = ixs(s)?;
                    let view = sv.view();
                    (0..view.len()).map(|k| view.at(k)).collect::<Vec<usize>>()
                }
                None => Vec::new(),
            };
            Some((
                ixs(r)?,
                f64s(v)?,
                bools(po)?,
                ixs(cp)?,
                ixs(rp)?,
                ixs(rc)?,
                f64s(rv)?,
                f64s(rl)?,
                f64s(ru)?,
                sr,
            ))
        }
        _ => None,
    };

    let c_s = slice(&c_a);
    let b_s = slice(&b_a);
    let is_int_s = slice(&is_int_a);
    let at_ptr_v = at_ptr_a.view();
    let at_idx_v = at_idx_a.view();
    let at_val_s = slice(&at_val_a);

    let y_s = slice(&y_a);
    let x_s = slice(&x_a);
    let lo_s = slice(&lo_a);
    let up_s = slice(&up_a);
    let nb_s = slice(&nb_a);
    let epol_s = slice(&epol_a);
    let ebr_s = slice(&ebr_a);

    let psd = slice(&psd_a);
    let psu = slice(&psu_a);
    let pcd = slice(&pcd_a);
    let pcu = slice(&pcu_a);
    let csc = slice(&csc_a);
    let bcd = slice(&bcd_a);
    let bcu = slice(&bcu_a);
    let bchd = slice(&bchd_a);
    let bchu = slice(&bchu_a);
    let isd = slice(&isd_a);
    let isu = slice(&isu_a);
    let icd = slice(&icd_a);
    let icu = slice(&icu_a);
    let br_imp_vec: Vec<usize> = match &br_imp_a {
        Some(a) => {
            let v = a.view();
            (0..v.len()).map(|k| v.at(k)).collect()
        }
        None => Vec::new(),
    };

    let n = c_s.len();
    let m = b_s.len();
    let batch_len = nb_s.len();

    let pol_view = pol_holder.as_ref().map(|(p, i, v, cp, ci, mg)| PolishView {
        ptr: p.view(),
        idx: i.view(),
        val: slice(v),
        cptr: cp.view(),
        cidx: ci.view(),
        margin: slice(mg),
        sweeps: pol_sweeps,
        sign_fix_sweeps: pol_sign_fix_sweeps,
        target: pol_target,
    });

    let prop_view = prop_holder
        .as_ref()
        .map(|(r, v, po, cp, rp, rc, rv, rl, ru, sr)| PropView {
            csc: Csc {
                rows: r.view(),
                vals: slice(v),
                positive: slice(po),
                col_ptr: cp.view(),
                row_lower: slice(rl),
                row_upper: slice(ru),
                is_int: is_int_s,
            },
            row_ptr: rp.view(),
            row_cols: rc.view(),
            row_vals: slice(rv),
            seed_rows: sr.as_slice(),
            tol: prop_tol,
            round_slack: prop_round_slack,
            max_work: (20 * slice(v).len() as i64).max(1024),
        });

    // Precompute global pseudocost means once for the whole batch!
    let (mean_d, mean_u) = {
        let (mut sd, mut cd, mut su, mut cu) = (0.0, 0usize, 0.0, 0usize);
        for j in 0..n {
            if pcd[j] > 0.0 {
                sd += psd[j] / pcd[j];
                cd += 1;
            }
            if pcu[j] > 0.0 {
                su += psu[j] / pcu[j];
                cu += 1;
            }
        }
        (
            if cd > 0 { sd / cd as f64 } else { 1.0 },
            if cu > 0 { su / cu as f64 } else { 1.0 },
        )
    };

    let workers = n_threads.max(1).min(batch_len.max(1));

    let items: Vec<EvalItemOut> = py.detach(|| {
        let run_slice = |start: usize, end: usize| -> Vec<EvalItemOut> {
            let mut out = Vec::with_capacity(end - start);
            let mut y_scratch = vec![0.0_f64; m];
            let mut r_alt = vec![0.0_f64; n];
            let mut moved = Vec::with_capacity(64);
            let mut cands = Vec::with_capacity(128);
            let mut gains_d = Vec::with_capacity(128);
            let mut gains_u = Vec::with_capacity(128);
            let mut prod = Vec::with_capacity(128);
            let mut cscore_v = Vec::with_capacity(128);
            let mut cut_rate = Vec::with_capacity(128);
            let mut inf_prod = Vec::with_capacity(128);
            let mut m_prod = Vec::with_capacity(128);
            let mut m_conf = Vec::with_capacity(128);
            let mut m_cut = Vec::with_capacity(128);
            let mut m_inf = Vec::with_capacity(128);
            let mut lazy_prop = prop_view
                .as_ref()
                .map(|pv| LazyProp::new(pv.csc.row_lower.len()));

            for bi in start..end {
                let yi = &y_s[bi * m..(bi + 1) * m];
                let xi = &x_s[bi * n..(bi + 1) * n];
                let loi = &lo_s[bi * n..(bi + 1) * n];
                let upi = &up_s[bi * n..(bi + 1) * n];
                let mut r_cur = vec![0.0_f64; n];
                let (mut constant, mut raw, mut rigorous) = eval_terms_and_bound(
                    c_s,
                    at_ptr_v,
                    at_idx_v,
                    at_val_s,
                    b_s,
                    n_eq,
                    yi,
                    loi,
                    upi,
                    is_int_s,
                    rc_tol,
                    &mut y_scratch,
                    &mut r_cur,
                );

                let mut adopted_y: Option<Vec<f64>> = None;
                let mut polish_tried = false;
                let mut polish_improved = false;
                let mut polish_made_rigorous = false;
                let mut polish_gain = 0.0_f64;
                let mut polish_closed = false;

                if epol_s[bi] && raw < cutoff {
                    if let Some(pv) = &pol_view {
                        polish_tried = true;
                        let need_sf = !(rigorous && raw.is_finite());
                        if let Some(y_pol) = run_dual_polish_one(
                            pv, c_s, b_s, n_eq, yi, loi, upi, is_int_s, need_sf,
                        ) {
                            let (nc, nraw, nrig) = eval_terms_and_bound(
                                c_s,
                                at_ptr_v,
                                at_idx_v,
                                at_val_s,
                                b_s,
                                n_eq,
                                &y_pol,
                                loi,
                                upi,
                                is_int_s,
                                rc_tol,
                                &mut y_scratch,
                                &mut r_alt,
                            );
                            let exact = nrig && !rigorous && nraw.is_finite();
                            if exact || (nraw > raw && (nrig || !rigorous)) {
                                polish_improved = true;
                                polish_made_rigorous = nrig && !rigorous;
                                if raw.is_finite() && nraw > raw {
                                    polish_gain = nraw - raw;
                                }
                                polish_closed = round_bound(nraw, obj_step) >= cutoff;
                                constant = nc;
                                raw = nraw;
                                rigorous = nrig;
                                r_cur.copy_from_slice(&r_alt);
                                adopted_y = Some(y_pol);
                            }
                        }
                    }
                }

                let bound = round_bound(raw, obj_step).max(nb_s[bi]);
                let mut rc_lo: Option<Vec<f64>> = None;
                let mut rc_up: Option<Vec<f64>> = None;
                let mut rc_infeasible = false;
                let mut rc_inc_props = 0u32;
                let mut best_var = -1i32;
                let mut est_rest = 0.0_f64;

                if ebr_s[bi] && bound < cutoff {
                    // Check if any integer is fractional before doing RC-fix/branching.
                    let mut any_int_frac = false;
                    for j in 0..n {
                        if is_int_s[j] && (xi[j] - xi[j].round()).abs() > int_tol {
                            any_int_frac = true;
                            break;
                        }
                    }
                    if any_int_frac {
                        // Local reduced-cost fixing + propagation (matches reduced_cost_fix).
                        let mut cur_lo_ref = loi;
                        let mut cur_up_ref = upi;
                        if do_rc_fix && rigorous && proof_cutoff.is_finite() && raw < proof_cutoff {
                            let mut t_lo = loi.to_vec();
                            let mut t_up = upi.to_vec();
                            if rc_tighten_inplace(
                                &r_cur,
                                raw,
                                proof_cutoff,
                                &mut t_lo,
                                &mut t_up,
                                is_int_s,
                                &mut moved,
                            ) {
                                // Check crossed bounds immediately
                                let mut inf = false;
                                for &j in &moved {
                                    if t_lo[j] > t_up[j] {
                                        inf = true;
                                        break;
                                    }
                                }
                                if !inf {
                                    if let Some(pv) = &prop_view {
                                        if prop_incremental && moved.len() * 4 < n {
                                            rc_inc_props = 1;
                                            let lp_eng = lazy_prop.as_mut().unwrap();
                                            inf = lp_eng.propagate_changed(
                                                pv,
                                                &mut t_lo,
                                                &mut t_up,
                                                &moved,
                                            );
                                        } else {
                                            let (pl, pu, pinf) = propagate_k(
                                                pv.csc,
                                                &t_lo,
                                                &t_up,
                                                20,
                                                pv.tol,
                                                pv.round_slack,
                                            );
                                            t_lo = pl;
                                            t_up = pu;
                                            inf = pinf;
                                        }
                                    }
                                }
                                rc_infeasible = inf;
                                rc_lo = Some(t_lo);
                                rc_up = Some(t_up);
                                if !inf {
                                    cur_lo_ref = rc_lo.as_ref().unwrap().as_slice();
                                    cur_up_ref = rc_up.as_ref().unwrap().as_slice();
                                }
                            }
                        }

                        if !rc_infeasible {
                            // Collect candidates: branchable = fractional & (x > lo) & (x < up)
                            cands.clear();
                            let mut any_strict = false;
                            for j in 0..n {
                                if is_int_s[j] && (xi[j] - xi[j].round()).abs() > int_tol {
                                    if xi[j] > cur_lo_ref[j] && xi[j] < cur_up_ref[j] {
                                        any_strict = true;
                                        cands.push(j);
                                    }
                                }
                            }
                            if !br_imp_vec.is_empty() {
                                for &j in &br_imp_vec {
                                    if !is_int_s[j]
                                        && (xi[j] - xi[j].round()).abs() > int_tol
                                        && xi[j] > cur_lo_ref[j]
                                        && xi[j] < cur_up_ref[j]
                                    {
                                        any_strict = true;
                                        cands.push(j);
                                    }
                                }
                            }
                            if !any_strict && rc_lo.is_none() {
                                // Fallback to all fractional when box wasn't tightened
                                for j in 0..n {
                                    if is_int_s[j] && (xi[j] - xi[j].round()).abs() > int_tol {
                                        cands.push(j);
                                    }
                                }
                                for &j in &br_imp_vec {
                                    if !is_int_s[j] && (xi[j] - xi[j].round()).abs() > int_tol {
                                        cands.push(j);
                                    }
                                }
                            }
                            let nc = cands.len();
                            if nc > 0 {
                                gains_d.clear();
                                gains_u.clear();
                                prod.clear();
                                cscore_v.clear();
                                cut_rate.clear();
                                inf_prod.clear();
                                for &v in &cands {
                                    let f = xi[v] - xi[v].floor();
                                    let pd = if pcd[v] > 0.0 { psd[v] / pcd[v] } else { mean_d };
                                    let pu = if pcu[v] > 0.0 { psu[v] / pcu[v] } else { mean_u };
                                    let gd = (f * pd).max(0.0);
                                    let gu = ((1.0 - f) * pu).max(0.0);
                                    gains_d.push(gd);
                                    gains_u.push(gu);
                                    prod.push(gd.max(1e-6) * gu.max(1e-6));
                                    cscore_v.push(csc[v]);
                                    cut_rate.push(
                                        bcd[v] / bchd[v].max(1.0) + bcu[v] / bchu[v].max(1.0),
                                    );
                                    let id = if icd[v] > 0.0 {
                                        (isd[v] / icd[v]).max(1e-6)
                                    } else {
                                        1e-6
                                    };
                                    let iu = if icu[v] > 0.0 {
                                        (isu[v] / icu[v]).max(1e-6)
                                    } else {
                                        1e-6
                                    };
                                    inf_prod.push(id * iu);
                                }
                                m_prod.resize(nc, 0.0);
                                m_conf.resize(nc, 0.0);
                                m_cut.resize(nc, 0.0);
                                m_inf.resize(nc, 0.0);
                                mapped_scores(&prod, &mut m_prod);
                                mapped_scores(&cscore_v, &mut m_conf);
                                mapped_scores(&cut_rate, &mut m_cut);
                                mapped_scores(&inf_prod, &mut m_inf);

                                let mut best_i = 0usize;
                                let mut best_sc = -INF;
                                for ci in 0..nc {
                                    let sc = m_prod[ci]
                                        + CONFL_W * m_conf[ci]
                                        + CUTOFF_W * m_cut[ci]
                                        + INFER_W * m_inf[ci];
                                    if sc > best_sc {
                                        best_sc = sc;
                                        best_i = ci;
                                    }
                                }
                                best_var = cands[best_i] as i32;

                                // Compute estimate_rest over all fractional integers except best_var
                                // in ONE pass (eliminates the duplicate _pseudocost_estimates call!).
                                let mut rest = 0.0_f64;
                                for j in 0..n {
                                    if j != best_var as usize
                                        && is_int_s[j]
                                        && (xi[j] - xi[j].round()).abs() > int_tol
                                    {
                                        let f = xi[j] - xi[j].floor();
                                        let pd = if pcd[j] > 0.0 { psd[j] / pcd[j] } else { mean_d };
                                        let pu = if pcu[j] > 0.0 { psu[j] / pcu[j] } else { mean_u };
                                        rest += (f * pd).min((1.0 - f) * pu);
                                    }
                                }
                                est_rest = if rest.is_finite() { rest } else { 0.0 };
                            }
                        }
                    }
                }

                out.push(EvalItemOut {
                    constant,
                    r: r_cur,
                    raw,
                    rigorous,
                    adopted_y,
                    polish_tried,
                    polish_improved,
                    polish_made_rigorous,
                    polish_gain,
                    polish_closed,
                    rc_lo,
                    rc_up,
                    rc_infeasible,
                    rc_inc_props,
                    best_var,
                    est_rest,
                });
            }
            out
        };

        if workers <= 1 || batch_len < 4 {
            run_slice(0, batch_len)
        } else {
            let chunk = (batch_len + workers - 1) / workers;
            let mut results: Vec<EvalItemOut> = Vec::with_capacity(batch_len);
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                let mut pos = 0;
                while pos < batch_len {
                    let end = (pos + chunk).min(batch_len);
                    handles.push(s.spawn(move || run_slice(pos, end)));
                    pos = end;
                }
                for h in handles {
                    results.extend(h.join().unwrap());
                }
            });
            results
        }
    });

    // Pack output Python dict
    let d = PyDict::new(py);
    let mut constants = Vec::with_capacity(batch_len);
    let mut raws = Vec::with_capacity(batch_len);
    let mut rigs = Vec::with_capacity(batch_len);
    let mut best_vars = Vec::with_capacity(batch_len);
    let mut est_rests = Vec::with_capacity(batch_len);
    let mut rc_infs = Vec::with_capacity(batch_len);
    let mut total_rc_inc = 0u64;
    let (mut p_tried, mut p_imp, mut p_rig, mut p_closed, mut p_gain) = (0u64, 0u64, 0u64, 0u64, 0.0_f64);

    let r_list = PyList::empty(py);
    let ay_list = PyList::empty(py);
    let rc_boxes = PyList::empty(py);

    for it in items {
        constants.push(it.constant);
        raws.push(it.raw);
        rigs.push(it.rigorous);
        best_vars.push(it.best_var);
        est_rests.push(it.est_rest);
        rc_infs.push(it.rc_infeasible);
        total_rc_inc += it.rc_inc_props as u64;
        if it.polish_tried {
            p_tried += 1;
            if it.polish_improved {
                p_imp += 1;
                p_gain += it.polish_gain;
                if it.polish_made_rigorous {
                    p_rig += 1;
                }
                if it.polish_closed {
                    p_closed += 1;
                }
            }
        }
        r_list.append(out(py, it.r))?;
        match it.adopted_y {
            Some(yv) => ay_list.append(out(py, yv))?,
            None => ay_list.append(py.None())?,
        }
        match (it.rc_lo, it.rc_up) {
            (Some(lo), Some(up)) => {
                rc_boxes.append(PyTuple::new(py, [out(py, lo).into_any(), out(py, up).into_any()])?)?;
            }
            _ => rc_boxes.append(py.None())?,
        }
    }

    d.set_item("constants", out(py, constants))?;
    d.set_item("r_list", r_list)?;
    d.set_item("raws", out(py, raws))?;
    d.set_item("rigorous", PyArray1::from_vec(py, rigs))?;
    d.set_item("adopted_y", ay_list)?;
    d.set_item("polish_stats", (p_tried, p_imp, p_rig, p_closed, p_gain))?;
    d.set_item("rc_boxes", rc_boxes)?;
    d.set_item("rc_infeasible", PyArray1::from_vec(py, rc_infs))?;
    d.set_item("rc_inc_props", total_rc_inc)?;
    d.set_item("best_var", PyArray1::from_vec(py, best_vars))?;
    d.set_item("est_rest", out(py, est_rests))?;
    Ok(d)
}

struct ChildOut {
    // status: 0 = live, 1 = crossed, 2 = prop_infeasible, 3 = conflict_infeasible, 4 = bound_pruned
    status: u8,
    inferences: u32,
    conflict_tightenings: u32,
    inc_props: u32,
    child_bound: f64,
    rigorous: bool,
    polish_tried: bool,
    polish_improved: bool,
    polish_gain: f64,
    polish_closed: bool,
    polished_const: f64,
    polished_r: Option<Vec<f64>>,
    // For nogoods (status == 2) or conflict learning (status == 3 or 4):
    raw_lo: Option<Vec<f64>>,
    raw_up: Option<Vec<f64>>,
    // For live children (status == 0): compressed diff against (root_lower, root_upper)!
    diff_idx: Vec<i32>,
    diff_lo: Vec<f64>,
    diff_up: Vec<f64>,
}

/// Parallel batch Stage 2: processes all `2K` children of `K` branching nodes
/// across CPU cores with GIL released (split, lazy incremental row propagation,
/// up to 3 conflict-pool passes, inference counting, widened box bound, optional
/// parallel child DualPolish, and sparse diff compression).
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn process_children_batch<'py>(
    py: Python<'py>,
    // Problem arrays (needed for child bound & optional child DualPolish)
    c: &Bound<'py, PyAny>,
    at_ptr: &Bound<'py, PyAny>,
    at_idx: &Bound<'py, PyAny>,
    at_val: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    n_eq: usize,
    is_int: &Bound<'py, PyAny>,
    root_lo: &Bound<'py, PyAny>,
    root_up: &Bound<'py, PyAny>,
    // Per-parent arrays (K, n), (K, n), (K,), (K,), (K,), (K, n), (K,), (K, m)?
    lo_all: &Bound<'py, PyAny>,
    up_all: &Bound<'py, PyAny>,
    vars: &Bound<'py, PyAny>,
    x_vars: &Bound<'py, PyAny>,
    parent_bounds: &Bound<'py, PyAny>,
    constants: &Bound<'py, PyAny>,
    r_all: &Bound<'py, PyAny>,
    y_all: Option<&Bound<'py, PyAny>>,
    // Optional row BoundPropagator
    prop_rows: Option<&Bound<'py, PyAny>>,
    prop_vals: Option<&Bound<'py, PyAny>>,
    prop_pos: Option<&Bound<'py, PyAny>>,
    prop_col_ptr: Option<&Bound<'py, PyAny>>,
    prop_row_ptr: Option<&Bound<'py, PyAny>>,
    prop_row_cols: Option<&Bound<'py, PyAny>>,
    prop_row_vals: Option<&Bound<'py, PyAny>>,
    prop_row_lo: Option<&Bound<'py, PyAny>>,
    prop_row_up: Option<&Bound<'py, PyAny>>,
    prop_seed_rows: Option<&Bound<'py, PyAny>>,
    prop_incremental: bool,
    prop_tol: f64,
    prop_round_slack: f64,
    // Optional ConflictPool BoundPropagator
    conf_rows: Option<&Bound<'py, PyAny>>,
    conf_vals: Option<&Bound<'py, PyAny>>,
    conf_pos: Option<&Bound<'py, PyAny>>,
    conf_col_ptr: Option<&Bound<'py, PyAny>>,
    conf_row_lo: Option<&Bound<'py, PyAny>>,
    conf_row_up: Option<&Bound<'py, PyAny>>,
    conf_tol: f64,
    // Optional DualPolish for children
    pol_ptr: Option<&Bound<'py, PyAny>>,
    pol_idx: Option<&Bound<'py, PyAny>>,
    pol_val: Option<&Bound<'py, PyAny>>,
    pol_cptr: Option<&Bound<'py, PyAny>>,
    pol_cidx: Option<&Bound<'py, PyAny>>,
    pol_margin: Option<&Bound<'py, PyAny>>,
    child_polish_sweeps: usize,
    child_polish_sign_fix: usize,
    child_polish_target: f64,
    do_child_polish: bool,
    // Scalars
    cutoff: f64,
    obj_step: f64,
    rc_tol: f64,
    learn_conflicts: bool,
    n_threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let c_a = f64s(c)?;
    let at_ptr_a = ixs(at_ptr)?;
    let at_idx_a = ixs(at_idx)?;
    let at_val_a = f64s(at_val)?;
    let b_a = f64s(b)?;
    let is_int_a = bools(is_int)?;
    let rlo_a = f64s(root_lo)?;
    let rup_a = f64s(root_up)?;

    let lo_a = f64s(lo_all)?;
    let up_a = f64s(up_all)?;
    let vars_a = ixs(vars)?;
    let xv_a = f64s(x_vars)?;
    let pb_a = f64s(parent_bounds)?;
    let const_a = f64s(constants)?;
    let r_a = f64s(r_all)?;
    let y_a = match y_all {
        Some(obj) => Some(f64s(obj)?),
        None => None,
    };

    let prop_holder = match (
        prop_rows,
        prop_vals,
        prop_pos,
        prop_col_ptr,
        prop_row_ptr,
        prop_row_cols,
        prop_row_vals,
        prop_row_lo,
        prop_row_up,
    ) {
        (
            Some(r),
            Some(v),
            Some(po),
            Some(cp),
            Some(rp),
            Some(rc),
            Some(rv),
            Some(rl),
            Some(ru),
        ) => {
            let sr = match prop_seed_rows {
                Some(s) => {
                    let sv = ixs(s)?;
                    let view = sv.view();
                    (0..view.len()).map(|k| view.at(k)).collect::<Vec<usize>>()
                }
                None => Vec::new(),
            };
            Some((
                ixs(r)?,
                f64s(v)?,
                bools(po)?,
                ixs(cp)?,
                ixs(rp)?,
                ixs(rc)?,
                f64s(rv)?,
                f64s(rl)?,
                f64s(ru)?,
                sr,
            ))
        }
        _ => None,
    };

    let conf_holder = match (conf_rows, conf_vals, conf_pos, conf_col_ptr, conf_row_lo, conf_row_up) {
        (Some(r), Some(v), Some(po), Some(cp), Some(rl), Some(ru)) => {
            Some((ixs(r)?, f64s(v)?, bools(po)?, ixs(cp)?, f64s(rl)?, f64s(ru)?))
        }
        _ => None,
    };

    let pol_holder = match (pol_ptr, pol_idx, pol_val, pol_cptr, pol_cidx, pol_margin) {
        (Some(p), Some(i), Some(v), Some(cp), Some(ci), Some(mg))
            if do_child_polish && child_polish_sweeps > 0 && y_a.is_some() =>
        {
            Some((ixs(p)?, ixs(i)?, f64s(v)?, ixs(cp)?, ixs(ci)?, f64s(mg)?))
        }
        _ => None,
    };

    let c_s = slice(&c_a);
    let b_s = slice(&b_a);
    let at_ptr_v = at_ptr_a.view();
    let at_idx_v = at_idx_a.view();
    let at_val_s = slice(&at_val_a);
    let is_int_s = slice(&is_int_a);
    let rlo_s = slice(&rlo_a);
    let rup_s = slice(&rup_a);

    let lo_s = slice(&lo_a);
    let up_s = slice(&up_a);
    let vars_v = vars_a.view();
    let xv_s = slice(&xv_a);
    let pb_s = slice(&pb_a);
    let const_s = slice(&const_a);
    let r_s = slice(&r_a);
    let y_s_opt = y_a.as_ref().map(|a| slice(a));

    let n = c_s.len();
    let m = b_s.len();
    let k_nodes = vars_v.len();
    let total_children = 2 * k_nodes;

    let prop_view = prop_holder
        .as_ref()
        .map(|(r, v, po, cp, rp, rc, rv, rl, ru, sr)| PropView {
            csc: Csc {
                rows: r.view(),
                vals: slice(v),
                positive: slice(po),
                col_ptr: cp.view(),
                row_lower: slice(rl),
                row_upper: slice(ru),
                is_int: is_int_s,
            },
            row_ptr: rp.view(),
            row_cols: rc.view(),
            row_vals: slice(rv),
            seed_rows: sr.as_slice(),
            tol: prop_tol,
            round_slack: prop_round_slack,
            max_work: (20 * slice(v).len() as i64).max(1024),
        });

    let conf_csc = conf_holder.as_ref().map(|(r, v, po, cp, rl, ru)| Csc {
        rows: r.view(),
        vals: slice(v),
        positive: slice(po),
        col_ptr: cp.view(),
        row_lower: slice(rl),
        row_upper: slice(ru),
        is_int: is_int_s,
    });

    let pol_view = pol_holder.as_ref().map(|(p, i, v, cp, ci, mg)| PolishView {
        ptr: p.view(),
        idx: i.view(),
        val: slice(v),
        cptr: cp.view(),
        cidx: ci.view(),
        margin: slice(mg),
        sweeps: child_polish_sweeps,
        sign_fix_sweeps: child_polish_sign_fix,
        target: child_polish_target,
    });

    let workers = n_threads.max(1).min(total_children.max(1));

    let children: Vec<ChildOut> = py.detach(|| {
        let run_range = |start: usize, end: usize| -> Vec<ChildOut> {
            let mut out = Vec::with_capacity(end - start);
            let mut lazy_prop = prop_view
                .as_ref()
                .map(|pv| LazyProp::new(pv.csc.row_lower.len()));
            let mut changed_buf: Vec<usize> = Vec::with_capacity(64);
            let mut y_scratch = vec![0.0_f64; m];
            let mut r_alt = vec![0.0_f64; n];

            for ci in start..end {
                let ni = ci / 2;
                let down = (ci % 2) == 0;
                let var = vars_v.at(ni);
                let xv = xv_s[ni];
                let parent_bound = pb_s[ni];
                let p_lo = &lo_s[ni * n..(ni + 1) * n];
                let p_up = &up_s[ni * n..(ni + 1) * n];
                let p_r = &r_s[ni * n..(ni + 1) * n];
                let p_const = const_s[ni];

                let mut lo = p_lo.to_vec();
                let mut up = p_up.to_vec();
                if down {
                    up[var] = up[var].min(xv.floor());
                } else {
                    lo[var] = lo[var].max(xv.ceil());
                }
                if lo[var] > up[var] {
                    out.push(ChildOut {
                        status: 1,
                        inferences: 0,
                        conflict_tightenings: 0,
                        inc_props: 0,
                        child_bound: INF,
                        rigorous: true,
                        polish_tried: false,
                        polish_improved: false,
                        polish_gain: 0.0,
                        polish_closed: false,
                        polished_const: p_const,
                        polished_r: None,
                        raw_lo: None,
                        raw_up: None,
                        diff_idx: Vec::new(),
                        diff_lo: Vec::new(),
                        diff_up: Vec::new(),
                    });
                    continue;
                }

                let split_lo_var = lo[var];
                let split_up_var = up[var];
                let mut inc_props = 0u32;

                // 1. Row propagation (matches child_propagate: incremental from diff vs root)
                if let Some(pv) = &prop_view {
                    let inf = if prop_incremental {
                        changed_buf.clear();
                        for j in 0..n {
                            if lo[j] != rlo_s[j] || up[j] != rup_s[j] {
                                changed_buf.push(j);
                            }
                        }
                        if changed_buf.len() * 4 < n {
                            inc_props += 1;
                            let lp_eng = lazy_prop.as_mut().unwrap();
                            lp_eng.propagate_changed(pv, &mut lo, &mut up, &changed_buf)
                        } else {
                            let (pl, pu, pinf) =
                                propagate_k(pv.csc, &lo, &up, 20, pv.tol, pv.round_slack);
                            lo = pl;
                            up = pu;
                            pinf
                        }
                    } else {
                        let (pl, pu, pinf) =
                            propagate_k(pv.csc, &lo, &up, 20, pv.tol, pv.round_slack);
                        lo = pl;
                        up = pu;
                        pinf
                    };
                    if inf {
                        // Return pre-propagation split box for learn_nogood if conflicts active
                        let (rlo_n, rup_n) = if learn_conflicts {
                            let mut slo = p_lo.to_vec();
                            let mut sup = p_up.to_vec();
                            slo[var] = split_lo_var;
                            sup[var] = split_up_var;
                            (Some(slo), Some(sup))
                        } else {
                            (None, None)
                        };
                        out.push(ChildOut {
                            status: 2,
                            inferences: 0,
                            conflict_tightenings: 0,
                            inc_props,
                            child_bound: INF,
                            rigorous: true,
                            polish_tried: false,
                            polish_improved: false,
                            polish_gain: 0.0,
                            polish_closed: false,
                            polished_const: p_const,
                            polished_r: None,
                            raw_lo: rlo_n,
                            raw_up: rup_n,
                            diff_idx: Vec::new(),
                            diff_lo: Vec::new(),
                            diff_up: Vec::new(),
                        });
                        continue;
                    }
                }

                // 2. Conflict propagation (up to 3 alternating rounds with row propagation)
                let mut conf_tight = 0u32;
                let mut conf_inf = false;
                if let Some(ccsc) = &conf_csc {
                    for _ in 0..3 {
                        let (nlo, nup, cinf) =
                            propagate_k(*ccsc, &lo, &up, 3, conf_tol, prop_round_slack);
                        if cinf {
                            conf_inf = true;
                            lo = nlo;
                            up = nup;
                            break;
                        }
                        changed_buf.clear();
                        for j in 0..n {
                            if nlo[j] != lo[j] || nup[j] != up[j] {
                                changed_buf.push(j);
                            }
                        }
                        if changed_buf.is_empty() {
                            break;
                        }
                        conf_tight += changed_buf.len() as u32;
                        lo = nlo;
                        up = nup;
                        if let Some(pv) = &prop_view {
                            let rinf = if prop_incremental && changed_buf.len() * 4 < n {
                                inc_props += 1;
                                lazy_prop
                                    .as_mut()
                                    .unwrap()
                                    .propagate_changed(pv, &mut lo, &mut up, &changed_buf)
                            } else {
                                let (pl, pu, pinf) =
                                    propagate_k(pv.csc, &lo, &up, 20, pv.tol, pv.round_slack);
                                lo = pl;
                                up = pu;
                                pinf
                            };
                            if rinf {
                                conf_inf = true;
                                break;
                            }
                        }
                    }
                }
                if conf_inf {
                    out.push(ChildOut {
                        status: 3,
                        inferences: 0,
                        conflict_tightenings: conf_tight,
                        inc_props,
                        child_bound: INF,
                        rigorous: true,
                        polish_tried: false,
                        polish_improved: false,
                        polish_gain: 0.0,
                        polish_closed: false,
                        polished_const: p_const,
                        polished_r: None,
                        raw_lo: Some(lo),
                        raw_up: Some(up),
                        diff_idx: Vec::new(),
                        diff_lo: Vec::new(),
                        diff_up: Vec::new(),
                    });
                    continue;
                }

                // 3. Count inferences beyond the split
                let mut inferences = 0u32;
                for j in 0..n {
                    let sl = if j == var { split_lo_var } else { p_lo[j] };
                    let su = if j == var { split_up_var } else { p_up[j] };
                    if lo[j] != sl || up[j] != su {
                        inferences += 1;
                    }
                }

                // 4. Child Lagrangian bound over propagated box
                let (mut cb, mut crig) =
                    widened_box_bound_k(p_const, p_r, &lo, &up, is_int_s, rc_tol);
                let mut p_tried = false;
                let mut p_imp = false;
                let mut p_gain = 0.0_f64;
                let mut p_closed = false;
                let mut pol_const = p_const;
                let mut pol_r: Option<Vec<f64>> = None;

                // 5. Optional parallel child DualPolish
                if round_bound(cb, obj_step).max(parent_bound) < cutoff {
                    if let (Some(pv), Some(y_s)) = (&pol_view, y_s_opt) {
                        p_tried = true;
                        let yi = &y_s[ni * m..(ni + 1) * m];
                        let need_sf = !(crig && cb.is_finite());
                        if let Some(y_pol) = run_dual_polish_one(
                            pv, c_s, b_s, n_eq, yi, &lo, &up, is_int_s, need_sf,
                        ) {
                            let (nc, nraw, nrig) = eval_terms_and_bound(
                                c_s,
                                at_ptr_v,
                                at_idx_v,
                                at_val_s,
                                b_s,
                                n_eq,
                                &y_pol,
                                &lo,
                                &up,
                                is_int_s,
                                rc_tol,
                                &mut y_scratch,
                                &mut r_alt,
                            );
                            if nraw > cb && (nrig || !crig) {
                                p_imp = true;
                                if cb.is_finite() {
                                    p_gain = nraw - cb;
                                }
                                p_closed = round_bound(nraw, obj_step) >= cutoff;
                                cb = nraw;
                                crig = nrig;
                                pol_const = nc;
                                if p_closed && learn_conflicts {
                                    pol_r = Some(r_alt.clone());
                                }
                            }
                        }
                    }
                }

                let final_bound = round_bound(cb, obj_step).max(parent_bound);
                if final_bound >= cutoff {
                    out.push(ChildOut {
                        status: 4,
                        inferences,
                        conflict_tightenings: conf_tight,
                        inc_props,
                        child_bound: cb,
                        rigorous: crig,
                        polish_tried: p_tried,
                        polish_improved: p_imp,
                        polish_gain: p_gain,
                        polish_closed: p_closed,
                        polished_const: pol_const,
                        polished_r: pol_r,
                        raw_lo: if learn_conflicts && crig { Some(lo) } else { None },
                        raw_up: if learn_conflicts && crig { Some(up) } else { None },
                        diff_idx: Vec::new(),
                        diff_lo: Vec::new(),
                        diff_up: Vec::new(),
                    });
                    continue;
                }

                // 6. Compress (lo, up) against (root_lower, root_upper) right here!
                let mut diff_idx = Vec::with_capacity(32);
                let mut diff_lo = Vec::with_capacity(32);
                let mut diff_up = Vec::with_capacity(32);
                for j in 0..n {
                    if lo[j] != rlo_s[j] || up[j] != rup_s[j] {
                        diff_idx.push(j as i32);
                        diff_lo.push(lo[j]);
                        diff_up.push(up[j]);
                    }
                }

                out.push(ChildOut {
                    status: 0,
                    inferences,
                    conflict_tightenings: conf_tight,
                    inc_props,
                    child_bound: cb,
                    rigorous: crig,
                    polish_tried: p_tried,
                    polish_improved: p_imp,
                    polish_gain: p_gain,
                    polish_closed: p_closed,
                    polished_const: pol_const,
                    polished_r: None,
                    raw_lo: None,
                    raw_up: None,
                    diff_idx,
                    diff_lo,
                    diff_up,
                });
            }
            out
        };

        if workers <= 1 || total_children < 4 {
            run_range(0, total_children)
        } else {
            let chunk = (total_children + workers - 1) / workers;
            let mut results: Vec<ChildOut> = Vec::with_capacity(total_children);
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers);
                let mut pos = 0;
                while pos < total_children {
                    let end = (pos + chunk).min(total_children);
                    handles.push(s.spawn(move || run_range(pos, end)));
                    pos = end;
                }
                for h in handles {
                    results.extend(h.join().unwrap());
                }
            });
            results
        }
    });

    // Pack Python output
    let d = PyDict::new(py);
    let mut statuses = Vec::with_capacity(total_children);
    let mut infs = Vec::with_capacity(total_children);
    let mut bounds = Vec::with_capacity(total_children);
    let mut rigs = Vec::with_capacity(total_children);
    let mut total_conf_tight = 0u64;
    let mut total_inc_props = 0u64;
    let (mut p_tried, mut p_imp, mut p_closed, mut p_gain) = (0u64, 0u64, 0u64, 0.0_f64);

    let diffs = PyList::empty(py);
    let extras = PyList::empty(py);

    for ch in children {
        statuses.push(ch.status);
        infs.push(ch.inferences);
        bounds.push(ch.child_bound);
        rigs.push(ch.rigorous);
        total_conf_tight += ch.conflict_tightenings as u64;
        total_inc_props += ch.inc_props as u64;
        if ch.polish_tried {
            p_tried += 1;
            if ch.polish_improved {
                p_imp += 1;
                p_gain += ch.polish_gain;
                if ch.polish_closed {
                    p_closed += 1;
                }
            }
        }
        if ch.status == 0 {
            diffs.append(PyTuple::new(
                py,
                [
                    PyArray1::from_vec(py, ch.diff_idx).into_any(),
                    out(py, ch.diff_lo).into_any(),
                    out(py, ch.diff_up).into_any(),
                ],
            )?)?;
            extras.append(py.None())?;
        } else {
            diffs.append(py.None())?;
            if let (Some(rlo), Some(rup)) = (ch.raw_lo, ch.raw_up) {
                let pr_obj = match ch.polished_r {
                    Some(pr) => PyTuple::new(
                        py,
                        [
                            ch.polished_const.into_pyobject(py)?.into_any(),
                            out(py, pr).into_any(),
                        ],
                    )?
                    .into_any(),
                    None => py.None().into_bound(py),
                };
                extras.append(PyTuple::new(
                    py,
                    [out(py, rlo).into_any(), out(py, rup).into_any(), pr_obj],
                )?)?;
            } else {
                extras.append(py.None())?;
            }
        }
    }

    d.set_item("status", PyArray1::from_vec(py, statuses))?;
    d.set_item("inferences", PyArray1::from_vec(py, infs))?;
    d.set_item("bound", out(py, bounds))?;
    d.set_item("rigorous", PyArray1::from_vec(py, rigs))?;
    d.set_item("diffs", diffs)?;
    d.set_item("extras", extras)?;
    d.set_item("conflict_tightenings", total_conf_tight)?;
    d.set_item("inc_props", total_inc_props)?;
    d.set_item("polish_stats", (p_tried, p_imp, p_closed, p_gain))?;
    Ok(d)
}

#[cfg(feature = "python")]
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(eval_batch, m)?)?;
    m.add_function(wrap_pyfunction!(process_children_batch, m)?)?;
    Ok(())
}
