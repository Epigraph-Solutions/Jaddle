//! High-level MIP tree drivers built on `SimplexSolver`:
//! - Milestone 1: multi-threaded `cutoff_probe` (shared `Arc<TreeLp>`, O(1) snapshot/rollback, in-loop `exact_side_bound`)
//! - Milestone 2: `strong_branch` (O(1) snapshot/rollback, lookahead, optional child basis + rigorous side bounds)
//! - Milestone 3: `solve_node` (warm-started node LP with optional reuse of current thread LU/DSE)

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::simplex::dual::{
    CompactBasis, SimplexSolver, SolveOptions, SolveStatus, VarStatus,
};
use crate::simplex::matrix::TreeLp;
use crate::simplex::plunge::{PropEngine, RowsView};

const INF: f64 = f64::INFINITY;

/// The time `seconds` from now, or `None` for no limit: not a number, below
/// zero, or so long (1e9 s, 30 years) that a `Duration` may not hold it.
pub fn deadline_in(seconds: f64) -> Option<Instant> {
    (0.0..1e9).contains(&seconds).then(|| Instant::now() + Duration::from_secs_f64(seconds))
}

/// Result of a single strong-branching side.
pub struct StrongSideResult {
    pub var: usize,
    pub is_down: bool,
    pub status: &'static str, // "optimal", "partial", "infeasible", "failed"
    pub obj: f64,
    pub x: Option<Vec<f64>>,
    pub y_eq: Option<Vec<f64>>,
    pub y_ineq: Option<Vec<f64>>,
    pub basis: Option<CompactBasis>,
    pub bound: Option<(f64, bool)>,
    pub farkas: Option<(f64, Vec<f64>)>,
}

/// Result of a single-node solve.
pub struct NodeSolveResult {
    pub status: &'static str, // "optimal", "infeasible", "cutoff", "time_limit", "failed"
    pub x: Option<Vec<f64>>,
    pub y_eq: Option<Vec<f64>>,
    pub y_ineq: Option<Vec<f64>>,
    pub basis: Option<CompactBasis>,
    pub pivots: usize,
    pub obj: f64,
    /// The rigorous bound a "cutoff" stop rests on.
    pub bound: Option<f64>,
}

/// Result of a cutoff probing round.
pub struct ProbeRoundResult {
    pub status: &'static str, // "done", "empty", "time", "failed"
    pub upper_cols: Vec<i64>,
    pub upper_vals: Vec<f64>,
    pub lower_cols: Vec<i64>,
    pub lower_vals: Vec<f64>,
    pub probed: usize,
    pub lps: usize,
    pub pivots: usize,
}

/// Solve one tree node LP warm-started from `basis` (or from the solver's
/// currently held basis if `basis` is `None`). With `cutoff` (the limit, and
/// `exact_side_bound`'s roundoff and tolerance) it stops, as "cutoff" with its
/// duals, once they prove a bound above the limit.
pub fn solve_node(
    solver: &mut SimplexSolver,
    basis: Option<&CompactBasis>,
    lower: &[f64],
    upper: &[f64],
    is_int: &[bool],
    max_iters: usize,
    seconds: f64,
    cutoff: Option<(f64, f64, f64)>,
) -> NodeSolveResult {
    solver.last_farkas = None;
    let loaded = match basis {
        Some(b) => solver.load_basis(b, lower, upper, false),
        None => solver.update_bounds_in_place(lower, upper),
    };
    match loaded {
        Ok(false) => {
            // Empty box (lo > up): trivially infeasible!
            return NodeSolveResult {
                status: "infeasible",
                x: None,
                y_eq: None,
                y_ineq: None,
                basis: None,
                pivots: 0,
                obj: INF,
                bound: None,
            };
        }
        Err(_) => {
            return NodeSolveResult {
                status: "failed",
                x: None,
                y_eq: None,
                y_ineq: None,
                basis: None,
                pivots: 0,
                obj: 0.0,
                bound: None,
            };
        }
        Ok(true) => {}
    }

    let deadline = deadline_in(seconds);

    let opts = SolveOptions {
        max_iters,
        deadline,
        obj_cutoff: cutoff.map(|(limit, _, _)| limit),
        exact_cutoff: cutoff,
        allow_refactor: true,
        strict_optimal: true,
        perturb_first: false,
        cleanup_budget: None,
    };

    let out = solver.solve(&opts, is_int);
    match out.status {
        SolveStatus::Optimal => {
            let x = solver.get_primal();
            let (y_eq, y_ineq) = solver.get_jaddle_duals();
            let b = solver.get_basis();
            NodeSolveResult {
                status: "optimal",
                x: Some(x),
                y_eq: Some(y_eq),
                y_ineq: Some(y_ineq),
                basis: Some(b),
                pivots: out.pivots,
                obj: out.obj,
                bound: None,
            }
        }
        SolveStatus::Cutoff => {
            let (y_eq, y_ineq) = solver.get_jaddle_duals();
            NodeSolveResult {
                status: "cutoff",
                x: None,
                y_eq: Some(y_eq),
                y_ineq: Some(y_ineq),
                basis: None,
                pivots: out.pivots,
                obj: out.obj,
                bound: out.rigorous_bound.map(|(b, _)| b),
            }
        }
        SolveStatus::Infeasible => NodeSolveResult {
            status: "infeasible",
            x: None,
            y_eq: None,
            y_ineq: None,
            basis: None,
            pivots: out.pivots,
            obj: INF,
            bound: None,
        },
        SolveStatus::TimeLimit => NodeSolveResult {
            status: "time_limit",
            x: None,
            y_eq: None,
            y_ineq: None,
            basis: Some(solver.get_basis()),
            pivots: out.pivots,
            obj: out.obj,
            bound: None,
        },
        _ => NodeSolveResult {
            status: "failed",
            x: None,
            y_eq: None,
            y_ineq: None,
            basis: None,
            pivots: out.pivots,
            obj: out.obj,
            bound: None,
        },
    }
}

/// Cross an approximate primal-dual point over to an optimal basis; see
/// `SimplexSolver::crossover`.
#[allow(clippy::too_many_arguments)]
pub fn crossover(
    solver: &mut SimplexSolver,
    lower: &[f64],
    upper: &[f64],
    x: &[f64],
    y_eq: &[f64],
    y_ineq: &[f64],
    max_iters: usize,
    seconds: f64,
    cleanup_budget: Option<usize>,
) -> NodeSolveResult {
    // Only a runaway cleanup should reach the default: finishing one costs
    // less than starting over.
    let budget = cleanup_budget.unwrap_or(10 * solver.lp.m + 1000);
    let deadline = deadline_in(seconds);
    let opts = SolveOptions {
        max_iters,
        deadline,
        obj_cutoff: None,
        exact_cutoff: None,
        allow_refactor: true,
        strict_optimal: true,
        perturb_first: false,
        cleanup_budget: Some(budget),
    };
    let is_int = vec![false; lower.len()];
    let out = solver.crossover(lower, upper, x, y_eq, y_ineq, &opts, &is_int);
    let status = match out.status {
        SolveStatus::Optimal => "optimal",
        SolveStatus::Infeasible => "infeasible",
        SolveStatus::TimeLimit => "time_limit",
        _ => "failed",
    };
    let optimal = out.status == SolveStatus::Optimal;
    let duals = optimal.then(|| solver.get_jaddle_duals());
    let (y_eq, y_ineq) = match duals {
        Some((a, b)) => (Some(a), Some(b)),
        None => (None, None),
    };
    NodeSolveResult {
        status,
        x: optimal.then(|| solver.get_primal()),
        y_eq,
        y_ineq,
        basis: optimal.then(|| solver.get_basis()),
        pivots: out.pivots,
        obj: out.obj,
        bound: None,
    }
}

/// Solve a root/node LP cold (no initial basis) via triangular equality crash
/// + Dual Phase I (if needed for unbounded/free variables) + Dual Phase II.
pub fn solve_cold(
    solver: &mut SimplexSolver,
    lower: &[f64],
    upper: &[f64],
    is_int: &[bool],
    max_iters: usize,
    seconds: f64,
) -> NodeSolveResult {
    let deadline = deadline_in(seconds);

    let opts = SolveOptions {
        max_iters,
        deadline,
        obj_cutoff: None,
        exact_cutoff: None,
        allow_refactor: true,
        strict_optimal: true,
        perturb_first: false,
        cleanup_budget: None,
    };

    let out = solver.solve_cold(lower, upper, is_int, &opts);
    match out.status {
        SolveStatus::Optimal => {
            let x = solver.get_primal();
            let (y_eq, y_ineq) = solver.get_jaddle_duals();
            let b = solver.get_basis();
            NodeSolveResult {
                status: "optimal",
                x: Some(x),
                y_eq: Some(y_eq),
                y_ineq: Some(y_ineq),
                basis: Some(b),
                pivots: out.pivots,
                obj: out.obj,
                bound: None,
            }
        }
        SolveStatus::Infeasible => NodeSolveResult {
            status: "infeasible",
            x: None,
            y_eq: None,
            y_ineq: None,
            basis: None,
            pivots: out.pivots,
            obj: INF,
            bound: None,
        },
        SolveStatus::TimeLimit => NodeSolveResult {
            status: "time_limit",
            x: None,
            y_eq: None,
            y_ineq: None,
            basis: None,
            pivots: out.pivots,
            obj: out.obj,
            bound: None,
        },
        _ => NodeSolveResult {
            status: "failed",
            x: None,
            y_eq: None,
            y_ineq: None,
            basis: None,
            pivots: out.pivots,
            obj: out.obj,
            bound: None,
        },
    }
}

/// Strong branching from the solver's CURRENT optimal node state (or loaded
/// from `basis` if provided). Uses O(1) snapshot/rollback so `B` is factored
/// at most once across all candidates!
#[allow(clippy::too_many_arguments)]
pub fn strong_branch(
    solver: &mut SimplexSolver,
    basis: Option<&CompactBasis>,
    lower: &[f64],
    upper: &[f64],
    x: &[f64],
    chosen: &[usize],
    is_int: &[bool],
    max_iters: usize,
    seconds: Option<f64>,
    lookahead: Option<usize>,
    objective_bound: Option<f64>,
    keep_bases: bool,
    compute_bounds: bool,
    roundoff: f64,
    rc_tol: f64,
) -> Result<(Vec<StrongSideResult>, usize), &'static str> {
    strong_branch_with_prop(
        solver, basis, lower, upper, x, chosen, is_int, max_iters, seconds, lookahead,
        objective_bound, keep_bases, compute_bounds, roundoff, rc_tol, None,
    )
}

/// Strong branching with optional fast 2-pass bound propagation on each side
/// before solving the child LP: detects propagation-infeasible sides in 0
/// pivots and feeds tighter implied bounds to the dual simplex.
#[allow(clippy::too_many_arguments)]
pub fn strong_branch_with_prop(
    solver: &mut SimplexSolver,
    basis: Option<&CompactBasis>,
    lower: &[f64],
    upper: &[f64],
    x: &[f64],
    chosen: &[usize],
    is_int: &[bool],
    max_iters: usize,
    seconds: Option<f64>,
    lookahead: Option<usize>,
    objective_bound: Option<f64>,
    keep_bases: bool,
    compute_bounds: bool,
    roundoff: f64,
    rc_tol: f64,
    mut prop: Option<(&mut PropEngine, f64)>,
) -> Result<(Vec<StrongSideResult>, usize), &'static str> {
    if chosen.is_empty() {
        return Ok((Vec::new(), 0));
    }

    if let Some(b) = basis {
        // Only pay m BTRANs for exact DSE when loading a fresh root/large
        // strong-branching basis (16+ candidates); tree nodes already reuse
        // warm DSE weights from solve_node!
        let ok = solver.load_basis(b, lower, upper, chosen.len() >= 16)?;
        if !ok {
            return Ok((Vec::new(), 0));
        }
    } else if !solver.update_bounds_in_place(lower, upper)? {
        return Ok((Vec::new(), 0));
    }

    // Never recompute m BTRANs on tree strong branching when solver already
    // holds warm DSE weights from solving the parent node LP.
    let snap = solver.snapshot(false)?;
    let node_value = snap.obj_value();
    let deadline = seconds.and_then(|s| deadline_in(s.max(0.0)));
    let looking = lookahead.is_some();
    let look_limit = lookahead.unwrap_or(usize::MAX);
    let exact_cut = objective_bound.map(|b| (b, roundoff, rc_tol));

    let mut out = Vec::with_capacity(chosen.len() * 2);
    let mut total_pivots = 0usize;
    let mut best_score = -INF;
    let mut behind = 0usize;
    let mut side_lo = lower.to_vec();
    let mut side_up = upper.to_vec();
    let mut y_full = vec![0.0_f64; solver.lp.m];

    for &var in chosen {
        if solver.past(deadline) {
            break;
        }
        if looking && behind >= look_limit {
            break;
        }
        let lo = lower[var];
        let up = upper[var];
        let mut gains = [0.0_f64; 2];
        let mut got_gains = 0usize;

        for (side_idx, &is_down) in [true, false].iter().enumerate() {
            let (s_lo, s_up) = if is_down {
                (lo, x[var].floor())
            } else {
                (x[var].ceil(), up)
            };
            side_lo[var] = s_lo;
            side_up[var] = s_up;

            // Optional 2-pass incremental propagation before pivoting.
            let mut prop_moved: Vec<usize> = Vec::new();
            let mut prop_infeas = false;
            if let Some((ref mut pe, ptol)) = prop {
                if pe.propagate_rows(
                    &RowsView::of_lp(&solver.lp), is_int, &mut side_lo, &mut side_up,
                    &[var], false, 2, ptol,
                ) {
                    prop_infeas = true;
                } else if !pe.moved.is_empty() {
                    prop_moved.extend_from_slice(&pe.moved);
                }
            }
            if prop_infeas {
                out.push(StrongSideResult {
                    var,
                    is_down,
                    status: "infeasible",
                    obj: INF,
                    x: None,
                    y_eq: None,
                    y_ineq: None,
                    basis: None,
                    bound: Some((INF, true)),
                    farkas: None,
                });
                gains[side_idx] = INF;
                got_gains += 1;
                if let Some((ref pe, _)) = prop {
                    for &j in &pe.moved {
                        side_lo[j] = lower[j];
                        side_up[j] = upper[j];
                    }
                }
                side_lo[var] = lo;
                side_up[var] = up;
                continue;
            }

            let mut used_prop = !prop_moved.is_empty();
            let bounds_ok = if !used_prop {
                solver.tighten_col_bound(var, s_lo, s_up)
            } else {
                match solver.update_bounds_in_place(&side_lo, &side_up) {
                    Ok(ok) => ok,
                    Err(_) => {
                        // Dual infeasibility on a propagated nonbasic column is NOT
                        // primal infeasibility: roll back and branch on `var` alone.
                        solver.restore(&snap)?;
                        for &j in &prop_moved {
                            side_lo[j] = lower[j];
                            side_up[j] = upper[j];
                        }
                        side_lo[var] = s_lo;
                        side_up[var] = s_up;
                        used_prop = false;
                        solver.tighten_col_bound(var, s_lo, s_up)
                    }
                }
            };

            if !bounds_ok {
                out.push(StrongSideResult {
                    var,
                    is_down,
                    status: "infeasible",
                    obj: INF,
                    x: None,
                    y_eq: None,
                    y_ineq: None,
                    basis: None,
                    bound: Some((INF, true)),
                    farkas: None,
                });
                gains[side_idx] = INF;
                got_gains += 1;
                if used_prop {
                    for &j in &prop_moved {
                        side_lo[j] = lower[j];
                        side_up[j] = upper[j];
                    }
                }
                side_lo[var] = lo;
                side_up[var] = up;
                solver.restore(&snap)?;
                continue;
            }

            let opts = SolveOptions {
                max_iters,
                deadline,
                obj_cutoff: objective_bound,
                exact_cutoff: exact_cut,
                allow_refactor: true,
                // Skip full O(nnz) primal residual re-check inside strong
                // branching: exact_side_bound rigorously certifies any cutoff
                // fixing or winning child bound.
                strict_optimal: false,
                perturb_first: false,
                cleanup_budget: None,
            };
            let res = solver.solve(&opts, is_int);
            total_pivots += res.pivots;

            match res.status {
                SolveStatus::Infeasible => {
                    out.push(StrongSideResult {
                        var,
                        is_down,
                        status: "infeasible",
                        obj: INF,
                        x: None,
                        y_eq: None,
                        y_ineq: None,
                        basis: None,
                        bound: Some((INF, true)),
                        farkas: solver.last_farkas.take(),
                    });
                    gains[side_idx] = INF;
                    got_gains += 1;
                }
                SolveStatus::Optimal
                | SolveStatus::Cutoff
                | SolveStatus::IterationLimit
                | SolveStatus::TimeLimit => {
                    let side_status = if res.status == SolveStatus::Optimal {
                        "optimal"
                    } else {
                        "partial"
                    };
                    let sx = solver.get_primal();
                    let (y_eq, y_ineq) = solver.get_jaddle_duals();
                    let side_basis = if keep_bases {
                        Some(solver.get_basis())
                    } else {
                        None
                    };
                    let bound = if let Some(rb) = res.rigorous_bound {
                        Some(rb)
                    } else if compute_bounds {
                        y_full[..solver.lp.n_eq].copy_from_slice(&y_eq);
                        y_full[solver.lp.n_eq..].copy_from_slice(&y_ineq);
                        let b = solver.lp.exact_side_bound(
                            &y_full, &side_lo, &side_up, is_int, roundoff, rc_tol,
                        );
                        Some(b)
                    } else {
                        None
                    };
                    if looking {
                        let g = (res.obj - node_value).max(0.0);
                        gains[side_idx] = g;
                        got_gains += 1;
                    }
                    out.push(StrongSideResult {
                        var,
                        is_down,
                        status: side_status,
                        obj: res.obj,
                        x: Some(sx),
                        y_eq: Some(y_eq),
                        y_ineq: Some(y_ineq),
                        basis: side_basis,
                        bound,
                        farkas: None,
                    });
                }
                SolveStatus::Failed => {
                    out.push(StrongSideResult {
                        var,
                        is_down,
                        status: "failed",
                        obj: 0.0,
                        x: None,
                        y_eq: None,
                        y_ineq: None,
                        basis: None,
                        bound: None,
                        farkas: None,
                    });
                    gains[side_idx] = 0.0;
                    got_gains += 1;
                }
            }

            // Restore side_lo/side_up and O(1) rollback solver to parent snapshot.
            for &j in &prop_moved {
                side_lo[j] = lower[j];
                side_up[j] = upper[j];
            }
            side_lo[var] = lo;
            side_up[var] = up;
            solver.restore(&snap)?;
        }

        if looking && got_gains == 2 {
            let score = gains[0].max(1e-6) * gains[1].max(1e-6);
            if score > best_score {
                best_score = score;
                behind = 0;
            } else {
                behind += 1;
            }
        }
    }

    Ok((out, total_pivots))
}

/// Multi-threaded cutoff probing (Milestone 1 — `_ProbeLane` / `_cutoff_probe`).
/// Shares a single immutable `Arc<TreeLp>` across all worker threads, snapshots
/// the root LU + exact DSE weights once per thread, and tests every candidate
/// column with zero-pivot reduced-cost screening + O(1) snapshot rollback +
/// in-loop rigorous `exact_side_bound` cutoff!
#[allow(clippy::too_many_arguments)]
pub fn cutoff_probe_parallel(
    lp: Arc<TreeLp>,
    basis: &CompactBasis,
    lower: &[f64],
    upper: &[f64],
    cols: &[usize],
    cutoff: f64,
    is_int: &[bool],
    roundoff: f64,
    rc_tol: f64,
    max_iters: usize,
    seconds: f64,
    refresh_fixes: usize,
    threads: usize,
    stop: &AtomicBool,
) -> ProbeRoundResult {
    let n_threads = threads.max(1).min(cols.len().max(1));
    let deadline = Instant::now() + Duration::from_secs_f64(seconds.max(0.0));
    let limit = cutoff + 1e-6 * (1.0 + cutoff.abs());
    let empty_found = AtomicBool::new(false);

    let results: Vec<ProbeRoundResult> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let lp_ref = Arc::clone(&lp);
            let empty_ref = &empty_found;
            handles.push(s.spawn(move || {
                cutoff_probe_worker(
                    lp_ref,
                    basis,
                    lower,
                    upper,
                    cols,
                    tid,
                    n_threads,
                    limit,
                    is_int,
                    roundoff,
                    rc_tol,
                    max_iters,
                    deadline,
                    refresh_fixes,
                    empty_ref,
                    stop,
                )
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut merged = ProbeRoundResult {
        status: "done",
        upper_cols: Vec::new(),
        upper_vals: Vec::new(),
        lower_cols: Vec::new(),
        lower_vals: Vec::new(),
        probed: 0,
        lps: 0,
        pivots: 0,
    };
    let mut saw_time = false;
    let mut saw_failed = false;
    for r in results {
        if r.status == "empty" {
            merged.status = "empty";
        } else if r.status == "failed" {
            saw_failed = true;
        } else if r.status == "time" {
            saw_time = true;
        }
        merged.upper_cols.extend(r.upper_cols);
        merged.upper_vals.extend(r.upper_vals);
        merged.lower_cols.extend(r.lower_cols);
        merged.lower_vals.extend(r.lower_vals);
        merged.probed += r.probed;
        merged.lps += r.lps;
        merged.pivots += r.pivots;
    }
    if merged.status != "empty" {
        if saw_failed {
            merged.status = "failed";
        } else if saw_time {
            merged.status = "time";
        }
    }
    merged
}

#[allow(clippy::too_many_arguments)]
fn cutoff_probe_worker(
    lp: Arc<TreeLp>,
    basis: &CompactBasis,
    init_lower: &[f64],
    init_upper: &[f64],
    cols: &[usize],
    tid: usize,
    stride: usize,
    limit: f64,
    is_int: &[bool],
    roundoff: f64,
    rc_tol: f64,
    max_iters: usize,
    deadline: Instant,
    refresh_fixes: usize,
    empty_found: &AtomicBool,
    stop: &AtomicBool,
) -> ProbeRoundResult {
    let mut out = ProbeRoundResult {
        status: "done",
        upper_cols: Vec::new(),
        upper_vals: Vec::new(),
        lower_cols: Vec::new(),
        lower_vals: Vec::new(),
        probed: 0,
        lps: 0,
        pivots: 0,
    };

    let mut lower = init_lower.to_vec();
    let mut upper = init_upper.to_vec();
    let mut solver = SimplexSolver::new(Arc::clone(&lp));

    // Load initial root basis, solve to optimal vertex (usually 0 pivots),
    // and compute exact DSE weights once for the snapshot!
    match solver.load_basis(basis, &lower, &upper, true) {
        Ok(false) => {
            empty_found.store(true, Ordering::Relaxed);
            out.status = "empty";
            return out;
        }
        Err(_) => {
            out.status = "failed";
            return out;
        }
        Ok(true) => {}
    }

    let root_opts = SolveOptions {
        max_iters: 100_000,
        deadline: Some(deadline),
        obj_cutoff: Some(limit),
        exact_cutoff: Some((limit, roundoff, rc_tol)),
        allow_refactor: true,
        strict_optimal: true,
        perturb_first: false,
        cleanup_budget: None,
    };
    let root_res = solver.solve(&root_opts, is_int);
    out.pivots += root_res.pivots;
    match root_res.status {
        SolveStatus::Infeasible | SolveStatus::Cutoff => {
            empty_found.store(true, Ordering::Relaxed);
            out.status = "empty";
            return out;
        }
        SolveStatus::TimeLimit => {
            out.status = "time";
            return out;
        }
        SolveStatus::Optimal => {}
        _ => {
            out.status = "failed";
            return out;
        }
    }

    let mut snap = match solver.snapshot(true) {
        Ok(s) => s,
        Err(_) => {
            out.status = "failed";
            return out;
        }
    };
    let mut x = solver.get_primal();
    let mut root_y = vec![0.0_f64; lp.m];
    {
        let (ye, yi) = solver.get_jaddle_duals();
        root_y[..lp.n_eq].copy_from_slice(&ye);
        root_y[lp.n_eq..].copy_from_slice(&yi);
    }
    let mut side_y = vec![0.0_f64; lp.m];
    let mut fresh = 0usize;

    let mut idx = tid;
    while idx < cols.len() {
        let j = cols[idx];
        idx += stride;

        if empty_found.load(Ordering::Relaxed) {
            break;
        }
        if stop.load(Ordering::Relaxed) || Instant::now() >= deadline {
            out.status = "time";
            break;
        }
        let lo = lower[j];
        let up = upper[j];
        if lo >= up {
            out.probed += 1;
            continue;
        }

        let mut closed_up = false;
        let mut closed_down = false;

        for &is_up in &[true, false] {
            let (s_lo, s_up) = if is_up {
                if !(lo.is_finite() && x[j] < lo + 1.0 - 1e-9) {
                    continue;
                }
                (lo + 1.0, up)
            } else {
                if !(up.is_finite() && x[j] > up - 1.0 + 1e-9) {
                    continue;
                }
                (lo, up - 1.0)
            };

            out.lps += 1;

            // Fast-path: 0-pivot reduced-cost check using root duals!
            if solver.status[j] != VarStatus::Basic {
                let rc_j = solver.rc[j];
                let est = if is_up && solver.status[j] == VarStatus::AtLower && rc_j > 0.0 {
                    let dx = (s_lo - lo) * lp.inv_col_scale[j];
                    snap.obj_value() + rc_j * dx
                } else if !is_up && solver.status[j] == VarStatus::AtUpper && rc_j < 0.0 {
                    let dx = (s_up - up) * lp.inv_col_scale[j];
                    snap.obj_value() + rc_j * dx
                } else {
                    -INF
                };
                if est > limit {
                    lower[j] = s_lo;
                    upper[j] = s_up;
                    let (b, rig) = lp.exact_side_bound(&root_y, &lower, &upper, is_int, roundoff, rc_tol);
                    lower[j] = lo;
                    upper[j] = up;
                    if rig && b > limit {
                        if is_up {
                            closed_up = true;
                        } else {
                            closed_down = true;
                        }
                        continue;
                    }
                }
            }

            let mut shut = !solver.tighten_col_bound(j, s_lo, s_up);
            if !shut {
                let side_opts = SolveOptions {
                    max_iters,
                    deadline: Some(deadline),
                    obj_cutoff: Some(limit),
                    exact_cutoff: Some((limit, roundoff, rc_tol)),
                    allow_refactor: true,
                    strict_optimal: false,
                    perturb_first: false,
                    cleanup_budget: None,
                };
                let res = solver.solve(&side_opts, is_int);
                out.pivots += res.pivots;
                match res.status {
                    SolveStatus::Infeasible | SolveStatus::Cutoff => {
                        shut = true;
                    }
                    SolveStatus::Optimal
                    | SolveStatus::IterationLimit
                    | SolveStatus::TimeLimit => {
                        let (ye, yi) = solver.get_jaddle_duals();
                        side_y[..lp.n_eq].copy_from_slice(&ye);
                        side_y[lp.n_eq..].copy_from_slice(&yi);
                        lower[j] = s_lo;
                        upper[j] = s_up;
                        let (b, rig) =
                            lp.exact_side_bound(&side_y, &lower, &upper, is_int, roundoff, rc_tol);
                        lower[j] = lo;
                        upper[j] = up;
                        shut = rig && b > limit;
                    }
                    SolveStatus::Failed => {
                        shut = false;
                    }
                }
            }

            if solver.restore(&snap).is_err() {
                out.status = "failed";
                return out;
            }

            if shut {
                if is_up {
                    closed_up = true;
                } else {
                    closed_down = true;
                }
            }
        }

        if Instant::now() >= deadline && !closed_up && !closed_down {
            out.status = "time";
            break;
        }
        out.probed += 1;

        if closed_up && closed_down {
            empty_found.store(true, Ordering::Relaxed);
            out.status = "empty";
            break;
        }
        if closed_up {
            upper[j] = lo;
            out.upper_cols.push(j as i64);
            out.upper_vals.push(lo);
            fresh += 1;
        } else if closed_down {
            lower[j] = up;
            out.lower_cols.push(j as i64);
            out.lower_vals.push(up);
            fresh += 1;
        }

        if fresh >= refresh_fixes {
            fresh = 0;
            match solver.update_bounds_in_place(&lower, &upper) {
                Ok(false) => {
                    empty_found.store(true, Ordering::Relaxed);
                    out.status = "empty";
                    break;
                }
                Err(_) => break,
                Ok(true) => {}
            }
            let r = solver.solve(&root_opts, is_int);
            out.pivots += r.pivots;
            match r.status {
                SolveStatus::Infeasible | SolveStatus::Cutoff => {
                    empty_found.store(true, Ordering::Relaxed);
                    out.status = "empty";
                    break;
                }
                SolveStatus::Optimal => {
                    if let Ok(new_snap) = solver.snapshot(false) {
                        snap = new_snap;
                        x = solver.get_primal();
                        let (ye, yi) = solver.get_jaddle_duals();
                        root_y[..lp.n_eq].copy_from_slice(&ye);
                        root_y[lp.n_eq..].copy_from_slice(&yi);
                    } else if solver.restore(&snap).is_err() {
                        // The failed snapshot lost its factorization.
                        out.status = "failed";
                        break;
                    }
                }
                SolveStatus::TimeLimit => {
                    out.status = "time";
                    break;
                }
                _ => {
                    // Keep probing from previous snapshot on refresh failure.
                    if solver.restore(&snap).is_err() {
                        out.status = "failed";
                        break;
                    }
                }
            }
        }
    }

    out
}
