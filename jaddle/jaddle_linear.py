# %%
import jax
import jax.numpy as jnp
import jax.experimental.sparse as jsp
from optax.projections import projection_non_negative, projection_box
import optax
import numpy as np
import copy
import functools
import inspect
import math
import os
from typing import NamedTuple
import threading
import time
from scipy import sparse as sp
from jaddle.jaddle_basic_types import (
    LP,
    JaddleLP,
    LPValues,
    SaddleState,
    _dot,
    _wide,
    scipy_to_bcoo,
    spmv,
)
from scipy.sparse.linalg import gmres
from jax.scipy.sparse.linalg import gmres
import jaddle.jaddle_optimisers as jo
from jaddle import jaddle_export as _export
from jaddle.cones import Cones, project_primal

np.set_printoptions(precision=2, suppress=True)


# %%
def estimate_augmented_spectral_norm(
    lp: JaddleLP,
    num_iters: int = 30,
    seed: int = 0,
):
    """Approximate the spectral norm (largest singular value) of the augmented
    matrix

        M = [[ A,    -b ],
             [ cᵀ,    0 ]]

    where ``A = [A_eq; A_ineq]`` (m×n), ``b`` is the length-m fused RHS appended
    as the extra column, and ``c`` the length-n cost appended (transposed) as
    the extra row. M has shape (m+1)×(n+1). (The signs of the ±b/±c blocks do
    not affect singular values, so this equals σ_max of [[A, b], [cᵀ, 0]].)

    The estimate is computed by power iteration on the normal operator MᵀM via
    matvecs only — never forming M, MᵀM, or any dense matrix. M acts on a
    vector ``[u; s]`` (u length n, scalar s) as

        M [u; s] = [A u - b s ;  cᵀ u],

    and its transpose on ``[p; q]`` (p length m, scalar q) as

        Mᵀ [p; q] = [Aᵀ p + c q ;  -bᵀ p].

    Each iteration applies Mᵀ(M·v) and renormalises; the returned value is
    sqrt(λ_max(MᵀM)) = σ_max(M). ``num_iters`` power steps are run from a fixed
    random start (``seed``); 30 is comfortably enough for a tight estimate on
    LP-scale matrices.
    """
    A = lp.A  # (m, n) fused [A_eq; A_ineq], BCOO
    A_T = lp.A_T  # (n, m) explicit transpose
    c = lp.c  # (n,)
    b = lp.b  # (m,)

    def M_matvec(u, s):
        # M @ [u; s] = [A u - b s; cᵀ u]
        top = spmv(A, u) - b * s
        bottom = c @ u
        return top, bottom

    def MT_matvec(p, q):
        # Mᵀ @ [p; q] = [Aᵀ p + c q; -bᵀ p]
        top = spmv(A_T, p) + c * q
        bottom = -(b @ p)
        return top, bottom

    def normal_op(u, s):
        # MᵀM @ [u; s]
        p, q = M_matvec(u, s)
        return MT_matvec(p, q)

    def vnorm(u, s):
        return jnp.sqrt(u @ u + s * s)

    key = jax.random.PRNGKey(seed)
    u = jax.random.normal(key, c.shape, dtype=c.dtype)
    s = jnp.array(1.0, dtype=c.dtype)
    n = vnorm(u, s)
    u, s = u / n, s / n

    def body(_, carry):
        u, s = carry
        u, s = normal_op(u, s)
        n = vnorm(u, s)
        return u / n, s / n

    u, s = jax.lax.fori_loop(0, num_iters, body, (u, s))

    # Rayleigh quotient on MᵀM gives λ_max; σ_max = sqrt(λ_max).
    Mu, Ms = M_matvec(u, s)
    lambda_max = Mu @ Mu + Ms * Ms
    return jnp.sqrt(lambda_max)


def estimate_augmented_inf_norm(lp: JaddleLP):
    """Compute the exact ∞-norm (max absolute row sum) of the augmented matrix

        M = [[ A,    -b ],
             [ cᵀ,    0 ]]

    where ``A = [A_eq; A_ineq]`` (m×n), ``b`` is the length-m fused RHS and ``c``
    the length-n cost. This is PDLP's step-size seed convention (Algorithm 1,
    line 2: ``η ← 1/‖·‖∞``), but on the augmented system rather than on ``A``
    alone — the ±b/±c signs do not affect absolute row sums so this equals
    ‖[[A, b], [cᵀ, 0]]‖∞.

    The ∞-norm is the largest ℓ₁ row norm. Row ``i`` of the top block is
    ``[A_i, -b_i]`` with absolute sum ``Σ_j |A_ij| + |b_i|``; the single bottom
    row is ``[cᵀ, 0]`` with absolute sum ``Σ_j |c_j|``. Per-row absolute sums of
    ``A`` are obtained with one matvec ``|A| · 1`` (no dense matrix formed, no
    power iteration), so this is a single O(nnz) pass and depends only on the
    matrix data, not a random seed.
    """
    A = lp.A  # (m, n) fused [A_eq; A_ineq], BCOO
    b = lp.b  # (m,)
    c = lp.c  # (n,)

    # Absolute row sums of A via one matvec against the all-ones vector.
    abs_A = jsp.BCOO((jnp.abs(A.data), A.indices), shape=A.shape)
    ones_n = jnp.ones(A.shape[1], dtype=c.dtype)
    top_row_sums = spmv(abs_A, ones_n) + jnp.abs(b)  # rows [A_i, -b_i]
    bottom_row_sum = jnp.sum(jnp.abs(c))  # row [cᵀ, 0]

    return jnp.maximum(jnp.max(top_row_sums, initial=0.0), bottom_row_sum)


# %%
# Solvers for constrained linear optimisation via saddle point formulation
@functools.partial(jax.jit, static_argnums=(2,))
def _bcoo_to_csr_arrays(data, indices, m):
    """Convert a row-sorted BCOO matrix's ``(data, indices)`` to CSR
    ``(data, col_indices, indptr)`` on device in a single ``searchsorted``."""
    rows = indices[:, 0].astype(jnp.int32)
    cols = indices[:, 1].astype(jnp.int32)
    indptr = jnp.searchsorted(rows, jnp.arange(m + 1, dtype=jnp.int32)).astype(
        jnp.int32
    )
    return data, cols, indptr


def _csr_spmv(data, indices, indptr, x, m, n):
    """CSR matrix-vector product whose ``vmap`` over ``x`` lowers to a
    single cuSPARSE ``csr_matmat`` (SpMM) instead of ``B`` vector passes.

    Below 32 bits (the float16 profile), compute runs in float32 because
    cuSPARSE has no float16 ``csr_matmat`` lowering (fallback is ~30x slower).
    """

    def _mv_impl(d, i, p, v):
        dt = jnp.result_type(d, v)
        if jnp.dtype(dt).itemsize < 4:
            out = jsp.CSR((d.astype(jnp.float32), i, p), shape=(m, n)) @ v.astype(
                jnp.float32
            )
            return out.astype(dt)
        return jsp.CSR((d, i, p), shape=(m, n)) @ v

    @jax.custom_batching.custom_vmap
    def _mv(d, i, p, v):
        return _mv_impl(d, i, p, v)

    @_mv.def_vmap
    def _mv_vmap(axis_size, in_batched, d, i, p, v):
        d_b, i_b, p_b, v_b = in_batched
        if not (d_b or i_b or p_b):
            if not v_b:
                return _mv_impl(d, i, p, v), False
            dt = jnp.result_type(d, v)
            if jnp.dtype(dt).itemsize < 4:
                out = (
                    jsp.CSR((d.astype(jnp.float32), i, p), shape=(m, n))
                    @ v.astype(jnp.float32).T
                ).T
                return out.astype(dt), True
            return (jsp.CSR((d, i, p), shape=(m, n)) @ v.T).T, True
        in_axes = tuple(0 if b else None for b in in_batched)
        return jax.vmap(_mv_impl, in_axes=in_axes)(d, i, p, v), True

    return _mv(data, indices, indptr, x)


def _lp_spmv(lp, transpose, x):
    """``spmv`` using cuSPARSE CSR when ``lp`` carries CSR arrays (set by
    ``solve`` for large GPU LPs and ``solve_many`` for GPU batches), else
    standard BCOO ``spmv``."""
    csr = getattr(lp, "_A_T_csr" if transpose else "_A_csr", None)
    if csr is not None:
        m, n = lp.A_T.shape if transpose else lp.A.shape
        return _csr_spmv(csr[0], csr[1], csr[2], x, m, n)
    return spmv(lp.A_T if transpose else lp.A, x)


# On GPU, cuSPARSE CSR SpMV beats XLA's BCOO scatter-add once the matrix is
# large enough to amortise cuSPARSE's per-call launch overhead (break-even
# ~750k nnz in float64 and ~500k in float32; 1.4x-3.1x faster at 2M-5M nnz).
# Float16 stays on BCOO for single-LP solves because cuSPARSE has no native
# float16 SpMV lowering and upcasts A.data to float32 on every call.
_GPU_CSR_MIN_NNZ_F64 = 750_000
_GPU_CSR_MIN_NNZ_F32 = 500_000


def _gpu_csr_eligible_single(lp):
    """Whether single-LP GPU solves should use cuSPARSE CSR SpMV for ``lp``."""
    itemsize = lp.A.data.dtype.itemsize
    if itemsize < 4:
        return False
    threshold = _GPU_CSR_MIN_NNZ_F64 if itemsize == 8 else _GPU_CSR_MIN_NNZ_F32
    return lp.A.nse >= threshold


def _maybe_gpu_csr(lp, force_batched=False):
    """Build ``(A_csr, A_T_csr)`` device tuples when ``lp`` is on GPU and
    either batched (cuSPARSE SpMM) or above the single-LP CSR threshold."""
    if not (
        lp.A.nse > 0
        and lp.A_T.nse > 0
        and lp.A.shape[0] > 0
        and lp.A.shape[1] > 0
        and lp.A.indices_sorted
        and lp.A_T.indices_sorted
        and any(d.platform == "gpu" for d in lp.A.data.devices())
    ):
        return None, None
    if not force_batched and not _gpu_csr_eligible_single(lp):
        return None, None
    return (
        _bcoo_to_csr_arrays(lp.A.data, lp.A.indices, lp.A.shape[0]),
        _bcoo_to_csr_arrays(lp.A_T.data, lp.A_T.indices, lp.A_T.shape[0]),
    )


_HALPERN_STEP_LIMIT_COEF = 0.2


def _make_epoch_fn(
    lp: JaddleLP,
    primal_damping=0.0,
    dual_damping_ineq=0.0,
    dual_damping_eq=0.0,
    average=True,
    update_mode="pdhg",
    merit_fn=None,
    check_every=None,
    diag=False,
    adaptive_step=True,
    return_Ax=False,
):
    # Returns `run_epoch(start_iter, state, average_state, opt_state,
    # total_weight, merit_threshold, stall_threshold, *, max_iter)`, which runs
    # one epoch of `max_iter` iterations and returns
    # (i, state, average_state, opt_state, total_weight, stalled[, Ax_end]).
    # With `diag` (diag_adapt) it also takes `diag=(t, s)` and `accum=(H_x, H_y)`
    # keywords and appends the updated `accum` (before `Ax_end` if `return_Ax`).
    #
    # Inside `run_epoch`, dual variables `[dual_eq; dual_ineq]` are kept as a
    # single contiguous length-m vector `y` with lower bound `[-inf]*n_eq + [0]*n_ineq`,
    # eliminating per-iteration concatenations and split eq/ineq reductions.
    # Epoch-constant step factors (`t/k`, `s*k`, `k/t`, `1/(k*s)`) are hoisted
    # outside the scan, `dx²`/`dy²` are reused between the line search and
    # `diag_adapt`, and `average_state` is accumulated as an unnormalised
    # weighted sum `(sum_x, sum_y)` and divided by `total_weight` only at check
    # and epoch boundaries.
    halpern = update_mode == "halpern"
    theta = 0.0 if update_mode == "alternating" else 1.0
    # Reflected Halpern (r2HPDHG) reflects R(z) = 2 T(z) - z, which amplifies
    # step-size overshoots if eta rides right up against the single-step PDHG
    # bound. Match Lu & Yang / MPAX r2HPDHG's tighter line-search limit and
    # gentler growth/shrink exponents for reflected Halpern.
    eta_limit_coef = _HALPERN_STEP_LIMIT_COEF if halpern else 1.0
    eta_shrink_exp = 0.4 if halpern else 0.3
    eta_grow_exp = 0.8 if halpern else 0.6
    diag_on = bool(diag)
    exp_on = bool(lp.cones) and lp.cones.exp > 0
    has_primal_damp = bool(primal_damping)
    has_dual_damp = bool(dual_damping_eq) or bool(dual_damping_ineq)
    n_eq = lp.n_eq
    m_rows = lp.b.shape[0]

    def projection_primal(primal_state, guess=None):
        # Box on the linear variables, cones on the tail (plain box for an
        # LP). With a guess, returns (projection, roots).
        return project_primal(
            lp.cones, primal_state, lp.lower_bounds, lp.upper_bounds, guess
        )

    def _to_state(x, y):
        return SaddleState(primal=x, dual_ineq=y[n_eq:], dual_eq=y[:n_eq])

    def run_epoch(
        start_iter,
        state,
        average_state,
        opt_state,
        total_weight,
        merit_threshold,
        stall_threshold,
        *,
        max_iter,
        diag=None,
        accum=None,
        halpern_z=None,
    ):
        use_inloop_checks = (
            merit_fn is not None and check_every is not None and check_every < max_iter
        )

        # Unpack caller-facing opt_state = (k, eta[, anchor]) and hoist all
        # epoch-constant vectors out of the scan body.
        #
        # For reflected Halpern ("halpern"), the dynamic recurrence runs on
        # `z` (`halpern_z`), which is unprojected after the reflection blend
        #   z_{k+1} = lam * z_0 + (1 - lam) * (2 * T(z_k) - z_k),
        # while the reported / averaged / restarted iterate `state` tracks the
        # latest accepted feasible PDHG operator point `hat_z = T(z_k)` (in
        # `[l, u]`, cones K, and `y_ineq >= 0`) together with its exact `A @ hat_x`.
        if halpern:
            k0, eta0, anchor0 = opt_state
            anchor_x = anchor0.primal
            anchor_y = jnp.concatenate([anchor0.dual_eq, anchor0.dual_ineq])
            Ax_anchor = _lp_spmv(lp, False, anchor_x)
            z_in = state if halpern_z is None else halpern_z
            x0 = z_in.primal
            y0 = jnp.concatenate([z_in.dual_eq, z_in.dual_ineq])
            Ax0 = _lp_spmv(lp, False, x0)
            hx0 = state.primal
            hy0 = jnp.concatenate([state.dual_eq, state.dual_ineq])
            Ax_h0 = _lp_spmv(lp, False, hx0)
        else:
            k0, eta0 = opt_state
            x0 = state.primal
            y0 = jnp.concatenate([state.dual_eq, state.dual_ineq])
            Ax0 = _lp_spmv(lp, False, x0)
            hx0 = hy0 = Ax_h0 = None

        state_dtype = y0.dtype

        y_lb = jnp.concatenate(
            [
                jnp.full(n_eq, -jnp.inf, dtype=state_dtype),
                jnp.zeros(m_rows - n_eq, dtype=state_dtype),
            ]
        )
        if has_dual_damp:
            if dual_damping_eq == dual_damping_ineq:
                dual_damp = jnp.asarray(dual_damping_eq, dtype=state_dtype)
            else:
                dual_damp = jnp.concatenate(
                    [
                        jnp.full(n_eq, dual_damping_eq, dtype=state_dtype),
                        jnp.full(m_rows - n_eq, dual_damping_ineq, dtype=state_dtype),
                    ]
                )

        inv_k = 1.0 / k0
        if diag_on:
            t, s = diag
            t_over_k = t * inv_k
            s_times_k = s * k0
            k_inv_t = k0 / t
            inv_k_inv_s = inv_k / s
            H_x0, H_y0 = accum
        else:
            H_x0 = H_y0 = None

        if average:
            avg_x0 = average_state.primal
            avg_y0 = jnp.concatenate([average_state.dual_eq, average_state.dual_ineq])
            sum_x0 = total_weight * avg_x0
            sum_y0 = total_weight * avg_y0
            if use_inloop_checks:
                # Seed Ax_avg0 once per epoch and maintain Ax_sum linearly so
                # in-epoch merit checks on `avg` skip recomputing A @ avg.primal.
                # Kept outside lax.cond so vmap (solve_many) never broadcasts
                # the closed-over sparse matrix across the batch.
                Ax_avg0 = _lp_spmv(lp, False, avg_x0)
                Ax_sum0 = total_weight * Ax_avg0
            else:
                Ax_avg0 = Ax_sum0 = None
        else:
            avg_x0 = avg_y0 = sum_x0 = sum_y0 = Ax_avg0 = Ax_sum0 = None

        roots0 = (
            jnp.full(lp.cones.exp, jnp.nan, x0.dtype) if exp_on else None
        )

        def step(carry, _):
            (
                i,
                x,
                y,
                eta,
                Ax_old,
                hx,
                hy,
                Ax_h,
                sum_x,
                sum_y,
                Ax_sum,
                tw,
                H_x,
                H_y,
                roots,
            ) = carry
            ip1 = jnp.asarray(i + 1, eta.dtype)

            # One trial per scan step (no inner while_loop).
            gp = lp.c + _lp_spmv(lp, True, y)
            if has_primal_damp:
                gp = gp + primal_damping * x

            tau = eta * t_over_k if diag_on else eta * inv_k
            sigma = eta * s_times_k if diag_on else eta * k0

            if exp_on:
                x_new, roots = projection_primal(x - tau * gp, roots)
            else:
                x_new = projection_primal(x - tau * gp)

            Ax_new = _lp_spmv(lp, False, x_new)
            if theta == 0.0:
                Ax_bar = Ax_new
                A_dx = Ax_new - Ax_old if adaptive_step else None
            else:
                A_dx = Ax_new - Ax_old
                Ax_bar = Ax_old + (1.0 + theta) * A_dx

            gd = lp.b - Ax_bar
            if has_dual_damp:
                gd = gd + dual_damp * y
            y_new = jnp.maximum(y - sigma * gd, y_lb)

            if adaptive_step or diag_on:
                dx = x_new - x
                dy = y_new - y
                dx2 = dx * dx
                dy2 = dy * dy

            if adaptive_step:
                interaction = jnp.abs(_dot(dy, A_dx))
                if diag_on:
                    move = _dot(dx2, k_inv_t) + _dot(dy2, inv_k_inv_s)
                else:
                    move = k0 * jnp.sum(dx2.astype(_wide(dx2.dtype))) + inv_k * jnp.sum(
                        dy2.astype(_wide(dy2.dtype))
                    )
                eta_bar = jnp.where(
                    interaction > 0.0,
                    (0.5 * eta_limit_coef) * move / interaction,
                    jnp.inf,
                )
                accepted = eta <= eta_bar
            else:
                eta_bar = None
                accepted = jnp.asarray(True)

            eta_cur = eta
            if diag_on:
                # Per-coordinate squared movement of the operator step (before
                # any reflection / Halpern blend), normalised by the accepted eta.
                inv_eta2 = jnp.where(accepted, 1.0 / (eta_cur * eta_cur), 0.0)
                H_x = H_x + inv_eta2 * dx2
                H_y = H_y + inv_eta2 * dy2

            if halpern:
                # Reflected Halpern PDHG (Lu & Yang, rHPDHG / r2HPDHG):
                #   R(z_k)  = 2 T(z_k) - z_k
                #   z_{k+1} = lam * z_0 + (1 - lam) * R(z_k),  lam = 1/(k_local+1).
                # By linearity of A, A @ z_{k+1} needs no extra matvec:
                #   A @ z_{k+1} = lam * (A @ z_0) + (1 - lam) * (2 A @ x_new - A @ z_k).
                # Keep `z_{k+1}` unprojected so R stays non-expansive, and track
                # the feasible PDHG point `T(z_k) = (x_new, y_new)` separately
                # for averaging, merit checks, restarts and reporting.
                k_local = jnp.asarray(i, eta.dtype)
                lam = 1.0 / (k_local + 1.0)
                one_m_lam = 1.0 - lam
                cand_x = lam * anchor_x + one_m_lam * (2.0 * x_new - x)
                cand_y = lam * anchor_y + one_m_lam * (2.0 * y_new - y)
                Ax_cand = lam * Ax_anchor + one_m_lam * (2.0 * Ax_new - Ax_old)
                hx_next = jnp.where(accepted, x_new, hx)
                hy_next = jnp.where(accepted, y_new, hy)
                Ax_h_next = jnp.where(accepted, Ax_new, Ax_h)
            else:
                cand_x, cand_y, Ax_cand = x_new, y_new, Ax_new
                hx_next = hy_next = Ax_h_next = None

            x_next = jnp.where(accepted, cand_x, x)
            y_next = jnp.where(accepted, cand_y, y)
            Ax_next = jnp.where(accepted, Ax_cand, Ax_old)

            if adaptive_step:
                eta_next = jnp.minimum(
                    (1.0 - ip1 ** (-eta_shrink_exp)) * eta_bar,
                    jnp.where(
                        accepted,
                        (1.0 + ip1 ** (-eta_grow_exp)) * eta_cur,
                        eta_cur,
                    ),
                )
                eta_next = jnp.where(jnp.isfinite(eta_bar), eta_next, eta_cur)
                eta_next = jnp.where(jnp.isfinite(eta_next), eta_next, eta_cur)
                eta_next = jnp.maximum(eta_next, 1e-12)
            else:
                eta_next = eta_cur

            if average:
                w = jnp.where(accepted, eta_cur, 0.0)
                tw = tw + w
                ax_src = hx_next if halpern else x_next
                ay_src = hy_next if halpern else y_next
                sum_x = sum_x + w * ax_src
                sum_y = sum_y + w * ay_src
                if use_inloop_checks:
                    Ax_sum = Ax_sum + w * (Ax_h_next if halpern else Ax_next)

            i_next = i + jnp.where(accepted, 1, 0)
            return (
                i_next,
                x_next,
                y_next,
                eta_next,
                Ax_next,
                hx_next,
                hy_next,
                Ax_h_next,
                sum_x,
                sum_y,
                Ax_sum,
                tw,
                H_x,
                H_y,
                roots,
            )

        step_carry = (
            start_iter,
            x0,
            y0,
            eta0,
            Ax0,
            hx0,
            hy0,
            Ax_h0,
            sum_x0,
            sum_y0,
            Ax_sum0,
            total_weight,
            H_x0,
            H_y0,
            roots0,
        )
        _carry_dtypes = jax.tree.map(lambda v: jnp.asarray(v).dtype, step_carry)

        def step_typed(carry, _):
            new_carry = step(carry, _)
            new_carry = jax.tree.map(
                lambda v, dt: v.astype(dt), new_carry, _carry_dtypes
            )
            return new_carry, None

        stalled = jnp.asarray(False)
        if not use_inloop_checks:
            scan_out, _ = jax.lax.scan(
                step_typed,
                step_carry,
                None,
                length=max_iter,
            )
        else:
            n_chunks = max_iter // check_every
            # Skip merit evaluations completely when no threshold can fire
            # (e.g. epoch 1 or dual-infeasible epochs where thresholds are -inf).
            can_trigger = jnp.isfinite(stall_threshold) | jnp.isfinite(merit_threshold)

            def eval_chunk_merit(carry):
                (
                    _,
                    cx,
                    cy,
                    _,
                    cAx,
                    chx,
                    chy,
                    cAx_h,
                    c_sx,
                    c_sy,
                    c_Axs,
                    cw,
                    _,
                    _,
                    _,
                ) = carry
                eval_x, eval_y, eval_Ax = (
                    (chx, chy, cAx_h) if halpern else (cx, cy, cAx)
                )
                m = merit_fn(_to_state(eval_x, eval_y), Ax=eval_Ax)
                if average:
                    has_w = cw > 0.0
                    inv_w = jnp.where(has_w, 1.0 / jnp.where(has_w, cw, 1.0), 0.0)
                    avg_s = _to_state(
                        jnp.where(has_w, c_sx * inv_w, avg_x0),
                        jnp.where(has_w, c_sy * inv_w, avg_y0),
                    )
                    avg_Ax = jnp.where(has_w, c_Axs * inv_w, Ax_avg0)
                    m = jnp.minimum(m, merit_fn(avg_s, Ax=avg_Ax))
                return m

            def chunk_cond(c):
                chunk, _, done, _, _ = c
                return (chunk < n_chunks) & (~done)

            def chunk_body(c):
                chunk, carry, _, _, prev_m = c
                carry, _ = jax.lax.scan(step_typed, carry, None, length=check_every)
                # Use a 0-or-1-iteration while_loop instead of lax.cond: under
                # vmap (solve_many), lax.cond broadcasts closed-over sparse
                # matrices to (B, nnz) and breaks cuSPARSE SpMM, whereas
                # while_loop keeps them unbatched while still skipping merit
                # SpMVs whenever can_trigger is False across the batch.
                _, m = jax.lax.while_loop(
                    lambda s: s[0],
                    lambda s: (jnp.asarray(False), eval_chunk_merit(carry)),
                    (can_trigger, jnp.asarray(jnp.inf, _wide(state_dtype))),
                )
                # Condition (ii) needs a previous chunk in this epoch, so the
                # first chunk (prev_m = inf) can only fire condition (i).
                stalled = (m <= stall_threshold) & jnp.isfinite(prev_m) & (m > prev_m)
                done = (m <= merit_threshold) | stalled
                return chunk + 1, carry, done, stalled, m

            _, scan_out, _, stalled, _ = jax.lax.while_loop(
                chunk_cond,
                chunk_body,
                (
                    jnp.asarray(0),
                    step_carry,
                    jnp.asarray(False),
                    jnp.asarray(False),
                    jnp.asarray(jnp.inf, _wide(state_dtype)),
                ),
            )

        (
            i,
            x_end,
            y_end,
            eta_end,
            Ax_end,
            hx_end,
            hy_end,
            Ax_h_end,
            sum_x,
            sum_y,
            _,
            total_weight,
            H_x,
            H_y,
            _,
        ) = scan_out

        if halpern:
            state_out = _to_state(hx_end, hy_end)
            halpern_z_out = _to_state(x_end, y_end)
            Ax_out = Ax_h_end
        else:
            state_out = _to_state(x_end, y_end)
            halpern_z_out = None
            Ax_out = Ax_end
        if average:
            has_w = total_weight > 0.0
            inv_w = jnp.where(has_w, 1.0 / jnp.where(has_w, total_weight, 1.0), 0.0)
            average_out = _to_state(
                jnp.where(has_w, sum_x * inv_w, avg_x0),
                jnp.where(has_w, sum_y * inv_w, avg_y0),
            )
        else:
            average_out = average_state

        opt_out = (k0, eta_end, anchor0) if halpern else (k0, eta_end)
        out = (i, state_out, average_out, opt_out, total_weight, stalled)
        if diag_on:
            out = out + ((H_x, H_y),)
        if halpern:
            out = out + (halpern_z_out,)
        if return_Ax:
            out = out + (Ax_out,)
        return out

    return run_epoch


# Epoch budget for a chunk that should run until convergence: large enough never
# to bind, small enough that `count + n` cannot overflow an int32 counter.
_UNBOUNDED_EPOCHS = 2**30


def _vector_norm(v, norm):
    """‖v‖∞ (``norm="inf"``) or ‖v‖₂ (``"l2"``); 0 for an empty vector.
    Computed and returned in at least float32 (see ``_wide``)."""
    v = jnp.asarray(v)
    v = v.astype(_wide(v.dtype))
    if norm == "l2":
        return jnp.linalg.norm(v)
    return jnp.max(jnp.abs(v), initial=0.0)


@functools.partial(jax.jit, static_argnames=("scale", "scaled_objective"))
def _unscale_output(
    output, col_scale, row_scale_ineq, row_scale_eq, c_max, *, scale, scaled_objective
):
    """Map the scaled-space solution back to true units (primal *= col_scale,
    duals *= row_scale, then duals *= c_max), as ONE compile instead of an
    eager per-op kernel each."""
    if scale:
        output = SaddleState(
            primal=output.primal * col_scale,
            dual_ineq=output.dual_ineq * row_scale_ineq,
            dual_eq=output.dual_eq * row_scale_eq,
        )
    if scaled_objective:
        output = SaddleState(
            primal=output.primal,
            dual_ineq=output.dual_ineq * c_max,
            dual_eq=output.dual_eq * c_max,
        )
    return output


# The `evaluate_lp_certificate` key each `gap_test` compares against
# `dual_gap_tolerance`: "abs" is the no-cancellation sum of |gap component|s,
# "pdlp" the signed |primal_obj − dual_obj| (PDLP / cuPDLP).
_GAP_TEST_KEYS = {"abs": "relative_gap_abs", "pdlp": "relative_gap"}


def _check_settings(
    dual_residual,
    termination_norm,
    restart_norm,
    update_mode,
    k_scale,
    adaptive_eta,
    step_size,
    gap_test="pdlp",
):
    """Validate the settings ``solve()`` and ``make_solver`` share. Returns
    ``(k_lo, k_hi, adaptive_step, step_size, halpern)``, with ``step_size``
    either a float or ``"auto"`` (resolved after scaling)."""
    if dual_residual not in ("pdlp", "projected"):
        raise ValueError(
            f"dual_residual must be 'pdlp' or 'projected', got {dual_residual!r}"
        )
    if gap_test not in _GAP_TEST_KEYS:
        raise ValueError(f"gap_test must be 'abs' or 'pdlp', got {gap_test!r}")
    if termination_norm not in ("inf", "l2"):
        raise ValueError(
            f"termination_norm must be 'inf' or 'l2', got {termination_norm!r}"
        )
    if restart_norm not in ("inf", "l2"):
        raise ValueError(f"restart_norm must be 'inf' or 'l2', got {restart_norm!r}")

    valid_update_modes = ["pdhg", "alternating", "halpern"]
    if update_mode not in valid_update_modes:
        raise ValueError(f"update_mode must be one of {valid_update_modes}")

    # ``k_scale`` sets the clamp band ``[1/k_scale, k_scale]`` for the primal
    # weight k; ``None`` leaves k unclamped.
    if k_scale is not None:
        k_lo, k_hi = 1.0 / k_scale, k_scale
    else:
        k_lo, k_hi = 0.0, np.inf
    # adaptive_eta switches the line search; step_size is the starting eta
    # either way ("auto": from the scaled LP's augmented spectral norm,
    # resolved after scaling).
    if adaptive_eta is not None and not isinstance(adaptive_eta, (bool, np.bool_)):
        raise ValueError(
            f"adaptive_eta must be True, False or None, got {adaptive_eta!r}; "
            "pass the starting step as step_size=..."
        )
    if isinstance(step_size, str):
        if step_size != "auto":
            raise ValueError(
                f"step_size must be a float > 0 or 'auto', got {step_size!r}"
            )
    elif not step_size > 0.0:
        raise ValueError(f"step_size must be a float > 0 or 'auto', got {step_size!r}")
    return k_lo, k_hi, bool(adaptive_eta), step_size, update_mode == "halpern"


def _relative_gap(duality_gap, objective_value):
    # PDLP/cuPDLP relative duality gap: |primal_obj − dual_obj| normalised by
    # (1 + |primal_obj| + |dual_obj|). The numerator IS `duality_gap` (built
    # as the unit-consistent complementarity decomposition in
    # compute_epoch_metrics — equal to primal_obj − dual_obj at a dual-feasible
    # point), and the dual objective is recovered exactly and unit-consistently
    # as `dual_obj = primal_obj − duality_gap` rather than recomputing bᵀy +
    # Σbox_infimum (which would risk the scaled/true unit mismatch the
    # decomposition exists to avoid). Adding |dual_obj| to the denominator
    # matches PDLP's convention so RDG magnitudes are directly comparable to
    # PDLP/HiGHS-PDLP certificates; it only enlarges the denominator, so it
    # slightly loosens the effective `dual_gap_tolerance` versus the old
    # (1+|obj|)-only normalisation.
    # If duality_gap is ever non-finite (nan/inf inputs), report +inf rather
    # than the raw inf/inf = nan ratio, so the log and any |gap|-based
    # comparison read sensibly. Convergence still gates on the separate
    # `dual_gap_is_finite` flag regardless.
    dual_bound = objective_value - duality_gap
    return jnp.where(
        jnp.isfinite(duality_gap),
        jnp.abs(duality_gap)
        / (1.0 + jnp.abs(objective_value) + jnp.abs(dual_bound)),
        jnp.inf,
    )

def _relative_gap_abs(
    objective_value, duality_gap, gap_bound_comp, gap_ineq_comp, gap_eq_comp
):
    # No-cancellation companion to `relative_gap`: sum of |component|s instead
    # of the signed sum, so a gap that reads small only through cancellation
    # between e.g. gap_bound_comp and gap_eq_comp (qap10) doesn't pass. Shared
    # by `converged()` (the actual gate) and `print_epoch_metrics` (so the
    # printed diagnostics can't show a converged-looking RDG while this hidden
    # condition is still what's blocking termination).
    dual_bound = objective_value - duality_gap
    gap_denom = 1.0 + jnp.abs(objective_value) + jnp.abs(dual_bound)
    return (
        jnp.abs(gap_bound_comp) + jnp.abs(gap_ineq_comp) + jnp.abs(gap_eq_comp)
    ) / gap_denom


def _print_epoch_metrics(
    termination_b_norm,
    termination_c_norm,
    gap_test,
    reference_objective,
    epoch,
    objective_value,
    termination_pfr,
    termination_dfr,
    duality_gap,
    gap_bound_comp,
    gap_ineq_comp,
    gap_eq_comp,
    epoch_time=None,
    k_val=None,
    eta_val=None,
):
    time_str = f"|Time {epoch_time:.2f}s|" if epoch_time is not None else ""
    ke_str = ""
    if k_val is not None:
        ke_str += f"|k {k_val:.2e}|"
    if eta_val is not None:
        ke_str += f"|eta {eta_val:.2e}|"
    # PFR/DFR are printed RELATIVE — normalised by (1+‖b‖)/(1+‖c‖), the same
    # way `converged()` tests them — so the logged values match the stopping
    # criterion (an absolute DFR of 2e-2 can be a relative 5e-4 that passes).
    # RDG is already relative (÷(1+|obj|)).
    relative_pfr = termination_pfr / (1.0 + float(termination_b_norm))
    relative_dfr = termination_dfr / (1.0 + float(termination_c_norm))
    # RDGABS: the no-cancellation companion to RDG (see relative_gap_abs),
    # printed only with gap_test="abs", where `converged()` requires
    # RDGABS <= dual_gap_tolerance; without it a run can show PFR/DFR/RDG
    # all comfortably inside tolerance yet never certify because the gap
    # components are cancelling rather than genuinely small.
    rdg = float(_relative_gap(duality_gap, objective_value))
    rdg_abs_str = ""
    if gap_test == "abs":
        rdg_abs = float(
            _relative_gap_abs(
                objective_value,
                duality_gap,
                gap_bound_comp,
                gap_ineq_comp,
                gap_eq_comp,
            )
        )
        rdg_abs_str = f"|RDGABS {rdg_abs:.2e}|"
    # OBJERR: true relative objective error vs a supplied reference optimum.
    # The duality gap (RDG) is a complementarity sum gated by the dual, so it
    # lags the primal; OBJERR isolates genuine primal suboptimality, and the
    # OBJERR≪RDG gap is the dual-lag artifact. Diagnostic only.
    objerr_str = ""
    if reference_objective is not None:
        obj_err = abs(objective_value - reference_objective) / (
            1.0 + abs(reference_objective)
        )
        objerr_str = f"|OBJERR {obj_err:.2e}|"
    print(
        f"|Epoch {epoch}|"
        f"|Obj{objective_value:.2e}|"
        f"|PFR {relative_pfr:.2e}|"
        f"|DFR {relative_dfr:.2e}|"
        f"|RDG {rdg:.2e}|"
        f"{rdg_abs_str}"
        f"{objerr_str}"
        f"{ke_str}"
        f"{time_str}"
    )
    print("----------------------------------------------")


def _device_solver(
    lp,
    *,
    c_true,
    c_max,
    col_scale,
    jnp_row_scale_ineq,
    jnp_row_scale_eq,
    initial_solution,
    initial_opt_state,
    k_init,
    k_lo,
    k_hi,
    eta_init,
    halpern,
    vertex_bias,
    primal_damping,
    dual_damping_ineq,
    dual_damping_eq,
    primal_feasibility_tolerance,
    dual_feasibility_tolerance,
    dual_gap_tolerance,
    gap_test,
    dual_residual,
    termination_norm,
    restart_norm,
    verbose,
    log_every,
    average,
    report_best,
    update_mode,
    k_theta,
    k_update_per_epoch,
    iterations_per_epoch,
    restarts,
    epochs_per_restart,
    restart_multiplier,
    artificial_restart_fraction,
    restart_decay,
    necessary_decay,
    primal_stop,
    primal_stop_window,
    primal_stop_obj_tol,
    halpern_reanchor_per_epoch,
    iterations_per_epoch_decay,
    iterations_per_epoch_min,
    restart_check_every,
    reference_objective,
    polish_trigger=None,
    diag_adapt=False,
    diag_theta=0.5,
    diag_clamp=10.0,
    adaptive_step=True,
    bound_stop=False,
):
    """The device side of ``solve()``: everything that runs inside its jitted
    epoch loop, built for one scaled problem.

    ``lp`` is the scaled ``JaddleLP``; ``c_true`` the (scaled) cost the metrics
    report when ``vertex_bias`` perturbs ``lp.c``; ``c_max``, ``col_scale`` and
    the row scales map residuals back to true units; ``initial_solution`` is
    in scaled space. ``polish_trigger`` is ``solve_with_polishing``'s
    ``(not_before_epoch, factor)`` stop (see ``solve()``'s ``_polish_trigger``),
    or ``None``. The remaining arguments are ``solve()``'s settings.

    Returns ``(build_chunk, carry, print_epoch_metrics, adaptive_theta,``
    ``chunk_target_seconds)``: ``build_chunk(ipe)`` gives the jitted
    ``run_chunk(carry, n_epochs)`` for an epoch length, ``carry`` is the
    initial loop state, and the rest serve ``solve()``'s host loop.
    """
    dual_feasibility_threshold = (
        float(dual_feasibility_tolerance)
        if dual_feasibility_tolerance is not None
        else 0.0
    )

    # When vertex_bias is off, the working cost IS the true cost — use lp.objective
    # exactly as before so the zero-bias compiled graph is byte-identical to the
    # pre-vertex_bias version (no extra captured constant). Only when biased do we
    # substitute c_true so the reported objective reflects the real problem.
    _report_c = c_true if vertex_bias else None

    def _metrics_core(average_state, Ax=None, include_bound=False):
        # Report the TRUE objective the user cares about; the dynamics /
        # dual-feasibility / gap below run on the (possibly vertex-biased) working
        # cost lp.c, since that is the problem actually being solved.
        if _report_c is None:
            objective_value = lp.objective(average_state.primal) * c_max
        else:
            objective_value = (_report_c @ average_state.primal) * c_max

        dual_avg = jnp.concatenate([average_state.dual_eq, average_state.dual_ineq])
        Ax_avg = _lp_spmv(lp, False, average_state.primal) if Ax is None else Ax
        grad_primal = lp.c + _lp_spmv(lp, True, dual_avg)
        Ax_minus_b = Ax_avg - lp.b
        grad_dual_eq = Ax_minus_b[: lp.n_eq]
        grad_dual_ineq = Ax_minus_b[lp.n_eq :]

        # Unscale constraint violations to original space
        grad_dual_ineq_unscaled = grad_dual_ineq / jnp_row_scale_ineq
        grad_dual_eq_unscaled = grad_dual_eq / jnp_row_scale_eq

        # Reduced cost in TRUE units for dual feasibility (consistent with
        # row-scale-unscaled PFR).
        reduced_cost_true = grad_primal * c_max / col_scale

        # initial=0.0 gives the reduction an identity so problems with no
        # inequality (or no equality) constraints — i.e. a zero-size
        # violations array — report 0 violation instead of raising.
        ineq_violations = jnp.maximum(grad_dual_ineq_unscaled, 0.0)
        eq_violations = jnp.abs(grad_dual_eq_unscaled)

        # Slots 1 and 2 were historical diagnostics (primal_grad_norm,
        # complementarity_slack) never read by solve(); keep scalar zeros to
        # preserve the metrics tuple layout without paying for project_primal.
        _unused = jnp.zeros((), objective_value.dtype)

        # Primal residual in a given norm. `constraint_bound` (restart_norm)
        # feeds only the restart merit; `termination_pfr` (termination_norm)
        # feeds the stopping test and printed PFR. When both norms match, XLA
        # CSEs the duplicate reduction.
        def primal_residual(norm):
            if norm == "l2":
                return jnp.sqrt(jnp.sum(ineq_violations**2) + jnp.sum(eq_violations**2))
            return jnp.maximum(
                jnp.max(ineq_violations, initial=0.0),
                jnp.max(eq_violations, initial=0.0),
            )

        constraint_bound = primal_residual(restart_norm)
        termination_pfr = primal_residual(termination_norm)

        # Optional Lagrangian lower bound reused directly from `grad_primal`
        # (no extra Aᵀy SpMV). Valid whenever dual_ineq >= 0 (always true after
        # any accepted PDHG step; falls back to -inf otherwise).
        if include_bound:
            if bound_stop:
                term = jnp.where(
                    grad_primal > 0,
                    grad_primal * lp.lower_bounds,
                    jnp.where(grad_primal < 0, grad_primal * lp.upper_bounds, 0.0),
                )
                lag_bound = jnp.where(
                    jnp.all(average_state.dual_ineq >= 0.0),
                    (jnp.sum(term) - lp.b @ dual_avg) * c_max,
                    jnp.asarray(-jnp.inf, _wide(lp.c.dtype)),
                )
            else:
                lag_bound = jnp.asarray(-jnp.inf, _wide(lp.c.dtype))

        # Scaled-space reduced cost / bounds — used ONLY by the duality-gap
        # decomposition below, which is built in scaled space and rescaled by
        # c_max (changing these to true units would mismatch the still-scaled
        # `average_state.primal` it multiplies; the gap is intentionally left
        # untouched here). Dual FEASIBILITY uses the true-space versions instead.
        reduced_cost = grad_primal
        lower_bounds = lp.lower_bounds
        upper_bounds = lp.upper_bounds

        def with_cone_violation(violation):
            # A cone block's reduced cost must lie in the dual cone K*; its
            # violation is the distance to it, |r - Π_{K*}(r)|. Cone variables
            # are unbounded, so their bound term in the gap is already 0. The
            # column scale is uniform on a block, so true units keep the cone.
            if not lp.cones:
                return violation
            n_lin = violation.shape[0] - lp.cones.size
            return violation.at[n_lin:].set(
                jnp.abs(lp.cones.dual_residual(reduced_cost_true[n_lin:]))
            )

        finite_lower = jnp.isfinite(lower_bounds)
        finite_upper = jnp.isfinite(upper_bounds)

        has_both_bounds = finite_lower & finite_upper
        has_only_lower = finite_lower & (~finite_upper)
        has_only_upper = (~finite_lower) & finite_upper

        lower_term = reduced_cost * lower_bounds
        upper_term = reduced_cost * upper_bounds

        if dual_residual == "pdlp":
            x_s = average_state.primal
            pos, neg = reduced_cost > 0.0, reduced_cost < 0.0
            lb_ok = finite_lower & (jnp.abs(x_s - lower_bounds) <= jnp.abs(x_s))
            ub_ok = finite_upper & (jnp.abs(x_s - upper_bounds) <= jnp.abs(x_s))
            absorb_lower = pos & lb_ok
            absorb_upper = neg & ub_ok
            box_infimum = jnp.where(
                absorb_lower, lower_term, jnp.where(absorb_upper, upper_term, 0.0)
            )
            dual_feasibility_violation = with_cone_violation(
                jnp.where(absorb_lower | absorb_upper, 0.0, jnp.abs(reduced_cost_true))
            )
            dual_feasibility_residual = _vector_norm(
                dual_feasibility_violation, restart_norm
            )
            gap_bound_comp = (
                reduced_cost @ average_state.primal - jnp.sum(box_infimum)
            ) * c_max
            gap_ineq_comp = -(average_state.dual_ineq @ grad_dual_ineq) * c_max
            gap_eq_comp = -(average_state.dual_eq @ grad_dual_eq) * c_max
            duality_gap = gap_bound_comp + gap_ineq_comp + gap_eq_comp
            base = (
                objective_value,
                _unused,
                _unused,
                constraint_bound,
                dual_feasibility_residual,
                duality_gap,
                jnp.isfinite(duality_gap),
                gap_bound_comp,
                gap_ineq_comp,
                gap_eq_comp,
                termination_pfr,
                _vector_norm(dual_feasibility_violation, termination_norm),
            )
            return (*base, lag_bound) if include_bound else base

        primal_true = average_state.primal * col_scale
        lower_bounds_true = lp.lower_bounds * col_scale
        upper_bounds_true = lp.upper_bounds * col_scale

        box_infimum = jnp.where(
            has_both_bounds,
            jnp.minimum(lower_term, upper_term),
            jnp.where(
                has_only_lower,
                lower_term,
                jnp.where(has_only_upper, upper_term, 0.0),
            ),
        )

        proj_box = projection_box(
            primal_true - reduced_cost_true, lower_bounds_true, upper_bounds_true
        )
        dual_feasibility_violation = jnp.where(
            has_both_bounds,
            jnp.abs(primal_true - proj_box),
            jnp.where(
                has_only_lower,
                jnp.maximum(-reduced_cost_true, 0.0),
                jnp.where(
                    has_only_upper,
                    jnp.maximum(reduced_cost_true, 0.0),
                    jnp.abs(reduced_cost_true),  # has_no_bounds (free variable)
                ),
            ),
        )
        dual_feasibility_violation = with_cone_violation(dual_feasibility_violation)
        dual_feasibility_residual = _vector_norm(
            dual_feasibility_violation, restart_norm
        )

        gap_bound_comp = (
            reduced_cost @ average_state.primal - jnp.sum(box_infimum)
        ) * c_max
        gap_ineq_comp = -(average_state.dual_ineq @ grad_dual_ineq) * c_max
        gap_eq_comp = -(average_state.dual_eq @ grad_dual_eq) * c_max

        duality_gap = gap_bound_comp + gap_ineq_comp + gap_eq_comp

        base = (
            objective_value,
            _unused,
            _unused,
            constraint_bound,
            dual_feasibility_residual,
            duality_gap,
            jnp.isfinite(duality_gap),
            gap_bound_comp,
            gap_ineq_comp,
            gap_eq_comp,
            termination_pfr,
            _vector_norm(dual_feasibility_violation, termination_norm),
        )
        return (*base, lag_bound) if include_bound else base

    relative_gap = _relative_gap
    relative_gap_abs = _relative_gap_abs

    def gap_measure(
        objective_value, duality_gap, gap_bound_comp, gap_ineq_comp, gap_eq_comp
    ):
        # The relative gap `dual_gap_tolerance` is tested against: the
        # no-cancellation `relative_gap_abs` ("abs") or PDLP's signed
        # `relative_gap` ("pdlp").
        if gap_test == "pdlp":
            return relative_gap(duality_gap, objective_value)
        return relative_gap_abs(
            objective_value, duality_gap, gap_bound_comp, gap_ineq_comp, gap_eq_comp
        )

    def converged(
        constraint_bound,
        dual_feasibility_residual,
        duality_gap,
        dual_gap_is_finite,
        objective_value,
        gap_bound_comp,
        gap_ineq_comp,
        gap_eq_comp,
    ):
        # Standard LP optimality certificate — all three conditions must hold:
        #   * primal feasibility: constraint_bound within tolerance
        #   * dual feasibility: reduced-cost residual within tolerance
        #   * a finite, small duality gap
        # All three are tested RELATIVELY: the gap by the PDLP normalisation
        # (1+|primal_obj|+|dual_obj|) via `relative_gap`, and primal/dual
        # feasibility by (1+‖b‖)/(1+‖c‖) — PDLP/HiGHS's relative-residual stopping
        # convention, and the same normalisation the restart `kkt_merit` uses. The
        # absolute residuals are misleadingly large on problems with big ‖b‖/‖c‖
        # (boeing: ‖b‖≈2952, ‖c‖≈43), so an absolute test never certified points
        # that were PDLP-optimal (e.g. PFR_abs 2.5e-3 but PFR_rel 8.6e-7; DFR_abs
        # 2.4e-2 but DFR_rel 5.4e-4 — both well inside 1e-3 relative). `b_norm`/
        # `c_norm` are defined below in `solve` and resolved at call time via the
        # closure. The residuals passed in, and the termination_*_norm
        # normalisers, are in `termination_norm`.
        relative_primal_residual = constraint_bound / (1.0 + termination_b_norm)
        relative_dual_residual = dual_feasibility_residual / (1.0 + termination_c_norm)

        # No-cancellation guard (gap_test="abs"), and the ONLY gap test
        # needed; gap_test="pdlp" (the default) tests the signed RDG instead,
        # as PDLP does. The qap10 case below predates the DFR c_max units fix and
        # qap10 is not in the MIPLIB benchmark set. `duality_gap` is
        # the SIGNED sum of three complementarity terms (bound, inequality,
        # equality coupling): duality_gap = gap_bound_comp + gap_ineq_comp +
        # gap_eq_comp exactly. At a true KKT point each term is ~0, so the sum is
        # ~0 honestly. But on degenerate problems with large dual multipliers the
        # equality-coupling term `y_eqᵀ(b−A_eq x)` can be large and negative —
        # (large y)·(small residual) — and CANCEL a large positive
        # bound-complementarity term, making the signed sum tiny while the point
        # is nowhere near complementary. qap10 (QAP assignment relaxation)
        # certified ~1.4–2.4% suboptimal this way: gap_bound≈+5.2, gap_eq≈−5.2,
        # sum≈0.04 → RDG 6.5e-5, yet the recovered dual_obj sat BELOW the true
        # optimum (weak-duality violation). Testing the sum of |component|s (not
        # their signed sum) closes this: cancellation can shrink the signed sum
        # but not the absolute sum. By the triangle inequality
        # |duality_gap| <= |gap_bound_comp|+|gap_ineq_comp|+|gap_eq_comp| always
        # (same denominator on both), so `relative_gap(duality_gap, ...)` (the
        # plain, cancellation-prone RDG) is NEVER larger than `gap_abs` — testing
        # gap_abs alone subsumes it; a separate RDG <= tol test can never reject
        # a point gap_abs already accepted.
        gap = gap_measure(
            objective_value, duality_gap, gap_bound_comp, gap_ineq_comp, gap_eq_comp
        )
        return (
            (relative_primal_residual <= primal_feasibility_tolerance)
            & (relative_dual_residual <= dual_feasibility_threshold)
            & dual_gap_is_finite
            & (gap <= dual_gap_tolerance)
        )

    def polish_ready(
        constraint_bound,
        dual_feasibility_residual,
        duality_gap,
        dual_gap_is_finite,
        objective_value,
        gap_bound_comp,
        gap_ineq_comp,
        gap_eq_comp,
    ):
        # solve_with_polishing's trigger: the certificate's gap test passes
        # (polishing does not improve the gap, so it cannot certify before
        # this) and, given a factor, both relative residuals are within that
        # factor of their tolerances (polishing cannot rescue a point far from
        # feasible).
        gap = gap_measure(
            objective_value, duality_gap, gap_bound_comp, gap_ineq_comp, gap_eq_comp
        )
        ready = dual_gap_is_finite & (gap <= dual_gap_tolerance)
        factor = polish_trigger[1]
        if factor is not None:
            relative_primal_residual = constraint_bound / (1.0 + termination_b_norm)
            relative_dual_residual = dual_feasibility_residual / (
                1.0 + termination_c_norm
            )
            ready = (
                ready
                & (relative_primal_residual <= factor * primal_feasibility_tolerance)
                & (relative_dual_residual <= factor * dual_feasibility_threshold)
            )
        return ready

    def converged_primal(constraint_bound, obj_window):
        # Dual-free, opt-in stopping rule for "I just want the primal solved".
        # Optimality is certified heuristically (no dual): primal feasibility
        # (`constraint_bound`, already the correct per-block ineq/eq measure) AND
        # the objective having stalled — relative change across the last
        # `primal_stop_window` epochs below `primal_stop_obj_tol`. `obj_window`
        # holds the most recent objective values (oldest first). The duality gap
        # and dual residuals are still computed but do NOT gate here.
        #
        # Primal feasibility is tested RELATIVELY — constraint_bound / (1+‖b‖) —
        # to match `converged()` and the printed PFR. The raw absolute
        # `constraint_bound` is misleadingly large on big-‖b‖ problems (e.g. big-M
        # relaxations): an absolute `constraint_bound <= tol` test never fires even
        # when the relative PFR is deep inside tolerance, so primal_stop ran to
        # max_epochs while reporting a feasible-looking PFR.
        relative_primal_residual = constraint_bound / (1.0 + termination_b_norm)
        feasible = relative_primal_residual <= primal_feasibility_tolerance
        oldest = obj_window[0]
        newest = obj_window[-1]
        rel_change = jnp.abs(newest - oldest) / (1.0 + jnp.abs(newest))
        window_full = jnp.all(jnp.isfinite(obj_window))
        stalled = window_full & (rel_change < primal_stop_obj_tol)
        return feasible & stalled

    # PDLP-style primal-weight initialisation. When k-scaling is on and k_init is
    # left as None we derive it from the objective/RHS norms ||c|| / ||b|| (in
    # the scaled space the solver iterates in), which puts the primal/dual step
    # ratio in the right order of magnitude before iteration 1 instead of
    # starting symmetric.
    if k_init is None:
        # Kept on the device (no float()) so this runs under jit / vmap.
        norm_c = _vector_norm(lp.c, "l2") + 1e-30
        norm_b = _vector_norm(lp.b, "l2") + 1e-30
        k_init = jnp.clip(norm_c / norm_b, k_lo, k_hi)

    if initial_opt_state is not None:
        # The state may come from a solve in the other update mode (as when
        # a MIP's node LPs use halpern and its root LP does not), or from an
        # LP with other rows (a MIP's cut rounds). Halpern then anchors at
        # the warm start; the other modes drop the anchor.
        opt_state = tuple(initial_opt_state)[:2]
        if halpern:
            anchor = initial_solution
            if len(initial_opt_state) > 2:
                same_shape = jax.tree.map(
                    lambda a, b: jnp.shape(a) == jnp.shape(b),
                    tuple(initial_opt_state[2]),
                    tuple(initial_solution),
                )
                if all(jax.tree.leaves(same_shape)):
                    anchor = initial_opt_state[2]
            opt_state = opt_state + (anchor,)
    else:
        # Step-size state (k, eta); halpern also carries the anchor z_0
        # (cycle-start iterate), seeded from the initial solution and reset at
        # each restart.
        # k and eta are scalars: keep them at least float32 (see _wide).
        _pik_dtype = _wide(initial_solution.primal.dtype)
        opt_state = (
            jnp.asarray(k_init, _pik_dtype),
            jnp.asarray(eta_init, _pik_dtype),
        )
        if halpern:
            opt_state = opt_state + (initial_solution,)

    # k_theta="adaptive": live smoothing coefficient, judged at each restart
    # (see the restart logic in `epoch` below).
    if isinstance(k_theta, str):
        if k_theta != "adaptive":
            raise ValueError(f"k_theta must be a float or 'adaptive', got {k_theta!r}")
        adaptive_theta, theta_init = True, 0.5
    else:
        adaptive_theta, theta_init = False, float(k_theta)
    k_per_epoch = bool(k_update_per_epoch)

    # Normalisation constants for the restart merit (PDLP-style). Each KKT
    # residual is divided by 1 + its natural scale so the three terms are
    # comparable across very differently-scaled problems and the merit reflects
    # *relative* progress, not absolute units. These MUST be in TRUE (original)
    # units, because the residuals they normalise are reported in true units
    # (constraint_bound is row-scale-unscaled; the reduced cost is /col_scale):
    # b_true = b_scaled / row_scale, c_true = c_scaled · c_max / col_scale. Using the
    # scaled-space norms here was a unit mismatch — on boeing it made the relative
    # convergence test and the gap sign-guard band wrong (true ‖c‖≈43 vs scaled
    # ‖c‖≈0.8), so the gap read +∞ at a point whose true relative gap was ~2e-3.
    _row_scale_all = jnp.concatenate([jnp_row_scale_eq, jnp_row_scale_ineq])
    # b_norm / c_norm normalise the restart merit (restart_norm); the
    # termination_* pair normalises the stopping test / printed PFR, DFR.
    _b_true = lp.b / _row_scale_all
    _c_true = lp.c * c_max / col_scale
    b_norm = _vector_norm(_b_true, restart_norm)
    c_norm = _vector_norm(_c_true, restart_norm)
    termination_b_norm = _vector_norm(_b_true, termination_norm)
    termination_c_norm = _vector_norm(_c_true, termination_norm)

    def kkt_merit(
        constraint_bound,
        dual_feasibility_residual,
        duality_gap,
        dual_gap_is_finite,
        objective_value,
    ):
        # Single scalar quality measure driving the restart trigger, normalised
        # like PDLP's relative KKT residual: primal feasibility by (1 + ‖b‖),
        # dual feasibility by (1 + ‖c‖), and the duality gap by (1 + |obj|). The
        # gap is only counted when finite (dual feasible); otherwise it is inf so
        # the feasibility terms dominate. Normalising makes the restart trigger
        # see *rotational stalling* (relative gap not shrinking) rather than raw
        # residual magnitude, which is the regime where epoch-level restarts pay
        # off most.
        gap_term = jnp.where(
            dual_gap_is_finite,
            relative_gap(duality_gap, objective_value),
            jnp.inf,
        )
        primal_term = constraint_bound / (1.0 + b_norm)
        dual_term = dual_feasibility_residual / (1.0 + c_norm)
        return jnp.maximum(jnp.maximum(primal_term, dual_term), gap_term)

    print_epoch_metrics = functools.partial(
        _print_epoch_metrics,
        termination_b_norm,
        termination_c_norm,
        gap_test,
        reference_objective,
    )

    def _inloop_merit(s, Ax=None):
        # Same restart merit `solve` computes at the epoch boundary, traced into
        # the epoch for the in-epoch sufficient-progress check. Reuses the
        # carried `Ax` when available and skips the Lagrangian bound.
        obj, _pgn, _cs, cb, dfr, dg, dgf, *_rest = _metrics_core(
            s, Ax=Ax, include_bound=False
        )
        return kkt_merit(cb, dfr, dg, dgf, obj)

    # PDLP-style primal-weight rebalance from the primal-vs-dual *movement*
    # between two iterates (distance, not per-step gradient norms). Shared by the
    # restart rebalance and the per-epoch rebalance: log-space geometric-mean
    # blend of the movement-ratio target with the current weight (k_theta), then
    # clamp to [k_lo, k_hi]. Squared norms avoid two sqrts; the ratio is preserved.
    def _rebalance_k(new_state, ref_state, k_prev, theta, diag=None):
        dp = new_state.primal - ref_state.primal
        dd = jnp.concatenate(
            [
                new_state.dual_eq - ref_state.dual_eq,
                new_state.dual_ineq - ref_state.dual_ineq,
            ]
        )
        if diag is None:
            move_p2 = _dot(dp, dp)
            move_d2 = _dot(dd, dd)
        else:
            # diag_adapt: measure the movement in the metric the cycle ran
            # under (‖·‖_{t⁻¹}, ‖·‖_{s⁻¹}), matching the line search's `move`.
            t, s = diag
            move_p2 = _dot(dp, dp / t)
            move_d2 = _dot(dd, dd / s)
        # PDLP primal-weight update: omega = ||dy|| / ||dx|| under tau = eta/k,
        # sigma = eta*k, balancing k||dx||^2 against ||dy||^2 / k. If either
        # side did not move, the ratio carries no information (0/0 = NaN, or
        # 0 / inf): keep k. (A `+ 1e-60` guard only works in float64; it is 0
        # in float32 and float16.)
        moved = (move_p2 > 0) & (move_d2 > 0) & jnp.isfinite(move_p2 + move_d2)
        k_target = jnp.where(
            moved, jnp.sqrt(move_d2 / jnp.where(moved, move_p2, 1.0)), k_prev
        )
        log_k = theta * jnp.log(k_target) + (1.0 - theta) * jnp.log(k_prev)
        return jnp.clip(jnp.exp(log_k), k_lo, k_hi)

    # --- Device-resident epoch loop -------------------------------------------
    # Epochs run in chunks: one jitted lax.while_loop (`run_chunk`) executes many
    # epochs back to back on the device -- the iterations, the end-of-epoch
    # metrics, the termination test, and the restart / primal-weight logic -- so
    # the host never waits on the device between epochs. Python regains control
    # only between chunks, to enforce max_epochs / max_seconds, print the
    # buffered epoch log and restart messages, and catch Ctrl-C. Chunks are sized
    # to take about `_CHUNK_TARGET_SECONDS`, so those checks stay responsive.
    #
    # All loop state lives in the `carry` dict below. A chunk also ends early
    # when a restart decays `iterations_per_epoch` (the epoch length is a static
    # scan length, so the next chunk is compiled for the new length) or when the
    # verbose log buffers fill.
    _CHUNK_TARGET_SECONDS = 1.0
    _LOG_CAP = 64  # buffered epoch-log rows per chunk
    _EVT_CAP = 64  # buffered restart events per chunk

    def compute_epoch_metrics(average_state, Ax=None):
        """The epoch metrics, plus the Lagrangian bound when ``bound_stop`` is on."""
        return _metrics_core(average_state, Ax=Ax, include_bound=True)

    _metric_shapes = jax.eval_shape(compute_epoch_metrics, initial_solution)
    _merit_dtype = _metric_shapes[3].dtype

    def _initial_metrics():
        # +inf everywhere (and gap finiteness False) so the convergence tests
        # can't fire before the first epoch has computed real metrics.
        return tuple(
            (
                jnp.zeros(m.shape, m.dtype)
                if m.dtype == jnp.bool_
                else jnp.full(m.shape, jnp.inf, m.dtype)
            )
            for m in _metric_shapes
        )

    def _merit_of(m):
        return kkt_merit(m[3], m[4], m[5], m[6], m[0])

    def _select(pred, a, b):
        return jax.tree.map(lambda x, y: jnp.where(pred, x, y), a, b)

    def _strong(tree):
        # Strip JAX's weak typing (from Python-scalar inputs like jnp.asarray(0))
        # so the carry handed to run_chunk always has exactly the types run_chunk
        # returns; otherwise the second call retraces and recompiles the chunk.
        return jax.tree.map(
            lambda x: jax.lax.convert_element_type(x, jnp.asarray(x).dtype), tree
        )

    def _check_every_for(ipe):
        # "auto": ten in-epoch checks per epoch. None disables the check.
        if restart_check_every == "auto":
            return max(1, ipe // 10)
        return restart_check_every

    def _build_chunk(ipe, single_step=False):
        check_every = _check_every_for(ipe)
        inloop_restart_check = bool(check_every) and restarts
        run_epoch = _make_epoch_fn(
            lp,
            primal_damping,
            dual_damping_ineq,
            dual_damping_eq,
            average,
            update_mode,
            merit_fn=_inloop_merit if inloop_restart_check else None,
            check_every=check_every,
            diag=diag_adapt,
            adaptive_step=adaptive_step,
            return_Ax=True,
        )
        # The floor stops the decay; it never lengthens an epoch already below it.
        ipe_after_restart = max(
            min(iterations_per_epoch_min, ipe), int(ipe * iterations_per_epoch_decay)
        )

        def epoch(c):
            mal = c["merit_at_last_restart"]
            # In-epoch restart thresholds: sufficient progress and necessary
            # decay relative to the merit at the last restart; -inf (never
            # fires) until a finite baseline exists, or when the check is off.
            if inloop_restart_check:
                finite = jnp.isfinite(mal)
                thr_sufficient = jnp.where(finite, restart_decay * mal, -jnp.inf)
                thr_stall = jnp.where(finite, necessary_decay * mal, -jnp.inf)
            else:
                thr_sufficient = thr_stall = jnp.asarray(-jnp.inf, _merit_dtype)

            # The epoch runs on the restart-shifted index, so a restart re-zeros
            # the halpern lambda counter and the eta growth schedule.
            start = c["i"] - c["restart_i_offset"]
            diag, accum = c["diag"], c["accum"]
            epoch_out = run_epoch(
                start,
                c["state"],
                c["avg"],
                c["opt"],
                c["total_weight"],
                thr_sufficient,
                thr_stall,
                max_iter=ipe,
                **(dict(diag=diag, accum=accum) if diag_adapt else {}),
                **(dict(halpern_z=c["halpern_z"]) if halpern else {}),
            )
            *epoch_out, Ax_state = epoch_out
            if halpern:
                *epoch_out, halpern_z = epoch_out
            else:
                halpern_z = None
            if diag_adapt:
                *epoch_out, accum = epoch_out
            shifted_i, state, avg, opt, total_weight, stalled = epoch_out
            i = shifted_i + c["restart_i_offset"]
            # Iterations actually run (an in-epoch restart check may exit early).
            iters_this_epoch = shifted_i - start
            count = c["count"] + 1

            metrics = compute_epoch_metrics(
                avg if average else state,
                Ax=None if average else Ax_state,
            )
            # `used_avg` tracks which point the metrics describe.
            used_avg = jnp.asarray(average)
            # report_best: when averaging is on, the average and the last iterate
            # are different points and either can be the better solution
            # (averaging stabilises rotational problems but lags the last iterate
            # when it is already contracting). Report/converge on whichever has
            # the lower KKT merit, at the cost of a second matvec pair per epoch.
            if report_best and average:
                state_metrics = compute_epoch_metrics(state, Ax=Ax_state)
                iterate_better = _merit_of(state_metrics) < _merit_of(metrics)
                metrics = _select(iterate_better, state_metrics, metrics)
                used_avg = ~iterate_better
            objective_value = metrics[0]

            # Roll the latest objective into the primal_stop window (oldest first).
            obj_window = jnp.concatenate(
                [c["obj_window"][1:], jnp.reshape(objective_value, (1,))]
            )

            log, n_log, evt, n_evt = c["log"], c["n_log"], c["evt"], c["n_evt"]
            if verbose:
                write = (count == 1) | (count % log_every == 0)
                row = jnp.stack(
                    [
                        count,
                        objective_value,
                        metrics[10],
                        metrics[11],
                        metrics[5],
                        metrics[7],
                        metrics[8],
                        metrics[9],
                        opt[0],
                        opt[1],
                    ]
                ).astype(log.dtype)
                log = jnp.where(write, log.at[n_log].set(row), log)
                n_log = n_log + write

            # --- Adaptive restart decision ---
            restarted = jnp.asarray(False)
            theta = c["theta"]
            k_before, has_k_before = c["k_before_last_move"], c["has_k_before"]
            at_restart = c["state_at_last_restart"]
            restart_i_offset = c["restart_i_offset"]
            iterations_since = c["iterations_since_restart"]
            cycle_cap = c["cycle_cap"]
            ipe_next = c["ipe"]
            restarts_done = c["restarts_done"]
            prev_pfr = c["prev_relative_pfr"]
            prev_dfr = c["prev_relative_dfr"]
            prev_epoch_merit = c["prev_epoch_merit"]
            if restarts:
                iterations_since = iterations_since + iters_this_epoch
                # `merit` is the metric of the *reported* point: with report_best
                # it is already the better of {average, iterate}; otherwise it is
                # the average (averaging on) or the last iterate.
                merit = _merit_of(metrics)
                cycle_exhausted = iterations_since >= cycle_cap

                # --- Two-point restart candidate (PDLP-style) ---
                # Restart to whichever of {average, iterate} has the lower merit
                # instead of always discarding a frequently-better average.
                restart_used_avg = used_avg if average else jnp.asarray(False)
                restart_point = (
                    _select(restart_used_avg, avg, state) if average else state
                )
                restart_merit = merit
                near_threshold = merit <= restart_decay * mal
                if average and not report_best:
                    # report_best is off, so the iterate's metrics were not
                    # computed yet. Only pay for them on epochs where a restart
                    # can actually fire (cycle exhausted, or the average already
                    # near the sufficient-progress threshold).
                    need = cycle_exhausted | near_threshold
                    _, state_merit = jax.lax.while_loop(
                        lambda s: s[0],
                        lambda s: (
                            jnp.asarray(False),
                            _merit_of(
                                compute_epoch_metrics(state, Ax=Ax_state)
                            ).astype(merit.dtype),
                        ),
                        (need, jnp.full((), jnp.inf, merit.dtype)),
                    )
                    iterate_better = need & (state_merit < merit)
                    restart_point = _select(iterate_better, state, restart_point)
                    restart_merit = jnp.where(
                        iterate_better, state_merit, restart_merit
                    )
                    restart_used_avg = restart_used_avg & ~iterate_better

                # A non-finite merit carries no progress signal — it just means
                # the iterate is dual-infeasible so the duality gap (hence the KKT
                # merit) is +∞. Without this gate the progress tests below
                # degenerate to `inf <= restart_decay*inf` → True, firing a
                # restart EVERY epoch (neos-3754480-nidda: 10 restarts in 10
                # epochs, all on merit=inf). Only the length-based
                # `cycle_exhausted` path may fire on an inf merit.
                merit_is_finite = jnp.isfinite(restart_merit)

                # While still dual-infeasible, BOTH relative feasibility residuals
                # decreasing epoch-over-epoch means the run is mid-flight on a
                # good trajectory, not stuck — a cycle-cap restart there only
                # destroys momentum (momentum1). Suppress just the exhaustion path.
                relative_pfr = metrics[3] / (1.0 + b_norm)
                relative_dfr = metrics[4] / (1.0 + c_norm)
                still_improving = (
                    (~merit_is_finite)
                    & (relative_pfr < prev_pfr)
                    & (relative_dfr < prev_dfr)
                )
                cycle_exhausted = cycle_exhausted & ~still_improving
                prev_pfr, prev_dfr = relative_pfr, relative_dfr

                # Seed the baseline on the first finite merit so the
                # sufficient-progress test has something real to compare against.
                mal = jnp.where(
                    ~jnp.isfinite(mal) & merit_is_finite, restart_merit, mal
                )

                sufficient_progress = merit_is_finite & (
                    restart_merit <= restart_decay * mal
                )
                # cuPDLP condition (ii) — "necessary decay + stalling": restart
                # once the merit has decayed to <= necessary_decay of its
                # cycle-start value AND has started rising again (the in-epoch
                # check saw it chunk-to-chunk, or vs the previous epoch).
                stalling_restart = (
                    merit_is_finite
                    & (restart_merit <= necessary_decay * mal)
                    & (
                        stalled
                        | (
                            jnp.isfinite(prev_epoch_merit)
                            & (restart_merit > prev_epoch_merit)
                        )
                    )
                )
                # cuPDLP condition (iii) — artificial restart: the cycle has run
                # for more than `artificial_restart_fraction` of all iterations
                # so far. Gated on the merit NOT having reached necessary_decay
                # of its cycle-start value, the one case where (i) and (ii) can
                # never fire: without it a merit that rises after a restart locks
                # the run into one endless cycle (hgms30: no restart for 1250+
                # epochs after epoch 3, k frozen, objective hovering 7% off).
                # Restarting resets `mal` to the current merit, re-arming (i)/(ii).
                # Never on the first epoch (the baseline is only seeded there),
                # and suppressed like the cycle cap while `still_improving`.
                if artificial_restart_fraction:
                    artificial_restart = (
                        jnp.isfinite(c["merit_at_last_restart"])
                        & (iterations_since >= artificial_restart_fraction * (i - 1))
                        & ~(merit_is_finite & (restart_merit <= necessary_decay * mal))
                        & ~still_improving
                    )
                else:
                    artificial_restart = jnp.asarray(False)
                restarted = (
                    sufficient_progress
                    | stalling_restart
                    | cycle_exhausted
                    | artificial_restart
                )

                # PDLP-style primal-weight rebalance from the movement over the
                # just-finished cycle, blended in log space (k_theta), clamped.
                k_prev = opt[0]
                theta_new = theta
                if adaptive_theta:
                    # Trust region on log k: the cycle just finished ran under
                    # the last k move, so judge that move by it.
                    judge = has_k_before & merit_is_finite & jnp.isfinite(mal)
                    improved = restart_merit < mal
                    theta_new = jnp.where(
                        judge,
                        jnp.where(
                            improved,
                            jnp.minimum(1.0, 2.0 * theta),
                            jnp.maximum(0.05, 0.5 * theta),
                        ),
                        theta,
                    )
                    k_prev = jnp.where(judge & ~improved, k_before, k_prev)
                k_new = _rebalance_k(
                    restart_point, at_restart, k_prev, theta_new, diag
                )
                if diag_adapt:
                    # After k, which is judged in the metric the cycle ran under.
                    diag_new = jo.rebalance_diag(
                        restart_point, at_restart, diag, accum, diag_theta, diag_clamp
                    )
                    if lp.cones:
                        # One step per cone block keeps the projection exact.
                        diag_new = (lp.cones.tie(diag_new[0]), diag_new[1])
                if halpern:
                    # Restarted reflected Halpern: carry the learned step size
                    # across restarts (PDLP / r2HPDHG convention) and re-anchor
                    # z_0 to the feasible restart point.
                    opt_restart = (k_new, opt[1], restart_point)
                else:
                    # Carry the learned step size across the restart (PDLP
                    # convention): re-seeding forced the adaptive rule to
                    # re-climb from scratch after every restart.
                    opt_restart = (k_new, opt[1])

                # Warm-start from the restart point; reset averaging, the weight
                # accumulator (else the new cycle's average stays frozen near the
                # restart point) and the iteration offset.
                theta = jnp.where(restarted, theta_new, theta)
                k_before = jnp.where(restarted, k_prev, k_before)
                has_k_before = has_k_before | restarted
                opt = _select(restarted, opt_restart, opt)
                if diag_adapt:
                    diag = _select(restarted, diag_new, diag)
                    accum = _select(
                        restarted, jax.tree.map(jnp.zeros_like, accum), accum
                    )
                state = _select(restarted, restart_point, state)
                if halpern:
                    halpern_z = _select(restarted, restart_point, halpern_z)
                if average:
                    avg = _select(restarted, restart_point, avg)
                at_restart = _select(restarted, restart_point, at_restart)
                total_weight = jnp.where(restarted, 0.0, total_weight)
                restart_i_offset = jnp.where(restarted, i - 1, restart_i_offset)
                mal = jnp.where(restarted, restart_merit, mal)
                # New cycle: no previous-epoch merit yet for condition (ii).
                prev_epoch_merit = jnp.where(restarted, jnp.inf, restart_merit)
                iterations_since = jnp.where(restarted, 0, iterations_since)
                cycle_cap = jnp.where(
                    restarted, cycle_cap * restart_multiplier, cycle_cap
                )
                ipe_next = jnp.where(restarted, ipe_after_restart, ipe_next)
                restarts_done = restarts_done + restarted
                if verbose:
                    reason = jnp.where(
                        sufficient_progress,
                        0,
                        jnp.where(
                            stalling_restart, 1, jnp.where(cycle_exhausted, 2, 3)
                        ),
                    )
                    row = jnp.stack(
                        [
                            count,
                            reason,
                            restart_merit,
                            restart_used_avg,
                            k_new,
                            theta_new,
                            cycle_cap,
                            ipe_next,
                        ]
                        + (
                            [jo.diag_log_spread(diag[0]), jo.diag_log_spread(diag[1])]
                            if diag_adapt
                            else []
                        )
                    ).astype(evt.dtype)
                    evt = jnp.where(restarted, evt.at[n_evt].set(row), evt)
                    n_evt = n_evt + restarted

            # Per-epoch primal-weight rebalance (k_update_per_epoch): only on
            # epochs where no restart fired (a restart already rebalanced k).
            # Leaves averaging, the halpern anchor and eta untouched.
            at_epoch = c["state_at_last_epoch"]
            if k_per_epoch:
                k_epoch = _rebalance_k(state, at_epoch, opt[0], theta, diag)
                opt = (jnp.where(restarted, opt[0], k_epoch),) + tuple(opt[1:])
                at_epoch = state

            # Optional per-epoch Halpern re-anchor: start a fresh Halpern cycle at
            # every epoch boundary (anchor := current iterate, lambda counter
            # reset), unless a real restart already re-anchored this epoch.
            if halpern and halpern_reanchor_per_epoch:
                opt = (opt[0], opt[1], _select(restarted, opt[2], state))
                halpern_z = _select(restarted, halpern_z, state)
                restart_i_offset = jnp.where(restarted, restart_i_offset, i - 1)

            # Termination. Check the certificate first: when both it and the
            # primal-stall heuristic fire on the same epoch, attribute the stop
            # to the certificate — the stronger reason.
            certificate = converged(
                metrics[10],
                metrics[11],
                metrics[5],
                metrics[6],
                metrics[0],
                metrics[7],
                metrics[8],
                metrics[9],
            )
            if primal_stop:
                primal_stall = converged_primal(metrics[10], obj_window)
            else:
                primal_stall = jnp.asarray(False)
            if bound_stop:
                bound_hit = metrics[12] >= c["bound_target"]
            else:
                bound_hit = jnp.asarray(False)
            if polish_trigger is not None:
                polish = (
                    polish_ready(
                        metrics[10],
                        metrics[11],
                        metrics[5],
                        metrics[6],
                        metrics[0],
                        metrics[7],
                        metrics[8],
                        metrics[9],
                    )
                    & (count >= c["polish_after"])
                    & ~certificate
                )
            else:
                polish = jnp.asarray(False)

            new = dict(
                state=state,
                halpern_z=halpern_z,
                avg=avg,
                opt=opt,
                diag=diag,
                accum=accum,
                state_at_last_restart=at_restart,
                state_at_last_epoch=at_epoch,
                metrics=metrics,
                used_avg=used_avg,
                count=count,
                i=i,
                restart_i_offset=restart_i_offset,
                total_weight=total_weight,
                obj_window=obj_window,
                iterations_since_restart=iterations_since,
                cycle_cap=cycle_cap,
                merit_at_last_restart=mal,
                theta=theta,
                k_before_last_move=k_before,
                has_k_before=has_k_before,
                prev_relative_pfr=prev_pfr,
                prev_relative_dfr=prev_dfr,
                prev_epoch_merit=prev_epoch_merit,
                restarts_done=restarts_done,
                ipe=ipe_next,
                polish_after=c["polish_after"],
                bound_target=c["bound_target"],
                done=certificate | primal_stall | polish | bound_hit,
                stop_code=jnp.where(
                    certificate,
                    1,
                    jnp.where(
                        primal_stall,
                        2,
                        jnp.where(polish, 3, jnp.where(bound_hit, 4, 0)),
                    ),
                ),
                log=log,
                n_log=n_log,
                evt=evt,
                n_evt=n_evt,
            )
            # Keep the loop carry type-stable.
            return jax.tree.map(
                lambda n, o: jnp.asarray(n).astype(jnp.asarray(o).dtype), new, c
            )

        if single_step:

            def step_one(c):
                go = (~c["done"]) & (c["ipe"] == ipe)
                nxt = epoch(c)
                return jax.tree.map(
                    lambda n, o: jnp.where(go, n, o), nxt, c
                )

            return step_one

        @jax.jit
        def run_chunk(c, n_epochs):
            end = c["count"] + n_epochs

            def cond(c):
                go = (~c["done"]) & (c["count"] < end) & (c["ipe"] == ipe)
                if verbose:
                    go = go & (c["n_log"] < _LOG_CAP) & (c["n_evt"] < _EVT_CAP)
                return go

            return jax.lax.while_loop(cond, epoch, c)

        return run_chunk

    carry = dict(
        state=initial_solution,
        # Dynamic (unprojected) iterate for reflected Halpern; None otherwise.
        halpern_z=initial_solution if halpern else None,
        # No average buffer when averaging is off (saves a state-sized copy).
        avg=initial_solution if average else None,
        opt=opt_state,
        # diag_adapt: the diagonal metric (t, s), starting at the Ruiz+PC
        # baseline, and its per-cycle accumulators (H_x, H_y).
        diag=(
            (
                jnp.ones_like(initial_solution.primal),
                jnp.ones(lp.b.shape, initial_solution.primal.dtype),
            )
            if diag_adapt
            else None
        ),
        accum=(
            (
                jnp.zeros_like(initial_solution.primal),
                jnp.zeros(lp.b.shape, initial_solution.primal.dtype),
            )
            if diag_adapt
            else None
        ),
        state_at_last_restart=initial_solution,
        state_at_last_epoch=initial_solution if k_per_epoch else None,
        metrics=_initial_metrics(),
        used_avg=jnp.asarray(average),
        count=jnp.asarray(0),
        i=jnp.asarray(1),
        restart_i_offset=jnp.asarray(0),
        total_weight=jnp.asarray(0.0),
        obj_window=jnp.full((max(int(primal_stop_window), 1),), jnp.inf),
        iterations_since_restart=jnp.asarray(0),
        # The cycle cap is tracked in ITERATIONS so `cycle_exhausted` fires at the
        # same point in the trajectory regardless of how iterations are chopped
        # into epochs; iterations_since_restart accumulates the ACTUAL count.
        # None = no cap: inf never exhausts and stays inf under restart_multiplier.
        cycle_cap=jnp.asarray(
            jnp.inf
            if epochs_per_restart is None
            else float(epochs_per_restart) * float(iterations_per_epoch)
        ),
        merit_at_last_restart=jnp.asarray(jnp.inf, _merit_dtype),
        theta=jnp.asarray(theta_init),
        k_before_last_move=jnp.asarray(1.0, opt_state[0].dtype),
        has_k_before=jnp.asarray(False),
        # Previous epoch's relative residuals (for the `still_improving` guard)
        # and merit (for condition (ii)); inf until the first epoch sets them.
        prev_relative_pfr=jnp.asarray(jnp.inf, _merit_dtype),
        prev_relative_dfr=jnp.asarray(jnp.inf, _merit_dtype),
        prev_epoch_merit=jnp.asarray(jnp.inf, _merit_dtype),
        restarts_done=jnp.asarray(0),
        ipe=jnp.asarray(iterations_per_epoch),
        # Earliest epoch for the polish stop. Carried, not baked into the jit,
        # so successive solve_with_polishing calls share one compiled loop.
        polish_after=jnp.asarray(
            0 if polish_trigger is None else int(polish_trigger[0])
        ),
        # ``solve(bound_target=...)``: carried, so new targets reuse the jit.
        bound_target=jnp.asarray(jnp.inf, _merit_dtype),
        done=jnp.asarray(False),
        stop_code=jnp.asarray(0),
        log=jnp.zeros((_LOG_CAP, 10), _merit_dtype) if verbose else None,
        n_log=jnp.asarray(0),
        evt=(
            jnp.zeros((_EVT_CAP, 10 if diag_adapt else 8), _merit_dtype)
            if verbose
            else None
        ),
        n_evt=jnp.asarray(0),
    )
    carry = _strong(carry)
    return (
        _build_chunk,
        carry,
        print_epoch_metrics,
        adaptive_theta,
        _CHUNK_TARGET_SECONDS,
        (termination_b_norm, termination_c_norm),
    )


# The values of `_device_solver` that change from solve to solve; every other
# argument is a setting.
_DEVICE_DATA = (
    "c_true",
    "c_max",
    "col_scale",
    "jnp_row_scale_ineq",
    "jnp_row_scale_eq",
    "initial_solution",
    "initial_opt_state",
    "k_init",
    "eta_init",
)


def _lp_arrays(lp, A_csr=None, A_T_csr=None):
    """A ``JaddleLP``'s arrays as a pytree, to pass into a jitted function."""
    out = dict(
        c=lp.c,
        b_eq=lp.b_eq,
        b_ineq=lp.b_ineq,
        b=lp.b,
        lower_bounds=lp.lower_bounds,
        upper_bounds=lp.upper_bounds,
        A_eq=lp.A_eq,
        A_ineq=lp.A_ineq,
        A=lp.A,
        A_T=lp.A_T,
    )
    if A_csr is not None and A_T_csr is not None:
        out["_A_csr"] = A_csr
        out["_A_T_csr"] = A_T_csr
    return out


def _lp_from_arrays(arrays, n_eq, cones):
    """The ``JaddleLP`` ``_lp_arrays`` came from, rebuilt (possibly from
    tracers) without host work. It has no sort permutations, so it cannot
    ``with_values``."""
    lp = object.__new__(JaddleLP)
    for key, value in arrays.items():
        setattr(lp, key, value)
    lp.n_eq, lp.cones = n_eq, cones
    lp._order = lp._order_T = None
    return lp


class _SolvePrograms:
    """``solve()``'s compiled device programs for one set of settings.

    ``init(problem)`` builds the loop carry and ``chunk(ipe)(problem, carry,
    n_epochs)`` runs epochs; ``problem`` holds the scaled LP's arrays and the
    other ``_DEVICE_DATA``, all traced. Nothing about the data is baked into
    the programs, so a later solve of the same shapes (a CVXPY parameter
    sweep, ``solve_with_polishing``'s sub-solves) reuses them without tracing
    or compiling. Cached by ``_solve_programs``."""

    def __init__(self, n_eq, cones, settings):
        self.n_eq, self.cones, self.settings = n_eq, cones, dict(settings)
        self.init = jax.jit(self._init)
        self._chunks = {}

    def _device(self, problem):
        lp = _lp_from_arrays(problem["lp"], self.n_eq, self.cones)
        data = {key: problem[key] for key in _DEVICE_DATA}
        return _device_solver(lp, **data, **self.settings)

    def _init(self, problem):
        _, carry, _, _, _, norms = self._device(problem)
        return carry, norms

    def _chunk_fn(self, ipe):
        """The chunk of ``ipe`` iterations an epoch, not jitted (``chunk``
        jits it; ``solve_many`` vmaps it first)."""

        def run(problem, carry, n_epochs):
            build_chunk = self._device(problem)[0]
            return build_chunk(ipe)(carry, n_epochs)

        return run

    def _step_fn(self, ipe):
        """One epoch step (no inner while_loop), for ``_batched_program``'s
        outer batched while_loop with majority-exit support."""

        def step(problem, carry):
            build_chunk = self._device(problem)[0]
            return build_chunk(ipe, single_step=True)(carry)

        return step

    def chunk(self, ipe):
        if ipe not in self._chunks:
            self._chunks[ipe] = jax.jit(self._chunk_fn(ipe))
        return self._chunks[ipe]


@functools.lru_cache(maxsize=16)
def _solve_programs(n_eq, cones, settings):
    return _SolvePrograms(n_eq, cones, settings)


def _cast_lp(lp: JaddleLP, dtype) -> JaddleLP:
    """``lp`` with its numbers in ``dtype`` (``lp`` itself if they already
    are). Works on any ``JaddleLP``, including one without sort permutations."""
    if lp.c.dtype == dtype:
        return lp

    def bcoo(A):
        return jsp.BCOO(
            (A.data.astype(dtype), A.indices),
            shape=A.shape,
            indices_sorted=A.indices_sorted,
            unique_indices=A.unique_indices,
        )

    out = copy.copy(lp)
    for key in ("c", "b", "b_eq", "b_ineq", "lower_bounds", "upper_bounds"):
        setattr(out, key, getattr(lp, key).astype(dtype))
    for key in ("A_eq", "A_ineq", "A", "A_T"):
        setattr(out, key, bcoo(getattr(lp, key)))
    return out


def _cast_state(state, dtype):
    """A ``SaddleState`` with its arrays in ``dtype`` (``None`` stays ``None``)."""
    if state is None:
        return None
    return SaddleState(*(jnp.asarray(v, dtype=dtype) for v in state))


@jo._with_local_settings
def solve(
    lp: JaddleLP,
    max_epochs=None,
    max_seconds=None,
    initial_solution=None,
    initial_opt_state=None,
    iterations_per_epoch=256,
    dual_damping_ineq=0.0,
    dual_damping_eq=0.0,
    primal_damping=0.0,
    primal_feasibility_tolerance=1e-3,
    dual_feasibility_tolerance=1e-3,
    dual_gap_tolerance=1e-3,
    gap_test="pdlp",
    dual_residual="pdlp",
    termination_norm="l2",
    restart_norm="l2",
    verbose=False,
    log_every=1,
    average=True,
    report_best=True,
    update_mode="alternating",
    k_scale=1e8,
    k_theta=0.5,
    k_init=None,
    k_update_per_epoch=False,
    adaptive_eta=True,
    step_size=1.0,
    scale=True,
    scaled_objective=True,
    scaled_rhs=True,
    scaled_augmented=True,
    augmented_weight=1.0,
    ruiz_iterations=10,
    pc_iterations=1,
    cost_col_floor=0,
    restarts=True,
    epochs_per_restart=None,
    restart_multiplier=1.0,
    artificial_restart_fraction=0.36,
    restart_decay=0.2,
    necessary_decay=0.8,
    primal_stop=False,
    primal_stop_window=5,
    primal_stop_obj_tol=1e-4,
    halpern_reanchor_per_epoch=False,
    iterations_per_epoch_decay=1.0,
    iterations_per_epoch_min=100,
    restart_check_every="auto",
    vertex_bias=0.0,
    vertex_bias_seed=0,
    reference_objective=None,
    diag_adapt=True,
    diag_theta=0.5,
    diag_clamp=10.0,
    bound_target=None,
    _polish_trigger=None,
    cancel=None,
    device=None,
    precision=None,
):
    """
    Solve a linear program via saddle-point optimisation.

    Termination uses the standard LP optimality certificate, all tested
    RELATIVELY (PDLP/HiGHS convention): primal feasibility
    (``primal_feasibility_tolerance``, normalised by 1+‖b‖), dual feasibility
    (``dual_feasibility_tolerance``, normalised by 1+‖c‖), and a finite duality
    gap within ``dual_gap_tolerance`` (normalised by 1+|primal_obj|+|dual_obj|,
    the PDLP/cuPDLP convention, so RDG is directly comparable to PDLP).

    Every update_mode is PDHG: plain projected primal-descent / dual-ascent
    steps with a step size ``eta`` and a primal weight ``k`` (no optimiser
    plug-in). ``eta`` starts at ``step_size`` and is line-searched every
    iteration (cuPDLP-style) unless ``adaptive_eta`` is off.

    Adaptive restarts (PDLP-style) accelerate ill-conditioned problems. A
    restart resets the averaging (and the halpern anchor) while keeping the current
    iterate as a warm start, which prevents the saddle iteration from settling
    into slow rotational orbits. A restart fires when either the normalised KKT
    merit decays past ``restart_decay`` of its value at the last restart
    (sufficient-progress restart) or the current cycle reaches its length cap
    (no-progress restart). On by default; disable with ``restarts=False``.

    The epoch loop runs on the device: each call into JAX executes a chunk of
    many epochs, including the metrics, convergence test and restart logic, with
    no host synchronisation between them. Python regains control between
    chunks (sized to take about a second) to enforce ``max_epochs`` /
    ``max_seconds``, print the verbose log and handle Ctrl-C. With
    ``verbose=True`` the per-epoch ``Time`` is therefore the average over the
    epoch's chunk.

    An infeasible or unbounded LP never meets the certificate: with neither
    ``max_epochs`` nor ``max_seconds``, it runs until Ctrl-C. Set a budget when
    that may happen, and call ``detect_infeasibility`` to look for a
    certificate of it.

    Args:
        max_seconds: Wall-clock budget in seconds (default ``None`` = no limit).
            Measured from entry into ``solve()``, so scaling / setup and the
            first-epoch XLA compile count against it. Checked between chunks
            of epochs, and each chunk is sized from the measured epoch time to
            fit the remaining budget; once the budget is spent the current
            point is returned with ``stop_reason="time_limit"``. The solve can
            overrun by about one epoch (shrink ``iterations_per_epoch`` for a
            tighter cutoff).
        gap_test: Which relative gap must be within ``dual_gap_tolerance``.
            ``"pdlp"`` (default) is PDLP's signed |primal_obj − dual_obj|.
            ``"abs"`` sums the |bound|, |inequality| and |equality|
            complementarity terms of the gap, so they cannot cancel; it is
            never smaller than ``"pdlp"``. Both divide by
            1+|primal_obj|+|dual_obj|.
            Near a feasible point the difference is about 2|yᵀ(b − Ax)|, so
            ``"abs"`` also bounds the objective error from primal
            infeasibility weighted by large duals.
        dual_residual: How reduced costs split between the dual residual (DFR)
            and the dual objective (hence the gap). ``"pdlp"`` (default) follows
            PDLP with ``handle_some_primal_gradients_on_finite_bounds_as_residuals``:
            rᵢ > 0 is absorbed by a finite lower bound and rᵢ < 0 by a finite
            upper bound when xᵢ is near it (|xᵢ - bound| <= |xᵢ|), adding rᵢ·bound
            to the dual objective; every other component is a residual |rᵢ|.
            Complementarity errors on boxed variables therefore show in the gap,
            and far finite bounds (e.g. [0, 1e6] boxes) can't swamp the dual
            objective. ``"projected"`` is the older per-variable projected-gradient
            residual |x - proj(x - r)| for boxed variables, with every finite bound
            always in the dual objective.
        termination_norm: Norm used for the primal / dual feasibility
            stopping tests (and the printed PFR / DFR): ``"l2"`` (default)
            tests ‖r_p‖₂/(1+‖b‖₂) and ‖r_d‖₂/(1+‖c‖₂), the cuPDLP-C / PDLP
            default, for like-for-like comparisons; ``"inf"`` tests
            ‖r_p‖∞/(1+‖b‖∞) and ‖r_d‖∞/(1+‖c‖∞). Termination only: the restart merit
            follows ``restart_norm``, so changing this alone leaves the iterate
            trajectory unchanged and only moves the epoch at which it stops.
        restart_norm: Norm (``"l2"`` default, or ``"inf"``) for the primal /
            dual feasibility terms of the restart KKT merit and the
            dual-infeasible ``still_improving`` cycle-cap guard, normalised by
            1+‖b‖ / 1+‖c‖ in the same norm. ``"l2"`` matches cuPDLP-C's restart
            criterion. Unlike ``termination_norm`` this changes the trajectory.
        restarts: Enable adaptive warm restarts (default ``True``). There is
            no cap on how many fire; the triggers alone decide. Each restart
            resets the averaging (and the halpern anchor / lambda counter) while
            keeping the current iterate as a warm start.
        epochs_per_restart: Length cap of the first restart cycle, or ``None``
            (default) for no cap — restarts then fire only on the
            sufficient-progress / stalling triggers. When set, expressed in
            epochs AT THE DEFAULT ``iterations_per_epoch`` but
            internally converted to and tracked in ITERATIONS
            (``epochs_per_restart * iterations_per_epoch``), so the cycle-cap
            restart fires at the same point in the optimisation trajectory
            regardless of ``iterations_per_epoch``. This matters because a
            restart is destructive (it wipes the PDHG averaging): tying the cap to a raw epoch count made the
            restart cadence an accident of how the iteration budget was chopped
            into epochs — e.g. on momentum1, ``iterations_per_epoch=1000``
            triggered a cap-exhaustion restart at 10,000 iterations while still
            dual-infeasible, wiping out a trajectory that would otherwise have
            converged smoothly, while ``iterations_per_epoch=10000`` reached
            full convergence in under 100,000 iterations before the same cap
            ever fired. Subsequent cycle caps grow by ``restart_multiplier``.
        restart_multiplier: Geometric growth factor for cycle-length caps
            (default 1.0 = fixed length, 2.0 = doubling).
        artificial_restart_fraction: cuPDLP's artificial restart (default
            0.36; ``None`` or 0 disables). A restart fires once the current
            cycle exceeds this fraction of all iterations run so far, but only
            while the merit is still above ``necessary_decay`` times its value
            at the last restart, the case where the sufficient-progress and
            stalling triggers can never fire. Without it, a merit that rises
            after a restart locks the solve into a single endless cycle.
        restart_decay: Sufficient-progress threshold (default 0.2; cuPDLP
            β_sufficient). A restart fires when the KKT merit drops below
            ``restart_decay`` times its value at the last restart.
        necessary_decay: Necessary-decay threshold for the cuPDLP "stalling"
            restart condition (default 0.8; cuPDLP β_necessary). A restart also
            fires when the merit has decayed below ``necessary_decay`` times its
            cycle-start value AND has risen versus the previous epoch (rotational
            turnaround). Must be > ``restart_decay`` to be meaningful.
        update_mode: Selects the per-iterate stepping scheme. One of:
            * ``"alternating"`` (default): primal step, then a dual step at the
              new primal x^{k+1} (Gauss–Seidel / alternating GDA, no
              extrapolation). Not contractive in general; relies on
              averaging/restarts.
            * ``"pdhg"``: Chambolle–Pock PDHG (primal step then dual step on
              the extrapolated primal x_bar = 2x^{k+1} − x^k).
            * ``"halpern"``: restarted reflected Halpern-anchored PDHG
              (rHPDHG / r2HPDHG). Each step applies the reflected PDHG
              operator ``R(z) = 2 T(z) − z`` and blends back toward the cycle
              anchor ``z_0``:
              ``z_{k+1} = lambda_k z_0 + (1−lambda_k)(2 T(z_k) − z_k)``,
              ``lambda_k = 1/(k+1)`` (cycle-local k). Metrics, averaging,
              restarts and the returned solution use the feasible PDHG point
              ``T(z_k)``. The anchor ``z_0``, dynamic iterate ``z`` and lambda
              counter reset to the restart point at each restart, while the
              learned step size ``eta`` is carried across restarts. Best paired
              with ``restarts=True``.
        k_scale: Clamp band ``[1/k_scale, k_scale]`` for the primal weight ``k``
            (default ``1e8``); ``None`` leaves ``k`` unclamped. The primal and
            dual steps are ``eta / k`` and ``eta * k``, so the dual/primal step
            ratio is ``k**2``. ``k`` is initialised from ``k_init`` and rebalanced
            at each restart (PDLP-style) from primal-vs-dual iterate movement; it
            is constant within an epoch (not adapted per iteration). Tuned by
            ``k_theta``/``k_scale`` and ``k_init``.
        k_init: Initial primal weight ``k``. ``None`` (default) initialises it to
            the PDLP heuristic ``||c|| / ||b||`` (objective vs RHS norms, in the
            scaled space the solver iterates in). Pass a float to override
            (``1.0`` = symmetric steps, the PC/Ruiz-scaled baseline).
        k_update_per_epoch: When ``True``, the primal weight ``k`` is
            rebalanced at every epoch boundary (not only at restarts) using the
            primal-vs-dual iterate movement over the just-finished epoch — same
            log-space geometric-mean blend (``k_theta``) and
            ``[1/k_scale, k_scale]`` clamp as the restart rebalance. Unlike a
            restart it does NOT reset averaging or (for halpern) re-anchor
            ``z_0`` / reset ``eta``; only ``k`` changes, so the step split
            tracks the local primal/dual progress within a restart cycle.
            ``False`` (default, the PDLP convention) keeps k frozen between
            restarts: under a wide ``k_scale`` clamp the per-epoch update let k
            run away on mzzv11 (k→1e8, gap 0.94).
        adaptive_eta: Switches the cuPDLP-style per-iteration line search on
            the step ``eta`` (default ``True``). Each iteration takes a trial
            step, forms the largest admissible step from the interaction term
            ``(y^{k+1}-y^k)ᵀ A (x^{k+1}-x^k)``, and rejects + shrinks ``eta`` if
            the trial overshot; ``eta`` is then advanced with a two-sided guard.
            The line search corrects a poor ``step_size`` within a few
            iterations, and the learned ``eta`` is carried across restarts.
            ``False`` (or ``None``) holds ``eta = step_size`` fixed and accepts
            every step: plain PDHG, stable while ``eta * ||A||_2 < 1`` in the
            metric the solve runs in (``step_size="auto"`` ensures it at the
            start). ``diag_adapt`` changes that metric at each restart, by up
            to a factor ``diag_clamp`` per coordinate, which can break the bound;
            pass ``diag_adapt=False`` with a fixed step to keep it.
        step_size: The starting step ``eta``, which drives the primal step
            ``tau = eta / k`` and dual step ``sigma = eta * k``. A float > 0
            sets it directly (default ``1.0``, a natural scale once Ruiz/PC
            scaling has brought ``||A||`` to O(1)); ``"auto"`` sets it to
            ``0.99/||[[A,b],[c,0]]||_2`` of the scaled LP, estimated by power
            iteration. Halpern resets ``eta`` to it at each restart.
        k_theta: Smoothing coefficient for the log-space primal-weight update at
            each restart / epoch. A float fixes it (default ``0.5``, as in PDLP;
            smaller = slower adaptation).
            ``"adaptive"`` sets it from data as a trust region on log k:
            starting at 0.5, each restart doubles theta (capped at 1) if the
            restart merit fell over the cycle since the previous k move, else
            halves it (floored at 0.05) and reverts k to its value before that
            move. The movement ratio alone can't tell a correct k move from a
            runaway (mzzv11's per-epoch runaway was monotone), but the merit can.
            Epochs to certify, restart-only vs fixed 0.5: barwon 41 vs 166,
            binschedule2 39 vs 61, plus gains on stp3d and mzzv11. It was the
            default briefly, but fixed 0.5 proved safer across instances
            (hgms30 ratchets k under ``"adaptive"``).
        primal_stop: Opt-in, dual-free termination (default ``False``). When
            ``True``, termination ignores the dual certificate entirely and stops
            on **primal feasibility** (``constraint_bound`` within
            ``primal_feasibility_tolerance``) **and** an **objective stall**. This
            is a heuristic, not an optimality certificate — it trades the dual's
            mathematical optimality guarantee for robust termination on problems
            where the dual is junk. The duality gap and dual residuals are still
            computed and reported as diagnostics, just not used to gate.
        primal_stop_window: Number of recent epochs over which the objective
            stall is measured (default 5). Only used when ``primal_stop=True``.
        primal_stop_obj_tol: Relative-change threshold for the objective stall:
            stop when ``|obj_now - obj_{window ago}| / (1 + |obj_now|)`` falls
            below this (default 1e-4). Only used when ``primal_stop=True``.
        bound_target: Also stop (``stop_reason="bound_target"``, not
            converged) once the Lagrangian bound of the reported point,
            ``−bᵀy + Σⱼ min(rⱼlⱼ, rⱼuⱼ)`` with ``r = c + Aᵀy`` (inequality
            duals clipped at 0), reaches this value. That bound holds for any
            duals, so a branch-and-bound node whose bound passes its cutoff
            can stop at once; on an infeasible LP the duals diverge along a
            Farkas ray and the bound passes any finite target. ``None``
            (default): off, and not computed. Not with ``vertex_bias`` or
            cones. The result gains ``"lagrangian_bound"``.
        halpern_reanchor_per_epoch: Opt-in (default ``False``, ``"halpern"`` only).
            When ``True``, re-anchor ``z_0`` to the current iterate and reset the
            ``lambda_k = 1/(k+1)`` counter at **every** epoch boundary, not only at
            restarts — i.e. each epoch starts a fresh Halpern cycle. This re-warms
            ``lambda`` toward 1/2 each epoch (strong pull to the cycle-start point)
            instead of letting it decay across the whole restart cycle. Note an
            epoch is a fixed iteration chunk, not a progress-driven boundary, so
            this re-anchors on a schedule rather than on convergence; it can help
            on rotation-limited problems but discards the long-horizon anchor that
            gives Halpern its last-iterate acceleration. Both ``eta`` and ``k`` are
            left to their usual per-epoch handling. No effect unless
            ``update_mode="halpern"``. On an epoch where a real restart fires, the
            restart's own re-anchor takes precedence (no double re-anchor).
        cost_col_floor: Scaling floor for cost-pinned columns: a costed column
            whose largest scaled matrix entry is below it is rescaled so that
            entry becomes 1. Fixes epigraph objectives (``min z, z >= a_k.x``
            over dense rows, fhnw-binschedule0) where augmented Ruiz leaves the
            variable huge in scaled units. Default ``0`` (disabled); pass e.g.
            ``1e-2`` to enable. See ``scale_problem``.
        restart_check_every: Evaluate the restart merit every this many
            iterations inside an epoch and end the epoch early once the
            sufficient-progress test (``restart_decay``) would fire, so restarts
            aren't delayed to the epoch boundary. Costs ~2 matvec pairs per check.
            Also exits on the condition-(ii) stall (merit within
            ``necessary_decay`` of the last restart and rising chunk-to-chunk).
            Epoch lengths round down to a multiple of it. Default ``"auto"``
            (a tenth of the current epoch length); ``None`` checks only at epoch
            boundaries.
        reference_objective: True optimal objective value ``z*`` from a reference
            solver, in the ORIGINAL problem's units. Purely diagnostic: when
            supplied and ``verbose=True``, each epoch also logs the true relative
            objective error ``|cᵀx − z*| / (1 + |z*|)`` (``OBJERR``) alongside the
            reported relative duality gap (``RDG``). The gap is gated by the dual
            (it is a complementarity sum that carries the dual's lag), so the
            primal typically reaches optimality well before the gap closes;
            comparing ``OBJERR`` against ``RDG`` quantifies how much of the gap is
            dual lag versus genuine primal suboptimality. Does not affect
            termination — convergence still uses the full LP certificate.
        diag_adapt: When ``True``, adapt a per-coordinate diagonal metric
            ``(t, s)`` on top of the Ruiz+PC scaling, in the spirit of
            AdaGrad/DoG: the steps become ``tau = eta/k * t`` and
            ``sigma = eta*k * s``. Over each restart cycle every coordinate
            accumulates its squared eta-normalised movement; at a restart its
            diagonal entry is multiplied by ``(rho / geomean rho)**diag_theta``,
            where ``rho = |net displacement| / sqrt(accumulated)`` (large for a
            steadily drifting coordinate, small for an oscillating one). The
            metric only changes at restarts, and the line search keeps any
            diagonal stable. Default ``True``: on the MIPLIB 2017 LP set it
            cut the shifted geometric-mean solve time by ~18% (by ~40% on the
            instances above 10 s) for ~6% more time per epoch. Some instances
            are slower with it, so ``False`` is worth trying on a stall.
        diag_theta: Log-space step of the ``diag_adapt`` update (``0`` freezes
            ``t = s = 1``).
        diag_clamp: ``diag_adapt`` clamp: ``t, s`` stay in
            ``[1/diag_clamp, diag_clamp]`` around the Ruiz+PC baseline.
        _polish_trigger: Internal to ``solve_with_polishing``. A
            ``(not_before_epoch, factor)`` pair that also stops the solve,
            unconverged, with ``stop_reason="polish_ready"`` at the first epoch
            ``>= not_before_epoch`` (counted within this call) where the gap
            test passes and, unless ``factor`` is ``None``, both relative
            residuals are within ``factor`` times their tolerances.
        device: Where the solve runs: ``"cpu"``, ``"gpu"``, ``"tpu"`` or a
            ``jax.Device``. ``None`` (default) keeps JAX's default device.
            The returned arrays live on this device.
        precision: Precision profile for this solve: ``"float64"``,
            ``"float32"`` or ``"float16"`` (see
            ``jaddle_optimisers.configure_jax``). ``None`` (default) keeps
            the global profile. The LP and ``initial_solution`` are converted
            to it, and the returned arrays are in it (float32 for
            ``"float16"``, whose iterates are float32). XLA flags and memory
            settings stay global (see ``jaddle_optimisers.local_settings``).

    Returns:
        dict: The solution together with diagnostics. Keys:
            * ``"solution"``: the ``SaddleState`` (primal/dual iterate), unscaled
              back to the original problem's units.
            * ``"converged"``: ``bool``, whether the solve terminated by meeting
              the LP optimality certificate or a ``primal_stop`` heuristic stop
              (see ``"stop_reason"`` to disambiguate).
            * ``"opt_state"``: the final step-size state ``(k, eta)`` (plus the
              anchor for halpern), for warm-starting a subsequent solve via
              ``initial_opt_state``.
            * ``"stop_reason"``: ``str`` recording *why* the solve terminated:
              ``"certificate"`` (full LP optimality certificate met),
              ``"primal_stall"`` (the ``primal_stop`` heuristic fired — feasible
              but not certified optimal, so the objective may be suboptimal even
              though ``"converged"`` is ``True``), ``"max_epochs"`` (epoch budget
              exhausted), ``"time_limit"`` (``max_seconds`` exhausted),
              ``"interrupted"`` (KeyboardInterrupt), ``"cancelled"`` (the
              ``cancel`` event was set), or ``"polish_ready"`` (only with
              ``_polish_trigger``).
            * ``"solve_seconds"``: ``float`` wall time of the epoch loop (incl. the
              first-epoch XLA compile but not the scaling / sparse-setup phase).
            * ``"corrected_seconds"``: ``float`` steady-state runtime with the
              one-off first-epoch XLA compile amortised out:
              ``n * (solve_seconds - first_epoch_seconds) / (n - 1)`` where ``n``
              is the epoch count. Falls back to ``solve_seconds`` when it can't be
              formed (fewer than two epochs).
            * ``"epochs"``: ``int``, number of epochs run.
    """

    # max_seconds is a wall-clock budget for the whole call, setup included.
    solve_entry_time = time.time()
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError("max_seconds must be > 0 (or None for no limit)")

    if precision is not None:
        # The decorator set the profile; bring the caller's data to it (at
        # the width to_jaddle_sparse builds under it). A scipy LP needs no
        # cast: scale_problem / to_jaddle_sparse read the profile.
        _, compute_dtype = __profile_dtypes()
        if isinstance(lp, JaddleLP):
            lp = _cast_lp(lp, compute_dtype)
        initial_solution = _cast_state(initial_solution, compute_dtype)

    lp = __pad_empty_blocks(lp)

    if log_every < 1:
        raise ValueError("log_every must be >= 1")

    if verbose:
        print("----------------------------------------------")

    k_lo, k_hi, adaptive_step, step_size, halpern = _check_settings(
        dual_residual,
        termination_norm,
        restart_norm,
        update_mode,
        k_scale,
        adaptive_eta,
        step_size,
        gap_test,
    )

    if verbose:
        print("====Starting Solve====")
        print("----------------------------------------------")

    # solve() takes a JaddleLP (the JAX-native, device-side representation) or a
    # raw scipy LP (e.g. hand-built in examples). scale_problem() accepts either
    # and runs on device, returning the JaddleLP the solver iterates on.
    if scale:
        # Augmented Ruiz: equilibrate [[A,b],[c,0]] so cost and RHS information also
        # drive the equilibration. Conditions the constraint (esp. equality) block
        # better on cost/RHS-dominated problems (momentum1: A-only Ruiz froze the
        # primal at a far-from-optimal point; augmented converges in ~15 epochs).
        # A-only Ruiz (scale_problem(augmented=False)) is available as a knob but is
        # not the default — it broke both momentum1 and boeing once the relative
        # convergence test + true-units norm fixes were in place. PC then applies
        # its single Pock-Chambolle finishing pass.
        lp, row_scale, col_scale, c_max = scale_problem(
            lp,
            scaled_objective=scaled_objective,
            scaled_rhs=scaled_rhs,
            augmented=scaled_augmented,
            augmented_weight=augmented_weight,
            ruiz_iter=ruiz_iterations,
            pc_iter=pc_iterations,
            cost_col_floor=cost_col_floor,
        )

        if verbose:
            print("Applied combined Ruiz + PC scaling to the LP.")
            print("----------------------------------------------")

    else:
        row_scale = np.ones(lp.A_eq.shape[0] + lp.A_ineq.shape[0])
        col_scale = np.ones(lp.c.shape[0])
        c_max = 1.0
        # solve() reassigns lp.c below (vertex_bias, c_max unscaling), so never
        # iterate on the caller's JaddleLP itself. Its arrays are immutable, so a
        # shallow copy suffices.
        lp = copy.copy(lp) if isinstance(lp, JaddleLP) else to_jaddle_sparse(lp)

    if step_size == "auto":
        step_size = 0.99 / float(estimate_augmented_spectral_norm(lp))
    if verbose:
        kind = "Adaptive step size seed" if adaptive_step else "Fixed step size"
        print(f"{kind} set to {step_size:.3e}")
        print("----------------------------------------------")

    # A user-supplied initial_solution is given in the LP's original (unscaled)
    # space, so it must be mapped into the scaled space the solver iterates in.
    # The default from lp.initial_solution() is already built from the scaled lp
    # and must NOT be rescaled again.
    user_supplied_initial = initial_solution is not None
    if initial_solution is None:
        initial_solution = lp.initial_solution()
    else:
        # A warm start for the caller's LP has no dual for the zero row that
        # __pad_empty_blocks gives an empty block; give it a zero dual.
        def fit(dual, rows):
            dual = jnp.asarray(dual)
            if dual.shape[0] == rows:
                return dual
            if dual.shape[0] == 0 and rows == 1:
                return jnp.zeros(1, dual.dtype)
            raise ValueError(
                f"initial_solution has {dual.shape[0]} duals for {rows} rows"
            )

        initial_solution = SaddleState(
            primal=jnp.asarray(initial_solution.primal),
            dual_ineq=fit(initial_solution.dual_ineq, lp.A_ineq.shape[0]),
            dual_eq=fit(initial_solution.dual_eq, lp.A_eq.shape[0]),
        )

    # lp.initial_solution() allocates with the JAX default float width (f32, or
    # f64 under x64), which mismatches the profile dtype the LP data carries
    # (e.g. float16). Cast the state to match so the solve runs end-to-end in
    # the active precision instead of silently upcasting.
    # Iterates are at least float32: float16 is only a storage format for the
    # scaled LP data (see _wide).
    _state_dtype = _wide(lp.c.dtype)
    initial_solution = SaddleState(
        primal=initial_solution.primal.astype(_state_dtype),
        dual_ineq=initial_solution.dual_ineq.astype(_state_dtype),
        dual_eq=initial_solution.dual_eq.astype(_state_dtype),
    )

    # Split and cast scaling vectors on device in a single jitted call,
    # avoiding a device -> host -> device round-trip. Match the state dtype so
    # dividing by the scales doesn't upcast out of the profile precision.
    jnp_row_scale_ineq, jnp_row_scale_eq, col_scale = _split_scales(
        row_scale, col_scale, len(lp.b_eq), jnp.dtype(_state_dtype)
    )

    # --- Vertex-biasing cost perturbation (Mangasarian tie-break) -------------
    # First-order saddle methods converge to the analytic centre of the optimal
    # FACE — the maximally-interior optimum — which is the worst possible warm
    # start for a vertex crossover (degenerate LPs then have far more "interior"
    # variables than rows; see [[crossover-polish]]). Adding a small perturbation
    # `c ← c + vertex_bias·r` to the cost used by the DYNAMICS breaks ties on the
    # optimal face so the solver settles on a unique VERTEX; for vertex_bias below
    # the LP's optimal-partition threshold that vertex is an exact optimal vertex
    # of the original problem. The convergence METRICS keep the TRUE cost
    # (`c_true` below), so we stop when the iterate is near-optimal for the real
    # LP while being pulled toward a vertex — and polish/crossover run against the
    # true cost too. Default 0.0 = off (unchanged behaviour).
    c_true = lp.c
    if bound_target is not None and (vertex_bias or lp.cones):
        raise ValueError("bound_target needs vertex_bias=0 and an LP without cones")
    if vertex_bias:
        rng = np.random.default_rng(vertex_bias_seed)
        # Per-variable perturbation, scaled by |c| magnitude so the relative tilt
        # is uniform; deterministic given the seed. Sign random so it tilts each
        # variable toward whichever bound the face allows.
        r = jnp.asarray(
            rng.standard_normal(lp.c.shape[0]).astype(np.float64), dtype=lp.c.dtype
        )
        c_scale_mag = float(jnp.max(jnp.abs(lp.c))) + 1e-30
        lp.c = lp.c + (vertex_bias * c_scale_mag) * r

    if user_supplied_initial:
        # Map the user's original-space solution into scaled space: the exact
        # inverse of _unscale_output (primal *= col_scale, dual *= row_scale *
        # c_max). c_max is 1 unless the objective was normalised; leaving it
        # out warm-started every dual off by that factor.
        initial_solution = SaddleState(
            primal=initial_solution.primal / col_scale,
            dual_ineq=initial_solution.dual_ineq / (jnp_row_scale_ineq * c_max),
            dual_eq=initial_solution.dual_eq / (jnp_row_scale_eq * c_max),
        )

    # The device programs depend only on the settings and the problem's shape:
    # the data go in as arguments, so a later solve of the same shapes reuses
    # them without tracing or compiling. The polish trigger's epoch is carried
    # (`polish_after`), so it is not part of the settings either.
    settings = dict(
        k_lo=k_lo,
        k_hi=k_hi,
        halpern=halpern,
        vertex_bias=vertex_bias,
        primal_damping=primal_damping,
        dual_damping_ineq=dual_damping_ineq,
        dual_damping_eq=dual_damping_eq,
        primal_feasibility_tolerance=primal_feasibility_tolerance,
        dual_feasibility_tolerance=dual_feasibility_tolerance,
        dual_gap_tolerance=dual_gap_tolerance,
        gap_test=gap_test,
        dual_residual=dual_residual,
        termination_norm=termination_norm,
        restart_norm=restart_norm,
        verbose=verbose,
        log_every=log_every,
        average=average,
        report_best=report_best,
        update_mode=update_mode,
        k_theta=k_theta,
        k_update_per_epoch=k_update_per_epoch,
        iterations_per_epoch=iterations_per_epoch,
        restarts=restarts,
        epochs_per_restart=epochs_per_restart,
        restart_multiplier=restart_multiplier,
        artificial_restart_fraction=artificial_restart_fraction,
        restart_decay=restart_decay,
        necessary_decay=necessary_decay,
        primal_stop=primal_stop,
        primal_stop_window=primal_stop_window,
        primal_stop_obj_tol=primal_stop_obj_tol,
        halpern_reanchor_per_epoch=halpern_reanchor_per_epoch,
        iterations_per_epoch_decay=iterations_per_epoch_decay,
        iterations_per_epoch_min=iterations_per_epoch_min,
        restart_check_every=restart_check_every,
        reference_objective=reference_objective,
        diag_adapt=diag_adapt,
        diag_theta=diag_theta,
        diag_clamp=diag_clamp,
        adaptive_step=adaptive_step,
        bound_stop=bound_target is not None,
        polish_trigger=(
            None if _polish_trigger is None else (0, _polish_trigger[1])
        ),
    )
    programs = _solve_programs(lp.n_eq, lp.cones, tuple(settings.items()))
    # Iterates are at least float32: float16 is only a storage format for the
    # scaled LP data (see _wide).
    _state_dtype = _wide(lp.c.dtype)
    a_csr, a_t_csr = _maybe_gpu_csr(lp)
    problem = dict(
        lp=_lp_arrays(lp, a_csr, a_t_csr),
        c_true=c_true,
        c_max=jnp.asarray(c_max, _state_dtype),
        col_scale=col_scale,
        jnp_row_scale_ineq=jnp_row_scale_ineq,
        jnp_row_scale_eq=jnp_row_scale_eq,
        initial_solution=initial_solution,
        initial_opt_state=initial_opt_state,
        k_init=None if k_init is None else jnp.asarray(k_init, _state_dtype),
        eta_init=jnp.asarray(step_size, _state_dtype),
    )
    carry, termination_norms = programs.init(problem)
    if bound_target is not None:
        carry = {
            **carry,
            "bound_target": jnp.asarray(float(bound_target), carry["bound_target"].dtype),
        }
    if _polish_trigger is not None:
        carry = {
            **carry,
            "polish_after": jnp.asarray(
                int(_polish_trigger[0]), carry["polish_after"].dtype
            ),
        }
    print_epoch_metrics = functools.partial(
        _print_epoch_metrics,
        *(float(v) for v in termination_norms),
        gap_test,
        reference_objective,
    )
    adaptive_theta = isinstance(k_theta, str)
    _CHUNK_TARGET_SECONDS = 1.0

    count = 0
    done = False
    stop_code = 0
    current_ipe = int(iterations_per_epoch)
    restarts_printed = 0
    # Wall time of the very first epoch (which pays the one-off XLA compile).
    # The first chunk is exactly one epoch; callers use its time to form a
    # "corrected" runtime.
    first_epoch_seconds = None
    seconds_per_epoch = None
    chunk_epochs = 1
    is_converged = True
    # Why the loop terminated; overwritten below by the reason that fired.
    stop_reason = "max_epochs"

    def print_chunk_log(host, epoch_time):
        nonlocal restarts_printed
        entries = [(int(r[0]), 0, r) for r in host["log"][: int(host["n_log"])]]
        entries += [(int(r[0]), 1, r) for r in host["evt"][: int(host["n_evt"])]]
        for epoch_no, kind, r in sorted(entries, key=lambda e: e[:2]):
            if kind == 0:
                print_epoch_metrics(
                    epoch_no,
                    *(float(v) for v in r[1:8]),
                    epoch_time=epoch_time,
                    k_val=float(r[8]),
                    eta_val=float(r[9]),
                )
                continue
            restarts_printed += 1
            reason = ("sufficient-progress", "stalling", "cycle-cap", "artificial")[
                int(r[1])
            ]
            which = "avg" if r[3] else "iterate"
            k_msg = f", k={float(r[4]):.3e}"
            if adaptive_theta:
                k_msg += f", k_theta={float(r[5]):.3g}"
            if diag_adapt:
                k_msg += f", t-spread=1e{float(r[8]):.2f}, s-spread=1e{float(r[9]):.2f}"
            print(
                f"Restart {restarts_printed} at epoch {epoch_no} "
                f"({reason}, merit={float(r[2]):.2e} "
                f"[{which}], next cap={float(r[6]):.0f} iters, "
                f"iters/epoch={int(r[7])}{k_msg})"
            )
            print("----------------------------------------------")

    start_time = time.time()

    try:
        while True:
            if done:
                stop_reason = {
                    1: "certificate",
                    2: "primal_stall",
                    3: "polish_ready",
                    4: "bound_target",
                }[stop_code]
                is_converged = stop_code not in (3, 4)
                break
            if max_epochs and count >= max_epochs:
                is_converged = False
                if verbose:
                    print(f"Reached maximum epochs: {max_epochs}. Stopping.")
                    print("----------------------------------------------")
                break
            if max_seconds is not None:
                if time.time() - solve_entry_time >= max_seconds:
                    is_converged = False
                    stop_reason = "time_limit"
                    if verbose:
                        print(f"Reached time limit: {max_seconds}s. Stopping.")
                        print("----------------------------------------------")
                    break
            if cancel is not None and cancel.is_set():
                is_converged = False
                stop_reason = "cancelled"
                break

            n_epochs = chunk_epochs
            if max_epochs:
                n_epochs = min(n_epochs, max_epochs - count)
            if max_seconds is not None and seconds_per_epoch:
                remaining = max_seconds - (time.time() - solve_entry_time)
                n_epochs = min(n_epochs, max(1, int(remaining / seconds_per_epoch)))

            run_chunk = programs.chunk(current_ipe)

            chunk_start = time.time()
            new_carry = run_chunk(problem, carry, n_epochs)
            keys = ["count", "done", "stop_code", "ipe"]
            if verbose:
                keys += ["log", "n_log", "evt", "n_evt"]
            # The one host/device synchronisation per chunk.
            host = jax.device_get({k: new_carry[k] for k in keys})
            carry = new_carry
            chunk_seconds = time.time() - chunk_start

            epochs_run = max(int(host["count"]) - count, 1)
            count = int(host["count"])
            done = bool(host["done"])
            stop_code = int(host["stop_code"])
            current_ipe = int(host["ipe"])
            if first_epoch_seconds is None:
                first_epoch_seconds = chunk_seconds
            else:
                seconds_per_epoch = chunk_seconds / epochs_run

            if verbose:
                print_chunk_log(host, chunk_seconds / epochs_run)
                zero = jnp.zeros_like(carry["n_log"])
                carry = {**carry, "n_log": zero, "n_evt": zero}

            # Size the next chunk to take about _CHUNK_TARGET_SECONDS, growing
            # by at most 8x per chunk (the first chunk's time includes compile).
            per_epoch = chunk_seconds / epochs_run
            chunk_epochs = int(
                min(max(1.0, _CHUNK_TARGET_SECONDS / per_epoch), 8 * epochs_run)
            )

        # Print the final converged epoch's criteria (skip when we stopped on a
        # budget, which prints its own message and leaves is_converged False).
        if verbose and is_converged and count > 0:
            m = jax.device_get(carry["metrics"])
            print("Convergence criteria met.")
            if report_best and average:
                print(
                    f"Reported point: "
                    f"{'average' if bool(carry['used_avg']) else 'iterate'}"
                )
            print("----------------------------------------------")
            print_epoch_metrics(
                count,
                float(m[0]),
                float(m[10]),
                float(m[11]),
                float(m[5]),
                float(m[7]),
                float(m[8]),
                float(m[9]),
            )
    except KeyboardInterrupt:
        # `carry` still holds the last completed chunk (it is not donated).
        is_converged = False
        stop_reason = "interrupted"
        count = int(carry["count"])
        print("KeyboardInterrupt received. Returning current solution.")
        print("----------------------------------------------")

    state, average_state, opt_state = carry["state"], carry["avg"], carry["opt"]
    reported_used_avg = bool(carry["used_avg"])
    if report_best and average:
        output = average_state if reported_used_avg else state
    elif average:
        output = average_state
    else:
        output = state

    output = jax.block_until_ready(output)

    end_time = time.time()

    lp.c = lp.c * c_max
    if verbose:
        print(f"Time to solution: {end_time - start_time:.2f} seconds")
        print("----------------------------------------------")
        print(f"Epochs to solution: {count}")
        print("----------------------------------------------")
        # Report against the TRUE cost (lp.c may carry the vertex-bias perturbation).
        print(f"Objective: {float((c_true * c_max) @ output.primal):.5e}")
        print("----------------------------------------------")

    output = _unscale_output(
        output,
        col_scale,
        jnp_row_scale_ineq,
        jnp_row_scale_eq,
        c_max,
        scale=bool(scale),
        scaled_objective=bool(scaled_objective),
    )

    # The internal solve time (epoch loop, incl. first-epoch XLA compile but
    # NOT the scaling / spectral-norm / sparse-setup phase before start_time).
    # This is the fair like-for-like figure against a baseline solver's own
    # run() timer, which also excludes problem setup.
    solve_seconds = end_time - start_time

    # "Corrected" (steady-state) runtime: amortise the one-off first-epoch XLA
    # compile out of the total. Extrapolates what the solve would have cost had
    # every epoch run at the warm per-epoch rate:
    #     n * (solve - first_epoch) / (n - 1)
    # Falls back to the raw solve time when it can't be formed (fewer than two
    # epochs, or the first-epoch time was never captured).
    if first_epoch_seconds is not None and count > 1:
        corrected_seconds = count * (solve_seconds - first_epoch_seconds) / (count - 1)
    else:
        corrected_seconds = solve_seconds

    return {
        "solution": output,
        "converged": is_converged,
        "opt_state": opt_state,
        "stop_reason": stop_reason,
        "solve_seconds": solve_seconds,
        "corrected_seconds": corrected_seconds,
        "epochs": count,
        **(
            {"lagrangian_bound": float(carry["metrics"][12])}
            if bound_target is not None
            else {}
        ),
    }


# ``_SolvePrograms`` jitted and vmapped over a batch (``solve_many``), per
# program; the shapes of the data key jit's own cache.
_BATCHED_PROGRAMS = {}


def _merge_member(shared, member):
    """``solve()``'s problem dict from the batch's shared part and one
    member's (its bounds, warm start and step-size state)."""
    lp = dict(
        shared["lp"],
        lower_bounds=member["lower_bounds"],
        upper_bounds=member["upper_bounds"],
    )
    return dict(
        shared,
        lp=lp,
        initial_solution=member["initial_solution"],
        initial_opt_state=member["initial_opt_state"],
    )


def _batched_program(programs, ipe=None):
    """``jax.jit(jax.vmap(...))`` of ``programs``' ``init`` (``ipe=None``)
    or its chunk of ``ipe`` iterations an epoch, over the members of a
    batch with the shared problem broadcast. Cached, so batches of the same
    shapes compile once whatever the LP's numbers or sparsity pattern."""
    key = (id(programs), ipe)
    cached = _BATCHED_PROGRAMS.get(key)
    if cached is None or cached[0] is not programs:
        if ipe is None:

            def fn(shared, member):
                return programs._init(_merge_member(shared, member))

            jitted = jax.jit(jax.vmap(fn, in_axes=(None, 0)))
        else:
            step_fn = programs._step_fn(ipe)
            step_batch = jax.vmap(
                lambda shared, member, carry: step_fn(
                    _merge_member(shared, member), carry
                ),
                in_axes=(None, 0, 0),
            )

            @jax.jit
            def jitted(shared, member, carry, n_epochs, done_fraction):
                def cond(loop_state):
                    step, c = loop_state
                    done_share = jnp.mean(c["done"].astype(jnp.float32))
                    return (step < n_epochs) & (done_share < done_fraction)

                def body(loop_state):
                    step, c = loop_state
                    return (step + 1, step_batch(shared, member, c))

                _, final_c = jax.lax.while_loop(
                    cond, body, (jnp.asarray(0, jnp.int32), carry)
                )
                return final_c
        if len(_BATCHED_PROGRAMS) > 64:
            _BATCHED_PROGRAMS.clear()
        cached = (programs, jitted)
        _BATCHED_PROGRAMS[key] = cached
    return cached[1]


# ``solve_many``'s last prepared LP: ``(lp, key, prepared)``. A branch and
# bound calls it with one LP for batch after batch; scaling that LP (Ruiz
# passes over the whole matrix) and placing its scales on the device are
# done once, until the LP or the settings change.
_MANY_PREPARED = None


@jo._with_local_settings
def solve_many(
    lp: JaddleLP,
    lower_bounds,
    upper_bounds,
    initial_solutions=None,
    initial_opt_states=None,
    max_epochs=None,
    iterations_per_epoch=256,
    dual_damping_ineq=0.0,
    dual_damping_eq=0.0,
    primal_damping=0.0,
    primal_feasibility_tolerance=1e-3,
    dual_feasibility_tolerance=1e-3,
    dual_gap_tolerance=1e-3,
    gap_test="pdlp",
    dual_residual="pdlp",
    termination_norm="l2",
    restart_norm="l2",
    average=True,
    report_best=True,
    update_mode="alternating",
    k_scale=1e8,
    k_theta=0.5,
    k_init=None,
    k_update_per_epoch=False,
    adaptive_eta=True,
    step_size=1.0,
    scale=True,
    scaled_objective=True,
    scaled_rhs=True,
    scaled_augmented=True,
    augmented_weight=1.0,
    ruiz_iterations=10,
    pc_iterations=1,
    cost_col_floor=0,
    restarts=True,
    epochs_per_restart=None,
    restart_multiplier=1.0,
    artificial_restart_fraction=0.36,
    restart_decay=0.2,
    necessary_decay=0.8,
    primal_stop=False,
    primal_stop_window=5,
    primal_stop_obj_tol=1e-4,
    halpern_reanchor_per_epoch=False,
    iterations_per_epoch_min=100,
    restart_check_every="auto",
    diag_adapt=True,
    diag_theta=0.5,
    diag_clamp=10.0,
    bound_target=None,
    device=None,
    precision=None,
    batch_done_fraction=1.0,
):
    """
    Solve a batch of LPs that share ``lp``'s rows, costs and right-hand
    sides and differ in their variable bounds: member ``i`` has
    ``lower_bounds[i] <= x <= upper_bounds[i]`` (arrays of shape
    ``(batch, n)``). ``initial_solutions`` (a ``SaddleState`` whose arrays
    have a leading batch axis, in true units) warm-starts each member, and
    ``initial_opt_states`` (likewise batched, or ``None``) their step sizes.

    It runs ``solve()``'s own compiled device programs (``_SolvePrograms``)
    under ``jax.vmap``: the LP, its sparsity pattern included, goes in as
    data, so a batch of LPs with other rows but the same shapes (nonzeros,
    rows, columns) reuses the compiled programs. That is what lets a branch
    and bound swap the cuts in a fixed-capacity block without recompiling,
    where ``make_solver`` reads the pattern on the host and compiles it in.
    The LP is scaled once for the batch (scaling never reads the bounds,
    which are then divided by the column scales per member), and the
    scaled LP is kept for the next call with the same ``lp`` object and
    settings: a branch and bound pays for the scaling once per LP, not
    once per batch. Members run in
    lockstep until the last one stops; a finished member is frozen.
    The epoch length never changes (no ``iterations_per_epoch_decay``), and
    there is no ``verbose``, ``max_seconds``, ``vertex_bias`` or ``cancel``.
    The whole batch is one device call, and nothing is read back: the
    results stay on the device until the caller reads them.

    ``bound_target`` (a float) stops a member once the Lagrangian bound of
    its reported point reaches it, as ``solve(bound_target=...)``.

    Returns a dict of arrays with a leading batch axis: ``"solution"``
    (``SaddleState``, true units), ``"opt_state"``, ``"converged"``,
    ``"stop_code"`` (1 certificate, 2 ``primal_stop``, 4 bound target, 0 the
    epoch budget) and ``"epochs"``.
    """
    given = lp  # the cache's key: before the cast and padding below
    if precision is not None:
        _, compute_dtype = __profile_dtypes()
        lp = _cast_lp(lp, compute_dtype)
        initial_solutions = _cast_state(initial_solutions, compute_dtype)
    lp = __pad_empty_blocks(lp)
    k_lo, k_hi, adaptive_step, step_size, halpern = _check_settings(
        dual_residual,
        termination_norm,
        restart_norm,
        update_mode,
        k_scale,
        adaptive_eta,
        step_size,
        gap_test,
    )
    global _MANY_PREPARED
    key = (
        scale,
        scaled_objective,
        scaled_rhs,
        scaled_augmented,
        augmented_weight,
        ruiz_iterations,
        pc_iterations,
        cost_col_floor,
        step_size,
        str(lp.c.dtype),
        str(jax.config.jax_default_device),
    )
    held = _MANY_PREPARED
    if held is not None and held[0] is given and held[1] == key:
        (
            lp,
            row_scale_ineq,
            row_scale_eq,
            col_scale,
            c_max,
            step_size,
            a_csr,
            a_t_csr,
        ) = held[2]
    else:
        if scale:
            lp, row_scale, col_scale, c_max = scale_problem(
                lp,
                scaled_objective=scaled_objective,
                scaled_rhs=scaled_rhs,
                augmented=scaled_augmented,
                augmented_weight=augmented_weight,
                ruiz_iter=ruiz_iterations,
                pc_iter=pc_iterations,
                cost_col_floor=cost_col_floor,
            )
        else:
            row_scale = np.ones(lp.A_eq.shape[0] + lp.A_ineq.shape[0])
            col_scale = np.ones(lp.c.shape[0])
            c_max = 1.0
            lp = copy.copy(lp)
        if step_size == "auto":
            step_size = 0.99 / float(estimate_augmented_spectral_norm(lp))
        _np_dtype = jnp.dtype(_wide(lp.c.dtype))
        row_scale_ineq, row_scale_eq, col_scale = _split_scales(
            row_scale, col_scale, len(lp.b_eq), _np_dtype
        )
        # Precompute CSR views once per LP on GPU so batched vmap lowers to
        # cuSPARSE csr_matmat (SpMM) and large single-member calls use CSR SpMV.
        a_csr, a_t_csr = _maybe_gpu_csr(lp, force_batched=True)
        _MANY_PREPARED = (
            given,
            key,
            (
                lp,
                row_scale_ineq,
                row_scale_eq,
                col_scale,
                c_max,
                step_size,
                a_csr,
                a_t_csr,
            ),
        )
    _state_dtype = _wide(lp.c.dtype)

    lower = jnp.asarray(lower_bounds, lp.lower_bounds.dtype)
    upper = jnp.asarray(upper_bounds, lp.upper_bounds.dtype)
    if lower.ndim != 2 or lower.shape != upper.shape:
        raise ValueError("lower_bounds and upper_bounds must be (batch, n) arrays")
    size = lower.shape[0]
    use_csr = (
        a_csr is not None
        and a_t_csr is not None
        and (size > 1 or _gpu_csr_eligible_single(lp))
    )
    scaled_lower = lower / col_scale.astype(lower.dtype)
    scaled_upper = upper / col_scale.astype(upper.dtype)
    m_ineq, m_eq = lp.A_ineq.shape[0], lp.A_eq.shape[0]
    if initial_solutions is None:
        primal = jnp.clip(jnp.zeros_like(scaled_lower), scaled_lower, scaled_upper)
        initial = SaddleState(
            primal=primal.astype(_state_dtype),
            dual_ineq=jnp.zeros((size, m_ineq), _state_dtype),
            dual_eq=jnp.zeros((size, m_eq), _state_dtype),
        )
    else:

        def fit(dual, rows):
            dual = jnp.asarray(dual, _state_dtype)
            if dual.shape[1] == rows:
                return dual
            if dual.shape[1] == 0 and rows == 1:
                return jnp.zeros((dual.shape[0], 1), _state_dtype)
            raise ValueError(
                f"initial_solutions have {dual.shape[1]} duals for {rows} rows"
            )

        initial = SaddleState(
            primal=jnp.asarray(initial_solutions.primal, _state_dtype) / col_scale,
            dual_ineq=fit(initial_solutions.dual_ineq, m_ineq)
            / (row_scale_ineq * c_max),
            dual_eq=fit(initial_solutions.dual_eq, m_eq) / (row_scale_eq * c_max),
        )

    settings = dict(
        k_lo=k_lo,
        k_hi=k_hi,
        halpern=halpern,
        vertex_bias=0.0,
        primal_damping=primal_damping,
        dual_damping_ineq=dual_damping_ineq,
        dual_damping_eq=dual_damping_eq,
        primal_feasibility_tolerance=primal_feasibility_tolerance,
        dual_feasibility_tolerance=dual_feasibility_tolerance,
        dual_gap_tolerance=dual_gap_tolerance,
        gap_test=gap_test,
        dual_residual=dual_residual,
        termination_norm=termination_norm,
        restart_norm=restart_norm,
        verbose=False,
        log_every=1,
        average=average,
        report_best=report_best,
        update_mode=update_mode,
        k_theta=k_theta,
        k_update_per_epoch=k_update_per_epoch,
        iterations_per_epoch=iterations_per_epoch,
        restarts=restarts,
        epochs_per_restart=epochs_per_restart,
        restart_multiplier=restart_multiplier,
        artificial_restart_fraction=artificial_restart_fraction,
        restart_decay=restart_decay,
        necessary_decay=necessary_decay,
        primal_stop=primal_stop,
        primal_stop_window=primal_stop_window,
        primal_stop_obj_tol=primal_stop_obj_tol,
        halpern_reanchor_per_epoch=halpern_reanchor_per_epoch,
        iterations_per_epoch_decay=1.0,
        iterations_per_epoch_min=iterations_per_epoch_min,
        restart_check_every=restart_check_every,
        reference_objective=None,
        diag_adapt=diag_adapt,
        diag_theta=diag_theta,
        diag_clamp=diag_clamp,
        adaptive_step=adaptive_step,
        bound_stop=bound_target is not None,
        polish_trigger=None,
    )
    programs = _solve_programs(lp.n_eq, lp.cones, tuple(settings.items()))
    shared = dict(
        lp=_lp_arrays(lp, a_csr, a_t_csr) if use_csr else _lp_arrays(lp),
        c_true=lp.c,
        c_max=jnp.asarray(c_max, _state_dtype),
        col_scale=col_scale,
        jnp_row_scale_ineq=row_scale_ineq,
        jnp_row_scale_eq=row_scale_eq,
        k_init=None if k_init is None else jnp.asarray(k_init, _state_dtype),
        eta_init=jnp.asarray(step_size, _state_dtype),
    )
    # The bounds, warm starts and step sizes are each member's; the LP's
    # arrays and scales are the batch's.
    member = dict(
        lower_bounds=scaled_lower,
        upper_bounds=scaled_upper,
        initial_solution=initial,
        initial_opt_state=initial_opt_states,
    )
    carry, _ = _batched_program(programs)(shared, member)
    if bound_target is not None:
        carry = {
            **carry,
            "bound_target": jnp.full_like(carry["bound_target"], float(bound_target)),
        }
    # One call: the epoch length never changes here, so the device loop only
    # returns once every member has stopped or ``max_epochs`` have run. No
    # host synchronisation: the results stay on the device until read.
    n_epochs = int(max_epochs) if max_epochs else _UNBOUNDED_EPOCHS
    carry = _batched_program(programs, int(iterations_per_epoch))(
        shared, member, carry, n_epochs, jnp.asarray(float(batch_done_fraction), jnp.float32)
    )

    state, average_state = carry["state"], carry["avg"]
    if report_best and average:
        used = carry["used_avg"]
        output = jax.tree.map(
            lambda a, s: jnp.where(
                used.reshape((-1,) + (1,) * (a.ndim - 1)), a, s
            ),
            average_state,
            state,
        )
    elif average:
        output = average_state
    else:
        output = state
    output = _unscale_output(
        output,
        col_scale,
        row_scale_ineq,
        row_scale_eq,
        c_max,
        scale=bool(scale),
        scaled_objective=bool(scaled_objective),
    )
    stop_code = carry["stop_code"]
    done = carry["done"]
    return {
        "solution": output,
        "opt_state": carry["opt"],
        "converged": done & (stop_code != 4),
        "stop_code": jnp.where(done, stop_code, 0),
        "epochs": carry["count"],
    }


class SolveCoreResult(NamedTuple):
    """What a ``make_solver`` function returns; every field is a JAX array, so
    results batch under ``vmap``.

    ``solution`` is the reported point in true units (as in ``solve()``),
    ``converged`` whether the LP certificate (or ``primal_stop``) fired,
    ``stop_code`` 1 for the certificate, 2 for ``primal_stop`` and 0 for the
    epoch budget, and ``epochs`` the epochs run."""

    solution: SaddleState
    converged: jnp.ndarray
    stop_code: jnp.ndarray
    epochs: jnp.ndarray


def make_solver(
    build_lp,
    max_epochs=None,
    iterations_per_epoch=256,
    dual_damping_ineq=0.0,
    dual_damping_eq=0.0,
    primal_damping=0.0,
    primal_feasibility_tolerance=1e-3,
    dual_feasibility_tolerance=1e-3,
    dual_gap_tolerance=1e-3,
    gap_test="pdlp",
    dual_residual="pdlp",
    termination_norm="l2",
    restart_norm="l2",
    average=True,
    report_best=True,
    update_mode="alternating",
    k_scale=1e8,
    k_theta=0.5,
    k_init=None,
    k_update_per_epoch=False,
    adaptive_eta=True,
    step_size=1.0,
    scale=True,
    scaled_objective=True,
    scaled_rhs=True,
    scaled_augmented=True,
    augmented_weight=1.0,
    ruiz_iterations=10,
    pc_iterations=1,
    cost_col_floor=0,
    restarts=True,
    epochs_per_restart=None,
    restart_multiplier=1.0,
    artificial_restart_fraction=0.36,
    restart_decay=0.2,
    necessary_decay=0.8,
    primal_stop=False,
    primal_stop_window=5,
    primal_stop_obj_tol=1e-4,
    halpern_reanchor_per_epoch=False,
    iterations_per_epoch_min=100,
    restart_check_every="auto",
    diag_adapt=True,
    diag_theta=0.5,
    diag_clamp=10.0,
    bound_stop=False,
):
    """
    Build a pure-JAX solve function for a family of LPs.

    ``build_lp(params)`` returns an ordinary ``LP`` or ``JaddleLP`` whose
    numbers depend on ``params`` (any pytree: costs, right-hand sides,
    bounds, matrix entries). ``make_solver`` returns
    ``solve_fn(params, initial_solution=None) -> SolveCoreResult``. The whole
    solve (scaling, the epoch loop to the certificate or ``max_epochs``,
    unscaling) is traceable, so ``solve_fn`` can be ``jax.jit``-ed and
    ``jax.vmap``-ed over a batch of ``params`` whose LPs share their sparsity
    pattern::

        def build_lp(price):
            return LP(c=price, A_eq=A_eq, b_eq=b_eq, A_ineq=A_ineq,
                      b_ineq=b_ineq, lower_bounds=lb, upper_bounds=ub)

        solve_fn = jax.jit(make_solver(build_lp, max_epochs=1000))
        result = solve_fn(price)
        batch = jax.vmap(solve_fn)(price_batch)

    ``build_lp`` runs under ``jax.ensure_compile_time_eval``, so whatever does
    not depend on ``params`` is concrete even under ``jit``, and the sparsity
    pattern is read from it on the host: a SciPy or concrete dense matrix
    keeps its nonzeros, a ``BCOO`` its stored entries, and a dense matrix
    that depends on ``params`` stores every entry. To reuse a ``JaddleLP``'s
    pattern with new numbers, ``make_solver(jaddle_lp.with_values)`` takes an
    ``LPValues`` as ``params``. ``initial_solution`` is an optional warm start
    in true units.

    The algorithm is ``solve()``'s, with the same arguments and defaults, and
    a single solve reproduces ``solve()`` exactly. What needs the host is not
    available: no ``verbose`` log, no ``max_seconds``, no ``vertex_bias``,
    and the epoch length never changes during a solve (no
    ``iterations_per_epoch_decay``; ``iterations_per_epoch_min`` is capped at
    ``iterations_per_epoch``). ``max_epochs=None`` runs to the certificate,
    which never comes on an infeasible LP: set a budget when that can happen.
    Batched members iterate in lockstep until the last one stops (finished
    members are frozen).

    With ``bound_stop=True``, ``solve_fn(params, initial_solution=None,
    bound_target=None)`` also stops once the Lagrangian bound of the reported
    point reaches ``bound_target`` (as ``solve(bound_target=...)``;
    ``stop_code`` 4, not converged; ``None`` never stops). It is traced, so
    new targets reuse the jit, and under ``vmap`` it can be one value for the
    batch or one per member.
    """
    k_lo, k_hi, adaptive_step, step_size, halpern = _check_settings(
        dual_residual,
        termination_norm,
        restart_norm,
        update_mode,
        k_scale,
        adaptive_eta,
        step_size,
        gap_test,
    )
    float_dtype, compute_dtype = __profile_dtypes()
    n_epochs = _UNBOUNDED_EPOCHS if not max_epochs else int(max_epochs)

    def solve_fn(params, initial_solution=None, bound_target=None):
        pattern, v = _build_padded(build_lp, params)
        n_eq = pattern.n_eq
        if scale:
            dr, dc, eq_data, ineq_data, c, b_eq, b_ineq, lb, ub, c_max = (
                __scale_problem_jax(
                    jnp.asarray(v.A_eq_data, compute_dtype),
                    pattern.A_eq.indices,
                    jnp.asarray(v.A_ineq_data, compute_dtype),
                    pattern.A_ineq.indices,
                    jnp.asarray(v.c, compute_dtype),
                    jnp.asarray(v.b_eq, compute_dtype),
                    jnp.asarray(v.b_ineq, compute_dtype),
                    jnp.asarray(v.lower_bounds, compute_dtype),
                    jnp.asarray(v.upper_bounds, compute_dtype),
                    1e-8,
                    augmented_weight,
                    cost_col_floor,
                    ruiz_iter=ruiz_iterations,
                    pc_iter=pc_iterations,
                    clip_bounds=(1e-6, 1e6),
                    augmented=scaled_augmented,
                    scaled_objective=scaled_objective,
                    scaled_rhs=scaled_rhs,
                    **_cone_groups(pattern.cones, pattern.c.shape[0]),
                )
            )
            scaled = pattern.with_values(
                LPValues(
                    *(
                        x.astype(float_dtype)
                        for x in (c, eq_data, b_eq, ineq_data, b_ineq, lb, ub)
                    )
                )
            )
        else:
            scaled = pattern.with_values(v)
            dr = jnp.ones(scaled.b.shape[0], scaled.c.dtype)
            dc = jnp.ones(scaled.c.shape[0], scaled.c.dtype)
            c_max = jnp.ones((), scaled.c.dtype)

        eta = step_size
        if eta == "auto":
            eta = 0.99 / estimate_augmented_spectral_norm(scaled)

        state_dtype = _wide(scaled.c.dtype)
        row_scale_eq = dr[:n_eq].astype(state_dtype)
        row_scale_ineq = dr[n_eq:].astype(state_dtype)
        col_scale = dc.astype(state_dtype)
        c_max = jnp.asarray(c_max, state_dtype)
        if initial_solution is None:
            # lp.initial_solution(), on the device: the box-projected zero.
            start = SaddleState(
                primal=jnp.clip(
                    jnp.zeros_like(scaled.c), scaled.lower_bounds, scaled.upper_bounds
                ),
                dual_ineq=jnp.zeros(scaled.b.shape[0] - n_eq, state_dtype),
                dual_eq=jnp.zeros(n_eq, state_dtype),
            )
        else:
            start = SaddleState(
                primal=initial_solution.primal.astype(state_dtype) / col_scale,
                dual_ineq=initial_solution.dual_ineq.astype(state_dtype)
                / (row_scale_ineq * c_max),
                dual_eq=initial_solution.dual_eq.astype(state_dtype)
                / (row_scale_eq * c_max),
            )

        build_chunk, carry, *_ = _device_solver(
            scaled,
            c_true=scaled.c,
            c_max=c_max,
            col_scale=col_scale,
            jnp_row_scale_ineq=row_scale_ineq,
            jnp_row_scale_eq=row_scale_eq,
            initial_solution=start,
            initial_opt_state=None,
            k_init=k_init,
            k_lo=k_lo,
            k_hi=k_hi,
            eta_init=eta,
            halpern=halpern,
            vertex_bias=0.0,
            primal_damping=primal_damping,
            dual_damping_ineq=dual_damping_ineq,
            dual_damping_eq=dual_damping_eq,
            primal_feasibility_tolerance=primal_feasibility_tolerance,
            dual_feasibility_tolerance=dual_feasibility_tolerance,
            dual_gap_tolerance=dual_gap_tolerance,
            gap_test=gap_test,
            dual_residual=dual_residual,
            termination_norm=termination_norm,
            restart_norm=restart_norm,
            verbose=False,
            log_every=1,
            average=average,
            report_best=report_best,
            update_mode=update_mode,
            k_theta=k_theta,
            k_update_per_epoch=k_update_per_epoch,
            iterations_per_epoch=iterations_per_epoch,
            restarts=restarts,
            epochs_per_restart=epochs_per_restart,
            restart_multiplier=restart_multiplier,
            artificial_restart_fraction=artificial_restart_fraction,
            restart_decay=restart_decay,
            necessary_decay=necessary_decay,
            primal_stop=primal_stop,
            primal_stop_window=primal_stop_window,
            primal_stop_obj_tol=primal_stop_obj_tol,
            halpern_reanchor_per_epoch=halpern_reanchor_per_epoch,
            iterations_per_epoch_decay=1.0,
            iterations_per_epoch_min=min(
                iterations_per_epoch_min, iterations_per_epoch
            ),
            restart_check_every=restart_check_every,
            reference_objective=None,
            diag_adapt=diag_adapt,
            diag_theta=diag_theta,
            diag_clamp=diag_clamp,
            adaptive_step=adaptive_step,
            bound_stop=bool(bound_stop),
        )
        if bound_stop and bound_target is not None:
            carry = {
                **carry,
                "bound_target": jnp.asarray(bound_target, carry["bound_target"].dtype),
            }
        carry = build_chunk(iterations_per_epoch)(carry, n_epochs)

        if report_best and average:
            output = _select_state(carry["used_avg"], carry["avg"], carry["state"])
        elif average:
            output = carry["avg"]
        else:
            output = carry["state"]
        output = _unscale_output(
            output,
            col_scale,
            row_scale_ineq,
            row_scale_eq,
            c_max,
            scale=bool(scale),
            scaled_objective=bool(scaled_objective),
        )
        stop_code = carry["stop_code"]
        return SolveCoreResult(
            solution=output,
            # A bound-target stop (4) is not convergence, as in ``solve()``.
            converged=(stop_code > 0) & (stop_code != 4),
            stop_code=stop_code,
            epochs=carry["count"],
        )

    return solve_fn


def _select_state(pred, a, b):
    return jax.tree.map(lambda x, y: jnp.where(pred, x, y), a, b)


def _build_padded(build_lp, params):
    """``build_lp(params)`` as a ``JaddleLP`` whose empty constraint blocks
    carry ``solve()``'s single zero row, and its numbers. The ``JaddleLP``
    holds the sparsity pattern, which is concrete; the numbers may be traced.
    """
    # Compile-time evaluation keeps everything that does not depend on
    # `params` concrete under `jit`, so the pattern can be read on the host.
    with jax.ensure_compile_time_eval():
        lp = build_lp(params)
        if not isinstance(lp, JaddleLP):
            lp = to_jaddle_sparse(lp)
        lp = __pad_empty_blocks(lp)
    return lp, lp.values()


def solve_batch(build_lp, params, in_axes=0, **settings):
    """
    Solve a batch of LPs sharing a sparsity pattern: ``jax.vmap`` of
    ``make_solver(build_lp, **settings)`` over ``params``, jitted.

    ``in_axes`` is ``jax.vmap``'s for ``params``: ``0`` batches every leaf
    along its leading axis, and a pytree of ``0`` / ``None`` shares the
    ``None`` leaves among the members. Each member is scaled on its own,
    exactly as ``solve()`` would. Members iterate in lockstep until the last
    one stops (a finished member is frozen), so one hard member sets the
    batch's run time; ``max_epochs`` bounds it.

    Batched members are not bit-identical to separate solves: XLA rounds
    batched reductions slightly differently, and the adaptive step size
    amplifies that over the iterations. Each member still certifies to the
    requested tolerance.

    Each call re-traces and compiles. To solve many batches of the same shape,
    jit ``jax.vmap(make_solver(build_lp, **settings))`` once and reuse it.

    Returns a ``SolveCoreResult`` with a leading batch axis on every field.
    """
    solve_fn = make_solver(build_lp, **settings)
    return jax.jit(jax.vmap(solve_fn, in_axes=(in_axes,)))(params)


def _lp_values(build_lp):
    """``params -> LPValues`` of ``build_lp(params)`` (padded as ``solve()``
    pads it), for pulling an ``LPValues`` cotangent back to ``params``."""
    return lambda params: _build_padded(build_lp, params)[1]


def make_optimal_value(build_lp, return_solution=False, **settings):
    """
    The optimal value ``z*(params) = min cᵀx`` of a family of LPs, as a
    differentiable function of ``params``.

    ``build_lp`` is as in ``make_solver`` (``settings`` are its options).
    Returns ``value_fn(params) -> z*``. Its gradient comes from the envelope
    theorem, read off the primal-dual solution ``(x*, y*)`` with no
    differentiation through the iterations, and is carried back through
    ``build_lp`` to ``params``, so costs, right-hand sides, bounds and matrix
    entries can all depend on them. With Jaddle's Lagrangian
    ``cᵀx + yᵀ(Ax − b)`` (``y_ineq >= 0``) and reduced cost ``r = c + Aᵀy*``:

    * ``∂z*/∂c = x*``, ``∂z*/∂b = −y*``;
    * ``∂z*/∂A_ij = y*_i x*_j`` on the stored entries;
    * ``∂z*/∂lower_j = max(r_j, 0)`` and ``∂z*/∂upper_j = min(r_j, 0)`` where
      the bound is finite, else 0.

    These are exact where the optimal primal and dual solutions are unique.
    At a degenerate optimum ``z*`` is not differentiable and this returns one
    element of the subdifferential, the one at the solution found. The
    gradient is only as accurate as the solve: use tight tolerances, and check
    ``converged`` when it matters. Works under ``jit`` and ``vmap``.

    Every call is a fresh solve, and separate solves differ slightly (on a GPU
    even identical ones; and where the optimal duals are not unique, as on
    stp3d, by more than the tolerance). To compare the gradient with the
    solution it came from, pass ``return_solution=True``: ``value_fn`` then
    returns ``(z*, SolveCoreResult)`` from one solve, for use with
    ``jax.grad(value_fn, has_aux=True)`` or
    ``jax.value_and_grad(value_fn, has_aux=True)``. Its duals include the
    zero row ``solve()`` adds to an empty constraint block.
    """
    solve_fn = make_solver(build_lp, **settings)
    lp_values = _lp_values(build_lp)

    # The solve runs once, outside the custom derivative; `value_at` turns
    # its solution into z* and, in the backward pass, into the gradient. So
    # the gradient always belongs to the solution the caller can get back.
    def value_at_forward(params, solution):
        return lp_values(params).c @ solution.primal, (params, solution)

    def value_at_backward(residuals, g):
        params, solution = residuals
        lp, values = _build_padded(build_lp, params)
        x, y_eq, y_ineq = solution.primal, solution.dual_eq, solution.dual_ineq
        eq_rows, eq_cols = lp.A_eq.indices[:, 0], lp.A_eq.indices[:, 1]
        ineq_rows, ineq_cols = lp.A_ineq.indices[:, 0], lp.A_ineq.indices[:, 1]
        reduced_cost = values.c + spmv(lp.A_T, jnp.concatenate([y_eq, y_ineq]))
        finite_lower = jnp.isfinite(values.lower_bounds)
        finite_upper = jnp.isfinite(values.upper_bounds)
        grad = LPValues(
            c=x,
            A_eq_data=y_eq[eq_rows] * x[eq_cols],
            b_eq=-y_eq,
            A_ineq_data=y_ineq[ineq_rows] * x[ineq_cols],
            b_ineq=-y_ineq,
            lower_bounds=jnp.where(finite_lower, jnp.maximum(reduced_cost, 0.0), 0.0),
            upper_bounds=jnp.where(finite_upper, jnp.minimum(reduced_cost, 0.0), 0.0),
        )
        grad = jax.tree.map(lambda t, v: (g * t).astype(v.dtype), grad, values)
        (grad_params,) = jax.vjp(lp_values, params)[1](grad)
        # The solution is treated as fixed: no gradient flows into the solve.
        return grad_params, jax.tree.map(jnp.zeros_like, solution)

    @jax.custom_vjp
    def value_at(params, solution):
        return value_at_forward(params, solution)[0]

    value_at.defvjp(value_at_forward, value_at_backward)

    def value_fn(params):
        result = solve_fn(jax.tree.map(jax.lax.stop_gradient, params))
        solution = jax.tree.map(jax.lax.stop_gradient, result.solution)
        z = value_at(params, solution)
        return (z, result) if return_solution else z

    return value_fn


def make_perturbed_solution(
    build_lp, sigma=0.1, num_samples=16, antithetic=True, **settings
):
    """
    A smoothed, differentiable solution map ``params -> x*_σ(c(params))``
    (the perturbed optimizer of Berthet et al., "Learning with Differentiable
    Perturbed Optimizers", 2020).

    An LP's solution is piecewise constant in its cost, so ``dx*/dc`` is zero
    almost everywhere. The perturbed solution ``x*_σ(c) = E[x*(c + σZ)]``
    (``Z`` standard normal) is smooth, and its Jacobian has the unbiased
    estimate ``E[x*(c + σZ) Zᵀ] / σ``. Both are estimated from
    ``num_samples`` solves, run as one batch with ``vmap``.

    ``build_lp`` is as in ``make_solver`` (``settings`` are its options).
    Returns ``x_fn(params, key)``, with ``key`` a ``jax.random`` key. Only the
    cost is perturbed, and the gradient reaches ``params`` only through the
    cost ``c(params)``: the other numbers' dependence on ``params`` is not
    differentiated. With ``antithetic=True`` the samples come in ``±Z`` pairs,
    which cancels the estimate's odd-order noise (``num_samples`` must then be
    even). ``sigma`` is in the units of ``c``: larger is smoother and more
    biased.

    The samples are solved to ``settings``' tolerances; a sample that does not
    converge within ``max_epochs`` still contributes its last point. The
    feasible region must be bounded: a perturbed cost can otherwise make a
    sample unbounded (measured: on ``min 3x₁ + 2x₂, x₁ + x₂ >= 4, x >= 0``
    samples with ``c₂ + σZ₂ < 0`` drove the mean of ``x₂`` to ~500).
    """
    if num_samples < 1 or (antithetic and num_samples % 2):
        raise ValueError("num_samples must be >= 1, and even when antithetic=True")
    if sigma <= 0:
        raise ValueError("sigma must be > 0")

    def build_perturbed(args):
        params, c = args
        lp, values = _build_padded(build_lp, params)
        return lp.with_values(values._replace(c=c))

    solve_fn = make_solver(build_perturbed, **settings)
    batched = jax.vmap(
        lambda c, params: solve_fn((params, c)).solution.primal, in_axes=(0, None)
    )

    def noise(key, c):
        if antithetic:
            half = jax.random.normal(key, (num_samples // 2,) + c.shape, c.dtype)
            return jnp.concatenate([half, -half])
        return jax.random.normal(key, (num_samples,) + c.shape, c.dtype)

    def forward(c, key, params):
        z = noise(key, c)
        xs = batched(c + sigma * z, params)
        return xs.mean(axis=0), (xs, z)

    def backward(residuals, g):
        xs, z = residuals
        # gᵀ J = E[(g · x*(c + σZ)) Z] / σ. No gradient for the key or the
        # LP's other numbers.
        grad_c = jnp.mean((xs @ g)[:, None] * z, axis=0) / sigma
        return grad_c, None, None

    @jax.custom_vjp
    def perturbed(c, key, params):
        return forward(c, key, params)[0]

    perturbed.defvjp(forward, backward)

    def x_fn(params, key):
        c = _lp_values(build_lp)(params).c
        return perturbed(c, key, jax.tree.map(jax.lax.stop_gradient, params))

    return x_fn


def make_solution(build_lp, active_tol=1e-6, **settings):
    """
    The solution ``x*(params)`` of a family of LPs, differentiable by implicit
    differentiation of the active constraints.

    ``build_lp`` is as in ``make_solver`` (``settings`` are its options).
    Returns ``x_fn(params) -> x*``. At a nondegenerate vertex the active
    constraints determine ``x*``: the equality rows and the inequality rows
    within ``active_tol`` of tight, restricted to the variables not within
    ``active_tol`` of a bound, form a square matrix ``M``. A VJP solves
    ``Mᵀλ = g`` once and gives, before it is carried back through
    ``build_lp`` to ``params``,

    * ``b``: ``λ`` on the active rows, 0 elsewhere;
    * ``A_ij``: ``−λ_i x*_j``;
    * the bound each variable sits at: ``(g − Aᵀλ)_j``;
    * ``c``: 0. An LP's solution is piecewise constant in its cost, so this is
      exact but rarely useful; ``make_perturbed_solution`` gives a smoothed
      ``dx*/dc``.

    ``active_tol`` is relative (``|x − bound| <= active_tol·(1 + |bound|)``,
    likewise for row slacks), so solve to tolerances well below it. The
    derivative is undefined unless the solution is a nondegenerate vertex;
    the VJP fails when the active set is not square (a degenerate vertex, or
    a point inside an optimal face, which first-order methods often return on
    degenerate LPs) or ``M`` is singular. The ``ValueError`` explaining which
    is raised in a host callback, so JAX surfaces it wrapped in a
    ``JaxRuntimeError`` whose message contains the original. The solve
    of ``Mᵀλ = g`` runs on the host with scipy (``jax.pure_callback``), so
    under ``vmap`` the members' VJPs run one after another.
    """
    import scipy.sparse.linalg as spla

    solve_fn = make_solver(build_lp, **settings)
    lp_values = _lp_values(build_lp)

    def host_lambda(a_rows, a_cols, a_data, basic, active_rows, g):
        basic = np.asarray(basic, bool)
        active_rows = np.asarray(active_rows, bool)
        n_basic, n_active = int(basic.sum()), int(active_rows.sum())
        if n_basic != n_active:
            raise ValueError(
                "make_solution: the solution is not a nondegenerate vertex "
                f"({n_basic} variables off their bounds, {n_active} active rows), "
                "so dx*/dθ is undefined there. Solve to tighter tolerances, "
                "adjust active_tol, or use make_perturbed_solution."
            )
        m, n = active_rows.shape[0], basic.shape[0]
        lam = np.zeros(m, np.asarray(g).dtype)
        if n_basic:
            A = sp.csr_matrix((np.asarray(a_data), (a_rows, a_cols)), shape=(m, n))
            M = A[np.flatnonzero(active_rows)][:, np.flatnonzero(basic)].tocsc()
            try:
                lam_active = spla.splu(M.T.tocsc()).solve(np.asarray(g)[basic])
            except RuntimeError as exc:
                raise ValueError(
                    "make_solution: the active-constraint matrix is singular"
                ) from exc
            lam[active_rows] = lam_active
        return lam

    def forward(params):
        solution = solve_fn(jax.tree.map(jax.lax.stop_gradient, params)).solution
        return solution.primal, (params, solution.primal)

    def backward(residuals, g):
        params, x = residuals
        lp, values = _build_padded(build_lp, params)
        _require_no_cones(lp, "make_solution")
        n_eq = lp.n_eq
        m, _ = lp.A.shape
        a_rows = np.asarray(lp.A.indices[:, 0])
        a_cols = np.asarray(lp.A.indices[:, 1])
        # A row with no stored entries (e.g. the 0 = 0 row padding an empty
        # block) never constrains x, so it is never active.
        row_has_entries = jnp.asarray(np.bincount(a_rows, minlength=m) > 0)
        eq_rows, eq_cols = lp.A_eq.indices[:, 0], lp.A_eq.indices[:, 1]
        ineq_rows, ineq_cols = lp.A_ineq.indices[:, 0], lp.A_ineq.indices[:, 1]
        lower, upper = values.lower_bounds, values.upper_bounds
        at_lower = jnp.isfinite(lower) & (
            jnp.abs(x - lower) <= active_tol * (1 + jnp.abs(lower))
        )
        at_upper = (
            jnp.isfinite(upper)
            & (jnp.abs(x - upper) <= active_tol * (1 + jnp.abs(upper)))
            & ~at_lower
        )
        basic = ~(at_lower | at_upper)
        slack = spmv(lp.A, x) - lp.b
        active_rows = row_has_entries & (
            (jnp.arange(m) < n_eq)
            | (jnp.abs(slack) <= active_tol * (1 + jnp.abs(lp.b)))
        )
        lam = jax.pure_callback(
            functools.partial(host_lambda, a_rows, a_cols),
            jax.ShapeDtypeStruct((m,), x.dtype),
            lp.A.data,
            basic,
            active_rows,
            g,
            vmap_method="sequential",
        )
        w = g - spmv(lp.A_T, lam)
        lam_eq, lam_ineq = lam[:n_eq], lam[n_eq:]
        grad = LPValues(
            c=jnp.zeros_like(x),
            A_eq_data=-lam_eq[eq_rows] * x[eq_cols],
            b_eq=lam_eq,
            A_ineq_data=-lam_ineq[ineq_rows] * x[ineq_cols],
            b_ineq=lam_ineq,
            lower_bounds=jnp.where(at_lower, w, 0.0),
            upper_bounds=jnp.where(at_upper, w, 0.0),
        )
        grad = jax.tree.map(lambda t, v: t.astype(v.dtype), grad, values)
        return jax.vjp(lp_values, params)[1](grad)

    @jax.custom_vjp
    def x_fn(params):
        return forward(params)[0]

    x_fn.defvjp(forward, backward)
    return x_fn


_export.register(SolveCoreResult, "jaddle.linear.SolveCoreResult")


def save_solver(fn, path, *args, batch=False, platforms=None, vjp_order=0):
    """
    Write a solver for a family of LPs to ``path``, for ``load_solver`` to
    read back without the code that built it.

    ``fn`` is a pure JAX function, typically from ``make_solver``,
    ``make_optimal_value``, ``make_solution`` or ``make_perturbed_solution``.
    ``args`` are example arguments for it: one LP's params (e.g. an
    ``LPValues`` for ``make_solver(lp.with_values)``), plus a
    ``jax.random`` key for ``make_perturbed_solution``. Only their
    structure, shapes and dtypes are used, and they are fixed in the file.
    So are the solver's settings, the sparsity pattern, and anything
    ``build_lp`` closes over. The loaded function takes the same arguments;
    optional ones not passed here (``make_solver``'s ``initial_solution``)
    keep their defaults.

    ``batch=True`` saves ``jax.vmap(fn)`` with a symbolic batch size: the
    loaded function takes every argument with an extra leading axis, of any
    length. A loaded function cannot be ``vmap``-ed itself, so save it
    batched if you need batches.

    ``vjp_order=1`` saves reverse-mode derivatives with respect to the
    arguments, for ``make_optimal_value`` and ``make_perturbed_solution``
    (``jax.grad`` then works on the loaded function). Leave it at 0 for
    ``make_solver`` (its solve loop has no derivative) and for
    ``make_solution``, whose derivative runs on the host with scipy and
    cannot be exported: a loaded ``make_solution`` gives ``x*`` but not its
    gradient. The file runs on ``platforms`` (default: the current backend),
    e.g. ``("cpu", "cuda")`` for both.
    """
    _export.save_function(
        fn, path, args, "lp_solver", batch=batch, platforms=platforms, vjp_order=vjp_order
    )


def load_solver(path):
    """
    Read a solver written by ``save_solver``, as a function of the arguments
    it was saved with (each with a leading batch axis if saved with
    ``batch=True``). It works under ``jit``, and under ``jax.grad`` if saved
    with ``vjp_order=1``, but not under ``vmap`` or forward-mode autodiff.
    Inputs are cast to the saved dtypes, so a float32 file also runs under
    x64; a float64 file needs ``jax_enable_x64``.
    """
    return _export.load_function(path, "lp_solver")


_LP_VECTORS = ("c", "b_eq", "b_ineq", "lower_bounds", "upper_bounds")
_LP_MATRICES = ("A_eq", "A_ineq")


def save_lp(lp, path):
    """
    Write the ``JaddleLP`` ``lp`` to ``path``, for ``load_lp`` to read back.

    The file holds the LP's numbers as they are (same dtype, same sparsity
    pattern and entry order) and its cones. It is an ``.npz`` (written to
    ``path`` as given) that loads without pickle. For a scipy ``LP``, save
    ``to_jaddle_sparse(lp)``.
    """
    if not isinstance(lp, JaddleLP):
        raise TypeError(
            f"save_lp takes a JaddleLP, got {type(lp).__name__}; for a scipy LP "
            "save jl.to_jaddle_sparse(lp)"
        )
    arrays = {name: np.asarray(getattr(lp, name)) for name in _LP_VECTORS}
    matrices = {}
    for name in _LP_MATRICES:
        A = getattr(lp, name)
        arrays[f"{name}_data"] = np.asarray(A.data)
        arrays[f"{name}_indices"] = np.asarray(A.indices)
        matrices[name] = dict(
            shape=list(A.shape),
            indices_sorted=bool(A.indices_sorted),
            unique_indices=bool(A.unique_indices),
        )
    cones = lp.cones
    meta = dict(
        dtype=np.asarray(lp.c).dtype.name,
        matrices=matrices,
        cones=None
        if cones is None
        else dict(soc=list(cones.soc), psd=list(cones.psd), exp=cones.exp),
    )
    _export.write(path, "lp", meta, arrays)


def load_lp(path, dtype=None):
    """
    Read a ``JaddleLP`` written by ``save_lp``, ready for ``solve()``.

    ``dtype=None`` keeps the saved dtype; a float64 file then needs
    ``jax_enable_x64``. Pass a dtype (e.g. ``jnp.float32``) to convert the
    numbers on loading instead.
    """
    meta, arrays, _ = _export.read(path, "lp")
    if dtype is None:
        dtype = np.dtype(meta["dtype"])
        if dtype.itemsize == 8 and not jax.config.jax_enable_x64:
            raise ValueError(
                f"{path} was saved in {dtype.name}: enable "
                "jax.config.update('jax_enable_x64', True) before loading it, "
                "or pass dtype=jnp.float32 to convert"
            )
    dtype = jnp.dtype(dtype)

    # jax.device_put, not jnp.asarray: the latter compiles a per-shape
    # jit(stage) for every numpy upload.
    def put(name):
        return jax.device_put(arrays[name].astype(dtype))

    def matrix(name):
        info = meta["matrices"][name]
        return jsp.BCOO(
            (put(f"{name}_data"), jax.device_put(arrays[f"{name}_indices"])),
            shape=tuple(info["shape"]),
            indices_sorted=info["indices_sorted"],
            unique_indices=info["unique_indices"],
        )

    cones = meta["cones"]
    return JaddleLP(
        put("c"),
        matrix("A_eq"),
        put("b_eq"),
        matrix("A_ineq"),
        put("b_ineq"),
        put("lower_bounds"),
        put("upper_bounds"),
        cones=None if cones is None else Cones(**cones),
    )


def _highs_model(model, highs_options=None, relax_integrality=True):
    """A ``highspy.Highs`` holding the LP relaxation of ``model``: a path to a
    file HiGHS reads, a ``highspy.Highs`` with a model loaded (used in place),
    a ``highspy.HighsLp``, or a Jaddle ``LP`` / ``JaddleLP``. Output is off
    unless ``highs_options`` (a dict of HiGHS options) turns it on.
    ``relax_integrality=False`` keeps the integer columns (for
    ``jaddle_mip``)."""
    import highspy
    from jaddle import highs_helpers as hh

    highs = model if isinstance(model, highspy.Highs) else highspy.Highs()
    highs.setOptionValue("output_flag", False)
    for key, value in (highs_options or {}).items():
        highs.setOptionValue(key, value)
    if isinstance(model, (str, os.PathLike)):
        hh.read_model(highs, os.fspath(model))
    elif isinstance(model, highspy.HighsLp):
        highs.passModel(model)
    elif isinstance(model, (LP, JaddleLP)):
        highs.passModel(hh.jaddle_lp_to_highs(model))
    elif not isinstance(model, highspy.Highs):
        raise TypeError(f"unsupported model type {type(model).__name__}")
    n = highs.getNumCol()
    if n and relax_integrality:
        highs.changeColsIntegrality(
            n, np.arange(n, dtype=np.int32), np.zeros(n, dtype=np.uint8)
        )
    return highs


def load(
    path,
    presolve=False,
    eliminate_defined_vars=False,
    highs_options=None,
    return_offset=False,
):
    """
    Load an LP from a file into a ``JaddleLP``, ready for ``solve()``.

    ``path`` is any file HiGHS reads (MPS, LP, gzipped or not). Integer
    variables are relaxed: the result is the LP relaxation, in Jaddle's
    standard form (``highs_helpers.rows_to_standard_form`` of the file's
    rows) and the active precision profile's dtype.

    ``presolve=True`` runs HiGHS's presolve and returns the reduced LP
    instead. Its variables and rows are not the file's, and nothing here
    maps a solution back: use ``solve_with_presolve`` for a solution of the
    problem as given. ``eliminate_defined_vars=True`` also runs
    ``presolve.eliminate_defined_variables`` (on the reduced LP when
    ``presolve`` is on, otherwise on the file's). ``highs_options`` (a dict)
    is applied to the HiGHS instance that reads and presolves.

    A ``JaddleLP`` has no objective constant, so the file's constant and
    whatever the reductions fold into it are dropped from the LP;
    ``return_offset=True`` returns ``(lp, offset)``, with ``offset`` to be
    added to ``c @ x``. A maximisation model is returned as the minimisation
    of its negated objective, so ``-(c @ x + offset)`` is its value.

    Raises ``ValueError`` when HiGHS cannot read the file or its presolve
    finds the problem infeasible or unbounded. Presolve may also solve the
    problem outright, leaving an LP with no variables whose ``offset`` is the
    optimal value.
    """
    import highspy
    from jaddle import highs_helpers as hh

    highs = _highs_model(os.fspath(path), highs_options)
    highs_lp = highs.getLp()
    if presolve:
        highs.presolve()
        status = highs.getModelPresolveStatus()
        PS = highspy.HighsPresolveStatus
        if status in (PS.kNullError, PS.kOptionsError):
            raise RuntimeError(f"HiGHS presolve failed: {status.name}")
        if status in (PS.kInfeasible, PS.kUnboundedOrInfeasible):
            raise ValueError(
                f"HiGHS presolve found {os.fspath(path)!r} "
                + (
                    "infeasible"
                    if status == PS.kInfeasible
                    else "unbounded or infeasible"
                )
            )
        highs_lp = highs.getPresolvedLp()
    lp = hh.highs_to_standard_form_sparse(highs_lp)
    offset = float(highs_lp.offset_)
    # HiGHS's presolve already hands back a minimisation.
    if highs_lp.sense_ == highspy.ObjSense.kMaximize:
        lp.c, offset = -lp.c, -offset
    if eliminate_defined_vars:
        from jaddle import presolve as jaddle_presolve

        lp, extra_offset, _ = jaddle_presolve.eliminate_defined_variables(lp)
        offset += extra_offset
    lp = to_jaddle_sparse(lp)
    return (lp, offset) if return_offset else lp


def solve_with_presolve(
    model,
    highs_options=None,
    eliminate_defined_vars=False,
    reduced_solver=None,
    run_crossover=False,
    polish=False,
    repair=True,
    crossover_engine="highs",
    **solve_kwargs,
):
    """
    Presolve with HiGHS, solve the reduced LP with ``solve()``, and map the
    primal-dual solution back to the original problem with HiGHS's postsolve.

    ``model`` is a path to a file HiGHS reads (MPS, LP, ...), a
    ``highspy.Highs`` with a model loaded, a ``highspy.HighsLp``, or a Jaddle
    ``LP`` / ``JaddleLP``. Integer variables are relaxed: Jaddle solves the
    LP relaxation. ``highs_options`` (a dict) is applied to the HiGHS instance
    that presolves; other keyword arguments go to ``solve()``.

    A maximisation model is solved as the minimisation of its negated
    objective. ``"objective"`` is the model's own (maximal) value and
    ``"highs_solution"`` carries HiGHS's duals for the model as given, while
    ``"solution"``'s duals and ``"certificate"`` are the minimisation's.

    ``eliminate_defined_vars=True`` also runs
    ``presolve.eliminate_defined_variables`` on HiGHS's reduced LP (dense
    rows defining an aggregate or hiding the objective, which HiGHS keeps but
    which stall first-order methods: gmut-*, proteindesign*, radiation*). Its
    own postsolve maps the primal and dual back before HiGHS's does.

    ``polish=True`` solves the reduced LP with ``solve_with_polishing``
    instead of ``solve()``, and the result gains its ``"polish"`` dict (absent
    when presolve leaves nothing to solve). ``first_polish_epoch``,
    ``polish_fraction``, ``polish_trigger``, ``polish_ready_factor``,
    ``polish_objective_slack`` and ``tol`` may then be given among the
    keyword arguments. The tolerances keep ``solve()``'s default of 1e-3, not
    ``solve_with_polishing``'s 1e-6, so the flag changes the method and not
    the target.

    ``reduced_solver`` replaces ``solve()`` for the reduced LP with any other
    callable; it is called with ``solve_kwargs`` and must return ``solve()``'s
    result keys. It cannot be combined with ``polish=True``.

    HiGHS's postsolve maps the duals as well as the primal values (no basis
    is needed), so the returned point carries a certificate for the problem
    as given. On neos-1593097 the postsolved pair certified on the original
    LP at the reduced solve's 1e-8 tolerance, with the objective matching
    HiGHS's optimum to 2e-10.

    Postsolve rebuilds eliminated rows' and columns' duals from the reduced
    ones, which is exact at a vertex but can enlarge a first-order solution's
    small dual errors (neos-1593097 at 1e-6: some runs certified on the
    original, one had dual residual 6.6e-5).

    ``repair=True`` (default) then runs ``solve()`` on the original LP, warm
    from the postsolved point, when the reduced solve met its tolerances but
    that point misses them on the original. It usually takes a few epochs
    (ns1830653 at 1e-4: 3, against 12 from a cold start). It stops at what is
    left of ``max_seconds`` and ``max_epochs``, and in any case after
    ``max(50, 2 * epochs)`` epochs, with ``epochs`` the reduced solve's. The
    repaired point is returned only if it certifies; otherwise, or with
    ``repair=False``, the postsolved point is returned as it is, with
    ``"converged"`` False and its residuals in ``"certificate"``. There is no
    repair with ``run_crossover=True``, which returns a vertex.

    ``run_crossover=True`` returns a vertex instead: ``crossover()`` takes
    the reduced solve's point to an optimal basic solution of the reduced
    LP, and HiGHS's postsolve carries that solution and its basis back to
    the original LP, repairing the basis with the simplex method where it
    has to. The result gains ``"basis"``, the ``highspy.HighsBasis`` of the
    original model (``None`` if HiGHS has no valid one), and ``"crossover"``,
    ``crossover()``'s statistics plus ``"postsolve_simplex_iterations"``
    (``None`` when presolve left nothing to cross over).
    ``highs_options`` applies to the crossover too.
    ``crossover_engine`` is ``crossover()``'s ``engine``; the postsolve's
    repair is HiGHS's either way.

    Returns ``solve()``'s dict for the reduced solve, with these keys
    replaced or added:

    * ``"solution"``: a ``SaddleState`` for the original LP in Jaddle's
      standard form (``highs_helpers.rows_to_standard_form`` of the original
      rows; for an ``LP`` input, exactly that LP's rows), or ``None`` when
      presolve settled the problem as infeasible or unbounded.
    * ``"objective"``: the original objective at that point, constant offset
      included.
    * ``"highs_solution"``: the same point in HiGHS's row form for the
      original model, ``col_value``, ``col_dual``, ``row_value``, ``row_dual``.
    * ``"certificate"``: ``evaluate_lp_certificate`` of the original LP at
      the postsolved point (l2 norm, PDLP dual residual, as ``solve()``
      tests), or at the repaired point.
    * ``"repair"``: ``None`` when no repair ran, else its ``"epochs"``,
      ``"seconds"``, ``"stop_reason"`` and ``"repaired"``, whether its point
      certified and is the one returned. ``"epochs"`` and
      ``"solve_seconds"`` stay the reduced solve's.
    * ``"converged"``: whether that certificate meets the requested
      tolerances, i.e. whether the point is certified for the problem as
      given; ``"reduced_converged"`` is the reduced solve's own verdict and
      ``"stop_reason"`` its reason for stopping.
    * ``"presolve"``: HiGHS's presolve status and the sizes before and after.

    The two verdicts can differ, because the tolerances are relative and
    presolve can change the problem's scale. On leo1 presolve substitutes a
    dense objective row (coefficients ~1e7) into the cost, so ‖c‖ grows from
    1 to 3e9: the reduced solve certifies at 1e-6 with reduced costs ~10 in
    absolute terms, which against the original ‖c‖ = 1 is a relative dual
    residual of ~50. The objective still matches HiGHS's optimum to ~1e-8;
    only the dual certificate fails on the original.
    * ``"stop_reason"``: also ``"presolve_infeasible"`` or
      ``"presolve_unbounded_or_infeasible"`` when presolve decides the problem
      (then ``"converged"`` is False), and ``"presolve_solved"`` when it reduces
      the problem to nothing.
    """
    entry_time = time.time()
    _require_no_cones(model, "solve_with_presolve")
    import highspy
    from jaddle import highs_helpers as hh

    polish_kwargs = {}
    if polish:
        if reduced_solver is not None:
            raise ValueError("polish=True and reduced_solver are alternatives")
        reduced_solver = solve_with_polishing
        # solve_with_polishing's own arguments, kept apart from solve()'s.
        polish_kwargs = {
            key: solve_kwargs.pop(key)
            for key in (
                "first_polish_epoch",
                "polish_fraction",
                "polish_trigger",
                "polish_ready_factor",
                "polish_objective_slack",
            )
            if key in solve_kwargs
        }
        # Resolve the tolerances here, so that the reduced solve and the
        # original certificate test the same ones.
        tol = solve_kwargs.pop("tol", 1e-3)
        for key in (
            "primal_feasibility_tolerance",
            "dual_feasibility_tolerance",
            "dual_gap_tolerance",
        ):
            if solve_kwargs.get(key) is None:
                solve_kwargs[key] = tol

    highs = _highs_model(model, highs_options)
    original = highs.getLp()
    maximise = original.sense_ == highspy.ObjSense.kMaximize
    if maximise:
        # Everything below is a minimisation (solve(), the certificate, the
        # dual signs), so work on min -objective in a HiGHS instance of our
        # own; a caller's instance keeps its model.
        original.sense_ = highspy.ObjSense.kMinimize
        original.col_cost_ = -np.asarray(original.col_cost_)
        original.offset_ = -original.offset_
        highs = _highs_model(original, highs_options)
        original = highs.getLp()

    start = time.time()
    highs.presolve()
    presolve_seconds = time.time() - start
    presolve_status = highs.getModelPresolveStatus()
    PS = highspy.HighsPresolveStatus
    if presolve_status in (PS.kNullError, PS.kOptionsError):
        raise RuntimeError(f"HiGHS presolve failed: {presolve_status.name}")
    reduced = highs.getPresolvedLp()
    presolve = {
        "status": presolve_status.name,
        "rows": (original.num_row_, reduced.num_row_),
        "cols": (original.num_col_, reduced.num_col_),
        "seconds": presolve_seconds,
    }

    lp_original = hh.highs_to_standard_form_sparse(original)
    if presolve_status in (PS.kInfeasible, PS.kUnboundedOrInfeasible):
        return {
            "solution": None,
            "converged": False,
            "stop_reason": (
                "presolve_infeasible"
                if presolve_status == PS.kInfeasible
                else "presolve_unbounded_or_infeasible"
            ),
            "objective": None,
            "highs_solution": None,
            "certificate": None,
            "presolve": presolve,
            "repair": None,
            "epochs": 0,
        }

    crossed, reduced_basis = None, None
    if presolve_status == PS.kReducedToEmpty:
        result = {"converged": True, "stop_reason": "presolve_solved", "epochs": 0}
        reduced_solution = highspy.HighsSolution()
        reduced_solution.value_valid = True
        reduced_solution.dual_valid = True
        if run_crossover:
            # Nothing is left to cross over; postsolve builds the basis.
            reduced_basis = highspy.HighsBasis()
            reduced_basis.valid = True
    else:
        lp_reduced = hh.highs_to_standard_form_sparse(reduced)
        lp_solved, elimination = lp_reduced, None
        if eliminate_defined_vars:
            from jaddle import presolve as jaddle_presolve

            lp_solved, _, elimination = jaddle_presolve.eliminate_defined_variables(
                lp_reduced
            )
        result = (reduced_solver or solve)(lp_solved, **polish_kwargs, **solve_kwargs)
        s = result["solution"]
        x = np.asarray(s.primal, dtype=np.float64)
        # solve() may have padded an empty block with one zero row; that row
        # is not one of the solved LP's rows.
        y_eq = np.asarray(s.dual_eq, dtype=np.float64)[: lp_solved.A_eq.shape[0]]
        y_ineq = np.asarray(s.dual_ineq, dtype=np.float64)[: lp_solved.A_ineq.shape[0]]
        if elimination is not None:
            x = elimination.primal(x)
            y_eq, y_ineq = elimination.dual(y_eq, y_ineq)
        presolve["eliminated_defined_vars"] = (
            0 if elimination is None else lp_reduced.c.shape[0] - lp_solved.c.shape[0]
        )
        if run_crossover:
            crossed = crossover(
                lp_reduced,
                SaddleState(primal=x, dual_ineq=y_ineq, dual_eq=y_eq),
                highs_options=highs_options,
                engine=crossover_engine,
            )
            v = crossed.pop("solution")
            del crossed["objective"]  # the reduced LP's, without its offset
            x = np.asarray(v.primal, dtype=np.float64)
            y_eq = np.asarray(v.dual_eq, dtype=np.float64)
            y_ineq = np.asarray(v.dual_ineq, dtype=np.float64)
            if crossed["basis"] is not None:
                reduced_basis = hh.standard_form_basis_to_highs(
                    crossed.pop("basis"),
                    np.asarray(reduced.row_lower_),
                    np.asarray(reduced.row_upper_),
                )
        A = sp.csc_matrix(
            (
                reduced.a_matrix_.value_,
                reduced.a_matrix_.index_,
                reduced.a_matrix_.start_,
            ),
            shape=(reduced.num_row_, reduced.num_col_),
        )
        row_dual = hh.jaddle_duals_to_highs(
            y_eq, y_ineq, np.asarray(reduced.row_lower_), np.asarray(reduced.row_upper_)
        )
        reduced_solution = highspy.HighsSolution()
        reduced_solution.col_value = x
        reduced_solution.row_value = A @ x
        reduced_solution.row_dual = row_dual
        reduced_solution.col_dual = np.asarray(reduced.col_cost_) - A.T @ row_dual
        reduced_solution.value_valid = True
        reduced_solution.dual_valid = True

    if reduced_basis is None:
        postsolve_status = highs.postsolve(reduced_solution)
    else:
        postsolve_status = highs.postsolve(reduced_solution, reduced_basis)
    if postsolve_status == highspy.HighsStatus.kError:
        raise RuntimeError("HiGHS postsolve failed")
    full = highs.getSolution()
    if run_crossover:
        if crossed is not None:
            crossed.pop("basis", None)
            crossed["postsolve_simplex_iterations"] = max(
                int(highs.getInfo().simplex_iteration_count), 0
            )
        basis = highs.getBasis()
        result.update(crossover=crossed, basis=basis if basis.valid else None)
    highs_solution = {
        "col_value": np.asarray(full.col_value),
        "col_dual": np.asarray(full.col_dual),
        "row_value": np.asarray(full.row_value),
        "row_dual": np.asarray(full.row_dual),
    }
    dual_eq, dual_ineq = hh.highs_duals_to_jaddle(
        highs_solution["row_dual"],
        np.asarray(original.row_lower_),
        np.asarray(original.row_upper_),
    )
    solution = SaddleState(
        primal=jnp.asarray(highs_solution["col_value"]),
        dual_ineq=jnp.asarray(dual_ineq),
        dual_eq=jnp.asarray(dual_eq),
    )
    lp_check = __pad_empty_blocks(to_jaddle_sparse(lp_original))

    def certify(point):
        """The original LP's certificate at ``point`` (padded to lp_check's
        rows: an empty block has one zero row), and whether it passes
        ``solve()``'s test on the problem as given."""
        values = evaluate_lp_certificate(
            lp_check,
            point.primal,
            jnp.zeros(lp_check.n_eq).at[: point.dual_eq.size].set(point.dual_eq),
            jnp.zeros(lp_check.A_ineq.shape[0])
            .at[: point.dual_ineq.size]
            .set(point.dual_ineq),
            norm=solve_kwargs.get("termination_norm", "l2"),
            dual_residual=solve_kwargs.get("dual_residual", "pdlp"),
        )
        values = {key: float(value) for key, value in values.items()}
        return values, bool(
            values["relative_primal_feasibility_residual"]
            <= solve_kwargs.get("primal_feasibility_tolerance", 1e-3)
            and values["relative_dual_feasibility_residual"]
            <= solve_kwargs.get("dual_feasibility_tolerance", 1e-3)
            and np.isfinite(values["duality_gap"])
            and values[_GAP_TEST_KEYS[solve_kwargs.get("gap_test", "pdlp")]]
            <= solve_kwargs.get("dual_gap_tolerance", 1e-3)
        )

    certificate, original_certified = certify(solution)
    repaired = None
    if (
        repair
        and not run_crossover
        and result["converged"]
        # primal_stop asks for a primal point only: nothing to certify.
        and result["stop_reason"] != "primal_stall"
        and not original_certified
    ):
        point, repaired = _repair_postsolved(
            lp_check, solution, result["epochs"], entry_time, solve_kwargs
        )
        if point is not None:
            point = SaddleState(
                primal=point.primal,
                dual_ineq=point.dual_ineq[: solution.dual_ineq.size],
                dual_eq=point.dual_eq[: solution.dual_eq.size],
            )
            repaired_certificate, repaired["repaired"] = certify(point)
            if repaired["repaired"]:
                solution, certificate = point, repaired_certificate
                original_certified = True
                A = sp.csc_matrix(
                    (
                        original.a_matrix_.value_,
                        original.a_matrix_.index_,
                        original.a_matrix_.start_,
                    ),
                    shape=(original.num_row_, original.num_col_),
                )
                x = np.asarray(point.primal, dtype=np.float64)
                row_dual = hh.jaddle_duals_to_highs(
                    np.asarray(point.dual_eq, dtype=np.float64),
                    np.asarray(point.dual_ineq, dtype=np.float64),
                    np.asarray(original.row_lower_),
                    np.asarray(original.row_upper_),
                )
                highs_solution = {
                    "col_value": x,
                    "col_dual": np.asarray(original.col_cost_) - A.T @ row_dual,
                    "row_value": A @ x,
                    "row_dual": row_dual,
                }
    if maximise:
        # HiGHS's duals of a maximisation are minus those of min -objective.
        highs_solution["col_dual"] = -highs_solution["col_dual"]
        highs_solution["row_dual"] = -highs_solution["row_dual"]
    result.update(
        solution=solution,
        converged=original_certified,
        reduced_converged=bool(result["converged"]),
        objective=(-1.0 if maximise else 1.0)
        * (
            float(np.asarray(original.col_cost_) @ np.asarray(solution.primal))
            + float(original.offset_)
        ),
        highs_solution=highs_solution,
        certificate=certificate,
        presolve=presolve,
        repair=repaired,
    )
    return result


# ``solve()`` arguments ``solve_with_presolve``'s repair leaves out: they belong
# to the reduced LP, or would end the repair early or off the optimum.
_REPAIR_DROPPED_KWARGS = frozenset(
    {
        "initial_solution",
        "initial_opt_state",
        "k_init",
        "reference_objective",
        "primal_stop",
        "vertex_bias",
        "bound_target",
        "max_epochs",
        "max_seconds",
    }
)


def _repair_postsolved(lp, solution, reduced_epochs, entry_time, solve_kwargs):
    """``solve_with_presolve``'s repair: ``solve()`` on the original ``lp``
    from the postsolved ``solution``, within what is left of the caller's
    budgets. Returns ``(point, report)``, with ``point`` ``None`` when there
    was no budget left or the solve did not converge."""
    report = {"epochs": 0, "seconds": 0.0, "stop_reason": None, "repaired": False}
    accepted = inspect.signature(solve).parameters
    kwargs = {
        key: value
        for key, value in solve_kwargs.items()
        if key in accepted and key not in _REPAIR_DROPPED_KWARGS
    }
    max_epochs = max(50, 2 * int(reduced_epochs))
    if solve_kwargs.get("max_epochs"):
        max_epochs = min(max_epochs, solve_kwargs["max_epochs"] - int(reduced_epochs))
        if max_epochs <= 0:
            return None, {**report, "stop_reason": "max_epochs"}
    if solve_kwargs.get("max_seconds") is not None:
        left = solve_kwargs["max_seconds"] - (time.time() - entry_time)
        if left <= 0:
            return None, {**report, "stop_reason": "time_limit"}
        kwargs["max_seconds"] = left
    start = time.time()
    result = solve(lp, initial_solution=solution, max_epochs=max_epochs, **kwargs)
    report.update(
        epochs=result["epochs"],
        seconds=time.time() - start,
        stop_reason=result["stop_reason"],
    )
    return (result["solution"] if result["converged"] else None), report


def crossover(lp, solution, highs_options=None, host=False, engine="highs"):
    """
    Cross a first-order solution over to a vertex: an optimal basic solution
    of ``lp`` with its basis, computed from ``solution``.

    ``engine`` is ``"highs"`` (default), HiGHS's crossover and simplex, or
    ``"rust"``, the crossover of Jaddle's compiled simplex (experimental; see
    the end). The notes below on snapping and repair are HiGHS's.

    ``lp`` is a Jaddle ``LP`` / ``JaddleLP`` and ``solution`` a ``SaddleState``
    for its rows, e.g. ``solve()``'s. ``highs_options`` (a dict) is applied to
    the HiGHS instance, e.g. ``{"time_limit": 60}``.

    HiGHS's crossover only starts from an exactly complementary pair, which a
    first-order solution never is, so the point is snapped first. A variable
    is put on a bound when its reduced cost points there and exceeds its
    distance from the bound, and its reduced cost is zeroed otherwise. An
    inequality row is active when its dual exceeds its slack, and its dual is
    zeroed otherwise. Rows cannot be snapped, so the crossover runs on a copy
    of the LP whose active rows have their right-hand side moved onto the
    snapped point, and the simplex method then repairs the resulting basis on
    the LP as given. That copy is what keeps the duals in play. On mzzv11
    (HiGHS-presolved, solved to 1e-4) the points of two solves needed 125
    and 6077 repair pivots (0.1 s and 1.2 s for the whole call), against
    29970 and 11761 when rows with any slack lose their dual, 44947 and
    56926 from the primal alone, and 47774 (20 s) for HiGHS's simplex from
    cold. The pivot count varies that much between runs of the same solve.

    HiGHS's crossover (1.14) reads past the end of the starting point on a
    model with two-sided or free rows, so it is always called on Jaddle's
    standard form, which has neither.

    The simplex repair makes the answer exact whatever the quality of
    ``solution``; a looser solution just costs more pivots. If HiGHS rejects
    the starting point the simplex method runs from cold. The repair runs
    with ``simplex_strategy=0`` (the primal simplex from a primal feasible
    basis, the dual otherwise) and Devex dual edge weights, which
    ``highs_options`` can override. On stp3d polished to 1e-8 the crossover's
    basis is primal feasible with a few dozen wrong-sign reduced costs, and
    HiGHS's defaults (dual simplex, exact steepest edge weights) spent 20 s
    of a 27 s call before the first pivot, against 6 s for the call now.
    A basis infeasible both ways is repaired in two stages, the primal
    simplex on relaxed bounds and then the dual, unless ``highs_options``
    sets ``simplex_strategy``.

    The snap ratio (on a bound when the distance is at most the dual) stays
    at 1. Ratios of 0.1, 10 and 100 were each best on some of 16 points from
    8 instances and each many times worse on others (rail01 at 1e-4: 2734
    repair pivots at 1, about 55000 at 0.1 and at 10), and which ratio won
    did not follow the point's accuracy.

    Returns a dict:

    * ``"solution"``: a ``SaddleState`` at the vertex (NumPy arrays with
      ``host=True``, so the call touches no JAX, e.g. on a worker thread;
      JAX arrays otherwise), or ``solution`` unchanged if HiGHS stopped
      without a primal-dual solution.
    * ``"objective"``: ``cᵀx`` there.
    * ``"converged"``: whether HiGHS proved the vertex optimal; ``"status"``
      is its model status (``"kOptimal"``, ``"kTimeLimit"``, ...).
    * ``"basis"``: the ``highspy.HighsBasis`` for
      ``highs_helpers.jaddle_lp_to_highs(lp)`` (the equality rows, then the
      inequality rows), or ``None`` without a valid one.
    * ``"crossover_status"``: HiGHS's verdict on the crossover itself
      (``"kOk"``, ``"kWarning"`` for an imprecise basic solution, ``"kError"``).
    * ``"pushes"``, ``"simplex_iterations"``: crossover pushes and repair
      pivots; ``"seconds"``: the time taken.

    ``engine="rust"`` pushes the duals and then the primal values from the
    point itself, so it needs no snapped copy of the LP. From one Jaddle
    point (tolerance 1e-4) per LP on 14 presolved MIPLIB relaxations, neither
    engine was faster overall: each won on about half, HiGHS by up to 3 times
    and Rust by up to 13, always with the same optimum. On the hardest,
    trento1, Rust ran past 8 s where HiGHS took 6. It returns the same keys;
    ``"pushes"`` counts the pushes that changed the basis.
    Of ``highs_options`` only ``"time_limit"`` applies, and Ctrl-C does not
    interrupt it. It raises ``RuntimeError`` in an install built without the
    compiled kernels.
    """
    if engine not in ("highs", "rust"):
        raise ValueError(f'engine must be "highs" or "rust", not {engine!r}')
    if engine == "rust":
        return _rust_crossover(lp, solution, highs_options, host)

    import highspy
    from jaddle import highs_helpers as hh

    start = time.time()
    _require_no_cones(lp, "crossover")
    model = hh.jaddle_lp_to_highs(lp)
    m_eq = lp.A_eq.shape[0]
    m_ineq = model.num_row_ - m_eq
    A = sp.csc_matrix(
        (model.a_matrix_.value_, model.a_matrix_.index_, model.a_matrix_.start_),
        shape=(model.num_row_, model.num_col_),
    ).tocsr()
    c = np.asarray(model.col_cost_)
    lower, upper = np.asarray(model.col_lower_), np.asarray(model.col_upper_)
    b = np.asarray(model.row_upper_)

    # solve() may have padded an empty block with one zero row.
    y = np.concatenate(
        [
            np.asarray(solution.dual_eq, dtype=np.float64)[:m_eq],
            np.asarray(solution.dual_ineq, dtype=np.float64)[:m_ineq],
        ]
    )
    x = np.clip(np.asarray(solution.primal, dtype=np.float64), lower, upper)
    reduced_cost = c + A.T @ y
    at_lower = (reduced_cost > 0) & np.isfinite(lower) & (x - lower <= reduced_cost)
    at_upper = (reduced_cost < 0) & np.isfinite(upper) & (upper - x <= -reduced_cost)
    x = np.where(at_lower, lower, np.where(at_upper, upper, x))
    col_dual = np.where(at_lower | at_upper | (lower == upper), reduced_cost, 0.0)
    activity = A @ x
    slack = (b - activity)[m_eq:]
    active = (y[m_eq:] > 0) & (slack <= y[m_eq:])
    y[m_eq:] = np.where(active, y[m_eq:], 0.0)
    # HiGHS recomputes the slacks in its own summation order, so the moved
    # right-hand sides sit a rounding margin inside the point.
    moved = m_eq + np.flatnonzero(active & (slack > 0))
    margin = 1e-12 * (1.0 + abs(A[moved]) @ np.abs(x))
    moved_b = b.copy()
    moved_b[moved] = activity[moved] - margin

    start_point = highspy.HighsSolution()
    start_point.col_value = x
    start_point.row_value = activity
    start_point.col_dual = col_dual
    start_point.row_dual = -y
    start_point.value_valid = True
    start_point.dual_valid = True

    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    # Highs.crossover (1.14) segfaults on a large model (stp3d) in a process
    # where HiGHS has not yet run or presolved anything. A run with no model
    # does that initialisation.
    highs.run()
    highs.setOptionValue("presolve", "off")
    # For the repair. HiGHS's default is the dual simplex with exact steepest
    # edge weights, which for a basis that is not the slack one cost a solve
    # per row before the first pivot, and a dual phase 1 when a few reduced
    # costs have the wrong sign. "Choose" takes the primal simplex when the
    # basis is primal feasible, as the crossover's is from an accurate point.
    highs.setOptionValue("simplex_strategy", 0)
    highs.setOptionValue("simplex_dual_edge_weight_strategy", 1)
    for key, value in (highs_options or {}).items():
        highs.setOptionValue(key, value)
    model.row_upper_ = moved_b
    highs.passModel(model)
    crossover_status = highs.crossover(start_point)
    pushes = max(int(highs.getInfo().crossover_iteration_count), 0)
    basis = highs.getBasis()

    model.row_upper_ = b
    highs.passModel(model)
    repair_iterations = 0
    if crossover_status != highspy.HighsStatus.kError and basis.valid:
        highs.setBasis(basis)
        if "simplex_strategy" not in (highs_options or {}):
            repair_iterations = __relaxed_primal_repair(
                highs, lower, upper, np.asarray(model.row_lower_), b
            )
    highs.run()
    status = highs.getModelStatus()
    info = highs.getInfo()
    repair_iterations += max(int(info.simplex_iteration_count), 0)
    vertex = highs.getSolution()
    basis = highs.getBasis()
    if vertex.value_valid and vertex.dual_valid:
        dual_eq, dual_ineq = hh.highs_duals_to_jaddle(
            np.asarray(vertex.row_dual), np.asarray(model.row_lower_), b
        )
        wrap = np.asarray if host else jnp.asarray
        solution = SaddleState(
            primal=wrap(vertex.col_value),
            dual_ineq=wrap(dual_ineq),
            dual_eq=wrap(dual_eq),
        )
    return {
        "solution": solution,
        "objective": float(c @ np.asarray(solution.primal, dtype=np.float64)),
        "converged": status == highspy.HighsModelStatus.kOptimal,
        "status": status.name,
        "basis": basis if basis.valid else None,
        "crossover_status": crossover_status.name,
        "pushes": pushes,
        "simplex_iterations": repair_iterations,
        "seconds": time.time() - start,
    }


def _rust_crossover(lp, solution, highs_options, host):
    """``crossover(engine="rust")``."""
    import highspy
    from jaddle import highs_helpers as hh

    try:
        from jaddle._native import simplex
    except ImportError as error:
        raise RuntimeError(
            'engine="rust" needs Jaddle\'s compiled kernels (rust/)'
        ) from error

    start = time.time()
    _require_no_cones(lp, "crossover")
    model = hh.jaddle_lp_to_highs(lp)
    m_eq = lp.A_eq.shape[0]
    A = sp.csc_matrix(
        (model.a_matrix_.value_, model.a_matrix_.index_, model.a_matrix_.start_),
        shape=(model.num_row_, model.num_col_),
    )
    A.eliminate_zeros()
    A.sort_indices()
    c = np.asarray(model.col_cost_, dtype=np.float64)
    tree = simplex.TreeLp(
        A.shape[0],
        A.shape[1],
        m_eq,
        c,
        np.asarray(model.row_upper_, dtype=np.float64),
        A.indptr,
        A.indices,
        A.data,
    )
    session = simplex.SimplexSession(tree)
    time_limit = (highs_options or {}).get("time_limit", np.inf)
    # solve() may have padded an empty block with one zero row.
    status, x, dual_eq, dual_ineq, basis, pivots, _ = session.crossover(
        np.asarray(model.col_lower_, dtype=np.float64),
        np.asarray(model.col_upper_, dtype=np.float64),
        np.asarray(solution.primal, dtype=np.float64),
        np.asarray(solution.dual_eq, dtype=np.float64)[:m_eq],
        np.asarray(solution.dual_ineq, dtype=np.float64)[: A.shape[0] - m_eq],
        seconds=float(time_limit),
    )
    pushes = session.stats()["push_pivots"]

    highs_basis = None
    if status == "optimal":
        wrap = np.asarray if host else jnp.asarray
        solution = SaddleState(
            primal=wrap(x), dual_ineq=wrap(dual_ineq), dual_eq=wrap(dual_eq)
        )
        codes = highspy.HighsBasisStatus
        table = (codes.kLower, codes.kBasic, codes.kUpper, codes.kZero)
        highs_basis = highspy.HighsBasis()
        highs_basis.col_status = [table[s] for s in basis.col_status.tolist()]
        highs_basis.row_status = [table[s] for s in basis.row_status.tolist()]
        highs_basis.valid = True
    return {
        "solution": solution,
        "objective": float(c @ np.asarray(solution.primal, dtype=np.float64)),
        "converged": status == "optimal",
        "status": {
            "optimal": "kOptimal",
            "infeasible": "kInfeasible",
            "time_limit": "kTimeLimit",
        }.get(status, "kSolveError"),
        "basis": highs_basis,
        "crossover_status": "kOk" if status == "optimal" else "kError",
        "pushes": pushes,
        "simplex_iterations": pivots - pushes,
        "seconds": time.time() - start,
    }


def __relaxed_primal_repair(highs, lower, upper, row_lower, row_upper):
    """
    First stage of ``crossover()``'s repair when the basis set on ``highs`` is
    both primal and dual infeasible; returns the pivots it took (0 when the
    basis is infeasible in at most one way, and nothing is done).

    From such a basis HiGHS runs a dual phase 1, which can take tens of
    thousands of pivots to remove a handful of infeasibilities. Instead the
    bounds the basic solution violates are relaxed onto it, which makes the
    basis primal feasible, the primal simplex is run to a basis that is dual
    feasible, and the bounds are put back. Dual feasibility does not depend on
    the bounds' values, so the caller's run can finish with the dual simplex,
    which this sets. At a snap ratio of 1, in repair pivots without and with:
    stp3d (polished) 9996 and 10, sct1 (polished) 622 and 13, rail01 (1e-4)
    12635 and 2734, mzzv11 (1e-4) 15871 and 11134, momentum1 (1e-4) 848 and
    1142.
    """
    _, iteration_limit = highs.getOptionValue("simplex_iteration_limit")
    # A run without pivots, for the basic solution and its infeasibilities.
    highs.setOptionValue("simplex_iteration_limit", 0)
    highs.run()
    highs.setOptionValue("simplex_iteration_limit", iteration_limit)
    info = highs.getInfo()
    if info.num_primal_infeasibilities <= 0 or info.num_dual_infeasibilities <= 0:
        return 0
    point = highs.getSolution()
    x, activity = np.asarray(point.col_value), np.asarray(point.row_value)
    cols = np.flatnonzero((x < lower) | (x > upper)).astype(np.int32)
    rows = np.flatnonzero((activity < row_lower) | (activity > row_upper)).astype(
        np.int32
    )
    if cols.size:
        highs.changeColsBounds(
            cols.size, cols, np.minimum(lower, x)[cols], np.maximum(upper, x)[cols]
        )
    if rows.size:
        highs.changeRowsBounds(
            rows.size,
            rows,
            np.minimum(row_lower, activity)[rows],
            np.maximum(row_upper, activity)[rows],
        )
    highs.setOptionValue("simplex_strategy", 4)
    highs.run()
    iterations = max(int(highs.getInfo().simplex_iteration_count), 0)
    if cols.size:
        highs.changeColsBounds(cols.size, cols, lower[cols], upper[cols])
    if rows.size:
        highs.changeRowsBounds(rows.size, rows, row_lower[rows], row_upper[rows])
    highs.setOptionValue("simplex_strategy", 1)
    return iterations


# %%
def to_jaddle_sparse(lp: LP):
    """Convert an ``LP`` of NumPy and SciPy sparse arrays to a ``JaddleLP``.

    The vectors become JAX arrays and the constraint matrices JAX ``BCOO``
    sparse arrays, all in the dtype of the active precision profile (see
    ``jaddle_optimisers.configure_jax``), but at least float32: under the
    float16 profile only the scaled copy ``solve`` iterates on is stored in
    float16, since raw coefficients and objectives overflow its range
    (65504). ``solve`` converts an ``LP`` itself;
    call this to get at the ``JaddleLP``, e.g. for its ``values()``.

    It also runs on traced numbers (inside ``make_solver``'s ``build_lp``).
    A matrix's sparsity pattern is then read from whatever does not depend on
    the traced values: a SciPy or concrete matrix keeps its nonzeros, a JAX
    ``BCOO`` its stored entries, and a dense matrix that is itself traced
    stores every entry.

    Args:
        lp: The LP to convert.

    Returns:
        JaddleLP: The same LP on the device.
    """
    _, float_dtype = __profile_dtypes()

    lp_jax = JaddleLP(
        jnp.asarray(lp.c, dtype=float_dtype),
        __to_bcoo(lp.A_eq, float_dtype),
        jnp.asarray(lp.b_eq, dtype=float_dtype),
        __to_bcoo(lp.A_ineq, float_dtype),
        jnp.asarray(lp.b_ineq, dtype=float_dtype),
        jnp.asarray(lp.lower_bounds, dtype=float_dtype),
        jnp.asarray(lp.upper_bounds, dtype=float_dtype),
        cones=getattr(lp, "cones", None),
    )
    return lp_jax


def __to_bcoo(A, dtype):
    """``A`` (SciPy sparse, dense, or ``BCOO``; the numbers possibly traced)
    as a sorted, deduplicated ``BCOO`` with ``dtype`` data."""
    if isinstance(A, jsp.BCOO):
        indices = np.asarray(A.indices)
        if isinstance(A.indices, jax.core.Tracer):
            raise ValueError(
                "to_jaddle_sparse: a BCOO's indices must not depend on traced values"
            )
        data = jnp.asarray(A.data, dtype)
        # Sort and merge duplicates: the grouping is found on the host, the
        # sums on the device (so traced data works).
        _, n = A.shape
        keys, inverse = np.unique(
            indices[:, 0].astype(np.int64) * n + indices[:, 1], return_inverse=True
        )
        data = jax.ops.segment_sum(data, inverse.ravel(), num_segments=keys.size)
        indices = np.column_stack([keys // n, keys % n]).astype(np.int32)
    elif isinstance(A, jax.core.Tracer):
        # A dense matrix that depends on the traced values: no structural
        # zeros are known, so every entry is stored.
        m, n = A.shape
        rows, cols = np.divmod(np.arange(m * n), n)
        indices = np.column_stack([rows, cols]).astype(np.int32)
        data = A.reshape(-1).astype(dtype)
    else:
        if not sp.issparse(A):
            A = np.asarray(A)
        return __scipy_to_bcoo(A, dtype)
    return jsp.BCOO(
        (data, jax.device_put(indices)),
        shape=A.shape,
        indices_sorted=True,
        unique_indices=True,
    )


def lp_summary_statistics(lp: LP):
    """Print an LP's dimensions, nonzero counts and coefficient ranges.

    The ranges of ``A_eq`` and ``A_ineq`` cover their stored entries and zero.
    Extreme or widely spread coefficients are the usual cause of a slow or
    stalled solve, so this is the first thing to check when an instance
    misbehaves.

    Args:
        lp: The LP to summarise.
    """
    num_vars = lp.num_variables()
    num_eq = lp.num_eq_constraints()
    num_ineq = lp.num_ineq_constraints()

    if lp.A_eq.data.size > 0:
        min_A_eq = np.minimum(np.min(lp.A_eq.data), 0.0)
        max_A_eq = np.maximum(np.max(lp.A_eq.data), 0.0)
        min_b_eq = np.min(lp.b_eq)
        max_b_eq = np.max(lp.b_eq)
        num_nnz_A_eq = lp.A_eq.data.size
    else:
        min_A_eq = None
        max_A_eq = None
        min_b_eq = None
        max_b_eq = None
        num_nnz_A_eq = None

    if lp.A_ineq.data.size > 0:
        min_A_ineq = np.minimum(np.min(lp.A_ineq.data), 0.0)
        max_A_ineq = np.maximum(np.max(lp.A_ineq.data), 0.0)
        min_b_ineq = np.min(lp.b_ineq)
        max_b_ineq = np.max(lp.b_ineq)
        num_nnz_A_ineq = lp.A_ineq.data.size
    else:
        min_A_ineq = None
        max_A_ineq = None
        min_b_ineq = None
        max_b_ineq = None
        num_nnz_A_ineq = None

    min_c = np.min(lp.c)
    max_c = np.max(lp.c)

    print("--------------------------------")
    print("LP Summary Statistics")
    print("--------------------------------")
    print(f"Number of variables: {num_vars}")
    print(f"Number of equality constraints: {num_eq}")
    print(f"Number of inequality constraints: {num_ineq}")
    print(f"Number of nonzeros in A_eq: {num_nnz_A_eq}")
    print(f"Number of nonzeros in A_ineq: {num_nnz_A_ineq}")
    print(f"[Min, Max] of c: [{min_c}, {max_c}]")
    print(f"[Min, Max] of A_eq: [{min_A_eq}, {max_A_eq}]")
    print(f"[Min, Max] of b_eq: [{min_b_eq}, {max_b_eq}]")
    print(f"[Min, Max] of A_ineq: [{min_A_ineq}, {max_A_ineq}]")
    print(f"[Min, Max] of b_ineq: [{min_b_ineq}, {max_b_ineq}]")
    print("----------------------------------------------")


# %%


def __convert_to_scipy(jsp_mat: jsp.BCOO) -> sp.csc_matrix:
    data = np.array(jsp_mat.data)
    indices = np.array(jsp_mat.indices)
    row, col = indices[:, 0], indices[:, 1]

    return sp.csc_matrix((data, (row, col)), shape=jsp_mat.shape)


def __profile_dtypes():
    """Resolve the active precision profile's float width.

    Returns ``(float_dtype, compute_dtype)``. ``float_dtype`` is the profile
    width: float64 (x64, PDLP-style double precision), float32, or float16;
    float64 requires x64 to be enabled (otherwise JAX silently truncates and
    spams warnings), so it falls back to float32 when x64 is off.
    ``compute_dtype`` is at least float32 -- scaling never runs in half
    precision, and scipy.sparse cannot hold float16 anyway.
    """
    float_dtype = jo.jaddle_dtype()
    if float_dtype == jnp.float64 and not jax.config.jax_enable_x64:
        float_dtype = jnp.float32
    return float_dtype, jnp.promote_types(float_dtype, jnp.float32)


def _model_dtype():
    """The dtype ``to_jaddle_sparse`` stores an LP's numbers in."""
    return __profile_dtypes()[0]


def __pad_empty_blocks(lp):
    """Give an empty constraint block a single all-zero row (``0 = 0`` /
    ``0 <= 0``) so downstream code never sees a zero-size constraint class.

    Returns a new LP of the caller's kind (scipy ``LP`` or ``JaddleLP``) when
    padding is needed, else ``lp`` itself; the caller's object is never modified.
    """
    if lp.A_eq.shape[0] > 0 and lp.A_ineq.shape[0] > 0:
        return lp
    n = lp.c.shape[0]

    if isinstance(lp, JaddleLP):

        def zero_row(like):
            return jsp.BCOO(
                (
                    jnp.zeros(0, like.data.dtype),
                    jnp.zeros((0, 2), like.indices.dtype),
                ),
                shape=(1, n),
                indices_sorted=True,
                unique_indices=True,
            )

        def zero_rhs(like):
            return jnp.zeros(1, like.dtype)

    else:

        def zero_row(like):
            return sp.csr_matrix((1, n), dtype=like.dtype)

        def zero_rhs(like):
            return np.zeros(1, np.asarray(like).dtype)

    A_eq, b_eq, A_ineq, b_ineq = lp.A_eq, lp.b_eq, lp.A_ineq, lp.b_ineq
    if A_eq.shape[0] == 0:
        A_eq, b_eq = zero_row(A_eq), zero_rhs(b_eq)
    if A_ineq.shape[0] == 0:
        A_ineq, b_ineq = zero_row(A_ineq), zero_rhs(b_ineq)
    return type(lp)(
        lp.c, A_eq, b_eq, A_ineq, b_ineq, lp.lower_bounds, lp.upper_bounds, lp.cones
    )


def __scipy_to_bcoo(A, dtype):
    """Sorted, deduplicated BCOO of the scipy matrix ``A`` with ``dtype`` data
    (see ``jaddle_basic_types.scipy_to_bcoo``: built on the host, no compiles)."""
    return scipy_to_bcoo(A, dtype)


def __equilibrate(
    absdata,
    row_idx,
    col_idx,
    row_scale,
    col_scale,
    max_iter,
    use_max,
    clip_bounds,
    threshold,
    col_group=None,
    num_groups=None,
):
    """Run ``max_iter`` Sinkhorn-Ruiz equilibration sweeps from the given scales.

    ``use_max=True`` gives the L-infinity (Ruiz) norm via ``segment_max``;
    ``use_max=False`` gives the L1 (Pock-Chambolle) norm via ``segment_sum``.
    Row/col norms of ``D_r M D_c`` factor as ``row_scale * reduce(|M| * col_scale)``
    so the scaled matrix is never rematerialised -- each sweep is two gathers and
    two segmented reductions over the nnz. Starting from non-unit scales
    therefore continues an earlier pass on the already-scaled matrix, returning
    the product of the incoming scales and this pass's updates. The
    empty-row/col guard is implicit: absent segments yield the reduction
    identity (0 for ``segment_sum``, -inf for ``segment_max``), which the
    ``<= threshold -> 1.0`` clamp maps to a unit (no-op) scale either way.

    ``col_group`` (one id per column, ``num_groups`` ids) ties columns: each
    group's columns get its largest norm, so a group that starts with one
    scale keeps one scale. Cone blocks are groups, since only a uniform
    scaling maps a cone to itself.
    """
    lo, hi = clip_bounds
    n_rows, n_cols = row_scale.shape[0], col_scale.shape[0]

    def reduce_segments(vals, seg, num):
        if use_max:
            return jax.ops.segment_max(vals, seg, num_segments=num)
        return jax.ops.segment_sum(vals, seg, num_segments=num)

    def body(_, carry):
        row_scale, col_scale = carry
        # Simultaneous (Jacobi) update: both norms are taken from the SAME
        # incoming (row_scale, col_scale), matching Ruiz/Pock-Chambolle and
        # PDLP. A sequential (Gauss-Seidel) update — col norms of the already
        # row-rescaled matrix — voids the PC single-pass guarantee
        # ||D_r^1/2 A D_c^1/2||_2 <= 1 (e.g. [[2]] -> 2^(1/4)).
        row_norms = reduce_segments(absdata * col_scale[col_idx], row_idx, n_rows)
        row_norms = row_norms * row_scale
        row_norms = jnp.where(row_norms <= threshold, 1.0, row_norms)

        col_norms = reduce_segments(absdata * row_scale[row_idx], col_idx, n_cols)
        col_norms = col_norms * col_scale
        col_norms = jnp.where(col_norms <= threshold, 1.0, col_norms)
        if col_group is not None:
            col_norms = jax.ops.segment_max(
                col_norms, col_group, num_segments=num_groups
            )[col_group]

        row_scale = row_scale * jnp.clip(1.0 / jnp.sqrt(row_norms), lo, hi)
        col_scale = col_scale * jnp.clip(1.0 / jnp.sqrt(col_norms), lo, hi)
        return row_scale, col_scale

    return jax.lax.fori_loop(0, max_iter, body, (row_scale, col_scale))


def _cone_groups(cones, n):
    """``__scale_problem_jax``'s column-tying arguments for ``cones``."""
    if not cones:
        return {}
    groups = cones.column_groups(n)
    return dict(col_group=jnp.asarray(groups), num_groups=int(groups[-1]) + 1)


def __nonzero_or_one(x):
    return jnp.where(x > 0, x, 1.0)


@functools.partial(
    jax.jit,
    static_argnames=(
        "ruiz_iter",
        "pc_iter",
        "clip_bounds",
        "augmented",
        "scaled_objective",
        "scaled_rhs",
        "num_groups",
        "out_dtype",
    ),
)
def __scale_problem_jax(
    eq_data,
    eq_idx,
    ineq_data,
    ineq_idx,
    c,
    b_eq,
    b_ineq,
    lower_bounds,
    upper_bounds,
    threshold,
    augmented_weight,
    cost_col_floor,
    *,
    ruiz_iter,
    pc_iter,
    clip_bounds,
    augmented,
    scaled_objective,
    scaled_rhs,
    col_group=None,
    num_groups=None,
    a_data_in=None,
    a_idx_in=None,
    at_data_in=None,
    at_idx_in=None,
    out_dtype=None,
):
    """Device-side body of ``scale_problem``: equilibrate, then apply the scales.

    Takes the BCOO data/indices of ``A_eq``/``A_ineq`` plus the LP vectors and
    returns ``(row_scale, col_scale, eq_data, ineq_data, c, b_eq, b_ineq,``
    ``lower_bounds, upper_bounds, c_max)``, all scaled. The sparsity pattern is
    unchanged by diagonal scaling, so the callers reuse the input indices.

    ``col_group``/``num_groups`` (from ``Cones.column_groups``) keep the
    column scale uniform on each cone block; ``None`` for a plain LP.
    """
    n_eq = b_eq.shape[0]
    m, n = n_eq + b_ineq.shape[0], c.shape[0]
    b = jnp.concatenate([b_eq, b_ineq])

    # [A_eq; A_ineq] as flat COO, ineq rows offset below the eq block.
    a_row = jnp.concatenate([eq_idx[:, 0], ineq_idx[:, 0] + n_eq])
    a_col = jnp.concatenate([eq_idx[:, 1], ineq_idx[:, 1]])
    a_data = jnp.concatenate([eq_data, ineq_data])

    if augmented:
        # |[[A, b], [w c^T/||c||_inf, 0]]|: b is column n, the cost row is row m.
        # ``augmented_weight`` (w) scales the cost row's participation,
        # interpolating between the two endpoints for a single-dense-big-M-row
        # instance like germanrr: the big-M magnitude is conserved and Ruiz can
        # only decide whether it lands in the matrix or in the cost vector
        # (their product ``matrix_ratio * c_max`` is invariant ~= sqrt of the
        # raw big-M ratio). 1.0 is full augmented (cost stays O(1), matrix
        # keeps the residual big-M spread); ->0 approaches A-only Ruiz (matrix
        # flattens, cost blows up). An intermediate value (~1e-3..1e-2 on
        # germanrr) balances the two. No effect without a big-M row.
        # Zero b/c entries are stored but inert: they add 0 to an L1 sum, can't
        # lift an L-inf max above a real entry, and an all-zero row/col still
        # hits the <= threshold -> 1.0 clamp.
        c_norm = __nonzero_or_one(jnp.max(jnp.abs(c), initial=0.0))
        absdata = jnp.abs(jnp.concatenate([a_data, b, augmented_weight * c / c_norm]))
        row_idx = jnp.concatenate(
            [a_row, jnp.arange(m, dtype=a_row.dtype), jnp.full(n, m, a_row.dtype)]
        )
        col_idx = jnp.concatenate(
            [a_col, jnp.full(m, n, a_col.dtype), jnp.arange(n, dtype=a_col.dtype)]
        )
        n_rows, n_cols = m + 1, n + 1
        if col_group is not None:
            # The b column is a group of its own.
            col_group = jnp.concatenate(
                [col_group, jnp.full(1, num_groups, col_group.dtype)]
            )
            num_groups = num_groups + 1
    else:
        absdata, row_idx, col_idx = jnp.abs(a_data), a_row, a_col
        n_rows, n_cols = m, n

    ones_r = jnp.ones(n_rows, dtype=absdata.dtype)
    ones_c = jnp.ones(n_cols, dtype=absdata.dtype)
    row_scale, col_scale = __equilibrate(
        absdata,
        row_idx,
        col_idx,
        ones_r,
        ones_c,
        ruiz_iter,
        True,
        clip_bounds,
        threshold,
        col_group,
        num_groups,
    )

    if augmented:
        # PC equilibrates the augmented matrix of the Ruiz-SCALED LP, whose b
        # column and cost row are rebuilt from the scaled vectors rather than
        # carrying Ruiz's appended row/col scales: the b column is D_r b (col
        # scale 1) and the cost row is re-normalised to w (c∘d_c)/||c∘d_c||_inf.
        # Continuing from the Ruiz scales reproduces that by resetting the
        # appended col scale to 1 and choosing the appended row scale so that
        # |w c_j / c_norm| · row_scale[m] · d_c,j equals the re-normalised row.
        c_ruiz = __nonzero_or_one(jnp.max(jnp.abs(c * col_scale[:n]), initial=0.0))
        row_scale = row_scale.at[m].set(c_norm / c_ruiz)
        col_scale = col_scale.at[n].set(1.0)

    row_scale, col_scale = __equilibrate(
        absdata,
        row_idx,
        col_idx,
        row_scale,
        col_scale,
        pc_iter,
        False,
        clip_bounds,
        threshold,
        col_group,
        num_groups,
    )
    dr, dc = row_scale[:m], col_scale[:n]

    # Apply D_r A D_c directly to the stored nonzeros.
    eq_data = eq_data * dr[eq_idx[:, 0]] * dc[eq_idx[:, 1]]
    ineq_data = ineq_data * dr[n_eq + ineq_idx[:, 0]] * dc[ineq_idx[:, 1]]
    c = c * dc
    b = b * dr
    lower_bounds = lower_bounds / dc
    upper_bounds = upper_bounds / dc

    # --- Objective/RHS constant normalisation second (on equilibrated c/b) ----
    if scaled_objective:
        # Normalise by the ||c||_inf of the EQUILIBRATED cost so the constant is
        # measured in scaled space. Returned as `c_max` and multiplied back
        # through at every unscaling site (objective, duals).
        c_max = __nonzero_or_one(jnp.max(jnp.abs(c), initial=0.0))
        c = c / c_max
    else:
        c_max = jnp.ones((), dtype=c.dtype)

    if scaled_rhs:
        # Rescale every row (both A's row and b's entry) by the SAME global
        # scalar ||b||_inf of the EQUILIBRATED RHS. Dividing a whole row of Ax=b
        # by a nonzero constant doesn't change its feasible set, so this is free
        # — unlike scaling b alone, which would change the constraint. Folded
        # into dr (not a separate c_max-style constant) so every existing
        # true-units unscaling site (b_norm, constraint_bound, the final dual
        # output rescale) picks it up automatically with no further threading.
        b_max = __nonzero_or_one(jnp.max(jnp.abs(b), initial=0.0))
        eq_data = eq_data / b_max
        ineq_data = ineq_data / b_max
        b = b / b_max
        dr = dr / b_max

    # --- Cost-pinned column floor (after both normalisations) -----------------
    # Augmented Ruiz lets the cost entry set a costed column's scale. When the
    # column's matrix entries are tiny next to its cost, the scaled variable
    # must take a huge value at the optimum and PDHG crawls towards it
    # (fhnw-binschedule0: min z over z >= load_k(x), dense load rows squashed to
    # ~1e-4, z_s* ~ 1.7e4 at 99.8% of ||x_s*||). Rescale such columns so their
    # largest matrix entry is 1; c and the bounds ride along, c_max is
    # untouched. Costed columns only: the same floor on every column fires on
    # half of binschedule0's columns and collapses the step size.
    a_col_all = jnp.concatenate([eq_idx[:, 1], ineq_idx[:, 1]])
    col_max = (
        jnp.zeros(n, dtype=c.dtype)
        .at[a_col_all]
        .max(jnp.abs(jnp.concatenate([eq_data, ineq_data])))
    )
    pinned = (c != 0.0) & (col_max > threshold) & (col_max < cost_col_floor)
    if col_group is not None:
        # Cone columns (groups of more than one column) keep their tied scale.
        group_size = jax.ops.segment_sum(
            jnp.ones(n, jnp.int32), col_group[:n], num_segments=num_groups
        )
        pinned = pinned & (group_size[col_group[:n]] == 1)
    col_boost = jnp.where(
        pinned,
        jnp.minimum(1.0 / jnp.where(pinned, col_max, 1.0), clip_bounds[1]),
        1.0,
    )
    eq_data = eq_data * col_boost[eq_idx[:, 1]]
    ineq_data = ineq_data * col_boost[ineq_idx[:, 1]]
    c = c * col_boost
    lower_bounds = lower_bounds / col_boost
    upper_bounds = upper_bounds / col_boost
    dc = dc * col_boost

    if a_data_in is not None:
        # Scale the fused A and Aᵀ nonzeros directly on device using the final
        # (dr, dc) scales (which already fold in 1/b_max and col_boost),
        # avoiding a host round-trip and SciPy transpose sort in scale_problem.
        a_scaled = (
            a_data_in.astype(c.dtype) * dr[a_idx_in[:, 0]] * dc[a_idx_in[:, 1]]
        )
        at_scaled = (
            at_data_in.astype(c.dtype) * dc[at_idx_in[:, 0]] * dr[at_idx_in[:, 1]]
        )
        dt = out_dtype if out_dtype is not None else c.dtype
        return (
            dr,
            dc,
            eq_data.astype(dt),
            ineq_data.astype(dt),
            c.astype(dt),
            b[:n_eq].astype(dt),
            b[n_eq:].astype(dt),
            b.astype(dt),
            lower_bounds.astype(dt),
            upper_bounds.astype(dt),
            c_max,
            a_scaled.astype(dt),
            at_scaled.astype(dt),
        )

    return (
        dr,
        dc,
        eq_data,
        ineq_data,
        c,
        b[:n_eq],
        b[n_eq:],
        lower_bounds,
        upper_bounds,
        c_max,
    )


@functools.partial(jax.jit, static_argnums=(2, 3))
def _split_scales(row_scale, col_scale, n_eq, dtype):
    """Split ``row_scale`` into ``(ineq, eq)`` and cast all three on device."""
    row_scale = jnp.asarray(row_scale)
    col_scale = jnp.asarray(col_scale)
    return (
        row_scale[n_eq:].astype(dtype),
        row_scale[:n_eq].astype(dtype),
        col_scale.astype(dtype),
    )


def scale_problem(
    lp,
    ruiz_iter=40,
    pc_iter=1,
    threshold=1e-8,
    clip_bounds=(1e-6, 1e6),
    augmented=True,
    augmented_weight=1.0,
    scaled_objective=True,
    scaled_rhs=True,
    cost_col_floor=1e-2,
):
    """
    Applies Ruiz+PC scaling to an LP in standard form with sparse matrices:
        min c^T x
        s.t. A_eq x = b_eq
             A_ineq x <= b_ineq
             lower_bounds <= x <= upper_bounds
    ``lp`` is a ``JaddleLP`` or a scipy-backed ``LP``. Returns the scaled
    ``JaddleLP``, row_scaling (length m), col_scaling (length n) as device
    arrays, and the objective constant ``c_max``.

    ``augmented`` selects what is equilibrated:
      * ``True`` (default): the augmented ``[[A, b], [c^T, 0]]`` so cost and RHS
        information also drive the equilibration.
      * ``False`` (PDLP-style): ``A`` alone, with ``b``/``c`` riding the
        resulting row/col scales. It froze momentum1's primal and broke boeing
        once the relative convergence test + true-units norm fixes were in.

    ``ruiz_iter`` L-infinity (Ruiz) sweeps run first, then ``pc_iter`` L1
    (Pock-Chambolle) sweeps continue from the Ruiz scales.

    Ordering (PDLP convention): equilibration (Ruiz + PC) runs FIRST, on the raw
    ``c``/``b``, so the appended cost row / RHS column of the augmented matrix
    carry their true magnitudes into the sweeps. The objective/RHS constant
    normalisation (``c_max``/``b_max``) is applied AFTERWARDS, to the already
    equilibrated ``c``/``b``. Doing the constant normalisation first would feed
    pre-flattened ``c``/``b`` into the augmented equilibration and change the
    resulting row/col scales; PDLP equilibrates, then rescales objective and RHS.

    ``cost_col_floor``: a costed column whose largest scaled matrix entry is
    below this floor is rescaled so that entry becomes 1 (its cost and bounds
    rescale with it). Under augmented Ruiz such a column's scale is pinned by
    its cost, which leaves the variable huge in scaled units (an epigraph
    ``min z, z >= a_k.x`` over dense rows, fhnw-binschedule0). ``0`` disables.

    Everything runs on device in one jitted call: the matrix never round-trips
    through scipy (that plumbing was ~95% of the old host-side pipeline's time,
    ~1 s on scpm1 vs ~50 ms for the sweeps themselves).
    """
    float_dtype, compute_dtype = __profile_dtypes()
    is_jaddle = isinstance(lp, JaddleLP)
    if is_jaddle:
        A_eq, A_ineq = lp.A_eq, lp.A_ineq
    else:
        # Convert at the compute width rather than the profile width, so a
        # float16 profile can't overflow raw big-M coefficients before scaling
        # brings them down.
        A_eq = __scipy_to_bcoo(lp.A_eq, compute_dtype)
        A_ineq = __scipy_to_bcoo(lp.A_ineq, compute_dtype)

    def vec(v):
        return jnp.asarray(v, dtype=compute_dtype)

    if is_jaddle:
        (
            dr,
            dc,
            eq_data,
            ineq_data,
            c,
            b_eq,
            b_ineq,
            b_fused,
            lb,
            ub,
            c_max,
            a_scaled,
            at_scaled,
        ) = __scale_problem_jax(
            A_eq.data.astype(compute_dtype),
            A_eq.indices,
            A_ineq.data.astype(compute_dtype),
            A_ineq.indices,
            vec(lp.c),
            vec(lp.b_eq),
            vec(lp.b_ineq),
            vec(lp.lower_bounds),
            vec(lp.upper_bounds),
            threshold,
            augmented_weight,
            cost_col_floor,
            ruiz_iter=ruiz_iter,
            pc_iter=pc_iter,
            clip_bounds=tuple(clip_bounds),
            augmented=augmented,
            scaled_objective=scaled_objective,
            scaled_rhs=scaled_rhs,
            a_data_in=lp.A.data,
            a_idx_in=lp.A.indices,
            at_data_in=lp.A_T.data,
            at_idx_in=lp.A_T.indices,
            out_dtype=jnp.dtype(float_dtype),
            **_cone_groups(lp.cones, lp.c.shape[0]),
        )

        def rebuild_same(data, like):
            return jsp.BCOO(
                (data, like.indices),
                shape=like.shape,
                indices_sorted=like.indices_sorted,
                unique_indices=like.unique_indices,
            )

        lp_scaled = object.__new__(JaddleLP)
        lp_scaled.c = c
        lp_scaled.b_eq = b_eq
        lp_scaled.b_ineq = b_ineq
        lp_scaled.b = b_fused
        lp_scaled.lower_bounds = lb
        lp_scaled.upper_bounds = ub
        lp_scaled.A_eq = rebuild_same(eq_data, A_eq)
        lp_scaled.A_ineq = rebuild_same(ineq_data, A_ineq)
        lp_scaled.A = rebuild_same(a_scaled, lp.A)
        lp_scaled.A_T = rebuild_same(at_scaled, lp.A_T)
        lp_scaled.n_eq = lp.n_eq
        lp_scaled.cones = lp.cones
        lp_scaled._order = lp._order
        lp_scaled._order_T = lp._order_T
        return lp_scaled, dr, dc, float(c_max)

    dr, dc, eq_data, ineq_data, c, b_eq, b_ineq, lb, ub, c_max = __scale_problem_jax(
        A_eq.data.astype(compute_dtype),
        A_eq.indices,
        A_ineq.data.astype(compute_dtype),
        A_ineq.indices,
        vec(lp.c),
        vec(lp.b_eq),
        vec(lp.b_ineq),
        vec(lp.lower_bounds),
        vec(lp.upper_bounds),
        threshold,
        augmented_weight,
        cost_col_floor,
        ruiz_iter=ruiz_iter,
        pc_iter=pc_iter,
        clip_bounds=tuple(clip_bounds),
        augmented=augmented,
        scaled_objective=scaled_objective,
        scaled_rhs=scaled_rhs,
        **_cone_groups(lp.cones, lp.c.shape[0]),
    )

    def rebuild(data, like):
        return jsp.BCOO(
            (data.astype(float_dtype), like.indices),
            shape=like.shape,
            indices_sorted=like.indices_sorted,
            unique_indices=like.unique_indices,
        )

    lp_scaled = JaddleLP(
        c.astype(float_dtype),
        rebuild(eq_data, A_eq),
        b_eq.astype(float_dtype),
        rebuild(ineq_data, A_ineq),
        b_ineq.astype(float_dtype),
        lb.astype(float_dtype),
        ub.astype(float_dtype),
        cones=lp.cones,
    )
    return lp_scaled, dr, dc, float(c_max)


def project_onto_eq(lp: JaddleLP, primal: jnp.ndarray, tol=1e-6) -> jnp.ndarray:
    """
    Projects a primal solution onto the equality constraints using JAX GMRES.

    Solves: min ||x - primal||_2 s.t. A_eq @ x = b_eq

    Args:
        lp: Linear program with equality constraints
        primal: Candidate primal solution to project
        tol: Tolerance for GMRES convergence

    Returns:
        Projected primal solution satisfying A_eq @ x = b_eq
    """

    # Solve normal equations: A_eq^T @ A_eq @ delta = A_eq^T @ (b_eq - A_eq @ primal)

    A_eq_T = lp.A_eq.transpose()

    residual = lp.b_eq - spmv(lp.A_eq, primal)

    def matvec(v):
        return spmv(A_eq_T, spmv(lp.A_eq, v))

    delta, info = gmres(matvec, spmv(A_eq_T, residual), tol=tol)

    if info != 0:
        print(f"GMRES did not converge (info={info})")

    return primal + delta


def _highs_ipm_leg(highs):
    """Run an interior-point solve (HiGHS, with its crossover if enabled) on
    ``highs`` and return the leg's result in ``solve_with_presolve``'s keys."""
    import highspy
    from jaddle import highs_helpers as hh

    highs.run()
    status = highs.getModelStatus()
    result = {
        "converged": status == highspy.HighsModelStatus.kOptimal,
        "stop_reason": status.name,
    }
    if not result["converged"]:
        return result
    lp = highs.getLp()
    full = highs.getSolution()
    dual_eq, dual_ineq = hh.highs_duals_to_jaddle(
        np.asarray(full.row_dual), np.asarray(lp.row_lower_), np.asarray(lp.row_upper_)
    )
    result.update(
        solution=SaddleState(
            primal=jnp.asarray(full.col_value),
            dual_ineq=jnp.asarray(dual_ineq),
            dual_eq=jnp.asarray(dual_eq),
        ),
        objective=highs.getInfo().objective_function_value,
        highs_solution={
            "col_value": np.asarray(full.col_value),
            "col_dual": np.asarray(full.col_dual),
            "row_value": np.asarray(full.row_value),
            "row_dual": np.asarray(full.row_dual),
        },
    )
    return result


# The names solve_concurrent reports its legs under.
LEG_NAMES = {"pdlp": "jaddle", "ipm": "highs"}


def solve_concurrent(
    model,
    highs_options=None,
    run_crossover=False,
    max_seconds=None,
    **solve_kwargs,
):
    """
    Race a HiGHS interior-point solve against ``solve_with_presolve``
    (PDLP) and return the first leg whose solution is converged. Works on a
    file, a ``highspy.Highs``, a ``highspy.HighsLp``, or a Jaddle
    ``LP`` / ``JaddleLP``, with the same input handling as
    ``solve_with_presolve``. Integer variables are relaxed.

    The IPM leg runs on its own HiGHS instance. When one leg converges the
    other is cancelled: PDLP stops at its next chunk boundary through its
    ``cancel`` event, and HiGHS through ``cancelSolve()``. If the first leg to
    finish has not converged, the race waits for the other one. If neither
    converges, the first to finish is returned with ``"converged"`` False.

    The PDLP leg counts as converged when its reduced (presolved) solve meets
    the tolerances (``"reduced_converged"``), even if the postsolved point
    misses them on the original problem (see ``solve_with_presolve``: on leo1
    presolve rescales ‖c‖ by ~3e9). The returned ``"converged"`` is that
    verdict; the original-problem one is in ``"original_converged"`` when
    PDLP wins.

    ``highs_options`` (a dict of HiGHS options) applies to both legs.
    ``run_crossover=True`` makes the IPM leg return a vertex; the PDLP leg
    never crosses over. ``max_seconds`` bounds both legs, and other keyword
    arguments go to ``solve()`` for the PDLP leg.

    Returns the winning leg's dict from ``solve_with_presolve`` (or its IPM
    counterpart, with the same keys ``solution``, ``objective``,
    ``highs_solution`` and ``converged``), plus:

    * ``"winner"``: ``"jaddle"`` (PDLP) or ``"highs"`` (IPM).
    * ``"legs"``: keyed by ``"jaddle"`` and ``"highs"``, for each leg that
      finished, its ``"converged"``,
      ``"stop_reason"`` and ``"seconds"``.
    """
    _require_no_cones(model, "solve_concurrent")
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    if max_seconds is not None:
        solve_kwargs["max_seconds"] = max_seconds
    ipm_options = {
        **(highs_options or {}),
        "solver": "ipm",
        "run_crossover": "on" if run_crossover else "off",
    }
    if max_seconds is not None:
        ipm_options["time_limit"] = float(max_seconds)

    # Copy the LP before any thread runs: solve_with_presolve works on a
    # caller's HiGHS instance in place.
    ipm = _highs_model(_highs_model(model, highs_options).getLp(), ipm_options)
    # Without this, cancelSolve() is a no-op and the loser runs to completion.
    ipm.HandleUserInterrupt = True
    cancel = threading.Event()

    def timed(leg):
        start = time.time()
        result = leg()
        result["seconds"] = time.time() - start
        return result

    legs = {
        "pdlp": lambda: solve_with_presolve(
            model,
            highs_options,
            cancel=cancel,
            # The race is decided on the reduced solve.
            **{"repair": False, **solve_kwargs},
        ),
        "ipm": lambda: _highs_ipm_leg(ipm),
    }
    pool = ThreadPoolExecutor(max_workers=len(legs))
    futures = {pool.submit(timed, leg): name for name, leg in legs.items()}
    results, finished, winner = {}, [], None
    try:
        pending = set(futures)
        while pending and winner is None:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                name = futures[future]
                results[name] = future.result()
                finished.append(name)
                if winner is None and _leg_accepted(results[name]):
                    winner = name
    finally:
        cancel.set()
        ipm.cancelSolve()
        pool.shutdown(wait=True)
    for future, name in futures.items():
        if name not in results:
            results[name] = future.result()

    winner = winner or finished[0]
    result = dict(results[winner])
    if "reduced_converged" in result:
        result["original_converged"] = result["converged"]
    result["converged"] = _leg_accepted(result)
    result["winner"] = LEG_NAMES[winner]
    result["legs"] = {
        LEG_NAMES[name]: {
            "converged": _leg_accepted(leg),
            "stop_reason": leg["stop_reason"],
            "seconds": leg["seconds"],
        }
        for name, leg in results.items()
    }
    return result


def _leg_accepted(leg):
    """Whether a ``solve_concurrent`` leg wins the race: the PDLP leg on its
    presolved problem's verdict, the IPM leg on its own."""
    return bool(leg.get("reduced_converged", leg["converged"]))


def _require_no_cones(lp, what):
    if getattr(lp, "cones", None):
        raise NotImplementedError(f"{what} does not support conic problems yet")


def lp_to_dual(lp: JaddleLP) -> JaddleLP:
    """
    Builds the true dual LP of ``lp``, adapted to THIS codebase's dual sign
    convention.

    The paper's (Applegate et al., arXiv:2501.07018) (2)/(3a) primal update is
    ``x' = proj_X(x - τ(c - Aᵀy))``, i.e. its dual stationarity is
    ``c - Aᵀy = r``. This codebase's primal update (`grad_primal` in
    `solve`'s `grad`/`grad_primal_only`, ~line 205/220) is instead
    ``x' = proj_X(x - τ(c + Aᵀy))`` — the OPPOSITE sign on the ``Aᵀy`` term,
    so its stationarity condition is ``c + Aᵀy = r``, i.e. this codebase's
    ``dual_eq``/``dual_ineq`` are the negative of the paper's ``y``. Using
    ``Aᵀy + r = c`` verbatim would silently solve for the paper's ``y``, which
    has the wrong sign relative to every other dual quantity this codebase
    produces (`solve()`'s own `dual_eq`/`dual_ineq`, `compute_epoch_metrics`'s
    reduced cost, etc.) — the resulting `dual_eq`/`dual_ineq` would fail
    `evaluate_lp_certificate`'s feasibility check despite solving *a* valid LP.

        maximize_{y, r}  b_eqᵀy_eq + b_ineqᵀy_ineq + Σ box_infimum(r; l, u)
        subject to:      Aᵀy - r = -c,  y ∈ Y,  r ∈ R

    which is exactly `evaluate_lp_certificate`'s own dual-objective/duality-gap
    decomposition (jaddle_linear.py ~2943), so a (dual_eq, dual_ineq, r) that
    solves this dual LP to optimality is a genuine LP dual solution, not just a
    feasible point of Eq (7).

    ``box_infimum(r; l, u)`` is ``min(r·l, r·u)`` when x has two finite bounds
    (r free there — see below), ``r·l``/``r·u`` when only one bound is finite,
    and 0 when x is free. The two-sided case makes the objective PIECEWISE
    LINEAR in a free r, which a plain JaddleLP (linear c) can't represent
    directly. Fix: split each two-sided column's r into ``r = r_plus - r_minus``
    with ``r_plus, r_minus ≥ 0`` — then ``min(r·l, r·u) = l·r_plus - u·r_minus``
    exactly (maximizing pushes whichever of r_plus/r_minus is slack to 0, which
    is the same thing the min() would have picked). Columns with only one
    finite bound (or none) keep a single ``r`` entry as before.

    The dual LP's primal variable is the stacked
    ``z = [y_eq; y_ineq; r_rest; r_plus; r_minus]`` — ``r_rest`` holds one
    entry per column that is NOT two-sided-bounded (free/lower-only/upper-only,
    same bounds rule as before), ``r_plus``/``r_minus`` hold one entry each per
    two-sided-bounded column. `solve()`'s own primal update IS the y/r update
    of the dual LP — no vestigial x, no vestigial objective coupling.

    ``y ∈ Y``: y_eq is free (equality rows dualize with no sign restriction),
    y_ineq ≥ 0 (matching this codebase's `A_ineq x ≤ b_ineq` convention) —
    encoded as bounds on the y-block of z, not as inequality rows.

    ``r ∈ R``: the per-variable normal-cone sign pattern implied by each
    original variable's bounds on x (same rule as `compute_epoch_metrics`'s
    dual-feasibility check): two-sided variables admit any sign, split into
    r_plus, r_minus ≥ 0; lower-only need r ≥ 0; upper-only need r ≤ 0; free
    variables need r = 0 — encoded as bounds on the r-block of z.

    The single equality block ``Aᵀy - r = -c`` (n rows, one per original
    variable, with the two-sided columns' ``-r`` split into ``-r_plus + r_minus``)
    is exactly this codebase's dual-feasibility constraint; there are no
    inequality rows since all sign structure now lives in the bounds on z.
    """
    _require_no_cones(lp, "lp_to_dual")
    m = lp.A_eq.shape[0] + lp.A_ineq.shape[0]
    n = lp.c.shape[0]

    lower_bounds_np = np.asarray(lp.lower_bounds)
    upper_bounds_np = np.asarray(lp.upper_bounds)
    finite_lower_np = np.isfinite(lower_bounds_np)
    finite_upper_np = np.isfinite(upper_bounds_np)
    has_both_bounds_np = finite_lower_np & finite_upper_np
    has_only_lower_np = finite_lower_np & (~finite_upper_np)
    has_only_upper_np = (~finite_lower_np) & finite_upper_np

    two_sided_idx = np.flatnonzero(has_both_bounds_np)
    rest_idx = np.flatnonzero(~has_both_bounds_np)
    n_rest = rest_idx.shape[0]
    n_two_sided = two_sided_idx.shape[0]

    # z = [y_eq; y_ineq; r_rest; r_plus; r_minus]
    rest_offset = m
    plus_offset = m + n_rest
    minus_offset = m + n_rest + n_two_sided
    z_size = m + n_rest + 2 * n_two_sided

    # [A_eq^T | A_ineq^T] acting on [y_eq; y_ineq], padded into the full
    # (n, z_size) constraint block.
    A_T_block = lp.A_T  # (n, m), rows = original variables, cols = [eq; ineq] duals
    index_dtype = A_T_block.indices.dtype
    AT_padded = jsp.BCOO((A_T_block.data, A_T_block.indices), shape=(n, z_size))

    # -r_rest on the rest columns' own rows.
    rest_rows = jnp.asarray(rest_idx, dtype=index_dtype)
    rest_cols = jnp.arange(n_rest, dtype=index_dtype) + rest_offset
    rest_data = -jnp.ones(n_rest, dtype=lp.c.dtype)

    # -r_plus + r_minus on the two-sided columns' own rows.
    two_sided_rows = jnp.asarray(two_sided_idx, dtype=index_dtype)
    plus_cols = jnp.arange(n_two_sided, dtype=index_dtype) + plus_offset
    minus_cols = jnp.arange(n_two_sided, dtype=index_dtype) + minus_offset

    r_rows = jnp.concatenate([rest_rows, two_sided_rows, two_sided_rows])
    r_cols = jnp.concatenate([rest_cols, plus_cols, minus_cols])
    r_data = jnp.concatenate(
        [
            rest_data,
            -jnp.ones(n_two_sided, dtype=lp.c.dtype),
            jnp.ones(n_two_sided, dtype=lp.c.dtype),
        ]
    )
    r_bcoo = jsp.BCOO((r_data, jnp.stack([r_rows, r_cols], axis=1)), shape=(n, z_size))

    # AT_padded and r_bcoo occupy disjoint columns (duals vs r), so summing
    # them just places both sets of entries into one (n, z_size) block.
    constraint_block = (AT_padded + r_bcoo).sum_duplicates()

    A_eq_new = constraint_block
    b_eq_new = -lp.c
    A_ineq_new = jsp.BCOO(
        (jnp.zeros(0, dtype=lp.c.dtype), jnp.zeros((0, 2), dtype=index_dtype)),
        shape=(0, z_size),
    )
    b_ineq_new = jnp.zeros(0, dtype=lp.c.dtype)

    y_eq_lower = jnp.full(lp.n_eq, -jnp.inf, dtype=lp.c.dtype)
    y_eq_upper = jnp.full(lp.n_eq, jnp.inf, dtype=lp.c.dtype)
    n_ineq = lp.A_ineq.shape[0]
    y_ineq_lower = jnp.zeros(n_ineq, dtype=lp.c.dtype)
    y_ineq_upper = jnp.full(n_ineq, jnp.inf, dtype=lp.c.dtype)

    # r_rest ∈ R: lower-only → [0, inf), upper-only → (-inf, 0], free → {0}.
    has_only_lower_rest = jnp.asarray(has_only_lower_np[rest_idx])
    has_only_upper_rest = jnp.asarray(has_only_upper_np[rest_idx])
    r_rest_lower = jnp.where(
        has_only_lower_rest, 0.0, jnp.where(has_only_upper_rest, -jnp.inf, 0.0)
    )
    r_rest_upper = jnp.where(
        has_only_lower_rest, jnp.inf, jnp.where(has_only_upper_rest, 0.0, 0.0)
    )

    # r_plus, r_minus ≥ 0 for two-sided columns.
    r_plus_lower = jnp.zeros(n_two_sided, dtype=lp.c.dtype)
    r_plus_upper = jnp.full(n_two_sided, jnp.inf, dtype=lp.c.dtype)
    r_minus_lower = jnp.zeros(n_two_sided, dtype=lp.c.dtype)
    r_minus_upper = jnp.full(n_two_sided, jnp.inf, dtype=lp.c.dtype)

    lower_new = jnp.concatenate(
        [y_eq_lower, y_ineq_lower, r_rest_lower, r_plus_lower, r_minus_lower]
    )
    upper_new = jnp.concatenate(
        [y_eq_upper, y_ineq_upper, r_rest_upper, r_plus_upper, r_minus_upper]
    )

    # solve() minimizes c_new @ z; the true dual maximizes
    # b_eq^T y_eq + b_ineq^T y_ineq + l^T r_plus - u^T r_minus (two-sided cols)
    # + box_infimum terms for the single-bound r_rest columns, so c_new is the
    # negative of all of that.
    lower_rest = jnp.asarray(lower_bounds_np[rest_idx], dtype=lp.c.dtype)
    upper_rest = jnp.asarray(upper_bounds_np[rest_idx], dtype=lp.c.dtype)
    # Only one of lower_rest/upper_rest is finite per rest column (has_both is
    # excluded from rest); the other is ±inf but multiplies a r bound pinned to
    # 0 in that regime, so replace the non-finite side with 0 to avoid inf*0.
    c_r_rest = -jnp.where(has_only_lower_rest, lower_rest, 0.0) - jnp.where(
        has_only_upper_rest, upper_rest, 0.0
    )
    lower_two_sided = jnp.asarray(lower_bounds_np[two_sided_idx], dtype=lp.c.dtype)
    upper_two_sided = jnp.asarray(upper_bounds_np[two_sided_idx], dtype=lp.c.dtype)
    c_r_plus = -lower_two_sided
    c_r_minus = upper_two_sided

    c_new = jnp.concatenate(
        [
            -lp.b_eq,
            -lp.b_ineq,
            c_r_rest,
            c_r_plus,
            c_r_minus,
        ]
    )

    dual_lp = JaddleLP(
        c=c_new,
        A_eq=A_eq_new,
        b_eq=b_eq_new,
        A_ineq=A_ineq_new,
        b_ineq=b_ineq_new,
        lower_bounds=lower_new,
        upper_bounds=upper_new,
    )
    # Layout needed to reconstruct r (length n) and unpack z downstream.
    dual_lp.rest_idx = rest_idx
    dual_lp.two_sided_idx = two_sided_idx
    dual_lp.rest_offset = rest_offset
    dual_lp.plus_offset = plus_offset
    dual_lp.minus_offset = minus_offset
    return dual_lp


def build_dual_feasibility_lp(lp: JaddleLP) -> JaddleLP:
    """
    Builds Equation (7) of Applegate et al. (arXiv:2501.07018) as its own LP:
    `lp_to_dual`'s true dual LP with its objective zeroed out (a feasibility
    problem, so it doesn't require the piecewise-linear box term of the true
    dual to be optimized — only for `z` to satisfy `Aᵀy - r = -c` within the
    y/r bounds `lp_to_dual` already encodes).

        maximize_{y, r}  0
        subject to:      Aᵀy - r = -c,  y ∈ Y,  r ∈ R

    (equivalently, minimizing 0 subject to the same constraint — same feasible
    set, same PDHG dynamics either way). This is exactly the stationarity
    condition ``c + Aᵀy = r`` this codebase's own gradient uses, so a
    (dual_eq, dual_ineq) solving this problem is directly comparable to (and
    interchangeable with) any dual iterate `solve()` itself produces.
    """
    dual_lp = lp_to_dual(lp)
    zeroed = JaddleLP(
        c=jnp.zeros_like(dual_lp.c),
        A_eq=dual_lp.A_eq,
        b_eq=dual_lp.b_eq,
        A_ineq=dual_lp.A_ineq,
        b_ineq=dual_lp.b_ineq,
        lower_bounds=dual_lp.lower_bounds,
        upper_bounds=dual_lp.upper_bounds,
    )
    zeroed.rest_idx = dual_lp.rest_idx
    zeroed.two_sided_idx = dual_lp.two_sided_idx
    zeroed.rest_offset = dual_lp.rest_offset
    zeroed.plus_offset = dual_lp.plus_offset
    zeroed.minus_offset = dual_lp.minus_offset
    return zeroed


def evaluate_lp_certificate(
    lp: JaddleLP, primal, dual_eq, dual_ineq, norm="inf", dual_residual="projected"
):
    """
    Standalone, TRUE-units reimplementation of `solve()`'s internal
    `compute_epoch_metrics`/`relative_gap` (jaddle_linear.py ~1458), for judging
    the quality of an (x, y) pair produced OUTSIDE a `solve()` call (e.g. from
    `solve_dual_feasibility`), where none of `solve()`'s internal scale factors
    (`col_scale`, `row_scale`, `c_max`) are available. `compute_epoch_metrics`
    itself can't be called directly for this: it's a closure over those scaled-
    space factors and operates on the solver's internal scaled iterate, not on
    true-unit (x, y).

    This runs the identical box_infimum / duality-gap decomposition with every
    scale factor set to its identity (col_scale=row_scale=c_max=1), which is
    algebraically equivalent to compute_epoch_metrics when `primal`/`dual_eq`/
    `dual_ineq` are already in true (unscaled) units — the case here, since
    `solve()` always returns `result["solution"]` unscaled back to true units.

    ``norm`` (``"inf"`` or ``"l2"``) and ``dual_residual`` (``"projected"`` or
    ``"pdlp"``) select the residual norm and reduced-cost split exactly as
    ``solve()``'s ``termination_norm`` / ``dual_residual`` do. The defaults keep
    this function's historical ∞-norm / projected certificate; pass
    ``norm="l2", dual_residual="pdlp"`` to reproduce ``solve()``'s default
    stopping test, which gates the gap on ``relative_gap_abs``.

    Returns a dict: ``objective``, ``dual_objective``, ``duality_gap``,
    ``relative_gap``, ``relative_gap_abs`` (the no-cancellation gap ``solve()``
    terminates on), ``primal_feasibility_residual``,
    ``dual_feasibility_residual`` and their ``relative_*`` forms.
    """
    if norm not in ("inf", "l2"):
        raise ValueError(f"norm must be 'inf' or 'l2', got {norm!r}")
    if dual_residual not in ("pdlp", "projected"):
        raise ValueError(
            f"dual_residual must be 'pdlp' or 'projected', got {dual_residual!r}"
        )
    # Judge in at least float32: in float16, Ax - b rounds to exactly 0 for
    # residuals below ~1e-3 relative, and objectives overflow above 65504.
    wide = _wide(lp.c.dtype)
    if wide != lp.c.dtype:
        lp = lp.with_values(LPValues(*(v.astype(wide) for v in lp.values())))
    primal, dual_eq, dual_ineq = (
        jnp.asarray(v).astype(_wide(jnp.asarray(v).dtype))
        for v in (primal, dual_eq, dual_ineq)
    )
    dual = jnp.concatenate([dual_eq, dual_ineq])
    Ax = spmv(lp.A, primal)
    reduced_cost = lp.c + spmv(lp.A_T, dual)
    Ax_minus_b = Ax - lp.b
    grad_dual_eq = Ax_minus_b[: lp.n_eq]
    grad_dual_ineq = Ax_minus_b[lp.n_eq :]

    objective_value = lp.objective(primal)

    lower_bounds = lp.lower_bounds
    upper_bounds = lp.upper_bounds
    finite_lower = jnp.isfinite(lower_bounds)
    finite_upper = jnp.isfinite(upper_bounds)
    has_both_bounds = finite_lower & finite_upper
    has_only_lower = finite_lower & (~finite_upper)
    has_only_upper = (~finite_lower) & finite_upper

    lower_term = reduced_cost * lower_bounds
    upper_term = reduced_cost * upper_bounds
    if dual_residual == "pdlp":
        # Same absorption rule as solve()'s compute_epoch_metrics: a reduced
        # cost is absorbed by a finite bound of the matching sign only when the
        # primal sits near that bound, else it is a dual residual.
        lb_ok = finite_lower & (jnp.abs(primal - lower_bounds) <= jnp.abs(primal))
        ub_ok = finite_upper & (jnp.abs(primal - upper_bounds) <= jnp.abs(primal))
        absorb_lower = (reduced_cost > 0.0) & lb_ok
        absorb_upper = (reduced_cost < 0.0) & ub_ok
        box_infimum = jnp.where(
            absorb_lower, lower_term, jnp.where(absorb_upper, upper_term, 0.0)
        )
        dual_feasibility_violation = jnp.where(
            absorb_lower | absorb_upper, 0.0, jnp.abs(reduced_cost)
        )
    else:
        box_infimum = jnp.where(
            has_both_bounds,
            jnp.minimum(lower_term, upper_term),
            jnp.where(
                has_only_lower, lower_term, jnp.where(has_only_upper, upper_term, 0.0)
            ),
        )
        proj_box = projection_box(primal - reduced_cost, lower_bounds, upper_bounds)
        dual_feasibility_violation = jnp.where(
            has_both_bounds,
            jnp.abs(primal - proj_box),
            jnp.where(
                has_only_lower,
                jnp.maximum(-reduced_cost, 0.0),
                jnp.where(
                    has_only_upper,
                    jnp.maximum(reduced_cost, 0.0),
                    jnp.abs(reduced_cost),
                ),
            ),
        )
    if lp.cones:
        # Cone blocks: distance of the reduced cost to the dual cone.
        n_lin = primal.shape[0] - lp.cones.size
        dual_feasibility_violation = dual_feasibility_violation.at[n_lin:].set(
            jnp.abs(lp.cones.dual_residual(reduced_cost[n_lin:]))
        )
    dual_feasibility_residual = _vector_norm(dual_feasibility_violation, norm)

    ineq_violations = jnp.maximum(grad_dual_ineq, 0.0)
    eq_violations = jnp.abs(grad_dual_eq)
    primal_feasibility_residual = _vector_norm(
        jnp.concatenate([eq_violations, ineq_violations]), norm
    )

    relative_primal_feasibility_residual = primal_feasibility_residual / (
        1.0 + _vector_norm(lp.b, norm)
    )
    relative_dual_feasibility_residual = dual_feasibility_residual / (
        1.0 + _vector_norm(lp.c, norm)
    )

    gap_bound_comp = reduced_cost @ primal - jnp.sum(box_infimum)
    gap_ineq_comp = -(dual_ineq @ grad_dual_ineq)
    gap_eq_comp = -(dual_eq @ grad_dual_eq)
    duality_gap = gap_bound_comp + gap_ineq_comp + gap_eq_comp

    dual_objective = objective_value - duality_gap
    gap_denom = 1.0 + jnp.abs(objective_value) + jnp.abs(dual_objective)
    relative_gap = jnp.abs(duality_gap) / gap_denom
    relative_gap_abs = (
        jnp.abs(gap_bound_comp) + jnp.abs(gap_ineq_comp) + jnp.abs(gap_eq_comp)
    ) / gap_denom

    return {
        "objective": objective_value,
        "dual_objective": dual_objective,
        "duality_gap": duality_gap,
        "relative_gap": relative_gap,
        "relative_gap_abs": relative_gap_abs,
        "primal_feasibility_residual": primal_feasibility_residual,
        "dual_feasibility_residual": dual_feasibility_residual,
        "relative_primal_feasibility_residual": relative_primal_feasibility_residual,
        "relative_dual_feasibility_residual": relative_dual_feasibility_residual,
    }


def solve_dual_feasibility(
    lp: JaddleLP,
    initial_dual_eq=None,
    initial_dual_ineq=None,
    **kwargs,
):
    """
    Solves the dual feasibility problem, Equation (7) of Applegate et al.
    (arXiv:2501.07018), by handing `build_dual_feasibility_lp`'s LP (the true
    dual LP from `lp_to_dual`, with its objective zeroed) to `solve()`
    unmodified — this is the literal PDLP-on-(7) construction from Algorithm 4
    step 3, using this codebase's own primal-dual saddle solver rather than a
    bespoke update rule. The imported (`initial_dual_eq`, `initial_dual_ineq`)
    dual — typically the outer solve's own warm-started dual — seeds `y`; `r`
    is seeded consistently from it rather than left at zero.

    Returns `solve()`'s result dict, with `solution.primal` split back into
    `dual_eq`/`dual_ineq` (the y found for the original LP) and `r` (the
    recovered reduced costs, length n, reassembled from the LP's r_rest/
    r_plus/r_minus split), added as extra keys.
    """
    dual_feasibility_lp = build_dual_feasibility_lp(lp)
    rest_idx = dual_feasibility_lp.rest_idx
    two_sided_idx = dual_feasibility_lp.two_sided_idx
    rest_offset = dual_feasibility_lp.rest_offset
    plus_offset = dual_feasibility_lp.plus_offset
    minus_offset = dual_feasibility_lp.minus_offset

    n_eq = lp.n_eq
    n_ineq = lp.A_ineq.shape[0]
    n = lp.c.shape[0]
    n_rest = rest_idx.shape[0]
    n_two_sided = two_sided_idx.shape[0]

    initial_solution = None
    if initial_dual_eq is not None or initial_dual_ineq is not None:
        y_eq0 = (
            jnp.zeros(n_eq, dtype=lp.c.dtype)
            if initial_dual_eq is None
            else initial_dual_eq
        )
        y_ineq0 = (
            jnp.zeros(n_ineq, dtype=lp.c.dtype)
            if initial_dual_ineq is None
            else initial_dual_ineq
        )
        # Seed r at the warm start's OWN reduced cost c + A^Ty0, not zero: r is
        # completely unconstrained (free) for any two-sided-box variable, so a
        # zero-seeded r has nothing pulling it back if PDHG's first few steps
        # overshoot while it catches up to the true reduced cost — starting it
        # already at the right value removes that transient entirely (measured
        # on stp3d: r=0 seed corrupted the polish within single-digit PDHG
        # iterations even though the warm y0 was already near-optimal).
        y0 = jnp.concatenate([y_eq0, y_ineq0])
        r0 = lp.c + spmv(lp.A_T, y0)
        r0_rest = r0[rest_idx]
        r0_two_sided = r0[two_sided_idx]
        # r = r_plus - r_minus with both >= 0: seed the positive part on
        # whichever side r0 actually sits, zero on the other, so z0 already
        # satisfies the split's sign constraints exactly (no projection jolt).
        r0_plus = jnp.maximum(r0_two_sided, 0.0)
        r0_minus = jnp.maximum(-r0_two_sided, 0.0)
        z0 = jnp.concatenate([y_eq0, y_ineq0, r0_rest, r0_plus, r0_minus])
        # dual_ineq/dual_eq here are the DUAL-FEASIBILITY LP's own duals (for
        # its equality block `A^Ty - r = -c`, which has n rows) — not y_eq0/
        # y_ineq0, which are its primal block. The dual-feasibility LP has 0
        # inequality rows, but `solve()` pads any zero-row A_ineq to a single
        # dummy row (jaddle_linear.py ~1188) without a matching primal LP
        # constructed here, so dual_ineq must be length 1, not 0, to match.
        initial_solution = SaddleState(
            primal=z0,
            dual_ineq=jnp.zeros(1, dtype=lp.c.dtype),
            dual_eq=jnp.zeros(n, dtype=lp.c.dtype),
        )

    result = solve(
        dual_feasibility_lp,
        initial_solution=initial_solution,
        **kwargs,
    )

    z = result["solution"].primal
    result["dual_eq"] = z[:n_eq]
    result["dual_ineq"] = z[n_eq : n_eq + n_ineq]

    r_rest = z[rest_offset : rest_offset + n_rest]
    r_plus = z[plus_offset : plus_offset + n_two_sided]
    r_minus = z[minus_offset : minus_offset + n_two_sided]
    r = jnp.zeros(n, dtype=lp.c.dtype)
    r = r.at[rest_idx].set(r_rest)
    r = r.at[two_sided_idx].set(r_plus - r_minus)
    result["r"] = r

    return result


# %%


def _with_vectors(lp: JaddleLP, c=None, b_eq=None, b_ineq=None, lower=None, upper=None):
    """Shallow copy of ``lp`` with some of its vectors replaced. The constraint
    matrices (and their sorted BCOO forms) are shared, not rebuilt."""
    out = copy.copy(lp)
    if c is not None:
        out.c = c
    if b_eq is not None:
        out.b_eq = b_eq
    if b_ineq is not None:
        out.b_ineq = b_ineq
    if lower is not None:
        out.lower_bounds = lower
    if upper is not None:
        out.upper_bounds = upper
    out.b = jnp.concatenate([out.b_eq, out.b_ineq])
    return out


def primal_feasibility_lp(lp: JaddleLP, objective_bound=None) -> JaddleLP:
    """The primal feasibility problem (Eq. 6 of Applegate et al.,
    arXiv:2501.07018): ``lp`` with its objective set to zero.

    With ``objective_bound`` ``U`` it also gets the inequality row
    ``cᵀx <= U`` (appended last to ``A_ineq``). Without it, the walk to
    feasibility is free to raise the objective, and on stp3d it did, by
    2e-4 to 6e-4 relative, giving back a gap that had already closed."""
    zero_c = jnp.zeros_like(lp.c)
    if objective_bound is None:
        return _with_vectors(lp, c=zero_c)
    c = np.asarray(lp.c)
    cols = np.flatnonzero(c)
    n_ineq, n = lp.A_ineq.shape
    row = np.stack([np.full(cols.size, n_ineq), cols], axis=1)
    A_ineq = jsp.BCOO(
        (
            jnp.concatenate(
                [lp.A_ineq.data, jnp.asarray(c[cols], lp.A_ineq.data.dtype)]
            ),
            jnp.concatenate(
                [lp.A_ineq.indices, jnp.asarray(row, lp.A_ineq.indices.dtype)]
            ),
        ),
        shape=(n_ineq + 1, n),
        # A row below every existing one, columns ascending: order is kept.
        indices_sorted=lp.A_ineq.indices_sorted,
        unique_indices=True,
    )
    b_ineq = jnp.concatenate(
        [lp.b_ineq, jnp.asarray([objective_bound], lp.b_ineq.dtype)]
    )
    return JaddleLP(
        zero_c,
        lp.A_eq,
        lp.b_eq,
        A_ineq,
        b_ineq,
        lp.lower_bounds,
        lp.upper_bounds,
        cones=lp.cones,
    )


def homogenised_dual_lp(lp: JaddleLP, primal=None) -> JaddleLP:
    """The LP whose saddle solve yields a dual-feasible point of ``lp`` (Eq. 7
    of Applegate et al., arXiv:2501.07018, in PDLP's form): ``b = 0`` and
    bounds homogenised to 0 or ±inf. Its optimal primal is 0, and its dual
    optima ``y`` are exactly those whose reduced cost ``c + Aᵀy`` every kept
    bound absorbs.

    Without ``primal`` every finite bound is kept (PDLP). A boxed variable
    then becomes fixed at 0 and absorbs a reduced cost of either sign, which
    ``solve()``'s ``dual_residual="pdlp"`` certificate does not accept unless
    x is near the matching bound: measured on a random LP, a dual polished
    this way went from DFR 1.5e-3 to 7.7e-2. With ``primal`` a bound is kept
    only where that certificate would absorb at ``primal`` (finite and
    ``|x - bound| <= |x|``), so a dual optimum has zero DFR at ``primal``."""
    lower, upper = lp.lower_bounds, lp.upper_bounds
    keep_lower, keep_upper = jnp.isfinite(lower), jnp.isfinite(upper)
    if primal is not None:
        keep_lower &= jnp.abs(primal - lower) <= jnp.abs(primal)
        keep_upper &= jnp.abs(primal - upper) <= jnp.abs(primal)
    return _with_vectors(
        lp,
        b_eq=jnp.zeros_like(lp.b_eq),
        b_ineq=jnp.zeros_like(lp.b_ineq),
        lower=jnp.where(keep_lower, 0.0, -jnp.inf).astype(lower.dtype),
        upper=jnp.where(keep_upper, 0.0, jnp.inf).astype(upper.dtype),
    )


def _primal_polish_solve(
    lp: JaddleLP, warm_start: SaddleState, objective_bound=None, **kwargs
):
    # Optimal dual of a zero-objective problem is 0, so start the dual there.
    # k_init is left to the ||c||/||b|| derivation: c = 0 sends it to the low
    # clamp, i.e. a large primal step and no objective force — what a
    # feasibility projection wants (seeding the main solve's learned k left
    # mzzv11's 2-epoch feasibility problem unconverged at 20 epochs).
    kwargs.setdefault("max_epochs", 1)
    feasibility_lp = primal_feasibility_lp(lp, objective_bound)
    if objective_bound is not None:
        # The relative PFR divides by 1 + ||b||, and the objective row puts
        # |U| into b: stp3d's 1 + ||b|| went from 48 to 485, so the sub-solve
        # stopped at 1e-8 of its own norm with PFR ~6e-8 of the original's.
        # Tighten its tolerance to the original's absolute target.
        norm = kwargs.get("termination_norm", "l2")
        kwargs["primal_feasibility_tolerance"] = kwargs.get(
            "primal_feasibility_tolerance",
            inspect.signature(solve).parameters["primal_feasibility_tolerance"].default,
        ) * float(
            (1.0 + _vector_norm(lp.b, norm))
            / (1.0 + _vector_norm(feasibility_lp.b, norm))
        )
    init = SaddleState(
        primal=warm_start.primal,
        dual_ineq=jnp.zeros(feasibility_lp.b_ineq.shape, warm_start.dual_ineq.dtype),
        dual_eq=jnp.zeros_like(warm_start.dual_eq),
    )
    return solve(feasibility_lp, initial_solution=init, **kwargs)


def _dual_polish_solve(lp: JaddleLP, warm_start: SaddleState, **kwargs):
    # Mirror image: the homogenised problem's optimal primal is 0. Its bounds
    # follow the warm start's primal (see homogenised_dual_lp).
    kwargs.setdefault("max_epochs", 1)
    init = SaddleState(
        primal=jnp.zeros_like(warm_start.primal),
        dual_ineq=warm_start.dual_ineq,
        dual_eq=warm_start.dual_eq,
    )
    return solve(
        homogenised_dual_lp(lp, warm_start.primal), initial_solution=init, **kwargs
    )


def primal_polish(
    lp: JaddleLP,
    warm_start: SaddleState,
    objective_bound=None,
    **kwargs,
):
    """
    Algorithm 4's primal step (Applegate et al., arXiv:2501.07018): a short
    ``solve()`` of the primal feasibility problem (``c = 0``) warm-started at
    ``warm_start.primal`` with a zero dual. Returns the polished primal.
    ``objective_bound`` adds the row ``cᵀx <= objective_bound`` (see
    ``primal_feasibility_lp``).

    The zero objective leaves the solver free to wander anywhere in the
    feasible set, so this must be a short burst from a point that is already
    nearly feasible and nearly optimal — not a solve to convergence. The burst
    is ``max_epochs`` epochs (default 1) of ``iterations_per_epoch``; PDLP uses
    an eighth of the main solve's iterations so far. Other keyword arguments
    go to ``solve()``.
    """
    if not isinstance(lp, JaddleLP):
        lp = to_jaddle_sparse(lp)
    return _primal_polish_solve(lp, warm_start, objective_bound, **kwargs)[
        "solution"
    ].primal


def dual_polish(
    lp: JaddleLP,
    warm_start: SaddleState,
    **kwargs,
):
    """
    Algorithm 4's dual step: a short ``solve()`` of the homogenised problem
    (``b = 0``, bounds moved to 0 or ±inf; see ``homogenised_dual_lp``)
    warm-started at the dual of ``warm_start`` with a zero primal. Returns the
    polished ``(dual_eq, dual_ineq)``. Same burst semantics as
    ``primal_polish``.

    The homogenised bounds are chosen from ``warm_start.primal``: only bounds
    the primal is near can absorb a reduced cost, matching ``solve()``'s
    default ``dual_residual="pdlp"`` certificate. Pair the result with that
    same primal.
    """
    if not isinstance(lp, JaddleLP):
        lp = to_jaddle_sparse(lp)
    sol = _dual_polish_solve(lp, warm_start, **kwargs)["solution"]
    return sol.dual_eq, sol.dual_ineq


# Main-solve arguments that must not reach the polishing sub-solves: they
# describe the main problem's start point, objective or heuristic stop.
_POLISH_DROPPED_KWARGS = frozenset(
    {
        "initial_solution",
        "initial_opt_state",
        "k_init",
        "reference_objective",
        "primal_stop",
        "primal_stop_window",
        "primal_stop_obj_tol",
        "vertex_bias",
        "vertex_bias_seed",
    }
)


def solve_with_polishing(
    lp: JaddleLP,
    tol=1e-6,
    primal_feasibility_tolerance=None,
    dual_feasibility_tolerance=None,
    dual_gap_tolerance=None,
    max_epochs=None,
    max_seconds=None,
    first_polish_epoch=16,
    polish_fraction=0.125,
    polish_trigger="doubling",
    polish_ready_factor=None,
    polish_objective_slack=None,
    **kwargs,
):
    """
    ``solve()`` with PDLP feasibility polishing (Applegate et al.,
    arXiv:2501.07018, Algorithm 4).

    First-order LP solvers often close the duality gap well before the primal
    and dual residuals reach a tight tolerance. Polishing targets that tail.
    A polishing attempt fires when the main solve's gap is within
    ``dual_gap_tolerance`` but the point is uncertified, no earlier than
    ``first_polish_epoch`` and, after an attempt at epoch ``E``, no earlier
    than ``2E``. ``polish_trigger`` decides when that is checked:

    * ``"auto"``: every epoch, inside ``solve()``'s loop, so an attempt fires
      as soon as it is allowed (optionally gated by ``polish_ready_factor``);
    * ``"doubling"``: PDLP's schedule, only when the main solve's total length
      reaches ``first_polish_epoch``, then 2×, 4×, … epochs.

    Each side that is still infeasible is then polished by a short sub-solve
    of ``polish_fraction`` times the main epochs so far:

    * primal: ``primal_polish`` (``c = 0``) from the current primal,
      optionally with an objective row (``polish_objective_slack``);
    * dual: ``dual_polish`` (homogenised ``b = 0`` problem) from the current dual.

    The recombined pair is checked against the same certificate ``solve()``
    uses; if it passes it is returned, otherwise it is discarded and the main
    solve resumes from its own (unpolished) point, so polishing never makes the
    result worse. Polishing costs at most about ``2 * polish_fraction`` of the
    main solve's epochs.

    Polishing is a finishing tool. It cannot rescue a solve that is stuck far
    from tolerance: a feasibility sub-solve warm-started there inherits the
    stall, and a cold-started feasible point ignores the objective.

    Each stop of the main solve is a warm restart (``initial_solution`` /
    ``initial_opt_state`` carry the point, ``k`` and ``eta``; the averaging
    resets), and each ``solve()`` call repeats the scaling setup. Under
    ``"auto"`` the main solve stops only for polishing attempts, which the
    ``2E`` back-off keeps as rare as under ``"doubling"``.

    Args:
        tol: Default for the three tolerances below.
        primal_feasibility_tolerance, dual_feasibility_tolerance,
            dual_gap_tolerance: As in ``solve()``; ``None`` means ``tol``. Set
            the gap tolerance looser than the feasibility ones to get PDLP's
            "feasible, approximately optimal" mode.
        max_epochs: Main-solve epoch budget across all chunks (polishing
            epochs are not counted). ``None`` = no limit.
        max_seconds: Wall-clock budget for the whole call, polishing included.
        first_polish_epoch: The earliest epoch at which polishing can fire.
        polish_fraction: Per-side polishing budget as a fraction of the main
            epochs so far (PDLP: 1/8).
        polish_trigger: ``"doubling"`` (default) or ``"auto"``; see above.
            On stp3d the two match (its gap first closes at epoch 32); on
            mzzv11 ``"auto"`` finds gap-closed windows that ``"doubling"``
            misses, but those attempts failed on the gap, as polishing moved
            the objective.
        polish_ready_factor: ``"auto"`` only. When set, an attempt also waits
            until both relative residuals are within this factor of their
            tolerances. ``None`` (default) waits only for the gap.
        polish_objective_slack: When set to ``θ``, the primal polish keeps
            ``cᵀx <= d + θ * dual_gap_tolerance * (1 + |p| + |d|)``, where
            ``p`` and ``d`` are the current primal and dual objectives, so the
            primal side may use only ``θ`` of the gap tolerance. ``None``
            (default) is PDLP's unconstrained ``c = 0`` problem, whose walk
            to feasibility can raise the objective and reopen the gap.
        **kwargs: Passed to ``solve()``. The sub-solves get them too, except
            the start point, ``k_init``, ``vertex_bias``, ``primal_stop`` and
            ``reference_objective``.

    Returns:
        ``solve()``'s result dict, with ``"epochs"`` summed over the main
        chunks, ``"solve_seconds"`` and ``"corrected_seconds"`` set to the
        whole call's wall time, and a ``"polish"`` dict: ``attempts``,
        ``epochs`` (sub-solve epochs, both sides) and ``polished`` (whether the
        returned point came from polishing).
    """
    entry_time = time.time()
    if not isinstance(lp, JaddleLP):
        lp = to_jaddle_sparse(lp)
    # solve() pads an empty constraint class with a zero row and returns duals
    # of that padded size; pad here so the certificate below sees the same LP.
    lp = __pad_empty_blocks(lp)
    _require_no_cones(lp, "solve_with_polishing")
    if first_polish_epoch < 1:
        raise ValueError("first_polish_epoch must be >= 1")
    if not 0.0 < polish_fraction:
        raise ValueError("polish_fraction must be > 0")
    if polish_trigger not in ("auto", "doubling"):
        raise ValueError('polish_trigger must be "auto" or "doubling"')

    tolerances = {
        "primal_feasibility_tolerance": (
            tol
            if primal_feasibility_tolerance is None
            else primal_feasibility_tolerance
        ),
        "dual_feasibility_tolerance": (
            tol if dual_feasibility_tolerance is None else dual_feasibility_tolerance
        ),
        "dual_gap_tolerance": tol if dual_gap_tolerance is None else dual_gap_tolerance,
    }
    p_tol = tolerances["primal_feasibility_tolerance"]
    d_tol = tolerances["dual_feasibility_tolerance"]
    g_tol = tolerances["dual_gap_tolerance"]
    gap_key = _GAP_TEST_KEYS[kwargs.get("gap_test", "pdlp")]
    # Judge points with solve()'s own stopping test.
    cert_options = {
        "norm": kwargs.get("termination_norm", "l2"),
        "dual_residual": kwargs.get("dual_residual", "pdlp"),
    }
    verbose = kwargs.get("verbose", False)
    sub_kwargs = {k: v for k, v in kwargs.items() if k not in _POLISH_DROPPED_KWARGS}
    state = kwargs.pop("initial_solution", None)
    opt_state = kwargs.pop("initial_opt_state", None)

    def seconds_left():
        if max_seconds is None:
            return None
        return max_seconds - (time.time() - entry_time)

    main_epochs = 0
    polish_epochs = 0
    attempts = 0
    polished = False
    polish_not_before = int(first_polish_epoch)
    result = None

    while True:
        remaining = None if max_epochs is None else int(max_epochs) - main_epochs
        if polish_trigger == "auto":
            # One solve() that stops itself once an attempt may fire.
            chunk = remaining
            trigger = (max(0, polish_not_before - main_epochs), polish_ready_factor)
        else:
            chunk = polish_not_before - main_epochs
            if remaining is not None:
                chunk = min(chunk, remaining)
            trigger = None
        left = seconds_left()
        if left is not None and left <= 0:
            if result is not None:
                result["stop_reason"] = "time_limit"
                break
            left = 1e-6  # spent before the first chunk: solve() reports it
        result = solve(
            lp,
            max_epochs=chunk,
            max_seconds=left,
            initial_solution=state,
            initial_opt_state=opt_state,
            _polish_trigger=trigger,
            **tolerances,
            **kwargs,
        )
        main_epochs += result["epochs"]
        state, opt_state = result["solution"], result["opt_state"]
        # Anything but a polishing stop (certified, primal_stall, time limit,
        # interrupted) ends the solve, as does the overall epoch budget.
        if result["stop_reason"] not in ("max_epochs", "polish_ready"):
            break
        if max_epochs is not None and main_epochs >= max_epochs:
            result["stop_reason"] = "max_epochs"
            break

        cert = evaluate_lp_certificate(
            lp, state.primal, state.dual_eq, state.dual_ineq, **cert_options
        )
        # PDLP polishes only once the gap has closed: polishing does not
        # improve the gap, so an earlier candidate cannot certify.
        if float(cert[gap_key]) <= g_tol:
            attempts += 1
            budget = max(1, int(np.ceil(polish_fraction * main_epochs)))
            if verbose:
                print(
                    f"Feasibility polish {attempts} after {main_epochs} epochs "
                    f"(PFR {float(cert['relative_primal_feasibility_residual']):.2e}, "
                    f"DFR {float(cert['relative_dual_feasibility_residual']):.2e}), "
                    f"{budget} epochs per side"
                )
            primal = state.primal
            dual_eq, dual_ineq = state.dual_eq, state.dual_ineq
            interrupted = False
            current = cert
            for side, residual, limit in (
                ("primal", "relative_primal_feasibility_residual", p_tol),
                ("dual", "relative_dual_feasibility_residual", d_tol),
            ):
                left = seconds_left()
                if float(current[residual]) <= limit or (
                    left is not None and left <= 0
                ):
                    continue
                polish_solve = (
                    _primal_polish_solve if side == "primal" else _dual_polish_solve
                )
                side_kwargs = {}
                if side == "primal" and polish_objective_slack is not None:
                    p0, d0 = float(cert["objective"]), float(cert["dual_objective"])
                    side_kwargs["objective_bound"] = d0 + (
                        polish_objective_slack * g_tol * (1.0 + abs(p0) + abs(d0))
                    )
                # The dual side runs second and homogenises its bounds at the
                # already-polished primal, the one it will be paired with.
                sub = polish_solve(
                    lp,
                    SaddleState(
                        primal=primal, dual_ineq=state.dual_ineq, dual_eq=state.dual_eq
                    ),
                    **{
                        **sub_kwargs,
                        **tolerances,
                        "max_epochs": budget,
                        "max_seconds": left,
                        **side_kwargs,
                    },
                )
                polish_epochs += sub["epochs"]
                if sub["stop_reason"] == "interrupted":
                    interrupted = True
                    break
                if side == "primal":
                    primal = sub["solution"].primal
                    # Moving x changes which bounds absorb reduced costs, so
                    # re-test the dual side at the polished primal.
                    current = evaluate_lp_certificate(
                        lp, primal, dual_eq, dual_ineq, **cert_options
                    )
                else:
                    dual_eq = sub["solution"].dual_eq
                    dual_ineq = sub["solution"].dual_ineq
            if interrupted:
                result["stop_reason"] = "interrupted"
                break

            candidate = evaluate_lp_certificate(
                lp, primal, dual_eq, dual_ineq, **cert_options
            )
            if (
                float(candidate["relative_primal_feasibility_residual"]) <= p_tol
                and float(candidate["relative_dual_feasibility_residual"]) <= d_tol
                and bool(jnp.isfinite(candidate["duality_gap"]))
                and float(candidate[gap_key]) <= g_tol
            ):
                if verbose:
                    print("Polished point is certified.")
                polished = True
                result["solution"] = SaddleState(
                    primal=primal, dual_ineq=dual_ineq, dual_eq=dual_eq
                )
                result["converged"] = True
                result["stop_reason"] = "certificate"
                break
            if verbose:
                print(
                    "Polished point not certified "
                    f"(PFR {float(candidate['relative_primal_feasibility_residual']):.2e}, "
                    f"DFR {float(candidate['relative_dual_feasibility_residual']):.2e}, "
                    f"gap {float(candidate[gap_key]):.2e}); resuming."
                )
        elif verbose:
            print(
                f"No polish after {main_epochs} epochs: gap "
                f"{float(cert[gap_key]):.2e} > {g_tol:.0e}."
            )

        # Back off: the next attempt waits until the main solve's length has
        # doubled, which bounds polishing at ~2 * polish_fraction of it.
        polish_not_before = 2 * main_epochs

    wall = time.time() - entry_time
    result["epochs"] = main_epochs
    result["solve_seconds"] = wall
    result["corrected_seconds"] = wall
    result["polish"] = {
        "attempts": attempts,
        "epochs": polish_epochs,
        "polished": polished,
    }
    return result


# %%
# Iterative refinement (Gleixner, Steffy & Wolter, "Iterative refinement for
# linear programming", INFORMS JOC 2016), adapted to a first-order solver.


def _slack_form_base(lp: JaddleLP) -> JaddleLP:
    """The constraint matrix of ``lp`` in slack form, ``[A_eq 0; A_ineq I]
    [x; s] = b`` with ``s >= 0``, with placeholder vectors. Every row of the
    correction LP is an equality (free dual), so the shifted sign condition
    ``y* + dy_ineq >= 0`` becomes a shifted bound on the slack instead of a
    dual projection ``solve()`` cannot express. The matrix is the same every
    refinement round; only the vectors change (``_with_vectors``), so the
    rounds share ``solve()``'s compiled programs."""
    n_ineq, n = lp.A_ineq.shape
    dtype = lp.c.dtype
    A_eq = sp.bmat(
        [
            [__convert_to_scipy(lp.A_eq), sp.csr_matrix((lp.n_eq, n_ineq))],
            [__convert_to_scipy(lp.A_ineq), sp.identity(n_ineq, format="csr")],
        ]
    )
    m, N = A_eq.shape
    zeros = jnp.zeros(N, dtype)
    return JaddleLP(
        zeros,
        scipy_to_bcoo(A_eq, dtype),
        jnp.zeros(m, dtype),
        # One all-zero inequality row (0 <= 0): solve() needs both classes.
        scipy_to_bcoo(sp.csr_matrix((1, N)), dtype),
        jnp.zeros(1, dtype),
        zeros,
        zeros,
    )


def _pow2_floor(value):
    """``value`` rounded down to a power of 2. A correction solve's
    tolerances go through it: ``solve()`` compiles a program per distinct
    tolerance (they are static settings), and each round's raw tolerances
    are new numbers, so every correction solve compiled its own. Rounded,
    they repeat across rounds and calls (a node LP's refinement reuses the
    last node's programs), at most a factor 2 tighter."""
    return float(2.0 ** np.floor(np.log2(value)))


def _pow2_scale(residual, previous, growth, max_scale):
    """Gleixner's scale factor 1 / residual, rounded down to a power of 2 (so
    scaling and unscaling are exact), at least 1, and capped at ``growth``
    times the previous round's and at ``max_scale``."""
    cap = min(previous * growth, max_scale)
    if not np.isfinite(residual) or residual <= 0.0 or 1.0 / residual >= cap:
        return float(cap)
    return float(max(1.0, 2.0 ** np.floor(np.log2(1.0 / residual))))


def _correction_lp(base, lp, x, y_eq, y_ineq, scale_p, scale_d, fix_threshold=None):
    """The refinement LP at (x, y) in the slack form of ``base``. Returns it
    with the primal point it is shifted to (``x`` after any snapping, below);
    ``_apply_correction`` adds the correction to that point.

    With z = (x, s), s* = max(b_ineq - A_ineq x, 0), the substitution
    z = z* + ẑ / scale_p and y = y* + ŷ / scale_d is exact: its objective is
    the reduced cost (c + Aᵀy*, y*_ineq) scaled by scale_d (adding y*ᵀ(Az)
    shifts the objective by a constant on the feasible set), its right-hand
    side the primal residual scaled by scale_p, its bounds the box shifted to
    z* and scaled by scale_p. ẑ = 0 is box-feasible and solve()'s default
    start.

    ``fix_threshold`` τ: a column (or slack) within one primal-residual unit
    of a bound (scale_p |x - bound| <= 1) whose scaled reduced cost has that
    bound's sign and size >= τ is snapped onto the bound and fixed there, at
    zero cost; the snap's effect on Ax joins the right-hand side. Left in,
    such costs dwarf the O(1) residuals the correction exists to remove: they
    inflate ``‖ĉ‖`` and so the relative dual tolerance the correction must
    meet. The correction's dual moves y by O(1/scale_d), so a reduced cost of
    τ/scale_d stays absorbed, and a wrong guess only costs progress: the
    result is always certified on the original LP."""
    n_eq = lp.n_eq
    y = jnp.concatenate([y_eq, y_ineq])
    reduced_cost = scale_d * (lp.c + spmv(lp.A_T, y))
    slack_cost = scale_d * y_ineq
    if fix_threshold is not None:
        lower, upper = lp.lower_bounds, lp.upper_bounds
        fix_lower = (scale_p * (x - lower) <= 1.0) & (reduced_cost >= fix_threshold)
        fix_upper = (scale_p * (upper - x) <= 1.0) & (reduced_cost <= -fix_threshold)
        x = jnp.where(fix_lower, lower, jnp.where(fix_upper, upper, x))
    Ax = spmv(lp.A, x)
    slack = jnp.maximum(lp.b[n_eq:] - Ax[n_eq:], 0.0)
    if fix_threshold is not None:
        fix_slack = (scale_p * slack <= 1.0) & (slack_cost >= fix_threshold)
        slack = jnp.where(fix_slack, 0.0, slack)
        fixed = jnp.concatenate([fix_lower | fix_upper, fix_slack])
    residual = lp.b - Ax - jnp.concatenate([jnp.zeros(n_eq, x.dtype), slack])
    c_hat = jnp.concatenate([reduced_cost, slack_cost])
    lower = jnp.concatenate([lp.lower_bounds - x, -slack])
    upper = jnp.concatenate([lp.upper_bounds - x, jnp.full_like(slack, jnp.inf)])
    if fix_threshold is not None:
        c_hat = jnp.where(fixed, 0.0, c_hat)
        lower = jnp.where(fixed, 0.0, lower)
        upper = jnp.where(fixed, 0.0, upper)
    correction_lp = _with_vectors(
        base,
        c=c_hat,
        b_eq=scale_p * residual,
        lower=scale_p * lower,
        upper=scale_p * upper,
    )
    return correction_lp, x


def _apply_correction(lp, x, y_eq, y_ineq, correction, scale_p, scale_d):
    """Map a correction-LP solution back: x* + x̂ / scale_p (clipped to the box
    against rounding) and y* + ŷ / scale_d (ineq part projected to >= 0)."""
    n, n_eq = x.shape[0], lp.n_eq
    dy = correction.dual_eq / scale_d
    return SaddleState(
        primal=jnp.clip(
            x + correction.primal[:n] / scale_p, lp.lower_bounds, lp.upper_bounds
        ),
        dual_ineq=jnp.maximum(y_ineq + dy[n_eq:], 0.0),
        dual_eq=y_eq + dy[:n_eq],
    )


# Main-solve arguments the correction solves of ``refine`` must not get: the
# polishing set, and ``bound_target``, which is in the original LP's
# objective units, not the correction LP's.
_REFINE_DROPPED_KWARGS = _POLISH_DROPPED_KWARGS | {"bound_target"}


def _check_refinement_options(inner_tol, max_rounds, max_scale_growth, max_scale):
    if not 0.0 < inner_tol < 1.0:
        raise ValueError("inner_tol must be in (0, 1)")
    if max_rounds < 0:
        raise ValueError("max_rounds must be >= 0")
    if max_scale_growth <= 1.0 or max_scale < 1.0:
        raise ValueError("max_scale_growth must be > 1 and max_scale >= 1")


def refine(
    lp: JaddleLP,
    solution,
    tol=1e-8,
    primal_feasibility_tolerance=None,
    dual_feasibility_tolerance=None,
    dual_gap_tolerance=None,
    inner_tol=1e-4,
    max_rounds=8,
    max_scale_growth=2.0**12,
    max_scale=2.0**40,
    fix_threshold=None,
    max_epochs=None,
    max_seconds=None,
    **kwargs,
):
    """
    Iterative refinement (Gleixner, Steffy & Wolter, INFORMS JOC 2016) of a
    given point of ``lp``: the refinement rounds of ``solve_with_refinement``
    without its first solve, from ``solution`` (a ``SaddleState``, e.g. a
    loose ``solve()`` result's). A point that is already certified takes no
    round.

    Each round builds the correction LP at the current point (x*, y*): the
    same problem in the shifted, scaled variables ẑ = scale_p (z - z*) and
    ŷ = scale_d (y - y*), whose right-hand side is the primal residual and
    whose objective is the reduced cost, both blown up to O(1) (see
    ``_correction_lp``). It is solved loosely from zero and the scaled-down
    correction is added to the point. Each round restarts the solver on a
    fresh, well-scaled problem, so the feasibility and gap tails of a long
    solve become the first epochs of a short one.

    Scales are powers of 2: ``scale_p`` is 1 / the ∞-norm primal residual and
    ``scale_d`` 1 / the ∞-norm dual residual. Both grow by at most
    ``max_scale_growth`` per round and stay below ``max_scale``.

    A correction LP's tolerances are its share of the original's targets: each
    round asks for ``inner_tol`` times the current residuals, or the final
    tolerances if those are looser, converted to the correction LP's units and
    relative norms. A large correctly-signed reduced cost inflates the
    correction's ``‖c‖``, so a plain relative tolerance would stop it before
    it improved anything.

    The best point seen is returned. Refinement stops when the point is
    certified, after ``max_rounds`` rounds, or when a round fails to halve the
    worst residual-to-tolerance ratio.

    Args:
        solution: The starting point, a ``SaddleState`` of ``lp`` (with an
            empty constraint block padded to one row, as ``solve()`` returns
            it, or not).
        tol: Default for the three tolerances below.
        primal_feasibility_tolerance, dual_feasibility_tolerance,
            dual_gap_tolerance: As in ``solve()``; ``None`` means ``tol``.
        inner_tol: The per-round reduction asked of each correction solve.
        max_rounds: Refinement rounds at most.
        max_scale_growth: Per-round growth cap on each scale factor.
        max_scale: Absolute cap on each scale factor.
        fix_threshold: Experimental. Columns and slacks near a bound whose
            scaled reduced cost absorbs into it by at least this much are
            snapped onto it and fixed in the correction LP (see
            ``_correction_lp``). ``None`` (default) keeps Gleixner's exact
            correction LP. 100 helped small random LPs but wrecked stp3d's
            dual (DFR 1e-4 -> 1.15 in one round): a row whose columns are all
            fixed leaves its correction dual free to drift.
        max_epochs: Epoch budget across every round.
        max_seconds: Wall-clock budget for the whole call.
        **kwargs: Passed to the correction solves (``solve()``), except the
            start point, ``k_init``, ``vertex_bias``, ``primal_stop``,
            ``reference_objective`` and ``bound_target``.

    Returns:
        A dict: ``"solution"`` the best point, ``"converged"`` whether it is
        certified, ``"stop_reason"`` (``"certificate"``, ``"max_rounds"``,
        ``"time_limit"``, ``"max_epochs"``, ``"refinement_stalled"``, or a
        correction solve's ``"interrupted"`` / ``"cancelled"``), ``"epochs"``
        summed over the rounds, ``"solve_seconds"`` the call's wall time, and
        a ``"refinement"`` dict: ``rounds``, ``epochs_per_round``, ``scales``
        (``(scale_p, scale_d)`` per round) and ``history`` (relative PFR, DFR
        and gap of the start point and after each round).
    """
    return _refine(
        lp,
        solution,
        tol,
        primal_feasibility_tolerance,
        dual_feasibility_tolerance,
        dual_gap_tolerance,
        inner_tol,
        max_rounds,
        max_scale_growth,
        max_scale,
        fix_threshold,
        max_epochs,
        max_seconds,
        time.time(),
        kwargs,
    )


def _refine(
    lp,
    solution,
    tol,
    primal_feasibility_tolerance,
    dual_feasibility_tolerance,
    dual_gap_tolerance,
    inner_tol,
    max_rounds,
    max_scale_growth,
    max_scale,
    fix_threshold,
    max_epochs,
    max_seconds,
    entry_time,
    kwargs,
):
    """``refine`` with its clock started at ``entry_time`` (so
    ``solve_with_refinement``'s budget covers its first solve too)."""
    if not isinstance(lp, JaddleLP):
        lp = to_jaddle_sparse(lp)
    # solve() pads an empty constraint class with a zero row and returns duals
    # of that padded size; pad here so the certificate below sees the same LP.
    lp = __pad_empty_blocks(lp)
    _require_no_cones(lp, "refine")
    _check_refinement_options(inner_tol, max_rounds, max_scale_growth, max_scale)

    p_tol = tol if primal_feasibility_tolerance is None else primal_feasibility_tolerance
    d_tol = tol if dual_feasibility_tolerance is None else dual_feasibility_tolerance
    g_tol = tol if dual_gap_tolerance is None else dual_gap_tolerance
    gap_key = _GAP_TEST_KEYS[kwargs.get("gap_test", "pdlp")]
    norm = kwargs.get("termination_norm", "l2")
    cert_options = {"norm": norm, "dual_residual": kwargs.get("dual_residual", "pdlp")}
    verbose = kwargs.get("verbose", False)
    sub_kwargs = {k: v for k, v in kwargs.items() if k not in _REFINE_DROPPED_KWARGS}
    b_norm = float(_vector_norm(lp.b, norm))
    c_norm = float(_vector_norm(lp.c, norm))
    dtype = lp.c.dtype

    def seconds_left():
        if max_seconds is None:
            return None
        return max_seconds - (time.time() - entry_time)

    def epochs_left(used):
        return None if max_epochs is None else int(max_epochs) - used

    def certify(state):
        cert = evaluate_lp_certificate(
            lp, state.primal, state.dual_eq, state.dual_ineq, **cert_options
        )
        cert = {k: float(v) for k, v in cert.items()}
        gap = cert[gap_key] if np.isfinite(cert["duality_gap"]) else np.inf
        # Worst residual-to-tolerance ratio: <= 1 means certified.
        cert["score"] = max(
            cert["relative_primal_feasibility_residual"] / p_tol,
            cert["relative_dual_feasibility_residual"] / d_tol,
            gap / g_tol,
        )
        return cert

    def history_entry(cert):
        return (
            cert["relative_primal_feasibility_residual"],
            cert["relative_dual_feasibility_residual"],
            cert[gap_key],
        )

    # At the LP's precision (a point may come from a solve at another).
    state = SaddleState(
        primal=jnp.asarray(solution.primal, dtype),
        dual_ineq=jnp.asarray(solution.dual_ineq, dtype),
        dual_eq=jnp.asarray(solution.dual_eq, dtype),
    )
    cert = certify(state)
    best, best_cert = state, cert
    history = [history_entry(cert)]
    epochs_per_round, scales = [], []
    stop_reason = None
    epochs = 0
    base = None
    scale_p = scale_d = 1.0

    rounds = 0
    while best_cert["score"] > 1.0:
        if rounds >= max_rounds:
            stop_reason = "max_rounds"
            break
        left = seconds_left()
        if left is not None and left <= 0:
            stop_reason = "time_limit"
            break
        remaining = epochs_left(epochs)
        if remaining is not None and remaining <= 0:
            stop_reason = "max_epochs"
            break
        if base is None:
            base = _slack_form_base(lp)

        x, y_eq, y_ineq = best.primal, best.dual_eq, best.dual_ineq
        x = jnp.clip(x, lp.lower_bounds, lp.upper_bounds)
        inf_cert = evaluate_lp_certificate(
            lp, x, y_eq, y_ineq, norm="inf", dual_residual=cert_options["dual_residual"]
        )
        pfr_inf = float(inf_cert["primal_feasibility_residual"])
        dfr_inf = float(inf_cert["dual_feasibility_residual"])
        gap_den = 1.0 + abs(best_cert["objective"]) + abs(best_cert["dual_objective"])
        gap_abs = best_cert[gap_key] * gap_den
        scale_p = _pow2_scale(pfr_inf, scale_p, max_scale_growth, max_scale)
        scale_d = _pow2_scale(dfr_inf, scale_d, max_scale_growth, max_scale)
        correction_lp, x = _correction_lp(
            base, lp, x, y_eq, y_ineq, scale_p, scale_d, fix_threshold
        )

        # Absolute targets in the original's units: inner_tol of the current
        # residual, or the final target if that is looser. In the correction
        # LP's units they scale by scale_p / scale_d / both, and solve() divides
        # by its own 1 + ‖b̂‖, 1 + ‖ĉ‖ and 1 + |p̂| + |d̂|. The correction
        # starts at p̂ = 0, d̂ = -ĝ with ĝ = scale_p scale_d gap, so its gap
        # denominator is estimated as 1 + 2 ĝ.
        pfr_abs = best_cert["primal_feasibility_residual"]
        dfr_abs = best_cert["dual_feasibility_residual"]
        p_target = max(p_tol * (1.0 + b_norm), inner_tol * pfr_abs) * scale_p
        d_target = max(d_tol * (1.0 + c_norm), inner_tol * dfr_abs) * scale_d
        g_target = max(g_tol * gap_den, inner_tol * gap_abs) * scale_p * scale_d
        b_hat = float(_vector_norm(correction_lp.b, norm))
        c_hat = float(_vector_norm(correction_lp.c, norm))
        # Rounded down to powers of 2, so the correction solves share
        # compiled programs (``_pow2_floor``).
        sub_tolerances = {
            "primal_feasibility_tolerance": _pow2_floor(
                min(inner_tol, p_target / (1.0 + b_hat))
            ),
            "dual_feasibility_tolerance": _pow2_floor(
                min(inner_tol, d_target / (1.0 + c_hat))
            ),
            "dual_gap_tolerance": _pow2_floor(
                min(inner_tol, g_target / (1.0 + 2.0 * gap_abs * scale_p * scale_d))
            ),
        }
        if verbose:
            print(
                f"Refinement round {rounds + 1}: scale_p 2^{np.log2(scale_p):.0f}, "
                f"scale_d 2^{np.log2(scale_d):.0f}; correction tolerances "
                + ", ".join(f"{v:.1e}" for v in sub_tolerances.values())
            )
        sub = solve(
            correction_lp,
            **{
                **sub_kwargs,
                **sub_tolerances,
                "max_epochs": remaining,
                "max_seconds": left,
            },
        )
        rounds += 1
        epochs += sub["epochs"]
        epochs_per_round.append(sub["epochs"])
        scales.append((scale_p, scale_d))
        if sub["stop_reason"] in ("interrupted", "cancelled"):
            stop_reason = sub["stop_reason"]
            break
        state = _apply_correction(
            lp, x, y_eq, y_ineq, sub["solution"], scale_p, scale_d
        )
        cert = certify(state)
        history.append(history_entry(cert))
        if verbose:
            print(
                f"  -> PFR {cert['relative_primal_feasibility_residual']:.2e}, "
                f"DFR {cert['relative_dual_feasibility_residual']:.2e}, "
                f"gap {cert[gap_key]:.2e} ({sub['epochs']} epochs)"
            )
        improved = cert["score"] <= 0.5 * best_cert["score"]
        if cert["score"] < best_cert["score"]:
            best, best_cert = state, cert
        if not improved and best_cert["score"] > 1.0:
            stop_reason = "refinement_stalled"
            break

    certified = best_cert["score"] <= 1.0
    return {
        "solution": best,
        "converged": certified,
        "stop_reason": "certificate" if certified else stop_reason,
        "epochs": epochs,
        "solve_seconds": time.time() - entry_time,
        "refinement": {
            "rounds": rounds,
            "epochs_per_round": epochs_per_round,
            "scales": scales,
            "history": history,
        },
    }


def solve_with_refinement(
    lp: JaddleLP,
    tol=1e-8,
    primal_feasibility_tolerance=None,
    dual_feasibility_tolerance=None,
    dual_gap_tolerance=None,
    inner_tol=1e-4,
    max_rounds=8,
    max_scale_growth=2.0**12,
    max_scale=2.0**40,
    fix_threshold=None,
    max_epochs=None,
    max_seconds=None,
    **kwargs,
):
    """
    ``solve()`` with iterative refinement (Gleixner, Steffy & Wolter, INFORMS
    JOC 2016): a first solve stops at the loose ``inner_tol``, then
    ``refine`` takes its point to the final tolerances (see ``refine`` for
    the rounds).

    Args:
        tol: Default for the three tolerances below.
        primal_feasibility_tolerance, dual_feasibility_tolerance,
            dual_gap_tolerance: As in ``solve()``; ``None`` means ``tol``.
        inner_tol: Relative tolerance of the first solve, and the per-round
            reduction asked of each correction solve.
        max_rounds: Refinement rounds after the first solve.
        max_scale_growth, max_scale, fix_threshold: As in ``refine``.
        max_epochs: Epoch budget across the first solve and every round.
        max_seconds: Wall-clock budget for the whole call.
        **kwargs: Passed to ``solve()``. The correction solves get them too,
            except the start point, ``k_init``, ``vertex_bias``,
            ``primal_stop``, ``reference_objective`` and ``bound_target``.

    Returns:
        ``solve()``'s result dict for the first solve, with ``"solution"`` the
        best point, ``"converged"`` / ``"stop_reason"`` describing it,
        ``"epochs"`` summed over every solve, ``"solve_seconds"`` and
        ``"corrected_seconds"`` set to the whole call's wall time, and a
        ``"refinement"`` dict: ``rounds``, ``epochs_per_round``, ``scales``
        (``(scale_p, scale_d)`` per round) and ``history`` (relative PFR, DFR
        and gap after the first solve and each round).
    """
    entry_time = time.time()
    if not isinstance(lp, JaddleLP):
        lp = to_jaddle_sparse(lp)
    # solve() pads an empty constraint class with a zero row and returns duals
    # of that padded size; pad here so the certificate sees the same LP.
    lp = __pad_empty_blocks(lp)
    _require_no_cones(lp, "solve_with_refinement")
    _check_refinement_options(inner_tol, max_rounds, max_scale_growth, max_scale)

    p_tol = tol if primal_feasibility_tolerance is None else primal_feasibility_tolerance
    d_tol = tol if dual_feasibility_tolerance is None else dual_feasibility_tolerance
    g_tol = tol if dual_gap_tolerance is None else dual_gap_tolerance
    loose = max(inner_tol, min(p_tol, d_tol, g_tol))
    result = solve(
        lp,
        primal_feasibility_tolerance=max(p_tol, loose),
        dual_feasibility_tolerance=max(d_tol, loose),
        dual_gap_tolerance=max(g_tol, loose),
        max_epochs=max_epochs,
        max_seconds=max_seconds,
        **kwargs,
    )
    first_epochs = result["epochs"]
    interrupted = result["stop_reason"] == "interrupted"
    refined = _refine(
        lp,
        result["solution"],
        tol,
        p_tol,
        d_tol,
        g_tol,
        inner_tol,
        0 if interrupted else max_rounds,
        max_scale_growth,
        max_scale,
        fix_threshold,
        None if max_epochs is None else int(max_epochs) - first_epochs,
        max_seconds,
        entry_time,
        kwargs,
    )
    stop_reason = refined["stop_reason"]
    if interrupted and not refined["converged"]:
        stop_reason = "interrupted"
    elif stop_reason is None:
        stop_reason = result["stop_reason"]
    wall = time.time() - entry_time
    result["solution"] = refined["solution"]
    result["converged"] = refined["converged"]
    result["stop_reason"] = stop_reason
    result["epochs"] = first_epochs + refined["epochs"]
    result["solve_seconds"] = wall
    result["corrected_seconds"] = wall
    result["refinement"] = refined["refinement"]
    return result


# %%


def _project_rays(lp: JaddleLP, primal_ray, dual_ray_eq, dual_ray_ineq):
    """Project candidate rays onto the cones a certificate needs: the primal
    ray onto the recession cone of the bounds (d_j >= 0 under a finite lower
    bound, <= 0 under a finite upper one, so boxed variables get 0) and the
    inequality part of the dual ray onto y >= 0. A certificate for the
    projected ray is a certificate, so projecting only discards noise."""
    d = jnp.where(
        jnp.isfinite(lp.lower_bounds), jnp.maximum(primal_ray, 0.0), primal_ray
    )
    d = jnp.where(jnp.isfinite(lp.upper_bounds), jnp.minimum(d, 0.0), d)
    return d, dual_ray_eq, jnp.maximum(dual_ray_ineq, 0.0)


def evaluate_infeasibility_certificate(
    lp: JaddleLP, primal_ray, dual_ray_eq, dual_ray_ineq
):
    """
    PDLP's infeasibility tests (Applegate et al., "Infeasibility detection
    with primal-dual hybrid gradient for large-scale linear programming",
    2021) for candidate rays, in true units and ∞-norms. The rays are first
    projected onto their cones (see ``_project_rays``); both tests are
    invariant to the rays' scale.

    Primal infeasibility (Farkas): a dual ray ``y`` (``y_ineq >= 0``) with
    ``q = Aᵀy`` and dual ray objective
    ``F = Σ_j inf_{l_j<=x_j<=u_j} q_j x_j − bᵀy``, where only the components
    of ``q`` some finite bound absorbs count towards the infimum and the rest
    are its infeasibility. If the
    infeasibility were 0 and ``F > 0``, every x in the box would have
    ``yᵀ(Ax − b) > 0``, which no feasible x can. The test is
    ``F > 0`` and ``infeasibility / F <= tol``; it then holds for no LP with a
    feasible point of ‖x‖₁ < 1/tol.

    Dual infeasibility (the primal is unbounded if feasible): a primal ray
    ``d`` in the bounds' recession cone with ``cᵀd < 0`` and infeasibility
    ``max(‖A_eq d‖∞, ‖max(A_ineq d, 0)‖∞)``. The test is ``cᵀd < 0`` and
    ``infeasibility / (−cᵀd) <= tol``; it then holds for no LP with a dual
    feasible point of ‖y‖₁ < 1/tol.

    A ray objective counts as positive (negative) only when it exceeds
    ``1000·eps`` times the sum of the magnitudes it is computed from, so
    rounding noise in a ray with zero infeasibility cannot certify.

    Returns a dict: ``dual_ray_objective``, ``dual_ray_infeasibility``,
    ``primal_infeasibility_ratio`` (the Farkas test's ratio, ``inf`` unless
    ``F > 0``), ``primal_ray_objective``, ``primal_ray_infeasibility`` and
    ``dual_infeasibility_ratio`` (``inf`` unless ``cᵀd < 0``).
    """
    d, y_eq, y_ineq = _project_rays(lp, primal_ray, dual_ray_eq, dual_ray_ineq)
    finite_lower = jnp.isfinite(lp.lower_bounds)
    finite_upper = jnp.isfinite(lp.upper_bounds)
    lower = jnp.where(finite_lower, lp.lower_bounds, 0.0)
    upper = jnp.where(finite_upper, lp.upper_bounds, 0.0)

    # Farkas ray. A positive q_j is bounded below only by a finite lower
    # bound, a negative one only by a finite upper bound.
    y = jnp.concatenate([y_eq, y_ineq])
    q = spmv(lp.A_T, y)
    absorb_lower = (q > 0.0) & finite_lower
    absorb_upper = (q < 0.0) & finite_upper
    box_infimum = jnp.where(
        absorb_lower, q * lower, jnp.where(absorb_upper, q * upper, 0.0)
    )
    dual_ray_objective = jnp.sum(box_infimum) - lp.b @ y
    dual_ray_infeasibility = jnp.max(
        jnp.where(absorb_lower | absorb_upper, 0.0, jnp.abs(q)), initial=0.0
    )
    # An objective within rounding of zero is no evidence: a ray with zero
    # infeasibility would otherwise certify on noise alone.
    noise = 1e3 * jnp.finfo(q.dtype).eps
    dual_significant = dual_ray_objective > noise * (
        jnp.sum(jnp.abs(box_infimum)) + jnp.abs(lp.b) @ jnp.abs(y)
    )
    primal_infeasibility_ratio = jnp.where(
        dual_significant,
        dual_ray_infeasibility / jnp.where(dual_significant, dual_ray_objective, 1.0),
        jnp.inf,
    )

    # Unbounded ray.
    Ad = spmv(lp.A, d)
    primal_ray_objective = lp.c @ d
    primal_ray_infeasibility = jnp.maximum(
        jnp.max(jnp.abs(Ad[: lp.n_eq]), initial=0.0),
        jnp.max(jnp.maximum(Ad[lp.n_eq :], 0.0), initial=0.0),
    )
    primal_significant = -primal_ray_objective > noise * (jnp.abs(lp.c) @ jnp.abs(d))
    dual_infeasibility_ratio = jnp.where(
        primal_significant,
        primal_ray_infeasibility
        / jnp.where(primal_significant, -primal_ray_objective, 1.0),
        jnp.inf,
    )

    return {
        "dual_ray_objective": dual_ray_objective,
        "dual_ray_infeasibility": dual_ray_infeasibility,
        "primal_infeasibility_ratio": primal_infeasibility_ratio,
        "primal_ray_objective": primal_ray_objective,
        "primal_ray_infeasibility": primal_ray_infeasibility,
        "dual_infeasibility_ratio": dual_infeasibility_ratio,
    }


def _min_norm_correction(M, rhs, iter_lim=2000):
    """Minimum-norm δ with M δ = rhs (least squares if inconsistent). The
    iteration cap bounds the cost of a check on a large LP; an unconverged
    correction just fails the certificate test that follows."""
    from scipy.sparse.linalg import lsqr

    if M.shape[0] == 0 or M.shape[1] == 0:
        return np.zeros(M.shape[1])
    return lsqr(M, rhs, atol=1e-15, btol=1e-15, iter_lim=iter_lim)[0]


def _refine_rays(A, n_eq, lower, upper, d, y_eq, y_ineq):
    """
    Remove the small infeasibility of nearly-certifying rays while keeping
    their sign pattern, on the host with scipy.

    Farkas ray: the components of ``q = Aᵀy`` no bound absorbs are set to 0
    exactly by the minimum-norm change to the rows ``y`` already uses
    (equality rows, and inequality rows with ``y > 0``). Unbounded ray: the
    equality rows and the violated inequality rows of ``A d`` are set to 0 by
    the minimum-norm change to the columns ``d`` already moves (plus free
    columns). PDHG's iterate differences reach the right pattern long before
    their infeasibility falls to a tight tolerance (it decays like 1/k), so
    this turns an early, rough ray into a certificate.
    The result must still be checked with ``evaluate_infeasibility_certificate``.
    """
    finite_lower, finite_upper = np.isfinite(lower), np.isfinite(upper)

    y = np.concatenate([y_eq, y_ineq])
    q = A.T @ y
    absorbed = ((q > 0) & finite_lower) | ((q < 0) & finite_upper)
    cols = np.flatnonzero(~absorbed & (q != 0))
    rows = np.concatenate([np.arange(n_eq), n_eq + np.flatnonzero(y_ineq > 0)])
    if cols.size:
        y = y.copy()
        y[rows] += _min_norm_correction(A[rows][:, cols].T.tocsr(), -q[cols])

    Ad = A @ d
    rows = np.concatenate([np.arange(n_eq), n_eq + np.flatnonzero(Ad[n_eq:] > 0)])
    cols = np.flatnonzero((d != 0) | (~finite_lower & ~finite_upper))
    if rows.size:
        d = d.copy()
        d[cols] += _min_norm_correction(A[rows][:, cols].tocsr(), -Ad[rows])

    return d, y[:n_eq], y[n_eq:]


def detect_infeasibility(
    lp: JaddleLP,
    tol=1e-8,
    max_epochs=None,
    max_seconds=None,
    first_check_epoch=4,
    refine=True,
    **kwargs,
):
    """
    Detect an infeasible or unbounded LP the PDLP way: on such a problem the
    PDHG iterates diverge, and their per-iteration difference converges to a
    direction (the infimal displacement vector) whose dual part is a Farkas
    ray when the primal is infeasible and whose primal part is an unbounded
    ray when the dual is infeasible.

    ``solve()`` runs in chunks whose total length doubles (``first_check_epoch``,
    then 2×, 4×, … epochs), each warm-started from the last iterate with its
    step-size state. After each chunk, the difference between the chunk's end
    and start points is tested with ``evaluate_infeasibility_certificate``
    against ``tol``. If ``solve()`` certifies optimality instead, the LP is
    feasible and bounded.

    The raw difference converges slowly: its infeasibility ratio falls like
    1/iterations (measured on a random LP with a contradictory row pair: 1e-4
    after ~100 epochs, still ~1e-6 after 4000). Its sign pattern settles much
    earlier, so with ``refine=True`` (default) a ray that fails the test is
    corrected by ``_refine_rays`` (a minimum-norm least-squares fix on the
    host, with scipy) and re-tested; on that LP the refined ray certified to
    1e-14 from 64 epochs.

    The certificates are sound up to scale: a primal-infeasibility result
    rules out any feasible point with ‖x‖₁ < 1/tol, a dual-infeasibility
    result any dual feasible point with ‖y‖₁ < 1/tol (see
    ``evaluate_infeasibility_certificate``). Run in float64 for tight
    ``tol``.

    The solve keeps ``solve()``'s restarted averaging and ``k`` rebalancing
    (PDLP detects on restarted PDHG too) but sets ``report_best=False``, since
    a best-merit point can freeze on a diverging trajectory. Measured on six
    netlib ``infeas`` problems (30 s each): last-iterate PDHG with restarts
    off and ``k`` frozen detected none; restarted averaging detected bgdbg1
    and reactor; adding ``k`` rebalancing (these defaults) also detected box1
    and ex72a, and left forest6 at 2.5e-8.

    Args:
        tol: Relative tolerance for both infeasibility tests (PDLP's default
            is 1e-8).
        max_epochs: Epoch budget across all chunks. ``None`` = no limit.
        max_seconds: Wall-clock budget for the whole call.
        first_check_epoch: Length of the first chunk, i.e. the earliest check.
        refine: Try the least-squares ray refinement when the raw ray fails.
        **kwargs: Passed to ``solve()``, including its optimality tolerances,
            which decide the ``"optimal"`` outcome. They default to ``tol``
            (not ``solve()``'s 1e-3), so an almost-feasible LP is not
            reported optimal.

    Returns:
        dict with
            * ``"status"``: ``"primal_infeasible"``, ``"dual_infeasible"``,
              ``"optimal"`` (``solve()`` certified optimality) or
              ``"undetermined"`` (budget spent, interrupted, or ``solve()``
              stopped on ``primal_stop``). When both tests pass,
              ``"primal_infeasible"`` wins.
            * ``"primal_ray"``, ``"dual_ray_eq"``, ``"dual_ray_ineq"``: the last
              candidate rays, projected onto their cones and scaled to unit
              ∞-norm (``None`` before the first check).
            * ``"certificate"``: ``evaluate_infeasibility_certificate``'s dict
              for those rays, as floats (``None`` before the first check).
            * ``"epochs"``, ``"seconds"``: epochs run and the whole call's wall
              time.
            * ``"result"``: the last ``solve()`` result.
    """
    entry_time = time.time()
    if not isinstance(lp, JaddleLP):
        lp = to_jaddle_sparse(lp)
    lp = __pad_empty_blocks(lp)
    _require_no_cones(lp, "detect_infeasibility")
    if first_check_epoch < 1:
        raise ValueError("first_check_epoch must be >= 1")
    for key, value in (
        ("report_best", False),
        # "optimal" must be as strict as an infeasibility claim: at solve()'s
        # default 1e-3, netlib's almost-feasible cplex2 certified as optimal.
        ("primal_feasibility_tolerance", tol),
        ("dual_feasibility_tolerance", tol),
        ("dual_gap_tolerance", tol),
    ):
        kwargs.setdefault(key, value)
    verbose = kwargs.get("verbose", False)

    state = kwargs.pop("initial_solution", None)
    if state is None:
        state = lp.initial_solution()
    opt_state = kwargs.pop("initial_opt_state", None)

    if refine:
        A_host = __convert_to_scipy(lp.A).tocsr()
        lower_host = np.asarray(lp.lower_bounds)
        upper_host = np.asarray(lp.upper_bounds)

    def check(d, y_eq, y_ineq):
        # The rays scaled to unit ∞-norm (the dual ray as a whole), and their
        # certificate as floats.
        cert = {
            key: float(value)
            for key, value in evaluate_infeasibility_certificate(
                lp, d, y_eq, y_ineq
            ).items()
        }
        d_scale = float(jnp.max(jnp.abs(d), initial=0.0))
        y_scale = float(jnp.max(jnp.abs(jnp.concatenate([y_eq, y_ineq])), initial=0.0))
        rays = (
            d / d_scale if d_scale > 0.0 else d,
            y_eq / y_scale if y_scale > 0.0 else y_eq,
            y_ineq / y_scale if y_scale > 0.0 else y_ineq,
        )
        return rays, cert

    def passes(cert):
        return (
            cert["primal_infeasibility_ratio"] <= tol
            or cert["dual_infeasibility_ratio"] <= tol
        )

    status = "undetermined"
    rays = (None, None, None)
    cert = None
    epochs = 0
    chunk = int(first_check_epoch)
    result = None

    while True:
        if max_epochs is not None:
            chunk = min(chunk, int(max_epochs) - epochs)
        left = None
        if max_seconds is not None:
            left = max_seconds - (time.time() - entry_time)
            if left <= 0:
                if result is not None:
                    break
                left = 1e-6  # spent before the first chunk: solve() reports it
        result = solve(
            lp,
            max_epochs=chunk,
            max_seconds=left,
            initial_solution=state,
            initial_opt_state=opt_state,
            **kwargs,
        )
        epochs += result["epochs"]
        new = result["solution"]
        if result["stop_reason"] == "certificate":
            status = "optimal"
            break
        if result["stop_reason"] not in ("max_epochs", "time_limit"):
            break  # interrupted, or primal_stop's heuristic stop

        candidate = _project_rays(
            lp,
            new.primal - state.primal,
            new.dual_eq - state.dual_eq,
            new.dual_ineq - state.dual_ineq,
        )
        rays, cert = check(*candidate)
        if verbose:
            print(
                f"Infeasibility check after {epochs} epochs: primal-infeasibility "
                f"ratio {cert['primal_infeasibility_ratio']:.2e}, "
                f"dual-infeasibility ratio {cert['dual_infeasibility_ratio']:.2e}"
            )
        if refine and not passes(cert):
            refined = _refine_rays(
                A_host,
                lp.n_eq,
                lower_host,
                upper_host,
                *(np.asarray(v) for v in candidate),
            )
            refined_rays, refined_cert = check(
                *_project_rays(lp, *(jnp.asarray(v, lp.c.dtype) for v in refined))
            )
            if verbose:
                print(
                    "  refined: primal-infeasibility ratio "
                    f"{refined_cert['primal_infeasibility_ratio']:.2e}, "
                    "dual-infeasibility ratio "
                    f"{refined_cert['dual_infeasibility_ratio']:.2e}"
                )
            if passes(refined_cert):
                rays, cert = refined_rays, refined_cert
        if cert["primal_infeasibility_ratio"] <= tol:
            status = "primal_infeasible"
            break
        if cert["dual_infeasibility_ratio"] <= tol:
            status = "dual_infeasible"
            break
        if result["stop_reason"] == "time_limit" or (
            max_epochs is not None and epochs >= max_epochs
        ):
            break

        state, opt_state = new, result["opt_state"]
        chunk = epochs  # double the total length

    return {
        "status": status,
        "primal_ray": rays[0],
        "dual_ray_eq": rays[1],
        "dual_ray_ineq": rays[2],
        "certificate": cert,
        "epochs": epochs,
        "seconds": time.time() - entry_time,
        "result": result,
    }


def _obbt_spectral_norm(A, A_T, use_csr, a_csr, a_t_csr, iterations=30):
    """Power-iteration estimate of ``||A||_2`` (multiplied by 1.05 margin)."""
    m, n = A.shape
    dtype = _wide(A.data.dtype)
    if m == 0 or n == 0 or A.nse == 0:
        return 1.0

    def mv(tr, v):
        if use_csr:
            csr = a_t_csr if tr else a_csr
            mm, nn = (n, m) if tr else (m, n)
            return _csr_spmv(csr[0], csr[1], csr[2], v, mm, nn)
        return spmv(A_T if tr else A, v)

    @jax.jit
    def _estimate():
        key = jax.random.PRNGKey(0)
        v = jax.random.normal(key, (n,), dtype=dtype)
        v = v / jnp.maximum(jnp.linalg.norm(v), 1e-12)

        def body(_, vec):
            u = mv(False, vec)
            w = mv(True, u)
            norm = jnp.linalg.norm(w)
            return jnp.where(norm > 0, w / norm, vec)

        v = jax.lax.fori_loop(0, iterations, body, v)
        return jnp.linalg.norm(mv(False, v))

    return max(float(_estimate()) * 1.05, 1e-6)


@jo._with_local_settings
def obbt_bounds(
    lp,
    vars_idx,
    lower,
    upper,
    is_int=None,
    x_init=None,
    batch_size=64,
    max_iterations=256,
    scale=True,
    polish_sweeps=3,
    round_slack=1e-6,
    cont_widen=1e-7,
    ruiz_iterations=20,
    pc_iterations=1,
):
    """GPU-batched optimality-based bound tightening (OBBT) with **rigorous**
    Lagrangian dual certification.

    For each column ``j`` in ``vars_idx``, runs two batched PDHG solves:
    ``min (+e_j)^T x`` (lower bound) and ``min (-e_j)^T x`` (upper bound) over
    ``lp``'s constraints and ``[lower, upper]``. On GPU, all ``batch_size``
    objectives share a single cuSPARSE CSR SpMM per iteration (``_csr_spmv``).

    Soundness: primal objective values are NEVER trusted. Every tightened
    bound comes from the unscaled exact ``float64`` Lagrangian dual bound
    with zero reduced-cost tolerance (``r = ±e_j + A^T y``), rounded inward
    for integers (``ceil(L - round_slack)`` / ``floor(U + round_slack)``) and
    widened outward for continuous variables (``cont_widen * (1 + |val|)``).

    Returns ``(new_lower, new_upper, infeasible, stats)``.
    """
    import scipy.sparse as sp

    started = time.perf_counter()
    n = int(lp.c.shape[0])
    lower = np.array(lower, dtype=np.float64, copy=True)
    upper = np.array(upper, dtype=np.float64, copy=True)
    if is_int is None:
        is_int = np.zeros(n, dtype=bool)
    else:
        is_int = np.asarray(is_int, dtype=bool)
    vars_idx = np.asarray(vars_idx, dtype=np.int64).reshape(-1)
    # Filter to valid, unfixed columns.
    vars_idx = vars_idx[
        (vars_idx >= 0) & (vars_idx < n) & (upper[vars_idx] - lower[vars_idx] > 1e-6)
    ]
    stats = dict(
        tried=int(vars_idx.size),
        tightened=0,
        fixed=0,
        infeasible=False,
        seconds=0.0,
    )
    if vars_idx.size == 0 or max_iterations <= 0:
        stats["seconds"] = time.perf_counter() - started
        return lower, upper, False, stats

    # Build a working LP with zero objective and the current box.
    if isinstance(lp, JaddleLP):
        if lp.A.shape[0] == 0:
            stats["seconds"] = time.perf_counter() - started
            return lower, upper, False, stats
        A_host = __convert_to_scipy(lp.A).tocsr()
        AT_host = A_host.T.tocsr()
        b_host = np.asarray(lp.b, dtype=np.float64)
        n_eq = int(lp.n_eq)
        lp_work = lp.with_values(
            lp.values()._replace(
                c=jnp.zeros_like(lp.c),
                lower_bounds=jnp.asarray(lower, dtype=lp.lower_bounds.dtype),
                upper_bounds=jnp.asarray(upper, dtype=lp.upper_bounds.dtype),
            )
        )
    else:
        A_eq = sp.csr_matrix(lp.A_eq)
        A_ineq = sp.csr_matrix(lp.A_ineq)
        if A_eq.shape[0] + A_ineq.shape[0] == 0:
            stats["seconds"] = time.perf_counter() - started
            return lower, upper, False, stats
        A_host = sp.vstack([A_eq, A_ineq], format="csr")
        AT_host = A_host.T.tocsr()
        b_host = np.concatenate(
            [np.asarray(lp.b_eq, np.float64), np.asarray(lp.b_ineq, np.float64)]
        )
        n_eq = int(A_eq.shape[0])
        lp_work = LP(
            np.zeros(n, np.float64),
            A_eq,
            np.asarray(lp.b_eq, np.float64),
            A_ineq,
            np.asarray(lp.b_ineq, np.float64),
            lower,
            upper,
        )
        lp_work = to_jaddle_sparse(lp_work)

    m = int(A_host.shape[0])
    m_eq = n_eq
    m_ineq = m - m_eq
    if scale:
        lp_s, row_scale, col_scale, _ = scale_problem(
            lp_work,
            scaled_objective=False,
            scaled_rhs=True,
            augmented=False,
            ruiz_iter=ruiz_iterations,
            pc_iter=pc_iterations,
            cost_col_floor=0.0,
        )
        dr_host = np.asarray(row_scale, dtype=np.float64)
        dc_host = np.asarray(col_scale, dtype=np.float64)
    else:
        lp_s = lp_work
        dr_host = np.ones(m, dtype=np.float64)
        dc_host = np.ones(n, dtype=np.float64)

    state_dtype = _wide(lp_s.c.dtype)
    use_csr = (
        lp_s.A.nse > 0
        and lp_s.A_T.nse > 0
        and m > 0
        and n > 0
        and lp_s.A.indices_sorted
        and lp_s.A_T.indices_sorted
        and any(d.platform == "gpu" for d in lp_s.A.data.devices())
    )
    a_csr = a_t_csr = None
    if use_csr:
        a_csr = _bcoo_to_csr_arrays(lp_s.A.data, lp_s.A.indices, m)
        a_t_csr = _bcoo_to_csr_arrays(lp_s.A_T.data, lp_s.A_T.indices, n)

    norm_a = _obbt_spectral_norm(lp_s.A, lp_s.A_T, use_csr, a_csr, a_t_csr)
    step = jnp.asarray(0.99 / norm_a, dtype=state_dtype)
    b_s = lp_s.b.astype(state_dtype)
    lo_s = lp_s.lower_bounds.astype(state_dtype)
    up_s = lp_s.upper_bounds.astype(state_dtype)
    if x_init is not None:
        x0_host = np.asarray(x_init, dtype=np.float64) / np.where(dc_host > 0, dc_host, 1.0)
        x0 = jnp.clip(jnp.asarray(x0_host, dtype=state_dtype), lo_s, up_s)
    else:
        x0 = jnp.clip(jnp.zeros((n,), dtype=state_dtype), lo_s, up_s)

    def _run_batch_pdhg(c_mat):
        def mv(tr, vec):
            if use_csr:
                csr = a_t_csr if tr else a_csr
                mm, nn = (n, m) if tr else (m, n)
                return _csr_spmv(csr[0], csr[1], csr[2], vec, mm, nn)
            return spmv(lp_s.A_T if tr else lp_s.A, vec)

        def single(c_row):
            x = x0
            y = jnp.zeros((m,), dtype=state_dtype)
            y_avg = y
            ax = mv(False, x)
            half = max_iterations // 2

            def body(i, carry):
                x, y, y_avg, ax = carry
                aty = mv(True, y)
                x_new = jnp.clip(x - step * (c_row + aty), lo_s, up_s)
                ax_new = mv(False, x_new)
                ax_bar = 2.0 * ax_new - ax
                y_raw = y + step * (ax_bar - b_s)
                if m_eq > 0 and m_ineq > 0:
                    y_new = jnp.concatenate(
                        [y_raw[:m_eq], jnp.maximum(y_raw[m_eq:], 0.0)]
                    )
                elif m_ineq > 0:
                    y_new = jnp.maximum(y_raw, 0.0)
                else:
                    y_new = y_raw
                # Tail averaging over the second half gives cleaner duals.
                w = jnp.where(i >= half, 1.0 / jnp.maximum(i - half + 1, 1), 0.0).astype(
                    state_dtype
                )
                y_avg_new = y_avg + w * (y_new - y_avg)
                return (x_new, y_new, y_avg_new, ax_new)

            _, _, y_avg_out, _ = jax.lax.fori_loop(
                0, max_iterations, body, (x, y, y_avg, ax)
            )
            return y_avg_out

        return jax.vmap(single)(c_mat)

    run_batch = jax.jit(_run_batch_pdhg)

    # Build (2 * K) jobs: (var, +1) for lower bound, (var, -1) for upper bound.
    jobs = []
    for j in vars_idx.tolist():
        jobs.append((j, 1.0))
        jobs.append((j, -1.0))

    # Native box bound kernel if built (exact float64 certification, zero tol).
    try:
        from jaddle import _native as _jnative

        bound_kernel = _jnative.bound
    except Exception:
        bound_kernel = None

    b_size = max(1, int(batch_size))
    tightened_cols = set()
    infeasible = False
    # Precompute CSR int32 indices for optional Rust dual_ascent polish.
    idx_dtype = np.int32 if (m < 2**31 and n < 2**31 and A_host.nnz < 2**31) else np.int64
    a_ptr = A_host.indptr.astype(idx_dtype)
    a_idx = A_host.indices.astype(idx_dtype)
    a_val = np.asarray(A_host.data, dtype=np.float64)
    at_ptr = AT_host.indptr.astype(idx_dtype)
    at_idx = AT_host.indices.astype(idx_dtype)
    at_val = np.asarray(AT_host.data, dtype=np.float64)
    for start in range(0, len(jobs), b_size):
        chunk = jobs[start : start + b_size]
        pad = b_size - len(chunk)
        full_chunk = chunk + [chunk[-1]] * pad
        c_np = np.zeros((b_size, n), dtype=np.float64)
        for p, (j, sg) in enumerate(full_chunk):
            c_np[p, j] = sg
        y_batch = np.asarray(
            run_batch(jnp.asarray(c_np, dtype=state_dtype)), dtype=np.float64
        )
        for p, (j, sg) in enumerate(chunk):
            dc_j = dc_host[j] if dc_host[j] > 0 else 1.0
            y = y_batch[p] * (dr_host / dc_j)
            if m_ineq > 0:
                y[m_eq:] = np.maximum(y[m_eq:], 0.0)
            if not np.all(np.isfinite(y)):
                continue
            if bound_kernel is not None:
                c_vec = np.zeros(n, dtype=np.float64)
                c_vec[j] = sg
                if polish_sweeps > 0:
                    y, _ = bound_kernel.dual_ascent(
                        c_vec, a_ptr, a_idx, a_val, b_host, m_eq, y,
                        lower, upper, is_int, int(polish_sweeps), np.inf,
                    )
                # Recompute exact r = sg * e_j + A^T y and certify with tol = 0.0.
                _, _, lb_val, rigorous = bound_kernel.terms_and_widened_bound(
                    c_vec, at_ptr, at_idx, at_val,
                    b_host, m_eq, y, lower, upper, is_int, 0.0,
                )
            else:
                r = AT_host @ y
                r[j] += sg
                cont = ~is_int
                lo_w = np.where(cont, lower - cont_widen * (1.0 + np.abs(lower)), lower)
                up_w = np.where(cont, upper + cont_widen * (1.0 + np.abs(upper)), upper)
                terms = np.where(r > 0.0, r * lo_w, np.where(r < 0.0, r * up_w, 0.0))
                if not np.all(np.isfinite(terms)):
                    continue
                lb_val = float(-(b_host @ y) + np.sum(terms))
                rigorous = True
            if not (rigorous and np.isfinite(lb_val)):
                continue
            if sg > 0.0:
                cand = (
                    math.ceil(lb_val - round_slack)
                    if is_int[j]
                    else lb_val - cont_widen * (1.0 + abs(lb_val))
                )
                if cand > lower[j] + 1e-9 * (1.0 + abs(lower[j])):
                    lower[j] = cand
                    tightened_cols.add(j)
            else:
                ub_raw = -lb_val
                cand = (
                    math.floor(ub_raw + round_slack)
                    if is_int[j]
                    else ub_raw + cont_widen * (1.0 + abs(ub_raw))
                )
                if cand < upper[j] - 1e-9 * (1.0 + abs(upper[j])):
                    upper[j] = cand
                    tightened_cols.add(j)
            if lower[j] > upper[j] + (0.0 if is_int[j] else 1e-9 * (1.0 + abs(upper[j]))):
                infeasible = True
                break
        if infeasible:
            break

    stats["tightened"] = len(tightened_cols)
    stats["fixed"] = int(sum(upper[j] - lower[j] <= 1e-9 for j in tightened_cols))
    stats["infeasible"] = infeasible
    stats["seconds"] = time.perf_counter() - started
    return lower, upper, infeasible, stats
