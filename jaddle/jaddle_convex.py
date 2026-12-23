# %%
import jax
import jax.numpy as jnp
from optax.projections import projection_non_negative, projection_box
import optax
from typing import Any, NamedTuple
import copy
import time
from jaddle.jaddle_basic_types import JaddleCP, SaddleState, _dot, _wide, spmv
import jaddle.jaddle_optimisers as jo
from jaddle import jaddle_export as _export
import numpy as np

# Epoch budget for a chunk that should run until convergence: large enough never
# to bind, small enough that `count + n` cannot overflow an int32 counter.
_UNBOUNDED_EPOCHS = 2**30
# Target wall time of one chunk of epochs between host check-ins.
_CHUNK_TARGET_SECONDS = 1.0
# Buffered verbose-log rows / restart events per chunk.
_LOG_CAP = 64
_EVT_CAP = 64
# Epochs in a row whose reported point has non-finite metrics before a solve
# gives up: NaN iterates never recover.
_NON_FINITE_EPOCHS = 2

_ADAPTIVE_MODES = ("alternating", "extragradient", "pdhg", "halpern", "fista")
# Adaptive modes whose line search validates each step one iteration late.
_LAGGED_MODES = ("alternating", "pdhg", "halpern")


def _dual_stack(state):
    return jnp.concatenate([state.dual_eq, state.dual_ineq])


def _is_tracing(*vals):
    return any(isinstance(x, jax.core.Tracer) for v in vals for x in jax.tree.leaves(v))


def _default_int_dtype():
    return jnp.int64 if jax.config.jax_enable_x64 else jnp.int32


def _default_float_dtype():
    return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32


def _dev_zeros(shape, dtype, tracing):
    if tracing:
        return jnp.zeros(shape, dtype)
    return jax.device_put(np.zeros(shape, dtype=np.dtype(dtype)))


def _dev_ones(shape, dtype, tracing):
    if tracing:
        return jnp.ones(shape, dtype)
    return jax.device_put(np.ones(shape, dtype=np.dtype(dtype)))


def _dev_full(shape, fill_value, dtype, tracing):
    if tracing:
        return jnp.full(shape, fill_value, dtype)
    return jax.device_put(np.full(shape, fill_value, dtype=np.dtype(dtype)))


def _dev_scalar(value, dtype, tracing):
    if tracing:
        return jnp.asarray(value, dtype)
    return jax.device_put(np.asarray(value, dtype=np.dtype(dtype)))


def _kkt_residuals_with_raw(cp, state):
    """Like ``_kkt_residuals``, also returning the raw saddle operator
    ``SaddleState(∇ₓL, g_ineq(x), g_eq(x))`` from the same VJP."""
    lmap = getattr(cp, "_lagrangian_map", None)

    def lagrangian_with_obj(s):
        # (lagrangian, objective) as (value, aux), so value_and_grad gets the
        # objective without a second forward pass.
        if lmap is not None:
            obj, ineq, eq = lmap(s.primal)
        else:
            obj = cp.objective(s.primal)
            ineq = cp.constraints_ineq(s.primal)
            eq = cp.constraints_eq(s.primal)
        lagrangian = obj + s.dual_ineq @ ineq + s.dual_eq @ eq
        return lagrangian, obj

    (_, objective_value), gradient = jax.value_and_grad(
        lagrangian_with_obj, has_aux=True
    )(state)

    projected_primal = projection_box(
        state.primal - gradient.primal, cp.lower_bounds, cp.upper_bounds
    )
    primal_grad_norm = jnp.max(jnp.abs(state.primal - projected_primal))

    ineq_violations = jnp.maximum(gradient.dual_ineq, 0.0)
    max_ineq_violation = (
        jnp.max(ineq_violations) if ineq_violations.size > 0 else jnp.zeros(())
    )
    eq_violations = jnp.abs(gradient.dual_eq)
    max_eq_violation = (
        jnp.max(eq_violations) if eq_violations.size > 0 else jnp.zeros(())
    )
    complementarity_slack = (
        jnp.max(jnp.abs(state.dual_ineq * gradient.dual_ineq))
        if state.dual_ineq.size > 0
        else jnp.zeros(())
    ) / (1.0 + jnp.abs(objective_value))
    constraint_bound = jnp.maximum(max_ineq_violation, max_eq_violation)
    return (
        objective_value,
        primal_grad_norm,
        constraint_bound,
        complementarity_slack,
        gradient,
    )


def _kkt_residuals(cp, state):
    """The generic convergence measures of ``cp`` at ``state``, in ``cp``'s
    own units: ``(objective, primal_grad_norm, constraint_bound,
    complementarity_slack)`` -- the ∞-norm projected-gradient (stationarity)
    residual, the largest constraint violation, and the largest |λ g| relative
    to ``1 + |objective|``."""
    return _kkt_residuals_with_raw(cp, state)[:4]


class _Consts(NamedTuple):
    """Arrays a problem's functions read when they are traced (a dataset, say),
    for the solver to pass to its compiled programs as arguments: captured by
    a closure, ``jit`` would embed them in the program as constants, which
    copies them and, for a large dataset, can exceed device memory or the
    compilation cache's 2 GiB limit. ``values`` are the arrays, and
    ``bind(v)`` is a context manager under which the functions read ``v``
    (a program's traced arguments, while it compiles) in their place."""

    bind: Any
    values: Any


def _jit_bound(fn, consts):
    """``jax.jit(fn)``, with ``consts`` (a ``_Consts`` or ``None``) passed as
    an argument instead of captured."""
    if consts is None:
        return jax.jit(fn)

    @jax.jit
    def bound(values, *args):
        with consts.bind(values):
            return fn(*args)

    return lambda *args: bound(consts.values, *args)


class _BoundChunk:
    """A jitted ``run_chunk(carry, n_epochs, values)`` called as
    ``run_chunk(carry, n_epochs)``, ``lower(...).compile()`` included, with
    ``values`` (a ``_Consts``'s arrays) supplied as an argument."""

    def __init__(self, fn, values):
        self._fn, self._values = fn, values

    def __call__(self, carry, n_epochs):
        return self._fn(carry, n_epochs, self._values)

    def lower(self, carry, n_epochs):
        lowered = self._fn.lower(carry, n_epochs, self._values)
        values = self._values

        class _Lowered:
            def compile(self):
                compiled = lowered.compile()
                return lambda c, n: compiled(c, n, values)

        return _Lowered()


# gradient_scaling clamps every scale factor to [1/clip, clip].
_GRADIENT_SCALING_CLIP = 1e4


def _gradient_scales(cp, x0, probes):
    """IPOPT-style gradient-based scales at ``x0``: ``sigma = 1/‖∇f(x0)‖₂`` for
    the objective and ``e_i = 1/‖∇g_i(x0)‖₂`` for each constraint row (stacked
    ``[eq; ineq]``), clamped to ``[1/clip, clip]``; a zero gradient keeps 1.

    The row norms are exact when the Jacobian is cheap (``n <= probes``:
    forward mode, or ``m <= probes``: reverse mode) and otherwise estimated
    from ``probes`` Rademacher JVPs: ``E[(J v)_i²] = ‖J_i‖²``, so the cost is
    ``probes`` JVPs whatever ``m`` and ``n``. The key is fixed, so the scales
    are deterministic and traceable."""

    def stacked(x):
        return jnp.concatenate([cp.constraints_eq(x), cp.constraints_ineq(x)])

    n = x0.shape[0]
    m = jax.eval_shape(stacked, x0).shape[0]
    grad_f = jax.grad(cp.objective)(x0)
    if m == 0:
        row_norm2 = jnp.zeros(0, x0.dtype)
    elif n <= probes or m <= probes:
        jac = jax.jacfwd(stacked) if n <= probes else jax.jacrev(stacked)
        row_norm2 = jnp.sum(jac(x0) ** 2, axis=1)
    else:
        V = jax.random.rademacher(jax.random.PRNGKey(0), (probes, n), dtype=x0.dtype)
        JV = jax.vmap(lambda v: jax.jvp(stacked, (x0,), (v,))[1])(V)
        row_norm2 = jnp.mean(JV**2, axis=0)

    def scale(norm2):
        safe = jnp.where(norm2 > 0.0, norm2, 1.0)
        return jnp.where(
            norm2 > 0.0,
            jnp.clip(
                1.0 / jnp.sqrt(safe),
                1.0 / _GRADIENT_SCALING_CLIP,
                _GRADIENT_SCALING_CLIP,
            ),
            1.0,
        )

    return scale(_dot(grad_f, grad_f)), scale(row_norm2)


# variable_scaling's sweeps, each of ``probes`` products with the Jacobian, its
# transpose and the Hessian.
_VARIABLE_SCALING_SWEEPS = 20


def _variable_scales(cp, x0, probes):
    """Variable scales ``d`` (``x = d * u``) that equilibrate the KKT matrix
    ``[[σH, Jᵀ], [J, 0]]`` of ``cp`` at ``x0`` (``H`` the objective's Hessian,
    ``J`` the constraints' Jacobian), as ``_equilibrate_kkt`` does for a QP
    but without forming it. Each sweep sets the rows of ``J D`` and the scaled
    objective gradient to norm 1, then divides ``d`` by the root of its
    columns' norms, estimated from ``probes`` random products as in
    ``_gradient_scales``. A variable in no row and without curvature keeps 1;
    the scales are clamped to ``[1/clip, clip]``. Deterministic and
    traceable."""

    def stacked(x):
        return jnp.concatenate([cp.constraints_eq(x), cp.constraints_ineq(x)])

    def reciprocal(v):
        return jnp.where(v > 0.0, 1.0 / jnp.where(v > 0.0, v, 1.0), 1.0)

    n, dtype = x0.shape[0], x0.dtype
    m = jax.eval_shape(stacked, x0).shape[0]
    grad = jax.grad(cp.objective)
    grad0 = grad(x0)
    _, vjp = jax.vjp(stacked, x0)

    def sweep(d, key):
        key_v, key_w = jax.random.split(key)
        V = jax.random.rademacher(key_v, (probes, n), dtype=dtype)
        W = jax.random.rademacher(key_w, (probes, m), dtype=dtype)
        sigma = reciprocal(jnp.linalg.norm(d * grad0))
        HV = jax.vmap(lambda v: jax.jvp(grad, (x0,), (d * v,))[1])(V)
        norm2 = jnp.mean((sigma * d * HV) ** 2, axis=0)
        if m:
            JV = jax.vmap(lambda v: jax.jvp(stacked, (x0,), (d * v,))[1])(V)
            e = reciprocal(jnp.sqrt(jnp.mean(JV**2, axis=0)))
            JTW = jax.vmap(lambda w: vjp(e * w)[0])(W)
            norm2 = norm2 + jnp.mean((d * JTW) ** 2, axis=0)
        d = d * jnp.sqrt(reciprocal(jnp.sqrt(norm2)))
        return (
            jnp.clip(d, 1.0 / _GRADIENT_SCALING_CLIP, _GRADIENT_SCALING_CLIP),
            None,
        )

    keys = jax.random.split(jax.random.PRNGKey(0), _VARIABLE_SCALING_SWEEPS)
    d, _ = jax.lax.scan(sweep, jnp.ones(n, dtype), keys)
    return d


def _variable_scaled(cp, d):
    """``cp`` in the variables ``u = x / d``. Returns ``(scaled_cp, to_scaled,
    from_scaled)``; the duals are unchanged. The scaled problem's residuals
    are ``cp``'s own, at ``x = d * u``, so the convergence test keeps its
    units."""

    def from_scaled(state):
        return state._replace(primal=d * state.primal)

    def to_scaled(state):
        return state._replace(primal=state.primal / d)

    own_residuals = getattr(cp, "residuals", None)
    own_with_obj = getattr(cp, "_residuals_with_obj", None)
    own_with_raw = getattr(cp, "_residuals_with_raw", None)

    def residuals_with_obj(state):
        x = from_scaled(state)
        if own_with_obj is not None:
            return own_with_obj(x)
        if own_residuals is not None:
            return cp.objective(x.primal), *own_residuals(x)
        return _kkt_residuals(cp, x)

    scaled_cp = JaddleCP(
        num_variables=cp.num_variables,
        objective=lambda u: cp.objective(d * u),
        constraints_eq=lambda u: cp.constraints_eq(d * u),
        constraints_ineq=lambda u: cp.constraints_ineq(d * u),
        lower_bounds=cp.lower_bounds / d,
        upper_bounds=cp.upper_bounds / d,
        dual_bound=cp.dual_bound,
        residuals=lambda state: residuals_with_obj(state)[1:],
    )
    scaled_cp._residuals_with_obj = residuals_with_obj
    if own_with_raw is not None or (own_residuals is None and own_with_obj is None):

        def residuals_with_raw(state):
            x = from_scaled(state)
            if own_with_raw is not None:
                *measures, raw = own_with_raw(x)
            else:
                *measures, raw = _kkt_residuals_with_raw(cp, x)
            return *measures, raw._replace(primal=d * raw.primal)

        scaled_cp._residuals_with_raw = residuals_with_raw
    for name in ("_constraints_stacked", "_lagrangian_map"):
        fn = getattr(cp, name, None)
        if fn is not None:
            setattr(scaled_cp, name, lambda u, fn=fn: fn(d * u))
    if getattr(cp, "_batch_metrics", False):
        scaled_cp._batch_metrics = True
    return scaled_cp, to_scaled, from_scaled


def _variable_scaled_at(cp, x0, probes, consts=None):
    """``_variable_scaled`` with the scales ``_variable_scales`` gives at
    ``x0``."""
    if getattr(cp, "gradient_scales", None) is not None:
        # From ``load_cp``: its callables have no forward mode, so the file
        # holds these scales, and the gradient scales that go with them.
        scales_fn = getattr(cp, "variable_scales", None)
        if scales_fn is None:
            raise ValueError(
                "this file was saved without variable scales: save it again with "
                "save_cp to solve it with variable_scaling=True"
            )
        d, sigma, e = scales_fn(projection_box(x0, cp.lower_bounds, cp.upper_bounds))
        scaled = _variable_scaled(cp, d)
        scaled[0].gradient_scales = lambda u: (sigma, e)
        return scaled
    d = _jit_bound(
        lambda x, lb, ub: _variable_scales(cp, projection_box(x, lb, ub), probes),
        consts,
    )(x0, cp.lower_bounds, cp.upper_bounds)
    return _variable_scaled(cp, d)


def _gradient_scaled(cp, x0, probes, consts=None):
    """``cp`` with its objective and constraint rows rescaled by
    ``_gradient_scales`` at ``x0`` (the variables are untouched). Returns
    ``(scaled_cp, to_scaled, from_scaled, sigma)``: the two maps convert a
    ``SaddleState``'s duals between the problems, since
    ``σf + Σ λ̃_i e_i g_i = σ (f + Σ (e_i λ̃_i / σ) g_i)`` gives
    ``λ_i = e_i λ̃_i / σ``. The scaled problem's ``residuals`` evaluate ``cp``'s
    own (or the generic ``_kkt_residuals``) at the unscaled point, so the
    convergence test keeps the original problem's units. ``consts`` (a
    ``_Consts``) is passed to the scales' program as an argument."""
    # A CP from ``load_cp`` carries its scales as an exported function: its
    # own callables have no forward mode or batching, which the scales need.
    scales_fn = getattr(cp, "gradient_scales", None)
    if scales_fn is None:
        scales_fn = lambda x: _gradient_scales(cp, x, probes)
    sigma, e = _jit_bound(
        lambda x, lb, ub: scales_fn(projection_box(x, lb, ub)), consts
    )(x0, cp.lower_bounds, cp.upper_bounds)
    return _gradient_scaled_from(cp, sigma, e)


def _gradient_scaled_from(cp, sigma, e):
    """``_gradient_scaled`` with the scales ``sigma`` (objective) and ``e``
    (constraint rows, stacked ``[eq; ineq]``) already computed."""
    x = jax.ShapeDtypeStruct(
        jnp.shape(cp.lower_bounds),
        jnp.result_type(float, jnp.asarray(cp.lower_bounds).dtype),
    )
    m_eq = jax.eval_shape(cp.constraints_eq, x).shape[0]
    e_eq, e_ineq = e[:m_eq], e[m_eq:]

    def from_scaled(state):
        return SaddleState(
            primal=state.primal,
            dual_ineq=e_ineq * state.dual_ineq / sigma,
            dual_eq=e_eq * state.dual_eq / sigma,
        )

    def to_scaled(state):
        return SaddleState(
            primal=state.primal,
            dual_ineq=sigma * state.dual_ineq / e_ineq,
            dual_eq=sigma * state.dual_eq / e_eq,
        )

    orig_residuals = getattr(cp, "residuals", None)
    orig_residuals_with_obj = getattr(cp, "_residuals_with_obj", None)

    def residuals(state):
        original = from_scaled(state)
        if orig_residuals is not None:
            return orig_residuals(original)
        return _kkt_residuals(cp, original)[1:]

    def residuals_with_obj(state):
        original = from_scaled(state)
        if orig_residuals_with_obj is not None:
            obj, pgn, cb, cs = orig_residuals_with_obj(original)
            return sigma * obj, pgn, cb, cs
        if orig_residuals is not None:
            return sigma * cp.objective(original.primal), *orig_residuals(original)
        obj, pgn, cb, cs = _kkt_residuals(cp, original)
        return sigma * obj, pgn, cb, cs

    dual_bound = None
    if cp.dual_bound is not None:

        def dual_bound(dual_ineq, dual_eq):
            return sigma * cp.dual_bound(
                e_ineq * dual_ineq / sigma, e_eq * dual_eq / sigma
            )

    scaled_cp = JaddleCP(
        num_variables=cp.num_variables,
        objective=lambda x: sigma * cp.objective(x),
        constraints_eq=lambda x: e_eq * cp.constraints_eq(x),
        constraints_ineq=lambda x: e_ineq * cp.constraints_ineq(x),
        lower_bounds=cp.lower_bounds,
        upper_bounds=cp.upper_bounds,
        dual_bound=dual_bound,
        residuals=residuals,
    )
    scaled_cp._residuals_with_obj = residuals_with_obj
    orig_residuals_with_raw = getattr(cp, "_residuals_with_raw", None)
    if orig_residuals_with_raw is not None or (
        orig_residuals is None and orig_residuals_with_obj is None
    ):

        def residuals_with_raw(state):
            original = from_scaled(state)
            if orig_residuals_with_raw is not None:
                obj, pgn, cb, cs, raw = orig_residuals_with_raw(original)
            else:
                obj, pgn, cb, cs, raw = _kkt_residuals_with_raw(cp, original)
            scaled_raw = SaddleState(
                primal=sigma * raw.primal,
                dual_ineq=e_ineq * raw.dual_ineq,
                dual_eq=e_eq * raw.dual_eq,
            )
            return sigma * obj, pgn, cb, cs, scaled_raw

        scaled_cp._residuals_with_raw = residuals_with_raw
    orig_stacked = getattr(cp, "_constraints_stacked", None)
    if orig_stacked is not None:
        scaled_cp._constraints_stacked = lambda x: e * orig_stacked(x)
    orig_lmap = getattr(cp, "_lagrangian_map", None)
    if orig_lmap is not None:

        def scaled_lmap(x):
            obj, ineq, eq = orig_lmap(x)
            return sigma * obj, e_ineq * ineq, e_eq * eq

        scaled_cp._lagrangian_map = scaled_lmap
    if getattr(cp, "_batch_metrics", False):
        scaled_cp._batch_metrics = True
    return scaled_cp, to_scaled, from_scaled, sigma


def _composed(steps):
    """The ``(to_scaled, from_scaled)`` pairs of successive scalings as one."""

    def to_scaled(state):
        for to_step, _ in steps:
            state = to_step(state)
        return state

    def from_scaled(state):
        for _, from_step in reversed(steps):
            state = from_step(state)
        return state

    return to_scaled, from_scaled


def _reported_point(carry, average):
    # The point the last epoch's metrics describe: the average or the last
    # iterate (with report_best, whichever had the lower merit).
    if not average:
        return carry["state"]
    return jax.tree.map(
        lambda a, s: jnp.where(carry["used_avg"], a, s), carry["avg"], carry["state"]
    )


def _init_k_slot(k, eta, state, update_mode):
    # The k-slot rides in opt_state next to the optimiser state:
    #   - k-scaling only (eta None):        k
    #   - adaptive extragradient:           (k, eta)
    #   - adaptive pdhg / alternating:      (k, eta, z_prev, F_prev, valid)
    #   - adaptive halpern:                 (k, eta, z_prev, F_prev, valid, anchor)
    #   - adaptive fista (m == 0):          (k, eta, y_mom, x_prev, y_prev, g_prev, t_mom, valid)
    # pdhg, alternating and halpern validate each step one iteration late:
    # z_prev is the iterate the current one was stepped from (at step eta),
    # F_prev the saddle operator there. valid=False (fresh start / restart)
    # skips the check once.
    tracing = _is_tracing(k, eta, state)
    dtype = _wide(state.primal.dtype)  # scalars at least float32
    k = k.astype(dtype) if isinstance(k, jax.Array) else _dev_scalar(k, dtype, tracing)
    if eta is None:
        return k
    eta = (
        eta.astype(dtype)
        if isinstance(eta, jax.Array)
        else _dev_scalar(eta, dtype, tracing)
    )
    if update_mode == "fista":
        p_shape, p_dtype = state.primal.shape, state.primal.dtype
        z = _dev_zeros(p_shape, p_dtype, tracing)
        return (
            k,
            eta,
            state.primal,
            state.primal,
            state.primal,
            z,
            _dev_scalar(1.0, dtype, tracing),
            _dev_scalar(False, jnp.bool_, tracing),
        )
    if update_mode not in _LAGGED_MODES:
        return (k, eta)

    def _zeros_like_state(s):
        return jax.tree.map(
            lambda a: _dev_zeros(a.shape, a.dtype, tracing), s
        )

    zeros = _zeros_like_state(state)
    zeros2 = _zeros_like_state(state)
    valid = _dev_scalar(False, jnp.bool_, tracing)
    if update_mode == "halpern":
        return (k, eta, zeros, zeros2, valid, state, state)
    return (k, eta, zeros, zeros2, valid)


class GradientOracle(NamedTuple):
    """A stochastic estimate of a problem's Lagrangian map, for the epoch loop
    (``jaddle_stochastic`` builds one).

    ``draw(key)`` returns a sample (any pytree, e.g. minibatch indices);
    ``lagrangian_map(x, sample)`` returns unbiased estimates
    ``(objective, constraints_ineq, constraints_eq)`` of the full problem's at
    ``x``, and ``constraints(x, sample)`` just the last two. Every gradient
    evaluation within one iteration uses one sample.

    Optional ``lagrangian_map_stoch(x, sample)`` and ``lagrangian_map_det(x)``
    split ``lagrangian_map`` into its data-dependent and deterministic parts so
    SVRG / VR-EG can precompute the deterministic part once per epoch and skip
    re-evaluating it at the anchor inside each minibatch step."""

    draw: Any
    lagrangian_map: Any
    constraints: Any
    lagrangian_map_stoch: Any = None
    lagrangian_map_det: Any = None


class _SampleContext(NamedTuple):
    # One iteration's sample, and with SVRG the constant correction
    # F(z̃) - F_s(z̃) at the epoch's anchor z̃ (the primal partial and the raw,
    # un-negated constraint residuals).
    sample: Any
    correction: Any


def _make_epoch_fn(
    cp: JaddleCP,
    optimiser,
    weight_function=None,
    average=True,
    update_mode="alternating",
    k_scaling=False,
    adaptive_step=False,
    diag=False,
    oracle=None,
    svrg=False,
    vreg=False,
    step_decay=None,
):
    # Returns `run_epoch(max_iter, start_iter, state, average_state, opt_state,
    # total_weight)`, which runs one epoch of `max_iter` iterations and returns
    # (i, state, average_state, opt_state, total_weight). With `diag`
    # (diag_adapt, adaptive step only) it also takes `diag=(t, s)` and
    # `accum=(H_x, H_y)` keywords and returns the updated `accum` last.
    #
    # Inside `run_epoch`, adaptive modes keep duals as a single contiguous
    # vector `y = [dual_eq; dual_ineq]`, hoist epoch-constant metric factors
    # (`inv_k`, `t/k`, `s*k`, `k/t`, `1/(k*s)`) outside `lax.scan`, reuse
    # squared displacements between the line search and `diag_adapt`,
    # accumulate `average_state` as an unnormalised weighted sum divided once
    # at epoch end, and in deterministic `pdhg` / `alternating` carry the
    # constraint residuals from `grad_dual_only` into the next step so XLA DCE
    # eliminates redundant forward `A @ x` evaluations for linear constraints.
    if adaptive_step and not k_scaling:
        raise ValueError("adaptive_eta requires k_scaling (primal weight k)")
    diag_on = bool(diag)
    stacked_fn = getattr(cp, "_constraints_stacked", None)
    grad_primal_fn = getattr(cp, "_grad_primal", None)
    cp_lmap = getattr(cp, "_lagrangian_map", None)
    has_split_det = (
        oracle is not None
        and getattr(oracle, "lagrangian_map_stoch", None) is not None
        and getattr(oracle, "lagrangian_map_det", None) is not None
    )

    def projection_primal(primal_state):
        return projection_box(primal_state, cp.lower_bounds, cp.upper_bounds)

    def constraints(primal, ctx=None):
        if ctx is not None:
            res_ineq, res_eq = oracle.constraints(primal, ctx.sample)
            if ctx.correction is not None:
                res_ineq = res_ineq + ctx.correction.dual_ineq
                res_eq = res_eq + ctx.correction.dual_eq
            return res_ineq, res_eq
        return (cp.constraints_ineq(primal), cp.constraints_eq(primal))

    def lagrangian_map(primal):
        if cp_lmap is not None:
            return cp_lmap(primal)
        return (
            cp.objective(primal),
            cp.constraints_ineq(primal),
            cp.constraints_eq(primal),
        )

    def _raw_saddle_from(state, fn):
        one = jnp.ones((), state.primal.dtype)
        (_, res_ineq, res_eq), vjp_fn = jax.vjp(fn, state.primal)
        (primal_grad,) = vjp_fn((one, state.dual_ineq, state.dual_eq))
        return SaddleState(primal=primal_grad, dual_ineq=res_ineq, dual_eq=res_eq)

    def raw_saddle(state, ctx=None):
        fn = lagrangian_map
        if ctx is not None:
            fn = lambda x: oracle.lagrangian_map(x, ctx.sample)
        raw = _raw_saddle_from(state, fn)
        if ctx is not None and ctx.correction is not None:
            return SaddleState(
                primal=raw.primal + ctx.correction.primal,
                dual_ineq=raw.dual_ineq + ctx.correction.dual_ineq,
                dual_eq=raw.dual_eq + ctx.correction.dual_eq,
            )
        return raw

    def grad_primal_only(state, ctx=None):
        if ctx is not None:
            return raw_saddle(state, ctx).primal
        one = jnp.ones((), state.primal.dtype)
        if stacked_fn is not None:
            y = _dual_stack(state)
            _, vjp_fn = jax.vjp(lambda p: (cp.objective(p), stacked_fn(p)), state.primal)
            (primal_grad,) = vjp_fn((one, y))
            return primal_grad
        _, vjp_fn = jax.vjp(lagrangian_map, state.primal)
        (primal_grad,) = vjp_fn((one, state.dual_ineq, state.dual_eq))
        return primal_grad

    def grad_dual_only(state, ctx=None):
        res_ineq, res_eq = constraints(state.primal, ctx)
        return -res_ineq, -res_eq

    def grad(state, ctx=None):
        raw = raw_saddle(state, ctx)
        return SaddleState(
            primal=raw.primal,
            dual_ineq=-raw.dual_ineq,
            dual_eq=-raw.dual_eq,
        )

    def make_ctx(stoch, step_idx, anchor):
        # ``stoch`` is the epoch's own key and its first global iteration. The
        # samples are keyed by the step within the epoch, rejected steps
        # included, so no two steps of a solve share a sample's key.
        if oracle is None:
            return None, None
        key, first_i = stoch
        global_i = first_i + step_idx
        sample = oracle.draw(jax.random.fold_in(key, step_idx))
        correction = None
        if svrg:
            z_anchor, F_anchor_base = anchor
            if has_split_det:
                F_s = _raw_saddle_from(
                    z_anchor, lambda x: oracle.lagrangian_map_stoch(x, sample)
                )
            else:
                F_s = raw_saddle(z_anchor, _SampleContext(sample, None))
            correction = jax.tree.map(lambda a, b: a - b, F_anchor_base, F_s)
        factor = None if step_decay is None else step_decay(global_i)
        return _SampleContext(sample, correction), factor

    def decay_grad(g, factor):
        if factor is None:
            return g
        return jax.tree.map(lambda a: a * jnp.asarray(factor, a.dtype), g)

    def opt_update(gradient, opt_state, state):
        return optimiser.update(gradient, opt_state, state)

    def keep_only_primal(updates):
        return SaddleState(
            primal=updates.primal,
            dual_ineq=jnp.zeros_like(updates.dual_ineq),
            dual_eq=jnp.zeros_like(updates.dual_eq),
        )

    def keep_only_dual(updates):
        return SaddleState(
            primal=jnp.zeros_like(updates.primal),
            dual_ineq=updates.dual_ineq,
            dual_eq=updates.dual_eq,
        )

    def scale_by_k(gradient, k):
        return SaddleState(
            primal=gradient.primal / k,
            dual_ineq=gradient.dual_ineq * k,
            dual_eq=gradient.dual_eq * k,
        )

    def unpack_k(opt_state):
        if k_scaling:
            if adaptive_step:
                inner, (k, eta) = opt_state
                return inner, k, eta
            return opt_state
        return opt_state, None

    def pack_k(opt_state, k, eta=None):
        if k_scaling:
            if adaptive_step:
                return (opt_state, (k, eta))
            return (opt_state, k)
        return opt_state

    def run_epoch(
        max_iter,
        start_iter,
        state,
        average_state,
        opt_state,
        total_weight,
        diag=None,
        accum=None,
        stoch=None,
        global_iter=None,
        svrg_anchor=None,
    ):
        m_eq = state.dual_eq.shape[0]
        m_ineq = state.dual_ineq.shape[0]
        global_start = start_iter if global_iter is None else global_iter

        def _to_state(x, y):
            return SaddleState(primal=x, dual_ineq=y[m_eq:], dual_eq=y[:m_eq])

        def _grad_dual_y(primal, ctx=None):
            if ctx is not None:
                res_ineq, res_eq = constraints(primal, ctx)
                return jnp.concatenate([-res_eq, -res_ineq])
            if stacked_fn is not None:
                return -stacked_fn(primal)
            return jnp.concatenate([-cp.constraints_eq(primal), -cp.constraints_ineq(primal)])

        def _grad_primal_y(x, y, ctx=None):
            if ctx is not None:
                return raw_saddle(_to_state(x, y), ctx).primal
            if grad_primal_fn is not None:
                return grad_primal_fn(x, y)
            one = jnp.ones((), x.dtype)
            if stacked_fn is not None:
                _, vjp_fn = jax.vjp(lambda p: (cp.objective(p), stacked_fn(p)), x)
                (primal_grad,) = vjp_fn((one, y))
                return primal_grad
            _, vjp_fn = jax.vjp(lagrangian_map, x)
            (primal_grad,) = vjp_fn((one, y[m_eq:], y[:m_eq]))
            return primal_grad

        def _grad_xy(x, y, ctx=None):
            if ctx is not None:
                raw = raw_saddle(_to_state(x, y), ctx)
                return raw.primal, jnp.concatenate([-raw.dual_eq, -raw.dual_ineq])
            one = jnp.ones((), x.dtype)
            if stacked_fn is not None:
                (_, res), vjp_fn = jax.vjp(lambda p: (cp.objective(p), stacked_fn(p)), x)
                (primal_grad,) = vjp_fn((one, y))
                return primal_grad, -res
            raw = raw_saddle(_to_state(x, y), None)
            return raw.primal, jnp.concatenate([-raw.dual_eq, -raw.dual_ineq])

        # SVRG / VR-EG anchor: reuse end-of-epoch full VJP when available, else compute once.
        F_anchor_det = None
        if oracle is not None and (svrg or vreg):
            if svrg_anchor is not None:
                anchor_F0, anchor_valid0 = svrg_anchor
                F_anchor = jax.lax.cond(
                    anchor_valid0, lambda s: anchor_F0, raw_saddle, state
                )
            else:
                F_anchor = raw_saddle(state)
            if has_split_det:
                F_anchor_det = _raw_saddle_from(state, oracle.lagrangian_map_det)
                F_anchor_base = jax.tree.map(
                    lambda a, b: a - b, F_anchor, F_anchor_det
                )
            else:
                F_anchor_base = F_anchor
            anchor = (state, F_anchor_base)
        else:
            F_anchor = None
            anchor = None

        scan_xs = jnp.arange(max_iter, dtype=start_iter.dtype) if oracle is not None else None

        if adaptive_step:
            _MT = 1.0 / jnp.sqrt(2.0)

            def _advance_eta(eta_bar, eta0, ip1):
                eta_next = jnp.minimum(
                    (1.0 - ip1 ** (-0.3)) * eta_bar,
                    (1.0 + ip1 ** (-0.6)) * eta0,
                )
                eta_next = jnp.where(jnp.isfinite(eta_bar), eta_next, eta0)
                eta_next = jnp.where(jnp.isfinite(eta_next), eta_next, eta0)
                return jnp.maximum(eta_next, 1e-12)

            def _shrink_eta(eta_bar, eta0, ip1):
                eta_s = jnp.minimum((1.0 - ip1 ** (-0.3)) * eta_bar, eta0)
                eta_s = jnp.where(jnp.isfinite(eta_s), eta_s, eta0)
                return jnp.maximum(eta_s, 1e-12)

            # --- Adaptive-Lipschitz FISTA with O'Donoghue-Candes restart (m == 0) ---
            if update_mode == "fista":
                inner0, (k0, eta0, y_mom0, x_prev0, y_prev0, g_prev0, t_mom0, valid0) = opt_state
                grad_obj = jax.grad(cp.objective)
                if diag_on:
                    t_diag = diag[0]
                    inv_t = 1.0 / t_diag
                    H_x0, H_y0 = accum
                else:
                    t_diag = inv_t = H_x0 = H_y0 = None
                if average:
                    avg_x0 = average_state.primal
                    sum_x0 = total_weight * avg_x0
                else:
                    avg_x0 = sum_x0 = None

                def fista_step(carry, _):
                    (
                        local_i,
                        global_i,
                        x,
                        y_mom,
                        t_mom,
                        eta,
                        x_prev,
                        y_prev,
                        g_prev,
                        valid,
                        sum_x,
                        tw,
                        H_x,
                    ) = carry
                    g = grad_obj(y_mom)
                    dy = y_mom - y_prev
                    dg = g - g_prev
                    dy2 = dy * dy
                    dg2_v = dg * dg
                    if diag_on:
                        dz2 = _dot(dy2, inv_t)
                        dg2 = _dot(dg2_v, t_diag)
                    else:
                        dz2 = jnp.sum(dy2.astype(_wide(dy2.dtype)))
                        dg2 = jnp.sum(dg2_v.astype(_wide(dg2_v.dtype)))
                    eta_bar = jnp.where(dg2 > 0.0, jnp.sqrt(dz2 / dg2), jnp.inf)
                    accept = (eta <= eta_bar) | ~valid
                    g_ip1 = jnp.asarray(global_i + 1, eta.dtype)
                    eta_use = jnp.where(
                        valid,
                        jnp.where(
                            accept,
                            _advance_eta(eta_bar, eta, g_ip1),
                            _shrink_eta(eta_bar, eta, g_ip1),
                        ),
                        eta,
                    )
                    acc_valid = accept & valid
                    if average:
                        w_raw = eta if weight_function is None else weight_function(local_i)
                        w = jnp.where(acc_valid, w_raw, 0.0)
                        tw = tw + w
                        sum_x = sum_x + w * x
                    if diag_on:
                        dx_acc = x - x_prev
                        inv_eta2 = jnp.where(acc_valid, 1.0 / (eta * eta), 0.0)
                        H_x = H_x + inv_eta2 * (dx_acc * dx_acc)

                    x_base = jnp.where(accept, x, x_prev)
                    y_base = jnp.where(accept, y_mom, y_prev)
                    g_base = jnp.where(accept, g, g_prev)
                    t_base = jnp.where(accept, t_mom, jnp.asarray(1.0, t_mom.dtype))

                    tau = eta_use * t_diag if diag_on else eta_use
                    x_new = projection_primal(y_base - tau * g_base)
                    restart_mom = _dot(y_base - x_new, x_new - x_base) > 0.0
                    one_t = jnp.asarray(1.0, t_mom.dtype)
                    t_next = jnp.where(
                        restart_mom,
                        one_t,
                        0.5 * (one_t + jnp.sqrt(one_t + 4.0 * t_base * t_base)),
                    )
                    beta = jnp.where(restart_mom, jnp.asarray(0.0, t_mom.dtype), (t_base - one_t) / t_next)
                    y_next = projection_primal(x_new + beta * (x_new - x_base))

                    inc = accept.astype(local_i.dtype)
                    return (
                        local_i + inc,
                        global_i + inc,
                        x_new,
                        y_next,
                        t_next,
                        eta_use,
                        x_base,
                        y_base,
                        g_base,
                        jnp.asarray(True),
                        sum_x,
                        tw,
                        H_x,
                    ), None

                init_f = (
                    start_iter,
                    global_start,
                    state.primal,
                    y_mom0,
                    t_mom0,
                    eta0,
                    x_prev0,
                    y_prev0,
                    g_prev0,
                    valid0,
                    sum_x0,
                    total_weight,
                    H_x0,
                )
                out_f, _ = jax.lax.scan(fista_step, init_f, None, length=max_iter)
                (
                    i_end,
                    _,
                    x_end,
                    y_mom_end,
                    t_mom_end,
                    eta_end,
                    x_prev_end,
                    y_prev_end,
                    g_prev_end,
                    valid_end,
                    sum_x_end,
                    tw_end,
                    H_x_end,
                ) = out_f
                state_out = SaddleState(x_end, state.dual_ineq, state.dual_eq)
                if average:
                    has_w = tw_end > 0.0
                    inv_w = jnp.where(has_w, 1.0 / jnp.where(has_w, tw_end, 1.0), 0.0)
                    avg_out = SaddleState(
                        jnp.where(has_w, sum_x_end * inv_w, avg_x0),
                        average_state.dual_ineq,
                        average_state.dual_eq,
                    )
                else:
                    avg_out = average_state
                opt_out = (
                    inner0,
                    (k0, eta_end, y_mom_end, x_prev_end, y_prev_end, g_prev_end, t_mom_end, valid_end),
                )
                res = (i_end, state_out, avg_out, opt_out, tw_end)
                return res + ((H_x_end, H_y0),) if diag_on else res

            # Common setup for dual-bearing adaptive modes (alternating, pdhg, halpern, extragradient)
            y0 = _dual_stack(state)
            y_lb = jnp.concatenate(
                [
                    jnp.full(m_eq, -jnp.inf, dtype=y0.dtype),
                    jnp.zeros(m_ineq, dtype=y0.dtype),
                ]
            )
            if average:
                avg_x0 = average_state.primal
                avg_y0 = _dual_stack(average_state)
                sum_x0 = total_weight * avg_x0
                sum_y0 = total_weight * avg_y0
            else:
                avg_x0 = avg_y0 = sum_x0 = sum_y0 = None

            if update_mode in _LAGGED_MODES:
                # --- Adaptive nonlinear PDHG / alternating / Halpern PDHG ---
                _PDHG_RHO = 1.0
                is_halpern = update_mode == "halpern"
                if is_halpern:
                    inner0, (k0, eta0, z_prev0, F_prev0, valid0, anchor0, z_dyn0) = opt_state
                    anchor_x = anchor0.primal
                    anchor_y = _dual_stack(anchor0)
                    x0_dyn = z_dyn0.primal
                    y0_dyn = _dual_stack(z_dyn0)
                    hx0 = state.primal
                    hy0 = y0
                else:
                    inner0, (k0, eta0, z_prev0, F_prev0, valid0) = opt_state
                    anchor_x = anchor_y = None
                    x0_dyn = state.primal
                    y0_dyn = y0
                    hx0 = hy0 = None

                inv_k = 1.0 / k0
                if diag_on:
                    t, s = diag
                    t_over_k = t * inv_k
                    s_times_k = s * k0
                    k_inv_t = k0 / t
                    inv_k_inv_s = inv_k / s
                    H_x0, H_y0 = accum
                else:
                    t_over_k = s_times_k = k_inv_t = inv_k_inv_s = H_x0 = H_y0 = None

                z_prev_x0 = z_prev0.primal
                z_prev_y0 = _dual_stack(z_prev0)
                F_prev_x0 = F_prev0.primal
                F_prev_y0 = _dual_stack(F_prev0)
                # In deterministic alternating/pdhg, cand_x == x_new so the
                # dual gradient computed at the end of step k is exact at the
                # start of step k+1; carrying it lets XLA DCE drop A @ x from
                # the primal VJP for linear constraints.
                cache_gd = (oracle is None) and (not is_halpern)
                gd_y0 = _grad_dual_y(state.primal) if cache_gd else None

                def step(carry, step_idx):
                    (
                        local_i,
                        global_i,
                        x,
                        y,
                        hx,
                        hy,
                        eta,
                        z_prev_x,
                        z_prev_y,
                        F_prev_x,
                        F_prev_y,
                        valid,
                        gd_y,
                        sum_x,
                        sum_y,
                        tw,
                        H_x,
                        H_y,
                    ) = carry
                    ctx, factor = make_ctx(stoch, step_idx, anchor)
                    if cache_gd:
                        F_x = _grad_primal_y(x, y)
                        F_y = gd_y
                    else:
                        F_x, F_y = _grad_xy(x, y, ctx)
                        if ctx is not None:
                            F_prev_x, F_prev_y = _grad_xy(z_prev_x, z_prev_y, ctx)

                    dx = x - z_prev_x
                    dy = y - z_prev_y
                    dx2 = dx * dx
                    dy2 = dy * dy
                    dg_x = F_x - F_prev_x
                    dg_y = F_y - F_prev_y
                    dg_x2 = dg_x * dg_x
                    dg_y2 = dg_y * dg_y
                    if diag_on:
                        dz2 = _dot(dx2, k_inv_t) + _dot(dy2, inv_k_inv_s)
                        dg2 = _dot(dg_x2, t_over_k) + _dot(dg_y2, s_times_k)
                    else:
                        dz2 = k0 * jnp.sum(dx2.astype(_wide(dx2.dtype))) + inv_k * jnp.sum(
                            dy2.astype(_wide(dy2.dtype))
                        )
                        dg2 = inv_k * jnp.sum(dg_x2.astype(_wide(dg_x2.dtype))) + k0 * jnp.sum(
                            dg_y2.astype(_wide(dg_y2.dtype))
                        )

                    eta_bar = jnp.where(
                        dg2 > 0.0, _PDHG_RHO * jnp.sqrt(dz2 / dg2), jnp.inf
                    )
                    accept = (eta <= eta_bar) | ~valid
                    g_ip1 = jnp.asarray(global_i + 1, eta.dtype)
                    eta_use = jnp.where(
                        valid,
                        jnp.where(
                            accept,
                            _advance_eta(eta_bar, eta, g_ip1),
                            _shrink_eta(eta_bar, eta, g_ip1),
                        ),
                        eta,
                    )
                    acc_valid = accept & valid
                    if average:
                        w_raw = eta if weight_function is None else weight_function(local_i)
                        w = jnp.where(acc_valid, w_raw, 0.0)
                        tw = tw + w
                        ax_src = hx if is_halpern else x
                        ay_src = hy if is_halpern else y
                        sum_x = sum_x + w * ax_src
                        sum_y = sum_y + w * ay_src
                    if diag_on:
                        inv_eta2 = jnp.where(acc_valid, 1.0 / (eta * eta), 0.0)
                        H_x = H_x + inv_eta2 * dx2
                        H_y = H_y + inv_eta2 * dy2

                    base_x = jnp.where(accept, x, z_prev_x)
                    base_y = jnp.where(accept, y, z_prev_y)
                    F_base_x = jnp.where(accept, F_x, F_prev_x)
                    F_base_y = jnp.where(accept, F_y, F_prev_y)

                    tau = eta_use * t_over_k if diag_on else eta_use * inv_k
                    sigma = eta_use * s_times_k if diag_on else eta_use * k0
                    x_new = projection_primal(base_x - tau * F_base_x)
                    gd_new_y = _grad_dual_y(x_new, ctx)
                    gd_use = (
                        2.0 * gd_new_y - F_base_y
                        if update_mode in ("pdhg", "halpern")
                        else gd_new_y
                    )
                    y_new = jnp.maximum(base_y - sigma * gd_use, y_lb)

                    if is_halpern:
                        # Feasible Halpern PDHG: dynamic iterate z blends anchor
                        # with T(z) (staying inside the box), while reported /
                        # averaged iterate tracks the feasible operator output T(z).
                        lam = 1.0 / (jnp.asarray(local_i, eta.dtype) + 1.0)
                        one_m_lam = 1.0 - lam
                        cand_x = lam * anchor_x + one_m_lam * x_new
                        cand_y = lam * anchor_y + one_m_lam * y_new
                        hx_next = x_new
                        hy_next = y_new
                    else:
                        cand_x, cand_y = x_new, y_new
                        hx_next = hy_next = None

                    if factor is not None:
                        fx = jnp.asarray(factor, cand_x.dtype)
                        fy = jnp.asarray(factor, cand_y.dtype)
                        cand_x = base_x + fx * (cand_x - base_x)
                        cand_y = base_y + fy * (cand_y - base_y)
                        if is_halpern:
                            hx_next = base_x + fx * (hx_next - base_x)
                            hy_next = base_y + fy * (hy_next - base_y)

                    inc = accept.astype(local_i.dtype)
                    return (
                        local_i + inc,
                        global_i + inc,
                        cand_x,
                        cand_y,
                        hx_next,
                        hy_next,
                        eta_use,
                        base_x,
                        base_y,
                        F_base_x,
                        F_base_y,
                        jnp.asarray(True),
                        gd_new_y if cache_gd else None,
                        sum_x,
                        sum_y,
                        tw,
                        H_x,
                        H_y,
                    ), None

                init = (
                    start_iter,
                    global_start,
                    x0_dyn,
                    y0_dyn,
                    hx0,
                    hy0,
                    eta0,
                    z_prev_x0,
                    z_prev_y0,
                    F_prev_x0,
                    F_prev_y0,
                    valid0,
                    gd_y0,
                    sum_x0,
                    sum_y0,
                    total_weight,
                    H_x0,
                    H_y0,
                )
                out, _ = jax.lax.scan(step, init, scan_xs, length=max_iter)
                (
                    i_end,
                    _,
                    x_end,
                    y_end,
                    hx_end,
                    hy_end,
                    eta_end,
                    z_prev_x_end,
                    z_prev_y_end,
                    F_prev_x_end,
                    F_prev_y_end,
                    valid_end,
                    _,
                    sum_x_end,
                    sum_y_end,
                    tw_end,
                    H_x_end,
                    H_y_end,
                ) = out
                state_out = _to_state(hx_end, hy_end) if is_halpern else _to_state(x_end, y_end)
                if average:
                    has_w = tw_end > 0.0
                    inv_w = jnp.where(has_w, 1.0 / jnp.where(has_w, tw_end, 1.0), 0.0)
                    avg_out = _to_state(
                        jnp.where(has_w, sum_x_end * inv_w, avg_x0),
                        jnp.where(has_w, sum_y_end * inv_w, avg_y0),
                    )
                else:
                    avg_out = average_state
                z_prev_out = _to_state(z_prev_x_end, z_prev_y_end)
                F_prev_out = _to_state(F_prev_x_end, F_prev_y_end)
                if is_halpern:
                    z_dyn_out = _to_state(x_end, y_end)
                    opt_out = (
                        inner0,
                        (k0, eta_end, z_prev_out, F_prev_out, valid_end, anchor0, z_dyn_out),
                    )
                else:
                    opt_out = (inner0, (k0, eta_end, z_prev_out, F_prev_out, valid_end))
                res = (i_end, state_out, avg_out, opt_out, tw_end)
                return res + ((H_x_end, H_y_end),) if diag_on else res

            # --- Adaptive extragradient (Malitsky-Tam or 2-VJP VR-EG) ---
            inner0, (k0, eta0) = opt_state
            inv_k = 1.0 / k0
            if diag_on:
                t, s = diag
                t_over_k = t * inv_k
                s_times_k = s * k0
                k_inv_t = k0 / t
                inv_k_inv_s = inv_k / s
                H_x0, H_y0 = accum
            else:
                t_over_k = s_times_k = k_inv_t = inv_k_inv_s = H_x0 = H_y0 = None

            if vreg and oracle is not None:
                # Alacaoglu-Malitsky (2022) 2-VJP variance-reduced extragradient:
                # look-ahead uses cached full anchor gradient F(w) (0 minibatch VJPs),
                # corrector uses 2 minibatch VJPs F_s(z_half) and F_s(w).
                wx, wy = state.primal, y0
                Fax = F_anchor.primal
                Fay = jnp.concatenate([-F_anchor.dual_eq, -F_anchor.dual_ineq])
                if has_split_det:
                    Fdet_x = F_anchor_det.primal
                    Fdet_y = jnp.concatenate(
                        [-F_anchor_det.dual_eq, -F_anchor_det.dual_ineq]
                    )
                p_pull = 1.0 / float(max_iter)
                alpha = 1.0 - p_pull
                vreg_rho = min(float(np.sqrt(p_pull)), float(1.0 / np.sqrt(2.0)))

                def eg_step(carry, step_idx):
                    local_i, global_i, x, y, eta, sum_x, sum_y, tw, H_x, H_y = carry
                    key, first_i = stoch
                    global_s = first_i + step_idx
                    sample = oracle.draw(jax.random.fold_in(key, step_idx))
                    factor = None if step_decay is None else step_decay(global_s)

                    xb = alpha * x + p_pull * wx
                    yb = alpha * y + p_pull * wy
                    tau = eta * t_over_k if diag_on else eta * inv_k
                    sigma = eta * s_times_k if diag_on else eta * k0
                    xh = projection_primal(xb - tau * Fax)
                    yh = jnp.maximum(yb - sigma * Fay, y_lb)

                    Fsh_x, Fsh_y = _grad_xy(xh, yh, _SampleContext(sample, None))
                    if has_split_det:
                        raw_sw = _raw_saddle_from(
                            state, lambda p: oracle.lagrangian_map_stoch(p, sample)
                        )
                        Fsw_x = Fdet_x + raw_sw.primal
                        Fsw_y = Fdet_y + jnp.concatenate(
                            [-raw_sw.dual_eq, -raw_sw.dual_ineq]
                        )
                    else:
                        Fsw_x, Fsw_y = _grad_xy(wx, wy, _SampleContext(sample, None))

                    dgx = Fsh_x - Fsw_x
                    dgy = Fsh_y - Fsw_y
                    gx = Fax + dgx
                    gy = Fay + dgy
                    x_cand = projection_primal(xb - tau * gx)
                    y_cand = jnp.maximum(yb - sigma * gy, y_lb)

                    dxw = xh - wx
                    dyw = yh - wy
                    dxw2 = dxw * dxw
                    dyw2 = dyw * dyw
                    dgx2 = dgx * dgx
                    dgy2 = dgy * dgy
                    if diag_on:
                        dz2 = _dot(dxw2, k_inv_t) + _dot(dyw2, inv_k_inv_s)
                        dg2 = _dot(dgx2, t_over_k) + _dot(dgy2, s_times_k)
                    else:
                        dz2 = k0 * jnp.sum(
                            dxw2.astype(_wide(dxw2.dtype))
                        ) + inv_k * jnp.sum(dyw2.astype(_wide(dyw2.dtype)))
                        dg2 = inv_k * jnp.sum(
                            dgx2.astype(_wide(dgx2.dtype))
                        ) + k0 * jnp.sum(dgy2.astype(_wide(dgy2.dtype)))
                    eta_bar = jnp.where(
                        dg2 > 0.0, vreg_rho * jnp.sqrt(dz2 / dg2), jnp.inf
                    )
                    accept = eta <= eta_bar
                    g_ip1 = jnp.asarray(global_i + 1, eta.dtype)
                    eta_next = jnp.where(
                        accept,
                        _advance_eta(eta_bar, eta, g_ip1),
                        _shrink_eta(eta_bar, eta, g_ip1),
                    )
                    x_new = jnp.where(accept, x_cand, x)
                    y_new = jnp.where(accept, y_cand, y)
                    if factor is not None:
                        fx = jnp.asarray(factor, x_new.dtype)
                        fy = jnp.asarray(factor, y_new.dtype)
                        x_new = x + fx * (x_new - x)
                        y_new = y + fy * (y_new - y)

                    if average:
                        w_raw = (
                            eta if weight_function is None else weight_function(local_i)
                        )
                        w = jnp.where(accept, w_raw, 0.0)
                        tw = tw + w
                        sum_x = sum_x + w * xh
                        sum_y = sum_y + w * yh
                    if diag_on:
                        inv_eta2 = jnp.where(accept, 1.0 / (eta * eta), 0.0)
                        dx = x_new - x
                        dy = y_new - y
                        H_x = H_x + inv_eta2 * (dx * dx)
                        H_y = H_y + inv_eta2 * (dy * dy)

                    inc = accept.astype(local_i.dtype)
                    return (
                        local_i + inc,
                        global_i + inc,
                        x_new,
                        y_new,
                        eta_next,
                        sum_x,
                        sum_y,
                        tw,
                        H_x,
                        H_y,
                    ), None

            else:

                def eg_step(carry, step_idx):
                    local_i, global_i, x, y, eta, sum_x, sum_y, tw, H_x, H_y = carry
                    ctx, factor = make_ctx(stoch, step_idx, anchor)

                    # step_decay shrinks the look-ahead too: both gradients
                    # share a sample, so a look-ahead of fixed length biases
                    # the corrector by a term that never vanishes.
                    eta_step = eta
                    if factor is not None:
                        eta_step = eta * jnp.asarray(factor, eta.dtype)
                    gx, gy = _grad_xy(x, y, ctx)
                    tau = eta_step * t_over_k if diag_on else eta_step * inv_k
                    sigma = eta_step * s_times_k if diag_on else eta_step * k0
                    xh = projection_primal(x - tau * gx)
                    yh = jnp.maximum(y - sigma * gy, y_lb)
                    gxh, gyh = _grad_xy(xh, yh, ctx)

                    x_cand = projection_primal(x - tau * gxh)
                    y_cand = jnp.maximum(y - sigma * gyh, y_lb)

                    dxh = xh - x
                    dyh = yh - y
                    dgx = gxh - gx
                    dgy = gyh - gy
                    dxh2 = dxh * dxh
                    dyh2 = dyh * dyh
                    dgx2 = dgx * dgx
                    dgy2 = dgy * dgy
                    if diag_on:
                        dz2 = _dot(dxh2, k_inv_t) + _dot(dyh2, inv_k_inv_s)
                        dg2 = _dot(dgx2, t_over_k) + _dot(dgy2, s_times_k)
                    else:
                        dz2 = k0 * jnp.sum(
                            dxh2.astype(_wide(dxh2.dtype))
                        ) + inv_k * jnp.sum(dyh2.astype(_wide(dyh2.dtype)))
                        dg2 = inv_k * jnp.sum(
                            dgx2.astype(_wide(dgx2.dtype))
                        ) + k0 * jnp.sum(dgy2.astype(_wide(dgy2.dtype)))
                    eta_bar = jnp.where(dg2 > 0.0, _MT * jnp.sqrt(dz2 / dg2), jnp.inf)
                    accept = eta <= eta_bar
                    g_ip1 = jnp.asarray(global_i + 1, eta.dtype)
                    eta_next = jnp.where(
                        accept,
                        _advance_eta(eta_bar, eta, g_ip1),
                        _shrink_eta(eta_bar, eta, g_ip1),
                    )
                    x_new = jnp.where(accept, x_cand, x)
                    y_new = jnp.where(accept, y_cand, y)

                    if average:
                        w_raw = (
                            eta if weight_function is None else weight_function(local_i)
                        )
                        w = jnp.where(accept, w_raw, 0.0)
                        tw = tw + w
                        sum_x = sum_x + w * x_new
                        sum_y = sum_y + w * y_new
                    if diag_on:
                        inv_eta2 = jnp.where(accept, 1.0 / (eta * eta), 0.0)
                        dx = x_new - x
                        dy = y_new - y
                        H_x = H_x + inv_eta2 * (dx * dx)
                        H_y = H_y + inv_eta2 * (dy * dy)

                    inc = accept.astype(local_i.dtype)
                    return (
                        local_i + inc,
                        global_i + inc,
                        x_new,
                        y_new,
                        eta_next,
                        sum_x,
                        sum_y,
                        tw,
                        H_x,
                        H_y,
                    ), None

            init_eg = (
                start_iter,
                global_start,
                state.primal,
                y0,
                eta0,
                sum_x0,
                sum_y0,
                total_weight,
                H_x0,
                H_y0,
            )
            out_eg, _ = jax.lax.scan(eg_step, init_eg, scan_xs, length=max_iter)
            i_end, _, x_end, y_end, eta_end, sum_x_end, sum_y_end, tw_end, H_x_end, H_y_end = out_eg
            state_out = _to_state(x_end, y_end)
            if average:
                has_w = tw_end > 0.0
                inv_w = jnp.where(has_w, 1.0 / jnp.where(has_w, tw_end, 1.0), 0.0)
                avg_out = _to_state(
                    jnp.where(has_w, sum_x_end * inv_w, avg_x0),
                    jnp.where(has_w, sum_y_end * inv_w, avg_y0),
                )
            else:
                avg_out = average_state
            opt_out = (inner0, (k0, eta_end))
            res = (i_end, state_out, avg_out, opt_out, tw_end)
            return res + ((H_x_end, H_y_end),) if diag_on else res

        # --- Fixed-step alternating / extragradient (with Optax optimiser) ---
        if average:
            sum_state0 = jax.tree.map(lambda a: total_weight * a, average_state)
        else:
            sum_state0 = None

        def step(carry, step_idx):
            (
                i,
                state,
                sum_state,
                opt_state,
                total_weight,
            ) = carry

            opt_state, k = unpack_k(opt_state)
            ctx, factor = make_ctx(stoch, step_idx, anchor)

            if update_mode == "alternating":
                grad_primal_start = decay_grad(grad_primal_only(state, ctx), factor)
                if k_scaling:
                    grad_primal_start = grad_primal_start / k

                primal_gradient = SaddleState(
                    primal=grad_primal_start,
                    dual_ineq=jnp.zeros_like(state.dual_ineq),
                    dual_eq=jnp.zeros_like(state.dual_eq),
                )
                primal_updates, _ = opt_update(
                    primal_gradient,
                    opt_state,
                    state,
                )
                primal_updates = keep_only_primal(primal_updates)
                state = optax.apply_updates(state, primal_updates)
                state = SaddleState(
                    primal=projection_primal(state.primal),
                    dual_ineq=state.dual_ineq,
                    dual_eq=state.dual_eq,
                )

                dual_ineq_g, dual_eq_g = decay_grad(grad_dual_only(state, ctx), factor)
                if k_scaling:
                    dual_ineq_g = dual_ineq_g * k
                    dual_eq_g = dual_eq_g * k
                combined_gradient = SaddleState(
                    primal=grad_primal_start,
                    dual_ineq=dual_ineq_g,
                    dual_eq=dual_eq_g,
                )
                combined_updates, opt_state = opt_update(
                    combined_gradient,
                    opt_state,
                    state,
                )
                dual_updates = keep_only_dual(combined_updates)
                state = optax.apply_updates(state, dual_updates)
                state = SaddleState(
                    primal=state.primal,
                    dual_ineq=projection_non_negative(state.dual_ineq),
                    dual_eq=state.dual_eq,
                )
            elif vreg and oracle is not None:
                p_pull = 1.0 / float(max_iter)
                alpha = 1.0 - p_pull
                z_anchor, F_anchor_base = anchor
                z_bar = jax.tree.map(
                    lambda a, b: alpha * a + p_pull * b, state, z_anchor
                )
                g_anchor = SaddleState(
                    primal=F_anchor.primal,
                    dual_ineq=-F_anchor.dual_ineq,
                    dual_eq=-F_anchor.dual_eq,
                )
                scaled_g = scale_by_k(g_anchor, k) if k_scaling else g_anchor
                la_updates, _ = opt_update(scaled_g, opt_state, z_bar)
                state_half = optax.apply_updates(z_bar, la_updates)
                state_half = SaddleState(
                    primal=projection_primal(state_half.primal),
                    dual_ineq=projection_non_negative(state_half.dual_ineq),
                    dual_eq=state_half.dual_eq,
                )
                raw_half = raw_saddle(state_half, _SampleContext(ctx.sample, None))
                if has_split_det:
                    raw_w_s = _raw_saddle_from(
                        z_anchor,
                        lambda x: oracle.lagrangian_map_stoch(x, ctx.sample),
                    )
                    raw_corr = jax.tree.map(
                        lambda a, b, c: a + b - c, F_anchor_base, raw_half, raw_w_s
                    )
                else:
                    raw_w = raw_saddle(z_anchor, _SampleContext(ctx.sample, None))
                    raw_corr = jax.tree.map(
                        lambda a, b, c: a + b - c, F_anchor, raw_half, raw_w
                    )
                g_half = decay_grad(
                    SaddleState(
                        primal=raw_corr.primal,
                        dual_ineq=-raw_corr.dual_ineq,
                        dual_eq=-raw_corr.dual_eq,
                    ),
                    factor,
                )
                scaled_g_half = scale_by_k(g_half, k) if k_scaling else g_half
                corr_updates, opt_state = opt_update(scaled_g_half, opt_state, z_bar)
                state = optax.apply_updates(z_bar, corr_updates)
                state = SaddleState(
                    primal=projection_primal(state.primal),
                    dual_ineq=projection_non_negative(state.dual_ineq),
                    dual_eq=state.dual_eq,
                )
            else:
                g = decay_grad(grad(state, ctx), factor)
                scaled_g = scale_by_k(g, k) if k_scaling else g
                la_updates, _ = opt_update(scaled_g, opt_state, state)
                state_half = optax.apply_updates(state, la_updates)
                state_half = SaddleState(
                    primal=projection_primal(state_half.primal),
                    dual_ineq=projection_non_negative(state_half.dual_ineq),
                    dual_eq=state_half.dual_eq,
                )

                g_half = decay_grad(grad(state_half, ctx), factor)
                scaled_g_half = scale_by_k(g_half, k) if k_scaling else g_half
                corr_updates, opt_state = opt_update(scaled_g_half, opt_state, state)
                state = optax.apply_updates(state, corr_updates)
                state = SaddleState(
                    primal=projection_primal(state.primal),
                    dual_ineq=projection_non_negative(state.dual_ineq),
                    dual_eq=state.dual_eq,
                )

            opt_state = pack_k(opt_state, k)

            if average:
                w = 1.0 if weight_function is None else weight_function(i)
                total_weight = total_weight + w
                sum_state = jax.tree.map(lambda s, x: s + w * x, sum_state, state)

            return (
                i + 1,
                state,
                sum_state,
                opt_state,
                total_weight,
            ), None

        (i, state, sum_state, opt_state, total_weight), _ = jax.lax.scan(
            step,
            (start_iter, state, sum_state0, opt_state, total_weight),
            scan_xs,
            length=max_iter,
        )
        if average:
            has_w = total_weight > 0.0
            inv_w = jnp.where(has_w, 1.0 / jnp.where(has_w, total_weight, 1.0), 0.0)
            average_state = jax.tree.map(
                lambda s, a: jnp.where(has_w, s * inv_w, a), sum_state, average_state
            )

        return i, state, average_state, opt_state, total_weight

    return run_epoch


def _check_settings(optimiser, adaptive_eta, step_size, update_mode, k_scale):
    """Resolve and validate the settings ``solve()`` and ``make_solver`` share.
    Returns ``(optimiser, step_size, adaptive_step, k_scaling, k_lo, k_hi)``."""
    if adaptive_eta is not None and not isinstance(adaptive_eta, (bool, np.bool_)):
        raise ValueError(
            f"adaptive_eta must be True, False or None, got {adaptive_eta!r}; "
            "pass the starting step as step_size=..."
        )
    if isinstance(step_size, str) or not step_size > 0.0:
        raise ValueError(f"step_size must be a float > 0, got {step_size!r}")
    adaptive_step = bool(adaptive_eta)

    if optimiser is not None and adaptive_step:
        raise ValueError(
            "optimiser is used only by the fixed-step scheme: pass adaptive_eta=False"
        )
    if optimiser is None:
        optimiser = jo.gd(step_size)

    valid_update_modes = ["alternating", "extragradient", "pdhg", "halpern", "fista"]
    if update_mode not in valid_update_modes:
        raise ValueError(f"update_mode must be one of {valid_update_modes}")

    if adaptive_step:
        if update_mode not in _ADAPTIVE_MODES:
            raise ValueError(
                f"adaptive_eta is only supported with update_mode in {_ADAPTIVE_MODES}"
            )
        if k_scale is None:
            raise ValueError("adaptive_eta requires k_scale (primal weight k)")
    elif update_mode in ("pdhg", "halpern", "fista"):
        raise ValueError(f"update_mode={update_mode!r} requires adaptive_eta=True")

    k_scaling = k_scale is not None
    if k_scaling:
        k_lo, k_hi = 1.0 / k_scale, k_scale
    else:
        k_lo, k_hi = None, None
    return optimiser, step_size, adaptive_step, k_scaling, k_lo, k_hi


def _device_solver(
    cp,
    *,
    optimiser,
    initial_solution,
    initial_opt_state,
    iterations_per_epoch,
    primal_grad_norm_tolerance,
    primal_feasibility_tolerance,
    complementarity_slack_tolerance,
    weight_function,
    verbose,
    log_every,
    average,
    report_best,
    update_mode,
    k_scaling,
    k_lo,
    k_hi,
    k_theta,
    k_init,
    eta_init,
    adaptive_step,
    restarts,
    epochs_per_restart,
    restart_multiplier,
    restart_decay,
    necessary_decay=0.8,
    artificial_restart_fraction=0.36,
    iterations_per_epoch_decay,
    iterations_per_epoch_min,
    diag_adapt=False,
    diag_theta=0.5,
    diag_clamp=10.0,
    oracle=None,
    key=None,
    svrg=False,
    vreg=False,
    step_decay=None,
    consts=None,
):
    """The device side of ``solve()`` for one problem: the jitted epoch loop
    (iterations, metrics, convergence test, restarts and the primal weight)
    and its initial state. ``cp``'s functions may close over traced values, so
    this also runs inside ``jit`` / ``vmap`` / ``grad`` (``make_solver``).

    Returns ``(build_chunk, carry)``: ``build_chunk(ipe)`` gives the jitted
    ``run_chunk(carry, n_epochs)`` for an epoch length, and ``carry`` is the
    initial loop state.
    """
    diag_adapt = bool(diag_adapt and adaptive_step and restarts)
    if isinstance(k_theta, str):
        if k_theta != "adaptive":
            raise ValueError(
                f"k_theta must be a float or 'adaptive', got {k_theta!r}"
            )
        adaptive_theta, theta_init = True, 0.5
    else:
        adaptive_theta, theta_init = False, float(k_theta)

    has_dual_bound = cp.dual_bound is not None
    residuals_fn = getattr(cp, "residuals", None)
    residuals_with_obj_fn = getattr(cp, "_residuals_with_obj", None)
    residuals_with_raw_fn = getattr(cp, "_residuals_with_raw", None)
    can_reuse_svrg_raw = (
        oracle is not None
        and (svrg or vreg)
        and (residuals_with_raw_fn is not None or (residuals_fn is None and residuals_with_obj_fn is None))
    )
    batch_metrics = (
        oracle is not None
        and report_best
        and average
        and getattr(cp, "_batch_metrics", False)
    )

    def _metrics_tuple(
        objective_value,
        primal_grad_norm,
        complementarity_slack,
        constraint_bound,
        state,
    ):
        if has_dual_bound:
            dual_bound = cp.dual_bound(state.dual_ineq, state.dual_eq)
            duality_gap = objective_value - dual_bound
        else:
            duality_gap = jnp.nan
        dual_gap_is_finite = has_dual_bound & jnp.isfinite(duality_gap)
        return (
            objective_value,
            primal_grad_norm,
            complementarity_slack,
            constraint_bound,
            duality_gap,
            dual_gap_is_finite,
        )

    def compute_epoch_metrics(state):
        if residuals_with_obj_fn is not None:
            (
                objective_value,
                primal_grad_norm,
                constraint_bound,
                complementarity_slack,
            ) = residuals_with_obj_fn(state)
        elif residuals_fn is not None:
            objective_value = cp.objective(state.primal)
            primal_grad_norm, constraint_bound, complementarity_slack = residuals_fn(
                state
            )
        else:
            (
                objective_value,
                primal_grad_norm,
                constraint_bound,
                complementarity_slack,
            ) = _kkt_residuals(cp, state)
        return _metrics_tuple(
            objective_value,
            primal_grad_norm,
            complementarity_slack,
            constraint_bound,
            state,
        )

    def compute_epoch_metrics_with_raw(state):
        if residuals_with_raw_fn is not None:
            (
                objective_value,
                primal_grad_norm,
                constraint_bound,
                complementarity_slack,
                raw,
            ) = residuals_with_raw_fn(state)
        else:
            (
                objective_value,
                primal_grad_norm,
                constraint_bound,
                complementarity_slack,
                raw,
            ) = _kkt_residuals_with_raw(cp, state)
        return (
            _metrics_tuple(
                objective_value,
                primal_grad_norm,
                complementarity_slack,
                constraint_bound,
                state,
            ),
            raw,
        )

    def check_convergence(
        primal_grad_norm,
        complementarity_slack,
        constraint_bound,
    ):
        # True while NOT yet converged. Written as the negation of "all within
        # tolerance" so that a NaN residual (a diverged solve) never certifies.
        return ~(
            (primal_grad_norm <= primal_grad_norm_tolerance)
            & (complementarity_slack <= complementarity_slack_tolerance)
            & (constraint_bound <= primal_feasibility_tolerance)
        )

    tracing = _is_tracing(cp.lower_bounds, cp.upper_bounds, initial_solution, key)

    if initial_solution is None:
        if not tracing and type(cp).initial_solution is JaddleCP.initial_solution:
            f_dtype = _default_float_dtype()
            x_struct = jax.ShapeDtypeStruct((cp.num_variables,), f_dtype)
            m_eq_init = jax.eval_shape(cp.constraints_eq, x_struct).shape[0]
            m_ineq_init = jax.eval_shape(cp.constraints_ineq, x_struct).shape[0]
            initial_solution = SaddleState(
                primal=_dev_zeros((cp.num_variables,), f_dtype, False),
                dual_ineq=_dev_zeros((m_ineq_init,), f_dtype, False),
                dual_eq=_dev_zeros((m_eq_init,), f_dtype, False),
            )
        else:
            initial_solution = cp.initial_solution()

    tracing = tracing or _is_tracing(initial_solution)

    m_eq = initial_solution.dual_eq.shape[0]
    m_ineq = initial_solution.dual_ineq.shape[0]
    m_total = m_eq + m_ineq
    if update_mode == "fista":
        if m_total > 0:
            raise ValueError(
                "update_mode='fista' only supports problems without equality or "
                "inequality constraints"
            )
        if oracle is not None:
            raise ValueError("update_mode='fista' does not support stochastic oracles")
    elif (
        m_total == 0
        and adaptive_step
        and oracle is None
        and update_mode in ("alternating", "pdhg")
    ):
        # Pure primal minimization over a box: FISTA with O'Donoghue-Candes
        # adaptive gradient restart has O(1/k^2) convergence at 1 grad/step.
        update_mode = "fista"

    # PDLP-style primal-weight initialisation.
    if k_scaling and k_init is None:
        if m_total == 0:
            k_init = 1.0
        else:
            zero = _dev_zeros(
                initial_solution.primal.shape, initial_solution.primal.dtype, tracing
            )
            stacked_fn = getattr(cp, "_constraints_stacked", None)

            def _k_init_fn(x):
                _, c = jax.value_and_grad(cp.objective)(x)
                b = (
                    stacked_fn(x)
                    if stacked_fn is not None
                    else jnp.concatenate([cp.constraints_eq(x), cp.constraints_ineq(x)])
                )
                norm_c2 = _dot(c, c)
                norm_b2 = _dot(b, b)
                ratio = jnp.sqrt(norm_c2 / jnp.where(norm_b2 > 0, norm_b2, 1.0))
                return jnp.where(
                    (norm_c2 > 0) & (norm_b2 > 0), jnp.clip(ratio, k_lo, k_hi), 1.0
                )

            k_init = _jit_bound(_k_init_fn, consts)(zero)
    elif k_init is None:
        k_init = 1.0

    if initial_opt_state is not None:
        opt_state = initial_opt_state
    elif k_scaling:
        k_slot = _init_k_slot(
            k_init,
            eta_init if adaptive_step else None,
            initial_solution,
            update_mode,
        )
        opt_state = (optimiser.init(initial_solution), k_slot)
    else:
        opt_state = optimiser.init(initial_solution)

    def _iterate_better(state_metrics, avg_metrics):
        # A NaN average must not hide a finite last iterate.
        state_merit = kkt_merit(*state_metrics[1:4])
        avg_merit = kkt_merit(*avg_metrics[1:4])
        return (state_merit < avg_merit) | (
            jnp.isfinite(state_merit) & ~jnp.isfinite(avg_merit)
        )

    def kkt_merit(primal_grad_norm, complementarity_slack, constraint_bound):
        return jnp.maximum(
            jnp.maximum(primal_grad_norm, complementarity_slack),
            constraint_bound,
        )

    def _k_of(opt_state):
        return opt_state[1][0] if adaptive_step else opt_state[1]

    def _rebalance_k(new_state, ref_state, k_prev, theta_val, diag=None):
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
            t, s = diag
            move_p2 = _dot(dp, dp / t)
            move_d2 = _dot(dd, dd / s)
        moved = (move_p2 > 0) & (move_d2 > 0) & jnp.isfinite(move_p2 + move_d2)
        k_target = jnp.where(
            moved, jnp.sqrt(move_d2 / jnp.where(moved, move_p2, 1.0)), k_prev
        )
        log_k = theta_val * jnp.log(k_target) + (1.0 - theta_val) * jnp.log(k_prev)
        return jnp.clip(jnp.exp(log_k), k_lo, k_hi)

    def _select(pred, a, b):
        return jax.tree.map(lambda x, y: jnp.where(pred, x, y), a, b)

    def _strong(tree):
        def fix(x):
            if x is None:
                return None
            if isinstance(x, jax.Array) and not getattr(
                getattr(x, "aval", None), "weak_type", True
            ):
                return x
            return jax.lax.convert_element_type(x, jnp.asarray(x).dtype)

        return jax.tree.map(fix, tree)

    _metric_shapes = jax.eval_shape(compute_epoch_metrics, initial_solution)
    _merit_dtype = _metric_shapes[1].dtype
    _int_dtype = _default_int_dtype()
    _scalar_dtype = _wide(initial_solution.primal.dtype)

    def _initial_metrics():
        return tuple(
            (
                _dev_zeros(m.shape, m.dtype, tracing)
                if m.dtype == jnp.bool_
                else _dev_full(m.shape, jnp.inf, m.dtype, tracing)
            )
            for m in _metric_shapes
        )

    def _build_chunk(ipe):
        run_epoch = _make_epoch_fn(
            cp,
            optimiser,
            weight_function,
            average,
            update_mode,
            k_scaling,
            adaptive_step,
            diag=diag_adapt,
            oracle=oracle,
            svrg=svrg,
            vreg=vreg,
            step_decay=step_decay,
        )
        # The floor stops the decay; it never lengthens an epoch already below it.
        ipe_after_restart = max(
            min(iterations_per_epoch_min, ipe), int(ipe * iterations_per_epoch_decay)
        )

        def epoch(c):
            start = c["i"] - c["restart_i_offset"]
            diag, accum = c["diag"], c["accum"]
            epoch_out = run_epoch(
                ipe,
                start,
                c["state"],
                c["avg"],
                c["opt"],
                c["total_weight"],
                **(dict(diag=diag, accum=accum) if diag_adapt else {}),
                **(
                    dict(stoch=(jax.random.fold_in(c["key"], c["count"]), c["i"]))
                    if oracle is not None
                    else {}
                ),
                global_iter=c["i"],
                **(
                    dict(svrg_anchor=(c["svrg_F"], c["svrg_valid"]))
                    if can_reuse_svrg_raw
                    else {}
                ),
            )
            if diag_adapt:
                *epoch_out, accum = epoch_out
            shifted_i, state, avg, opt, total_weight = epoch_out
            i = shifted_i + c["restart_i_offset"]
            count = c["count"] + 1

            raw_avg = raw_state = None
            used_avg = jnp.asarray(bool(average))
            if batch_metrics:
                pair = jax.tree.map(lambda a, b: jnp.stack([a, b]), avg, state)
                if can_reuse_svrg_raw:
                    pair_metrics, pair_raw = jax.vmap(
                        compute_epoch_metrics_with_raw
                    )(pair)
                    metrics = jax.tree.map(lambda a: a[0], pair_metrics)
                    state_metrics = jax.tree.map(lambda a: a[1], pair_metrics)
                    raw_avg = jax.tree.map(lambda a: a[0], pair_raw)
                    raw_state = jax.tree.map(lambda a: a[1], pair_raw)
                else:
                    pair_metrics = jax.vmap(compute_epoch_metrics)(pair)
                    metrics = jax.tree.map(lambda a: a[0], pair_metrics)
                    state_metrics = jax.tree.map(lambda a: a[1], pair_metrics)
                iterate_better = _iterate_better(state_metrics, metrics)
                metrics = _select(iterate_better, state_metrics, metrics)
                used_avg = ~iterate_better
            else:
                if can_reuse_svrg_raw:
                    if average:
                        metrics, raw_avg = compute_epoch_metrics_with_raw(avg)
                    else:
                        metrics, raw_state = compute_epoch_metrics_with_raw(state)
                else:
                    metrics = compute_epoch_metrics(avg if average else state)

                if report_best and average:
                    if can_reuse_svrg_raw:
                        state_metrics, raw_state = compute_epoch_metrics_with_raw(
                            state
                        )
                    else:
                        state_metrics = compute_epoch_metrics(state)
                    iterate_better = _iterate_better(state_metrics, metrics)
                    metrics = _select(iterate_better, state_metrics, metrics)
                    used_avg = ~iterate_better
            (
                objective_value,
                primal_grad_norm,
                complementarity_slack,
                constraint_bound,
            ) = metrics[:4]
            finite = jnp.all(jnp.isfinite(jnp.stack(metrics[:4])))
            non_finite = jnp.where(finite, 0, c["non_finite"] + 1)

            log, n_log, evt, n_evt = c["log"], c["n_log"], c["evt"], c["n_evt"]
            if verbose:
                write = (count == 1) | (count % log_every == 0)
                row = jnp.stack(
                    [
                        count,
                        objective_value,
                        primal_grad_norm,
                        complementarity_slack,
                        constraint_bound,
                    ]
                ).astype(log.dtype)
                log = jnp.where(write, log.at[n_log].set(row), log)
                n_log = n_log + write

            # --- Adaptive restart decision (cuPDLP conditions i, ii, iii) ---
            restart_i_offset = c["restart_i_offset"]
            at_restart = c["state_at_last_restart"]
            mal = c["merit_at_last_restart"]
            prev_merit = c["prev_epoch_merit"]
            epochs_since = c["epochs_since_restart"]
            cycle_cap = c["cycle_cap"]
            ipe_next = c["ipe"]
            theta = c["k_theta"]
            k_before = c["k_before"]
            has_k_before = c["has_k_before"]
            restarted = jnp.asarray(False)
            restart_used_avg = used_avg
            if restarts:
                epochs_since = epochs_since + 1
                merit = kkt_merit(
                    primal_grad_norm, complementarity_slack, constraint_bound
                )

                cycle_exhausted = epochs_since >= cycle_cap
                restart_point = _select(used_avg, avg, state) if average else state
                restart_merit = merit
                if average and not report_best:
                    need = (
                        cycle_exhausted
                        | ~jnp.isfinite(mal)
                        | (merit <= restart_decay * mal)
                        | (
                            (merit <= necessary_decay * mal)
                            & jnp.isfinite(prev_merit)
                            & (merit > prev_merit)
                        )
                        | (
                            bool(artificial_restart_fraction)
                            & jnp.isfinite(c["merit_at_last_restart"])
                            & (epochs_since >= artificial_restart_fraction * count)
                        )
                    )
                    state_merit = jax.lax.cond(
                        need,
                        lambda s: kkt_merit(*compute_epoch_metrics(s)[1:4]).astype(
                            merit.dtype
                        ),
                        lambda s: jnp.full((), jnp.inf, merit.dtype),
                        state,
                    )
                    iterate_better = need & (state_merit < merit)
                    restart_point = _select(iterate_better, state, restart_point)
                    restart_merit = jnp.where(iterate_better, state_merit, merit)
                    restart_used_avg = ~iterate_better

                merit_is_finite = jnp.isfinite(restart_merit)
                mal_seeded = jnp.isfinite(c["merit_at_last_restart"])
                mal = jnp.where(
                    ~jnp.isfinite(mal) & merit_is_finite, restart_merit, mal
                )
                sufficient_progress = merit_is_finite & (
                    restart_merit <= restart_decay * mal
                )
                stalling_restart = (
                    merit_is_finite
                    & (restart_merit <= necessary_decay * mal)
                    & jnp.isfinite(prev_merit)
                    & (restart_merit > prev_merit)
                )
                if artificial_restart_fraction:
                    artificial_restart = (
                        mal_seeded
                        & (epochs_since >= artificial_restart_fraction * count)
                        & ~(merit_is_finite & (restart_merit <= necessary_decay * mal))
                    )
                else:
                    artificial_restart = jnp.asarray(False)
                restarted = (
                    sufficient_progress
                    | stalling_restart
                    | cycle_exhausted
                    | artificial_restart
                )

                if k_scaling:
                    k_prev = _k_of(opt)
                    theta_new = theta
                    if adaptive_theta:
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
                    k_slot = _init_k_slot(
                        k_new,
                        opt[1][1] if adaptive_step else None,
                        restart_point,
                        update_mode,
                    )
                    opt_restart = (optimiser.init(restart_point), k_slot)
                    theta = jnp.where(restarted, theta_new, theta)
                    k_before = jnp.where(restarted, k_prev, k_before)
                    has_k_before = has_k_before | restarted
                else:
                    k_new = jnp.asarray(jnp.nan, _merit_dtype)
                    opt_restart = optimiser.init(restart_point)

                opt = _select(restarted, opt_restart, opt)
                if diag_adapt:
                    diag_new = jo.rebalance_diag(
                        restart_point, at_restart, diag, accum, diag_theta, diag_clamp
                    )
                    diag = _select(restarted, diag_new, diag)
                    accum = _select(
                        restarted, jax.tree.map(jnp.zeros_like, accum), accum
                    )
                state = _select(restarted, restart_point, state)
                if average:
                    avg = _select(restarted, restart_point, avg)
                at_restart = _select(restarted, restart_point, at_restart)
                total_weight = jnp.where(restarted, 0.0, total_weight)
                restart_i_offset = jnp.where(restarted, i - 1, restart_i_offset)
                mal = jnp.where(restarted, restart_merit, mal)
                prev_merit = jnp.where(
                    restarted, jnp.asarray(jnp.inf, _merit_dtype), restart_merit
                )
                epochs_since = jnp.where(restarted, 0, epochs_since)
                cycle_cap = jnp.where(
                    restarted, cycle_cap * restart_multiplier, cycle_cap
                )
                ipe_next = jnp.where(restarted, ipe_after_restart, ipe_next)
                if verbose:
                    reason_code = jnp.where(
                        sufficient_progress,
                        0,
                        jnp.where(
                            stalling_restart, 1, jnp.where(cycle_exhausted, 2, 3)
                        ),
                    )
                    row = jnp.stack(
                        [
                            count,
                            reason_code,
                            restart_merit,
                            restart_used_avg,
                            k_new,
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

            svrg_F = c["svrg_F"]
            svrg_valid = c["svrg_valid"]
            if can_reuse_svrg_raw:
                if not average:
                    svrg_F = raw_state
                    svrg_valid = jnp.asarray(True)
                elif report_best:
                    svrg_F = _select(
                        restarted & restart_used_avg, raw_avg, raw_state
                    )
                    svrg_valid = jnp.asarray(True)
                else:
                    svrg_F = raw_avg
                    svrg_valid = restarted & restart_used_avg

            new = dict(
                key=c["key"],
                state=state,
                avg=avg,
                used_avg=used_avg,
                opt=opt,
                diag=diag,
                accum=accum,
                state_at_last_restart=at_restart,
                metrics=metrics,
                count=count,
                i=i,
                restart_i_offset=restart_i_offset,
                total_weight=total_weight,
                merit_at_last_restart=mal,
                prev_epoch_merit=prev_merit,
                epochs_since_restart=epochs_since,
                cycle_cap=cycle_cap,
                k_theta=theta,
                k_before=k_before,
                has_k_before=has_k_before,
                svrg_F=svrg_F,
                svrg_valid=svrg_valid,
                ipe=ipe_next,
                done=~check_convergence(
                    primal_grad_norm, complementarity_slack, constraint_bound
                ),
                non_finite=non_finite,
                log=log,
                n_log=n_log,
                evt=evt,
                n_evt=n_evt,
            )
            return jax.tree.map(
                lambda n, o: jnp.asarray(n).astype(jnp.asarray(o).dtype), new, c
            )

        def run_chunk(c, n_epochs):
            end = c["count"] + n_epochs

            def cond(c):
                go = (
                    (~c["done"])
                    & (c["non_finite"] < _NON_FINITE_EPOCHS)
                    & (c["count"] < end)
                    & (c["ipe"] == ipe)
                )
                if verbose:
                    go = go & (c["n_log"] < _LOG_CAP) & (c["n_evt"] < _EVT_CAP)
                return go

            return jax.lax.while_loop(cond, epoch, c)

        if consts is None:
            return jax.jit(run_chunk)

        @jax.jit
        def run_chunk_bound(c, n_epochs, values):
            with consts.bind(values):
                return run_chunk(c, n_epochs)

        return _BoundChunk(run_chunk_bound, consts.values)

    p_shape, p_dtype = initial_solution.primal.shape, initial_solution.primal.dtype
    d_dtype = initial_solution.dual_eq.dtype
    carry = _strong(
        dict(
            key=key if oracle is not None else None,
            state=initial_solution,
            avg=initial_solution if average else None,
            used_avg=_dev_scalar(bool(average), jnp.bool_, tracing),
            opt=opt_state,
            diag=(
                (
                    _dev_ones(p_shape, p_dtype, tracing),
                    _dev_ones((m_total,), d_dtype, tracing),
                )
                if diag_adapt
                else None
            ),
            accum=(
                (
                    _dev_zeros(p_shape, p_dtype, tracing),
                    _dev_zeros((m_total,), d_dtype, tracing),
                )
                if diag_adapt
                else None
            ),
            state_at_last_restart=initial_solution,
            metrics=_initial_metrics(),
            count=_dev_scalar(0, _int_dtype, tracing),
            i=_dev_scalar(1, _int_dtype, tracing),
            restart_i_offset=_dev_scalar(0, _int_dtype, tracing),
            total_weight=_dev_scalar(0.0, _scalar_dtype, tracing),
            merit_at_last_restart=_dev_scalar(jnp.inf, _merit_dtype, tracing),
            prev_epoch_merit=_dev_scalar(jnp.inf, _merit_dtype, tracing),
            epochs_since_restart=_dev_scalar(0, _int_dtype, tracing),
            cycle_cap=_dev_scalar(
                jnp.inf if epochs_per_restart is None else float(epochs_per_restart),
                _scalar_dtype,
                tracing,
            ),
            k_theta=_dev_scalar(theta_init, _scalar_dtype, tracing),
            k_before=_dev_scalar(1.0, _scalar_dtype, tracing),
            has_k_before=_dev_scalar(False, jnp.bool_, tracing),
            svrg_F=(
                jax.tree.map(
                    lambda a: _dev_zeros(a.shape, a.dtype, tracing), initial_solution
                )
                if can_reuse_svrg_raw
                else None
            ),
            svrg_valid=(
                _dev_scalar(False, jnp.bool_, tracing) if can_reuse_svrg_raw else None
            ),
            ipe=_dev_scalar(iterations_per_epoch, _int_dtype, tracing),
            done=_dev_scalar(False, jnp.bool_, tracing),
            non_finite=_dev_scalar(0, _int_dtype, tracing),
            log=(
                _dev_zeros((_LOG_CAP, 5), _merit_dtype, tracing) if verbose else None
            ),
            n_log=_dev_scalar(0, _int_dtype, tracing),
            evt=(
                _dev_zeros((_EVT_CAP, 9 if diag_adapt else 7), _merit_dtype, tracing)
                if verbose
                else None
            ),
            n_evt=_dev_scalar(0, _int_dtype, tracing),
        )
    )
    return _build_chunk, carry


def _run_host_loop(
    build_chunk,
    carry,
    *,
    iterations_per_epoch,
    precompile,
    verbose,
    max_epochs,
    max_seconds,
    solve_entry_time,
    obj_scale,
    k_scaling,
    diag_adapt,
    average,
    from_scaled,
    objective,
):
    """The host side of ``solve()``: runs ``_device_solver``'s chunks of epochs
    until the convergence test passes or a budget (``max_epochs``,
    ``max_seconds`` from ``solve_entry_time``) or Ctrl-C stops it, prints the
    verbose log (objective divided by ``obj_scale``), and returns ``solve()``'s
    result dict, with the solution mapped back by ``from_scaled`` (if set)."""

    count_dtype = np.dtype(carry["count"].dtype)

    def _epochs_arg(n):
        return jax.device_put(np.asarray(n, dtype=count_dtype))

    chunk_fns = {}
    current_ipe = int(iterations_per_epoch)
    from_scaled_fn = jax.jit(from_scaled) if from_scaled is not None else None
    if precompile:
        # Compile the first chunk (and unscaling if active) ahead of time so
        # solve_seconds measures iteration time rather than XLA compilation.
        chunk_fns[current_ipe] = (
            build_chunk(current_ipe).lower(carry, _epochs_arg(1)).compile()
        )
        if from_scaled_fn is not None:
            from_scaled_fn = from_scaled_fn.lower(carry["state"]).compile()

    chunk_epochs = 1
    seconds_per_epoch = None
    count = 0
    done = False
    non_finite = False
    used_avg = bool(average)
    restarts_printed = 0
    is_converged = True
    stop_reason = "certificate"

    _RESTART_REASONS = ("sufficient-progress", "stalling", "cycle-cap", "artificial")

    def print_chunk_log(host, epoch_time):
        nonlocal restarts_printed
        entries = [(int(r[0]), 0, r) for r in host["log"][: int(host["n_log"])]]
        entries += [(int(r[0]), 1, r) for r in host["evt"][: int(host["n_evt"])]]
        for epoch_no, kind, r in sorted(entries, key=lambda e: e[:2]):
            if kind == 0:
                print(
                    f"|Epoch {epoch_no}|"
                    f"|Obj{float(r[1]) / obj_scale:.2e}|"
                    f"|PGN {float(r[2]):.2e}|"
                    f"|CS {float(r[3]):.2e}|"
                    f"|PFR {float(r[4]):.2e}|"
                    f"|Time {epoch_time:.2f}s|"
                )
                print("----------------------------------------------")
                continue
            restarts_printed += 1
            reason = _RESTART_REASONS[min(int(r[1]), len(_RESTART_REASONS) - 1)]
            which = "avg" if r[3] else "iterate"
            k_msg = f", k={float(r[4]):.3e}" if k_scaling else ""
            if diag_adapt:
                k_msg += f", t-spread=1e{float(r[7]):.2f}, s-spread=1e{float(r[8]):.2f}"
            print(
                f"Restart {restarts_printed} at epoch {epoch_no} "
                f"({reason}, merit={float(r[2]):.2e} "
                f"[{which}], next cap={float(r[5]):.0f} epochs, "
                f"iters/epoch={int(r[6])}{k_msg})"
            )
            print("----------------------------------------------")

    start_time = time.time()

    try:
        while True:
            if done:
                break
            if non_finite:
                is_converged = False
                stop_reason = "non_finite"
                if verbose:
                    print("The iterates' residuals are not finite. Stopping.")
                    print("----------------------------------------------")
                break
            if max_epochs and count >= max_epochs:
                is_converged = False
                stop_reason = "max_epochs"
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

            n_epochs = chunk_epochs
            if max_epochs:
                n_epochs = min(n_epochs, max_epochs - count)
            if max_seconds is not None and seconds_per_epoch:
                remaining = max_seconds - (time.time() - solve_entry_time)
                n_epochs = min(n_epochs, max(1, int(remaining / seconds_per_epoch)))

            run_chunk = chunk_fns.get(current_ipe)
            if run_chunk is None:
                run_chunk = chunk_fns[current_ipe] = build_chunk(current_ipe)

            chunk_start = time.time()
            new_carry = run_chunk(carry, _epochs_arg(n_epochs))
            keys = ["count", "done", "non_finite", "ipe", "used_avg"]
            if verbose:
                keys += ["log", "n_log", "evt", "n_evt"]
            # The one host/device synchronisation per chunk.
            host = jax.device_get({k: new_carry[k] for k in keys})
            carry = new_carry
            chunk_seconds = time.time() - chunk_start

            epochs_run = max(int(host["count"]) - count, 1)
            count = int(host["count"])
            done = bool(host["done"])
            non_finite = int(host["non_finite"]) >= _NON_FINITE_EPOCHS
            current_ipe = int(host["ipe"])
            used_avg = bool(host["used_avg"])
            seconds_per_epoch = chunk_seconds / epochs_run

            if verbose:
                print_chunk_log(host, seconds_per_epoch)
                zero = jax.device_put(np.asarray(0, dtype=count_dtype))
                carry = {**carry, "n_log": zero, "n_evt": zero}

            # Size the next chunk to take about _CHUNK_TARGET_SECONDS, growing
            # by at most 8x per chunk.
            chunk_epochs = int(
                min(
                    max(1.0, _CHUNK_TARGET_SECONDS / seconds_per_epoch),
                    8 * epochs_run,
                )
            )
    except KeyboardInterrupt:
        # `carry` still holds the last completed chunk (it is not donated).
        is_converged = False
        stop_reason = "interrupted"
        count = int(carry["count"])
        used_avg = bool(carry["used_avg"])
        print("KeyboardInterrupt received. Returning current solution.")
        print("----------------------------------------------")

    opt_state = carry["opt"]
    # Pick avg vs state in Python from the already-synced scalar flag: avoids
    # compiling per-shape eager jnp.where kernels inside solve_seconds.
    output = carry["avg"] if (average and used_avg) else carry["state"]
    if from_scaled_fn is not None:
        output = from_scaled_fn(output)

    output = jax.block_until_ready(output)
    end_time = time.time()
    if verbose:
        print(f"Time to solution: {end_time - start_time:.2f} seconds")
        print("----------------------------------------------")
        print(f"Epochs to solution: {count}")
        print("----------------------------------------------")
        print(f"Objective: {objective(output.primal):.5e}")
        print("----------------------------------------------")

    return {
        "solution": output,
        "converged": is_converged,
        "stop_reason": stop_reason,
        "opt_state": opt_state,
        "solve_seconds": end_time - start_time,
        "epochs": count,
    }


@jo._with_local_settings
def solve(
    cp: JaddleCP,
    optimiser=None,
    max_epochs=None,
    max_seconds=None,
    initial_solution=None,
    initial_opt_state=None,
    iterations_per_epoch=256,
    primal_grad_norm_tolerance=1e-2,
    primal_feasibility_tolerance=1e-3,
    complementarity_slack_tolerance=1e-3,
    weight_function=None,
    verbose=False,
    log_every=1,
    average=True,
    report_best=True,
    update_mode="alternating",
    k_scale=100.0,
    k_theta=0.5,
    k_init=None,
    adaptive_eta=True,
    step_size=1.0,
    restarts=True,
    epochs_per_restart=None,
    restart_multiplier=1.0,
    restart_decay=0.2,
    necessary_decay=0.8,
    artificial_restart_fraction=0.36,
    iterations_per_epoch_decay=1.0,
    iterations_per_epoch_min=100,
    diag_adapt=True,
    diag_theta=0.5,
    diag_clamp=10.0,
    gradient_scaling=True,
    gradient_scaling_probes=16,
    variable_scaling=False,
    precompile=True,
    device=None,
    precision=None,
):
    """
    Solve a convex saddle-point problem via saddle-point optimisation.

    Runs primal descent / dual ascent on the Lagrangian
    ``f(x) + λᵀg(x) + μᵀh(x)`` (``λ >= 0``), with the primal projected onto the
    box ``[lower_bounds, upper_bounds]``; all gradients come from ``jax.grad``.
    Iterations run in compiled epochs of ``iterations_per_epoch`` steps. After
    each epoch the convergence test is evaluated, and the solve stops once all
    three of the following are within tolerance:

    * stationarity, ``‖x - proj(x - ∇ₓL)‖∞ <= primal_grad_norm_tolerance``;
    * primal feasibility, the largest violation
      ``max(g(x)⁺, |h(x)|) <= primal_feasibility_tolerance``;
    * complementary slackness,
      ``max|λ ⊙ g(x)| / (1 + |f(x)|) <= complementarity_slack_tolerance``.

    The epoch loop runs on the device: each call into JAX executes a chunk of
    many epochs, including the metrics, convergence test and restart logic, with
    no host synchronisation between them. Python regains control between chunks
    (sized to take about a second) to enforce ``max_epochs`` / ``max_seconds``,
    print the verbose log and handle Ctrl-C; with ``verbose=True`` the per-epoch
    ``Time`` is the average over the epoch's chunk.

    With neither ``max_epochs`` nor ``max_seconds``, a solve that cannot
    converge (the problem is infeasible or unbounded, say) runs until Ctrl-C.
    Only one whose residuals stop being finite ends by itself.

    Args:
        optimiser: Optax ``GradientTransformation`` for the primal and dual
            players (build one with
            ``jaddle_optimisers.create_saddle_optimiser``, or use a ready-made
            one such as ``jo.gd`` or ``jo.optimistic_gd``). It drives the steps
            of ``"alternating"`` and ``"extragradient"`` when the adaptive step
            is off, so passing one requires ``adaptive_eta=False``. ``None``
            (default) uses plain gradient descent, ``jo.gd(step_size)``, for
            the fixed step.
        max_epochs: Epoch budget (default ``None`` = no limit). The solve stops
            with ``stop_reason="max_epochs"`` once it is reached.
        max_seconds: Wall-clock budget in seconds (default ``None`` = no limit).
            Measured from entry into ``solve()``, so setup and ``precompile``
            count against it. Checked between chunks of epochs, and each chunk is
            sized from the measured epoch time to fit the remaining budget; once
            the budget is spent the current point is returned with
            ``stop_reason="time_limit"``. The solve can overrun by about one
            epoch (shrink ``iterations_per_epoch`` for a tighter cutoff).
        initial_solution: Starting ``SaddleState`` (default ``None`` = zeros
            for the primal and both duals), e.g. the ``"solution"`` of a
            previous solve.
        initial_opt_state: Starting step-size / optimiser state (default
            ``None`` = fresh), e.g. the ``"opt_state"`` of a previous solve.
            Pass it together with ``initial_solution`` to resume a solve.
        iterations_per_epoch: Iterations per compiled epoch (default 256, as
            in ``jaddle_linear.solve``).
            Convergence, budgets, logging and restarts are checked between
            epochs, so smaller values react faster at some per-epoch cost.
        primal_grad_norm_tolerance: Stationarity tolerance (default 1e-2); see
            the convergence test above.
        primal_feasibility_tolerance: Constraint-violation tolerance (default
            1e-3).
        complementarity_slack_tolerance: Relative complementary-slackness
            tolerance (default 1e-3).
        weight_function: Weight ``w(i)`` given to iterate ``i`` in the running
            average (default ``None``: step-size weighted ``w = eta`` when
            ``adaptive_eta=True``, matching ``jaddle_linear.solve``, and
            uniform ``1.0`` otherwise; see also
            ``jaddle_optimisers.tail_average``). Only used when
            ``average=True``.
        verbose: Print per-epoch progress (default ``False``).
        log_every: With ``verbose``, print every this many epochs (default 1).
        average: Keep a weighted running average of the iterates (default
            ``True``) and report / test convergence on it (see
            ``report_best``); restarts then resume from whichever of the average
            and the last iterate has the better merit. Averaging helps
            non-contractive schemes such as ``"alternating"``; the adaptive
            schemes converge in the last iterate.
        report_best: With ``average``, test convergence on and return
            whichever of the average and the last iterate has the lower KKT
            merit, re-chosen every epoch (default ``True``), so averaging never
            holds back a last iterate that is already converging. Costs a second
            metrics evaluation per epoch. ``False`` always uses the average.
        update_mode: Selects the stepping scheme (single source of truth):
            ``"alternating"`` (default; primal step, then dual step at the new
            primal: with ``adaptive_eta`` it is ``"pdhg"`` without the
            extrapolation, the dual reading ``c(x+)``, and with
            ``adaptive_eta=False`` the steps come from ``optimiser``),
            ``"extragradient"`` (Korpelevich two-call), ``"pdhg"`` (cuPDLP-style
            PDHG with extrapolated constraint values ``2 c(x+) - c(x)``),
            ``"halpern"`` (feasible Halpern-anchored PDHG, blending ``T(z)``
            with the restart anchor at weight ``1 / (k_local + 1)``), or
            ``"fista"`` (adaptive-Lipschitz Nesterov accelerated projected
            gradient with O'Donoghue-Candes adaptive gradient restart for
            unconstrained / box-constrained problems with zero constraints;
            ``"alternating"`` and ``"pdhg"`` also dispatch to this path
            automatically when there are no equality/inequality constraints).
            ``"pdhg"``, ``"halpern"`` and ``"fista"`` require
            ``adaptive_eta=True``.
        k_scale: Primal-weight (k) scaling control. ``None`` disables it;
            otherwise a float sets a symmetric clamp band
            ``[1/k_scale, k_scale]`` for ``k`` (default ``100`` →
            ``[0.01, 100]``; ``jaddle_linear.solve`` uses ``1e8``, but here
            ``k`` swinging to 1e-7 drove the adaptive step to its floor, where
            it stayed across restarts). When enabled — orthogonal to ``update_mode``, so
            it composes with every scheme — a primal weight ``k`` rescales the
            primal/dual gradients by ``(1/k, k)`` before each ``opt_update``,
            making the dual/primal step ratio ``k**2``. ``k`` is initialised
            from ``k_init`` and rebalanced at each restart (PDLP-style) from
            primal-vs-dual iterate movement; it is constant within an epoch
            (not adapted per iteration). Tuned by ``k_theta``/``k_scale`` and
            ``k_init``.
        k_theta: Smoothing coefficient for the log-space primal-weight update at
            each restart (default 0.5 = geometric mean of the movement-based
            target and the current weight, matching PDLP), or ``"adaptive"`` for
            ``jaddle_linear.solve``'s trust-region adaptation on ``log k``.
            Smaller = slower adaptation. Only used when ``k_scale`` is set.
        k_init: Initial primal weight ``k``. ``None`` (default) initialises it to
            the PDLP heuristic ``||c|| / ||b||`` (objective vs RHS norms), where
            ``c = grad(objective)(0)`` and ``b = -[c_eq(0); c_ineq(0)]``, or
            ``1.0`` when either is zero (as in PDLP). Pass a
            float to override (``1.0`` = symmetric steps). Only used when
            ``k_scale`` is set.
        adaptive_eta: Switches on a per-iteration adaptive step size with a
            Malitsky-Tam local-Lipschitz line search (default ``True``, as in
            ``jaddle_linear.solve``), started from ``step_size``. ``False`` (or
            ``None``) uses the fixed step of ``optimiser`` instead (``pdhg``
            requires the line search). The adaptive step is a single scalar
            base step ``eta`` driving the primal step ``tau = eta / k`` and dual
            step ``sigma = eta * k``. The extragradient look-ahead and corrector
            already evaluate the gradient twice, so the local Lipschitz estimate
            ``L_hat = ‖g_half - g‖_w / ‖z_half - z‖_w`` (the k-weighted norm)
            comes free; the step is admissible while ``eta · L_hat <= 1/sqrt2``,
            and ``eta`` is rejected + shrunk if the trial overshot, then advanced
            with a two-sided guard. ``"pdhg"`` and ``"alternating"`` estimate
            ``L_hat`` from consecutive iterations instead, so each step is
            validated one iteration late and rolled back if it overshot.
            Requires ``k_scale`` (the primal weight k). The learned ``eta`` is
            carried across restarts.
        step_size: The starting step ``eta`` (default ``1.0``, as in
            ``jaddle_linear.solve``). With ``adaptive_eta`` it seeds the line
            search, which corrects a poor value within a few iterations;
            without it, it is the learning rate of the default optimiser
            ``jo.gd(step_size)`` (with ``k_scale`` set, again ``tau = eta / k``
            and ``sigma = eta * k``). An explicit ``optimiser`` carries its own
            learning rate and ignores it.
        restarts: Enable adaptive warm restarts (default ``True``, as in
            ``jaddle_linear.solve``). There is
            no cap on how many fire; the triggers alone decide. Each restart
            resets the optimiser momentum and averaging while keeping the
            current iterate as a warm start. A restart fires when the normalised
            KKT merit drops below ``restart_decay`` × the merit at the last
            restart (sufficient-progress restart) or the cycle-length cap is
            exhausted (no-progress restart).
        epochs_per_restart: Length cap (epochs) of the first restart cycle, or
            ``None`` (default) for no cap — restarts then fire only on the
            sufficient-progress trigger. Subsequent caps grow by
            ``restart_multiplier``.
        restart_multiplier: Geometric growth factor for cycle-length caps
            (default 1.0 = fixed length, 2.0 = doubling).
        restart_decay: Sufficient-progress threshold (default 0.2). A restart
            fires early when the merit drops below this fraction of the merit at
            the last restart.
        necessary_decay: Necessary-decay threshold for cuPDLP's stalling
            restart (default 0.8). A restart fires when the merit is below
            ``necessary_decay`` × the merit at the last restart and has risen
            compared to the previous epoch. Set to ``0.0`` to disable.
        artificial_restart_fraction: cuPDLP's artificial restart fraction
            (default 0.36). Fires when the current cycle has run for at least
            this fraction of total epochs while merit remains above
            ``necessary_decay`` × the cycle-start merit. Set to ``0.0`` or
            ``None`` to disable.
        iterations_per_epoch_decay: Multiplicative decay applied to
            ``iterations_per_epoch`` after each restart (default 1.0 = no
            decay). Values < 1 shrink the epoch length at each restart to spend
            more time checking convergence.
        iterations_per_epoch_min: Floor for the decayed epoch length (default
            100). Only used when ``iterations_per_epoch_decay < 1``; an
            ``iterations_per_epoch`` already below it is kept.
        diag_adapt: When ``True``, adapt a per-coordinate diagonal metric
            ``(t, s)`` in the spirit of AdaGrad/DoG: the steps become
            ``tau = eta/k * t`` and ``sigma = eta*k * s``. Over each restart
            cycle every coordinate accumulates its squared eta-normalised
            movement; at a restart its entry is multiplied by
            ``(rho / geomean rho)**diag_theta``, where
            ``rho = |net displacement| / sqrt(accumulated)`` (large for a
            steadily drifting coordinate, small for an oscillating one). The
            metric only changes at restarts and the line search measures in it,
            so it has no effect with ``restarts=False`` or the fixed-step
            optimiser (``adaptive_eta=False``). Default ``True``, as in
            ``jaddle_linear.solve``.
        diag_theta: Log-space step of the ``diag_adapt`` update (``0`` freezes
            ``t = s = 1``).
        diag_clamp: ``diag_adapt`` clamp: ``t, s`` stay in
            ``[1/diag_clamp, diag_clamp]``.
        gradient_scaling: When ``True``, rescale the objective and each
            constraint row by the size of its gradient at the start point
            (IPOPT's gradient-based scaling): ``σ f`` and ``e_i g_i`` with
            ``σ = 1/‖∇f(x₀)‖₂``, ``e_i = 1/‖∇g_i(x₀)‖₂``, clamped to
            ``[1e-4, 1e4]`` (a zero gradient keeps 1). The variables are not
            touched, so this fixes rows and objectives in mismatched units but
            not variables in mismatched units (see ``variable_scaling``). The convergence test and the
            returned duals stay in the problem's own units. Default ``True``
            (``quadratic_program``, which scales its matrices itself, turns it
            off unless asked).
        gradient_scaling_probes: Row norms are exact when the constraint
            Jacobian has at most this many rows or columns, and otherwise
            estimated from this many random Jacobian-vector products
            (default 16).
        variable_scaling: When ``True``, also solve in rescaled variables
            ``x = d * u``, with ``d`` equilibrating the problem's KKT matrix
            (the objective's Hessian and the constraints' Jacobian) at the
            start point. For variables in mismatched units, which otherwise
            stall the solver. It costs 20 sweeps of
            ``gradient_scaling_probes`` Jacobian, transposed-Jacobian and
            Hessian products (about 1000 gradients) and needs functions that
            can be differentiated twice. The convergence test and the returned
            solution stay in the problem's own units. Default ``False``: on a
            well-scaled problem it gains little.
        precompile: Compile the device loop before the timed loop starts
            (default ``True``), so ``"solve_seconds"`` measures iteration time
            rather than XLA compilation. The compile still counts against
            ``max_seconds``. A restart that changes ``iterations_per_epoch``
            compiles a new loop inside the timed region.
        device: Where the solve runs: ``"cpu"``, ``"gpu"``, ``"tpu"`` or a
            ``jax.Device``. ``None`` (default) keeps JAX's default device.
            The returned arrays live on this device.
        precision: Precision profile for this solve: ``"float64"``,
            ``"float32"`` or ``"float16"`` (see
            ``jaddle_optimisers.configure_jax``). ``None`` (default) keeps
            the global profile. The bounds and ``initial_solution`` are
            converted to it, and the CP's functions run at it (JAX converts
            the constants they capture). Iterates are at least float32, so
            ``"float16"`` runs a general CP in float32; ``quadratic_program``
            is where it stores matrices in half precision. XLA flags and
            memory settings stay global (see
            ``jaddle_optimisers.local_settings``).

    Returns:
        dict: The solution together with diagnostics. Keys:
            * ``"solution"``: the ``SaddleState`` (primal/dual iterate).
            * ``"converged"``: ``bool``, whether the solve met the convergence
              criteria (``False`` if the epoch / time budget was exhausted or the
              solve was interrupted).
            * ``"stop_reason"``: ``str``, why the solve terminated:
              ``"certificate"`` (the convergence criteria were met, as in
              ``jaddle_linear.solve``), ``"max_epochs"``, ``"time_limit"`` (``max_seconds``
              exhausted), ``"non_finite"`` (the objective or a residual was
              NaN or infinite for two epochs in a row: the solve diverged, or
              the start point is outside the functions' domain, as 0 is for
              ``-log(x)``; pass an ``initial_solution`` or tighter bounds) or
              ``"interrupted"`` (KeyboardInterrupt).
            * ``"opt_state"``: the final optimiser state, for warm-starting a
              subsequent solve via ``initial_opt_state``.
            * ``"solve_seconds"``: ``float`` wall time of the epoch loop,
              excluding setup. With ``precompile=True`` (default) it also
              excludes XLA compilation; with ``precompile=False`` it includes
              the first-epoch compile.
            * ``"epochs"``: ``int``, number of epochs run.
    """

    # max_seconds is a wall-clock budget for the whole call, setup included.
    solve_entry_time = time.time()
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError("max_seconds must be > 0 (or None for no limit)")

    if precision is not None:
        # The decorator set the profile; bring the caller's data to it.
        dtype = _wide(jo.jaddle_dtype())
        cp = copy.copy(cp)
        cp.lower_bounds = jnp.asarray(cp.lower_bounds, dtype=dtype)
        cp.upper_bounds = jnp.asarray(cp.upper_bounds, dtype=dtype)
        if initial_solution is not None:
            initial_solution = SaddleState(
                *(jnp.asarray(v, dtype=dtype) for v in initial_solution)
            )

    if log_every < 1:
        raise ValueError("log_every must be >= 1")

    if verbose:
        print("----------------------------------------------")

    optimiser, step_size, adaptive_step, k_scaling, k_lo, k_hi = _check_settings(
        optimiser, adaptive_eta, step_size, update_mode, k_scale
    )

    if verbose:
        print("====Starting Solve====")
        print("----------------------------------------------")

    # A problem whose functions read a dataset (``JaddleCPStochastic.full_cp``)
    # names it, so the compiled programs take it as an argument.
    consts = getattr(cp, "_consts", None)
    solve_cp, from_scaled, obj_scale = cp, None, 1.0
    if gradient_scaling or variable_scaling:
        was_default_init = initial_solution is None
        if was_default_init:
            if type(cp).initial_solution is JaddleCP.initial_solution:
                f_dtype = _default_float_dtype()
                x_struct = jax.ShapeDtypeStruct((cp.num_variables,), f_dtype)
                m_eq_i = jax.eval_shape(cp.constraints_eq, x_struct).shape[0]
                m_ineq_i = jax.eval_shape(cp.constraints_ineq, x_struct).shape[0]
                initial_solution = SaddleState(
                    primal=_dev_zeros((cp.num_variables,), f_dtype, False),
                    dual_ineq=_dev_zeros((m_ineq_i,), f_dtype, False),
                    dual_eq=_dev_zeros((m_eq_i,), f_dtype, False),
                )
            else:
                initial_solution = cp.initial_solution()
        steps = []  # (to_scaled, from_scaled) of each scaling, in order
        if variable_scaling:
            solve_cp, *step = _variable_scaled_at(
                solve_cp, initial_solution.primal, gradient_scaling_probes, consts
            )
            steps.append(step)
        if gradient_scaling:
            x0 = steps[0][0](initial_solution).primal if steps else initial_solution.primal
            solve_cp, *step, sigma = _gradient_scaled(
                solve_cp, x0, gradient_scaling_probes, consts
            )
            steps.append(step)
            obj_scale = float(sigma)
        to_scaled, from_scaled = _composed(steps)
        if not was_default_init or type(cp).initial_solution is not JaddleCP.initial_solution:
            initial_solution = jax.jit(to_scaled)(initial_solution)

    _build_chunk, carry = _device_solver(
        solve_cp,
        optimiser=optimiser,
        initial_solution=initial_solution,
        initial_opt_state=initial_opt_state,
        iterations_per_epoch=iterations_per_epoch,
        primal_grad_norm_tolerance=primal_grad_norm_tolerance,
        primal_feasibility_tolerance=primal_feasibility_tolerance,
        complementarity_slack_tolerance=complementarity_slack_tolerance,
        weight_function=weight_function,
        verbose=verbose,
        log_every=log_every,
        average=average,
        report_best=report_best,
        update_mode=update_mode,
        k_scaling=k_scaling,
        k_lo=k_lo,
        k_hi=k_hi,
        k_theta=k_theta,
        k_init=k_init,
        eta_init=step_size,
        adaptive_step=adaptive_step,
        restarts=restarts,
        epochs_per_restart=epochs_per_restart,
        restart_multiplier=restart_multiplier,
        restart_decay=restart_decay,
        necessary_decay=necessary_decay,
        artificial_restart_fraction=artificial_restart_fraction,
        iterations_per_epoch_decay=iterations_per_epoch_decay,
        iterations_per_epoch_min=iterations_per_epoch_min,
        diag_adapt=diag_adapt,
        diag_theta=diag_theta,
        diag_clamp=diag_clamp,
        consts=consts,
    )

    return _run_host_loop(
        _build_chunk,
        carry,
        iterations_per_epoch=iterations_per_epoch,
        precompile=precompile,
        verbose=verbose,
        max_epochs=max_epochs,
        max_seconds=max_seconds,
        solve_entry_time=solve_entry_time,
        obj_scale=obj_scale,
        k_scaling=k_scaling,
        # The restart log has the diagonal's columns only when it is learned.
        diag_adapt=bool(diag_adapt and adaptive_step and restarts),
        average=average,
        from_scaled=from_scaled,
        objective=cp.objective,
    )


# %%


class SolveCoreResult(NamedTuple):
    """What a ``make_solver`` function returns; every field is a JAX array, so
    results batch under ``vmap``. ``solution`` is the reported point (the
    average when ``average=True``, else the last iterate), ``converged``
    whether the convergence test passed, and ``epochs`` the epochs run."""

    solution: SaddleState
    converged: jnp.ndarray
    epochs: jnp.ndarray


def make_solver(
    build_cp,
    max_epochs=None,
    optimiser=None,
    iterations_per_epoch=256,
    primal_grad_norm_tolerance=1e-2,
    primal_feasibility_tolerance=1e-3,
    complementarity_slack_tolerance=1e-3,
    weight_function=None,
    average=True,
    report_best=True,
    update_mode="alternating",
    k_scale=100.0,
    k_theta=0.5,
    k_init=None,
    adaptive_eta=True,
    step_size=1.0,
    restarts=True,
    epochs_per_restart=None,
    restart_multiplier=1.0,
    restart_decay=0.2,
    necessary_decay=0.8,
    artificial_restart_fraction=0.36,
    iterations_per_epoch_min=100,
    diag_adapt=True,
    diag_theta=0.5,
    diag_clamp=10.0,
    gradient_scaling=True,
    gradient_scaling_probes=16,
    variable_scaling=False,
):
    """
    Build a pure-JAX solve function for a family of convex problems.

    ``build_cp(params)`` returns an ordinary ``JaddleCP`` whose functions
    close over ``params`` (any pytree: data, weights, right-hand sides,
    bounds). ``make_solver`` returns
    ``solve_fn(params, initial_solution=None) -> SolveCoreResult``. The whole
    solve is traceable, so ``solve_fn`` can be ``jax.jit``-ed and
    ``jax.vmap``-ed over a batch of ``params`` whose problems share their
    shapes::

        def build_cp(a):
            return JaddleCP(n, objective=lambda x: jnp.sum((x - a) ** 2), ...)

        solve_fn = jax.jit(make_solver(build_cp, max_epochs=300))
        result = solve_fn(a)
        batch = jax.vmap(solve_fn)(a_batch)

    The algorithm is ``solve()``'s, with the same arguments and defaults.
    Called directly, a solve reproduces ``solve()`` exactly; under an outer
    ``jax.jit`` XLA fuses the whole solve into one program and may round
    differently (measured: 1e-16 to 1e-14, at most 1e-6 after the adaptive
    step amplified it, same epoch counts). What needs the host is not
    available: no ``verbose`` log, no ``max_seconds``, and the epoch length
    never changes during a solve (no ``iterations_per_epoch_decay``;
    ``iterations_per_epoch_min`` is capped at ``iterations_per_epoch``).
    ``max_epochs=None`` runs until the convergence test passes, so set a budget
    when that may not happen (it also stops, unconverged, once a member's
    residuals are not finite for two epochs). Batched members iterate in lockstep until the
    last one stops (finished members are frozen).
    """
    optimiser, step_size, adaptive_step, k_scaling, k_lo, k_hi = _check_settings(
        optimiser, adaptive_eta, step_size, update_mode, k_scale
    )
    n_epochs = _UNBOUNDED_EPOCHS if not max_epochs else int(max_epochs)

    def solve_fn(params, initial_solution=None):
        cp = build_cp(params)
        steps = []
        if initial_solution is None and (gradient_scaling or variable_scaling):
            initial_solution = cp.initial_solution()
        if variable_scaling:
            cp, *step = _variable_scaled_at(
                cp, initial_solution.primal, gradient_scaling_probes
            )
            initial_solution = step[0](initial_solution)
            steps.append(step)
        if gradient_scaling:
            cp, *step, _ = _gradient_scaled(
                cp, initial_solution.primal, gradient_scaling_probes
            )
            initial_solution = step[0](initial_solution)
            steps.append(step)
        _, from_scaled = _composed(steps)
        build_chunk, carry = _device_solver(
            cp,
            optimiser=optimiser,
            initial_solution=initial_solution,
            initial_opt_state=None,
            iterations_per_epoch=iterations_per_epoch,
            primal_grad_norm_tolerance=primal_grad_norm_tolerance,
            primal_feasibility_tolerance=primal_feasibility_tolerance,
            complementarity_slack_tolerance=complementarity_slack_tolerance,
            weight_function=weight_function,
            verbose=False,
            log_every=1,
            average=average,
            report_best=report_best,
            update_mode=update_mode,
            k_scaling=k_scaling,
            k_lo=k_lo,
            k_hi=k_hi,
            k_theta=k_theta,
            k_init=k_init,
            eta_init=step_size,
            adaptive_step=adaptive_step,
            restarts=restarts,
            epochs_per_restart=epochs_per_restart,
            restart_multiplier=restart_multiplier,
            restart_decay=restart_decay,
            necessary_decay=necessary_decay,
            artificial_restart_fraction=artificial_restart_fraction,
            iterations_per_epoch_decay=1.0,
            iterations_per_epoch_min=min(
                iterations_per_epoch_min, iterations_per_epoch
            ),
            diag_adapt=diag_adapt,
            diag_theta=diag_theta,
            diag_clamp=diag_clamp,
        )
        carry = build_chunk(iterations_per_epoch)(
            carry, jnp.asarray(n_epochs, carry["count"].dtype)
        )
        solution = from_scaled(_reported_point(carry, average))
        return SolveCoreResult(
            solution=solution,
            converged=carry["done"],
            epochs=carry["count"],
        )

    return solve_fn


_export.register(SolveCoreResult, "jaddle.convex.SolveCoreResult")


def save_cp(cp, path, *, platforms=None, vjp_order=1, gradient_scaling_probes=16):
    """
    Write ``cp`` to ``path`` as a self-contained file that ``load_cp`` reads
    back without the code that built it.

    Each callable (objective, constraints, and ``dual_bound`` / ``residuals``
    when set) is traced with ``jax.export`` and stored as StableHLO, with
    reverse-mode derivatives up to ``vjp_order`` (the solver needs 1). Arrays
    the callables close over are stored inside the file as constants. The
    file is an ``.npz`` (written to ``path`` as given) that loads without
    pickle.

    Shapes and dtype are fixed when saving: the number of variables and
    constraints, and the dtype of ``cp.lower_bounds``. The file runs on
    ``platforms`` (default: the current backend), e.g. ``("cpu", "cuda")``
    for both.

    Exported functions have no forward-mode derivatives and no batching, so a
    loaded CP cannot be used under ``vmap``. ``solve``'s
    ``gradient_scaling`` and ``variable_scaling`` need both, so their scales
    are exported here too, from the original callables, with ``gradient_scaling_probes`` fixed at
    save time (the loaded CP ignores ``solve``'s value). To save a family of
    problems ``build_cp(params)``, save a solver for it with ``save_solver``.
    """
    n = int(cp.num_variables)
    dtype = jnp.result_type(float, jnp.asarray(cp.lower_bounds).dtype)
    x = jax.ShapeDtypeStruct((n,), dtype)
    m_eq = jax.eval_shape(cp.constraints_eq, x).shape[0]
    m_ineq = jax.eval_shape(cp.constraints_ineq, x).shape[0]
    d_eq = jax.ShapeDtypeStruct((m_eq,), dtype)
    d_ineq = jax.ShapeDtypeStruct((m_ineq,), dtype)

    def exported(fn, *args, order=vjp_order):
        return _export.serialized(fn, args, platforms, order)

    def variable_scales(x0):
        # The variable scales, and the gradient scales of the scaled problem.
        d = _variable_scales(cp, x0, gradient_scaling_probes)
        sigma, e = _gradient_scales(
            _variable_scaled(cp, d)[0], x0 / d, gradient_scaling_probes
        )
        return d, sigma, e

    arrays = {
        "fn_objective": exported(cp.objective, x),
        "fn_constraints_eq": exported(cp.constraints_eq, x),
        "fn_constraints_ineq": exported(cp.constraints_ineq, x),
        # Only evaluated, never differentiated.
        "fn_gradient_scales": exported(
            lambda x0: _gradient_scales(cp, x0, gradient_scaling_probes), x, order=0
        ),
        "fn_variable_scales": exported(variable_scales, x, order=0),
    }
    if cp.dual_bound is not None:
        arrays["fn_dual_bound"] = exported(cp.dual_bound, d_ineq, d_eq)
    if getattr(cp, "residuals", None) is not None:
        state = SaddleState(primal=x, dual_ineq=d_ineq, dual_eq=d_eq)
        arrays["fn_residuals"] = exported(cp.residuals, state)

    meta = dict(
        num_variables=n,
        num_eq_constraints=m_eq,
        num_ineq_constraints=m_ineq,
        dtype=jnp.dtype(dtype).name,
        gradient_scaling_probes=gradient_scaling_probes,
    )
    arrays["lower_bounds"] = np.asarray(cp.lower_bounds, dtype=dtype)
    arrays["upper_bounds"] = np.asarray(cp.upper_bounds, dtype=dtype)
    _export.write(path, "cp", meta, arrays)


def load_cp(path):
    """
    Read a ``JaddleCP`` written by ``save_cp``. It solves with ``solve`` like
    the original, but its shapes are fixed, it cannot be used under ``vmap``,
    and it runs only on the platforms it was saved for (see ``save_cp``).
    Inputs are cast to the saved dtype, so a float32 file also runs under
    x64; a float64 file needs ``jax_enable_x64``.
    """
    meta, arrays, fns = _export.read(path, "cp")
    dtype = jnp.dtype(meta["dtype"])

    def wrap(name):
        if name not in fns:
            return None
        return lambda *args: _export.call_in_saved_dtypes(fns[name], args)

    cp = JaddleCP(
        num_variables=meta["num_variables"],
        objective=wrap("objective"),
        constraints_eq=wrap("constraints_eq"),
        constraints_ineq=wrap("constraints_ineq"),
        lower_bounds=jnp.asarray(arrays["lower_bounds"], dtype),
        upper_bounds=jnp.asarray(arrays["upper_bounds"], dtype),
        dual_bound=wrap("dual_bound"),
        residuals=wrap("residuals"),
    )
    cp.gradient_scales = wrap("gradient_scales")
    cp.variable_scales = wrap("variable_scales")
    return cp


def save_solver(fn, path, *args, batch=False, platforms=None, vjp_order=0):
    """
    Write a solver for a family of problems to ``path``, for ``load_solver``
    to read back without the code that built it.

    ``fn`` is a pure JAX function, typically from ``make_solver``,
    ``make_optimal_value`` or ``make_solution``. ``args`` are example
    arguments for it, usually one problem's params (arrays or
    ``ShapeDtypeStruct``s): only their structure, shapes and dtypes are used,
    and they are fixed in the file. So are the solver's settings
    (tolerances, ``max_epochs``, ...) and anything ``build_cp`` closes over.
    The loaded function takes the same arguments; optional ones not passed
    here (``make_solver``'s ``initial_solution``) keep their defaults.

    ``batch=True`` saves ``jax.vmap(fn)`` with a symbolic batch size: the
    loaded function takes every argument with an extra leading axis, of any
    length. A loaded function cannot be ``vmap``-ed itself, so save it
    batched if you need batches.

    ``vjp_order=1`` saves reverse-mode derivatives with respect to the
    arguments, for ``make_optimal_value`` / ``make_solution`` (``jax.grad``
    then works on the loaded function). ``make_solver``'s solve loop has no
    derivative, so leave it at 0 there. The file runs on ``platforms``
    (default: the current backend), e.g. ``("cpu", "cuda")`` for both.
    """
    _export.save_function(
        fn, path, args, "cp_solver", batch=batch, platforms=platforms, vjp_order=vjp_order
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
    return _export.load_function(path, "cp_solver")


def make_optimal_value(build_cp, return_solution=False, **settings):
    """
    The optimal value ``z*(params) = min f(x; params)`` of a family of convex
    problems, as a differentiable function of ``params``.

    ``build_cp`` is as in ``make_solver`` (``settings`` are its options).
    Returns ``value_fn(params) -> z*``. Its gradient comes from the envelope
    theorem, with no differentiation through the iterations: with the
    solution ``(x*, λ*, μ*)`` held fixed,

        ∂z*/∂params = ∂/∂params [ f(x*) + λ*ᵀ g(x*) + μ*ᵀ h(x*)
                                  + ν_lᵀ lower − ν_uᵀ upper ],

    differentiated through ``build_cp``, so data, weights, right-hand sides
    and bounds can all depend on ``params``. The bound multipliers come from
    the stationarity residual ``r = ∇ₓL`` at the solution: ``ν_l = max(r, 0)``
    on finite lower bounds and ``ν_u = max(−r, 0)`` on finite upper bounds.

    Exact where the optimal multipliers are unique; elsewhere ``z*`` has a
    kink and this is the subgradient at the solution found. Only as accurate
    as the solve: use tight tolerances. Works under ``jit`` and ``vmap``.

    ``return_solution=True`` makes ``value_fn`` return ``(z*, SolveCoreResult)``
    from the same solve, for ``jax.grad(value_fn, has_aux=True)``: each call
    is a fresh solve, and separate solves differ slightly.
    """
    solve_fn = make_solver(build_cp, **settings)

    def lagrangian(params, solution, nu_lower, nu_upper):
        cp = build_cp(params)
        x = solution.primal
        lower, upper = jnp.asarray(cp.lower_bounds), jnp.asarray(cp.upper_bounds)
        return (
            cp.objective(x)
            + solution.dual_ineq @ cp.constraints_ineq(x)
            + solution.dual_eq @ cp.constraints_eq(x)
            + nu_lower @ jnp.where(jnp.isfinite(lower), lower, 0.0)
            - nu_upper @ jnp.where(jnp.isfinite(upper), upper, 0.0)
        )

    def value_at_forward(params, solution):
        return build_cp(params).objective(solution.primal), (params, solution)

    def value_at_backward(residuals, g):
        params, solution = residuals
        cp = build_cp(params)
        # Bound multipliers from the stationarity residual r = ∇ₓL.
        r = jax.grad(
            lambda x: cp.objective(x)
            + solution.dual_ineq @ cp.constraints_ineq(x)
            + solution.dual_eq @ cp.constraints_eq(x)
        )(solution.primal)
        lower, upper = jnp.asarray(cp.lower_bounds), jnp.asarray(cp.upper_bounds)
        nu_lower = jnp.where(jnp.isfinite(lower), jnp.maximum(r, 0.0), 0.0)
        nu_upper = jnp.where(jnp.isfinite(upper), jnp.maximum(-r, 0.0), 0.0)
        _, vjp = jax.vjp(lambda p: lagrangian(p, solution, nu_lower, nu_upper), params)
        (grad_params,) = vjp(g)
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


def make_solution(build_cp, active_tol=1e-6, gmres_tol=1e-10, **settings):
    """
    The solution ``x*(params)`` of a family of convex problems, differentiable
    by implicit differentiation of the KKT conditions on the active set.

    ``build_cp`` and ``settings`` are as in ``make_solver``. Returns
    ``x_fn(params) -> x*``. At the solution the active set is frozen:
    variables within ``active_tol`` (relative) of a finite bound, and
    inequality rows with ``g(x*) >= -active_tol``. The KKT conditions then form
    a square system ``F(x, μ, λ; params) = 0``: stationarity ``∇ₓL = 0`` on
    the free variables, ``x = bound(params)`` on the bound ones, ``h(x) = 0``,
    ``g(x) = 0`` on the active rows and ``λ = 0`` on the inactive ones. A VJP
    solves ``(∂F/∂z)ᵀ w = (g, 0, 0)`` matrix-free with GMRES (using
    ``jax.vjp``, so all on the device and fine under ``vmap``) and returns
    ``−(∂F/∂params)ᵀ w``.

    This needs a nondegenerate solution: strict complementarity, independent
    active constraints, and a Hessian of the Lagrangian positive definite on
    their null space (e.g. a strictly convex objective). Where GMRES cannot
    solve the system to ``gmres_tol`` (relative residual), the gradient is
    returned as NaN rather than silently wrong: a jitted function cannot raise.
    Solve to tolerances well below ``active_tol``.
    """
    from jax.scipy.sparse.linalg import gmres

    solve_fn = make_solver(build_cp, **settings)

    def kkt(z, params, masks):
        x, mu, lam = z
        free, at_lower, active = masks
        cp = build_cp(params)
        lower, upper = jnp.asarray(cp.lower_bounds), jnp.asarray(cp.upper_bounds)

        def lag(x):
            return (
                cp.objective(x)
                + lam @ cp.constraints_ineq(x)
                + mu @ cp.constraints_eq(x)
            )

        bound = jnp.where(at_lower, lower, upper)
        bound = jnp.where(jnp.isfinite(bound), bound, 0.0)
        return (
            jnp.where(free, jax.grad(lag)(x), x - bound),
            cp.constraints_eq(x),
            jnp.where(active, cp.constraints_ineq(x), lam),
        )

    def forward(params):
        solution = solve_fn(jax.tree.map(jax.lax.stop_gradient, params)).solution
        return solution.primal, (params, solution)

    def backward(residuals, g):
        params, solution = residuals
        cp = build_cp(params)
        x = solution.primal
        lower, upper = jnp.asarray(cp.lower_bounds), jnp.asarray(cp.upper_bounds)
        at_lower = jnp.isfinite(lower) & (
            jnp.abs(x - lower) <= active_tol * (1 + jnp.abs(lower))
        )
        at_upper = (
            jnp.isfinite(upper)
            & (jnp.abs(x - upper) <= active_tol * (1 + jnp.abs(upper)))
            & ~at_lower
        )
        g_ineq = cp.constraints_ineq(x)
        active = g_ineq >= -active_tol * (1 + jnp.abs(g_ineq))
        masks = (~(at_lower | at_upper), at_lower, active)
        z = (x, solution.dual_eq, solution.dual_ineq)

        _, vjp_z = jax.vjp(lambda zz: kkt(zz, params, masks), z)
        rhs = (g, jnp.zeros_like(solution.dual_eq), jnp.zeros_like(solution.dual_ineq))

        def transpose_jacobian(w):
            return vjp_z(w)[0]

        w, _ = gmres(
            transpose_jacobian, rhs, tol=gmres_tol, atol=0.0, restart=50, maxiter=50
        )
        residual = jax.tree.map(lambda a, b: a - b, transpose_jacobian(w), rhs)
        flat_norm = lambda t: jnp.sqrt(sum(_dot(a, a) for a in jax.tree.leaves(t)))
        ok = flat_norm(residual) <= 1e3 * gmres_tol * (1 + flat_norm(rhs))

        _, vjp_params = jax.vjp(lambda p: kkt(z, p, masks), params)
        (grad_params,) = vjp_params(w)
        return (jax.tree.map(lambda t: jnp.where(ok, -t, jnp.nan), grad_params),)

    @jax.custom_vjp
    def solution_map(params):
        return forward(params)[0]

    solution_map.defvjp(forward, backward)
    return solution_map


# %%
class LowRankPSD(NamedTuple):
    """``Q = diag(q) + F Fᵀ`` with ``q >= 0`` and ``F`` of shape ``(n, k)``,
    never formed: a product with it costs ``O(nk)``. A pytree, so it passes
    through ``jit`` and ``vmap`` like the matrices it stands in for. Pass it
    as ``Q`` to ``quadratic_program`` or ``make_qp_solver`` with
    ``factor_Q=True`` (without, it is formed and solved as a matrix)."""

    q: Any
    F: Any

    @property
    def shape(self):
        n = self.q.shape[0]
        return (n, n)

    def __matmul__(self, v):
        return self.q * v + self.F @ (self.F.T @ v)

    def diagonal(self):
        return self.q + (self.F * self.F).sum(axis=1)

    def scaled(self, d):
        """``D Q D = diag(d² q) + (D F)(D F)ᵀ``."""
        return LowRankPSD(d * d * self.q, d[:, None] * self.F)

    def toarray(self):
        return np.diag(self.q) + self.F @ self.F.T


# Eigenvalues below this fraction of the largest are dropped when a matrix Q
# is factored: Q ≈ V_k Λ_k V_kᵀ.
_FACTOR_RANK_TOL = 1e-10


def _factor_Q(Q):
    """``Q`` (scipy, symmetric) as a ``LowRankPSD`` from its eigendecomposition,
    or ``None`` if the factor would not be cheaper to multiply by than ``Q``
    itself (``n + 2nk`` against its stored entries). The eigendecomposition
    is dense, ``O(n³)``, once on the host."""
    n = Q.shape[0]
    if n == 0:
        return None
    lam, V = np.linalg.eigh(Q.toarray())
    top = max(lam[-1], 0.0)
    if lam[0] < -1e-8 * max(top, 1.0):
        raise ValueError("Q must be positive semidefinite")
    keep = lam > _FACTOR_RANK_TOL * top
    k = int(keep.sum())
    stored = Q.nnz if _device_size(Q) is None else n * n
    if n + 2 * n * k >= stored:
        return None
    return LowRankPSD(np.zeros(n), V[:, keep] * np.sqrt(lam[keep]))


def _device_size(A):
    """``None`` if ``_device_matrix`` would store ``A`` sparse, else its size."""
    size = A.shape[0] * A.shape[1]
    if size > 0 and (size <= _DENSE_SIZE or A.nnz >= _DENSE_DENSITY * size):
        return size
    return None


def _equilibrate_kkt(Q, A, ruiz_iterations, pc_iterations):
    """Variable scales ``d`` and constraint scales ``e`` that equilibrate the
    KKT matrix ``[[Q, Aᵀ], [A, 0]]`` symmetrically: Ruiz sweeps (each row's
    largest entry to 1), then Pock-Chambolle sweeps (each row's absolute sum
    to 1). One scale per row of the KKT matrix keeps ``D Q D`` symmetric, so
    the scaling is a change of variables ``x = D x̃``. An empty row keeps
    scale 1.

    A ``LowRankPSD`` Q is never formed; its rows' reductions are bounded
    instead. Ruiz: Q is PSD, so ``|Q_ij| <= √(Q_ii Q_jj)``, and row i of
    ``|SQS|`` peaks below ``s_i√Q_ii · max_j s_j√Q_jj`` (exact on the
    diagonal). Pock-Chambolle: row i of ``|SQS|`` sums below
    ``s_i²|q_i| + s_i (|F| |F|ᵀ s)_i`` (exact for ``F >= 0``)."""
    import scipy.sparse as sp

    n = Q.shape[0]
    low_rank = isinstance(Q, LowRankPSD)
    Q_block = sp.csr_matrix((n, n)) if low_rank else Q
    kkt = abs(sp.bmat([[Q_block, A.T], [A, None]], format="csr"))
    scale = np.ones(kkt.shape[0])
    indptr, indices, data = kkt.indptr, kkt.indices, kkt.data
    nonempty = np.diff(indptr) > 0
    starts = indptr[:-1][nonempty]
    if low_rank:
        root_diag = np.sqrt(np.maximum(Q.diagonal(), 0.0))
        abs_q, abs_F = np.abs(Q.q), np.abs(Q.F)

    def q_rows(s, kind):
        if kind == "max":
            r = s * root_diag
            return r * (r.max() if n else 0.0)
        return s * s * abs_q + s * (abs_F @ (abs_F.T @ s))

    def sweep(kind):
        reduced = np.zeros(kkt.shape[0])
        if starts.size:
            sd = data * scale[indices]
            if kind == "max":
                reduced[nonempty] = np.maximum.reduceat(sd, starts)
            else:
                reduced[nonempty] = np.add.reduceat(sd, starts)
        norms = scale * reduced
        if low_rank:
            rows = q_rows(scale[:n], kind)
            norms[:n] = (
                np.maximum(norms[:n], rows) if kind == "max" else norms[:n] + rows
            )
        return scale / np.sqrt(np.where(norms > 0, norms, 1.0))

    for _ in range(ruiz_iterations):
        scale = sweep("max")
    for _ in range(pc_iterations):
        scale = sweep("sum")
    return scale[:n], scale[n:]


# A product with a BCOO matrix gathers and scatters every entry, where a dense
# one is a single BLAS call: on a GPU the dense product wins from about a
# quarter of the entries being nonzero, by 9x (n = 1000) to 40x (n = 4000) on a
# full matrix. A small matrix is dense whatever its density: its dense product
# is one cheap call, and under vmap a batched one, where a batched BCOO product
# was 9x slower at 105 x 120 with 20% nonzeros (examples/cp/mpc_fleet.py).
_DENSE_DENSITY = 0.25
_DENSE_SIZE = 1 << 16


def _device_matrix(A, dtype):
    """The scipy matrix ``A`` on the device with ``dtype`` data: a dense array
    if it has at most ``_DENSE_SIZE`` entries or at least ``_DENSE_DENSITY``
    of them are nonzero, else a BCOO."""
    from jaddle.jaddle_basic_types import scipy_to_bcoo

    if _device_size(A) is not None:
        return jax.device_put(A.toarray().astype(jnp.dtype(dtype)))
    return scipy_to_bcoo(A, dtype)


def _qp_certificate(Q, c, A_eq, b_eq, A_ineq, b_ineq, lower, upper, solution):
    """Relative KKT residuals and duality gap of a primal-dual pair for
    ``min ½xᵀQx + cᵀx``, in the problem's own units (l2 norms)."""
    x = np.asarray(solution.primal, dtype=np.float64)
    y_eq = np.asarray(solution.dual_eq, dtype=np.float64)
    y_ineq = np.asarray(solution.dual_ineq, dtype=np.float64)
    Qx = Q @ x
    reduced_cost = Qx + c + A_eq.T @ y_eq + A_ineq.T @ y_ineq
    # A reduced cost is paid for by the bound it pushes against, if finite.
    at_lower = (reduced_cost > 0) & np.isfinite(lower)
    at_upper = (reduced_cost < 0) & np.isfinite(upper)
    bound_term = np.sum(
        reduced_cost * np.where(at_lower, lower, np.where(at_upper, upper, 0.0)),
    )
    primal_residual = np.linalg.norm(
        np.concatenate(
            [
                A_eq @ x - b_eq,
                np.maximum(A_ineq @ x - b_ineq, 0.0),
                np.maximum(lower - x, 0.0),
                np.maximum(x - upper, 0.0),
            ]
        )
    )
    dual_residual = np.linalg.norm(
        np.concatenate(
            [np.where(at_lower | at_upper, 0.0, reduced_cost), np.minimum(y_ineq, 0.0)]
        )
    )
    objective = 0.5 * x @ Qx + c @ x
    # Lagrangian lower bound, with the quadratic linearised at x.
    dual_objective = -0.5 * x @ Qx - b_eq @ y_eq - b_ineq @ y_ineq + bound_term
    gap = objective - dual_objective
    b_norm = np.linalg.norm(np.concatenate([b_eq, b_ineq]))
    c_norm = max(np.linalg.norm(c), np.linalg.norm(Qx))
    return {
        "objective": float(objective),
        "dual_objective": float(dual_objective),
        "duality_gap": float(gap),
        "relative_gap": float(abs(gap) / (1 + abs(objective) + abs(dual_objective))),
        "primal_feasibility_residual": float(primal_residual),
        "dual_feasibility_residual": float(dual_residual),
        "relative_primal_feasibility_residual": float(primal_residual / (1 + b_norm)),
        "relative_dual_feasibility_residual": float(dual_residual / (1 + c_norm)),
    }


def _matvec(M, v):
    """``M @ v`` at full precision for a dense ``M``. Under ``vmap`` a product
    with a shared matrix becomes a matrix-matrix product, which the float32
    profile would run in TF32 (about 3 significant digits)."""
    if isinstance(M, LowRankPSD):
        # O(nk). Under vmap F stays shared, so each product is one GEMM.
        Ftv = jnp.matmul(M.F.T, v, precision="highest")
        return M.q * v + jnp.matmul(M.F, Ftv, precision="highest")
    if isinstance(M, jax.Array):
        return jnp.matmul(M, v, precision="highest")
    return spmv(M, v)


def _scipy_to_gpu_csr(M_scipy, M_dev, dtype, force_batched=False):
    """Build host-sorted device CSR ``(data, indices, indptr)`` for a sparse
    GPU matrix when large enough (or batched for ``vmap`` SpMM), else ``None``."""
    import scipy.sparse as sp
    from jax.experimental.sparse import BCOO

    if not isinstance(M_dev, BCOO):
        return None
    if not (
        M_dev.nse > 0
        and M_dev.shape[0] > 0
        and M_dev.shape[1] > 0
        and M_dev.indices_sorted
        and M_dev.data.dtype.itemsize >= 4
        and any(d.platform == "gpu" for d in M_dev.data.devices())
    ):
        return None
    threshold = 750_000 if M_dev.data.dtype.itemsize == 8 else 500_000
    if not force_batched and M_dev.nse < threshold:
        return None
    M_csr = sp.csr_matrix(M_scipy).sorted_indices()
    M_csr.sum_duplicates()
    return (
        jax.device_put(M_csr.data.astype(np.dtype(dtype))),
        jax.device_put(M_csr.indices.astype(np.int32)),
        jax.device_put(M_csr.indptr.astype(np.int32)),
    )


def _csr_linear_matvec(A_csr, A_T_csr, shape, x):
    """CSR SpMV with explicit transpose CSR VJP; lowers ``vmap`` to cuSPARSE
    ``csr_matmat`` in both forward and backward passes."""
    from jaddle.jaddle_linear import _csr_spmv

    m, n = shape

    @jax.custom_vjp
    def _mv(v):
        return _csr_spmv(A_csr[0], A_csr[1], A_csr[2], v, m, n)

    def _mv_fwd(v):
        return _mv(v), None

    def _mv_bwd(_, ct):
        return (_csr_spmv(A_T_csr[0], A_T_csr[1], A_T_csr[2], ct, n, m),)

    _mv.defvjp(_mv_fwd, _mv_bwd)
    return _mv(x)


def _norm(v):
    """‖v‖₂ computed in at least float32 (see ``_wide``)."""
    return jnp.sqrt(_dot(v, v))


def _scaled_qp_cp(matrices, c_s, b_eq_s, b_ineq_s, c_norm, b_norm):
    """The ``JaddleCP`` of a KKT-scaled QP, with the QP certificate (in the
    problem's own units) as its ``residuals``. ``matrices`` is
    ``(Q_s, Q_csr, A_s, A_csr, A_T_csr, m_eq, lower_s, upper_s, d, e_eq,
    e_ineq)``: the scaled data and the variable and row scales. ``c_norm``
    and ``b_norm`` are the l2 norms of the unscaled ``c`` and ``b``."""
    Q_s, Q_csr, A_s, A_csr, A_T_csr, m_eq, lower_s, upper_s, d, e_eq, e_ineq = matrices
    b_s = jnp.concatenate([b_eq_s, b_ineq_s])
    m_total = A_s.shape[0]
    n = c_s.shape[0]

    def _Q_mv(x):
        if Q_csr is not None:
            from jaddle.jaddle_linear import _csr_spmv

            return _csr_spmv(Q_csr[0], Q_csr[1], Q_csr[2], x, n, n)
        return _matvec(Q_s, x)

    def _A_mv(x):
        if m_total == 0:
            return jnp.zeros(0, x.dtype)
        if A_csr is not None:
            return _csr_linear_matvec(A_csr, A_T_csr, (m_total, n), x)
        return _matvec(A_s, x)

    def _AT_mv(y, x_like):
        if m_total == 0:
            return jnp.zeros_like(x_like)
        if A_T_csr is not None:
            from jaddle.jaddle_linear import _csr_spmv

            return _csr_spmv(A_T_csr[0], A_T_csr[1], A_T_csr[2], y, n, m_total)
        if isinstance(A_s, jax.Array):
            return jnp.matmul(A_s.T, y, precision="highest")
        import jax.experimental.sparse as _jsp

        dt = jnp.result_type(A_s.data, y)
        if jnp.dtype(dt).itemsize < 4:
            return _jsp.bcoo_dot_general(
                A_s,
                y,
                dimension_numbers=(([0], [0]), ([], [])),
                preferred_element_type=jnp.float32,
            ).astype(dt)
        return _jsp.bcoo_dot_general(
            A_s, y, dimension_numbers=(([0], [0]), ([], []))
        )

    def objective(x):
        # Q is symmetric, so the gradient is Qx + c: one product with Q,
        # where differentiating xᵀQx would take a second with Qᵀ.
        Qx = jax.lax.stop_gradient(_Q_mv(x))
        return x @ Qx - 0.5 * jax.lax.stop_gradient(x) @ Qx + c_s @ x

    def constraints_stacked(x):
        return _A_mv(x) - b_s

    def residuals_with_obj(state):
        x = state.primal
        y = _dual_stack(state)
        Qx = _Q_mv(x)
        reduced_cost = Qx + c_s + _AT_mv(y, x)
        at_lower = (reduced_cost > 0) & jnp.isfinite(lower_s)
        at_upper = (reduced_cost < 0) & jnp.isfinite(upper_s)
        bound_term = jnp.sum(
            reduced_cost
            * jnp.where(at_lower, lower_s, jnp.where(at_upper, upper_s, 0.0))
        )
        dual_residual = _norm(jnp.where(at_lower | at_upper, 0.0, reduced_cost) / d)
        res = _A_mv(x) - b_s
        primal_residual = _norm(
            jnp.concatenate(
                [
                    res[:m_eq] / e_eq,
                    jnp.maximum(res[m_eq:], 0.0) / e_ineq,
                ]
            )
        )
        primal_objective = 0.5 * x @ Qx + c_s @ x
        dual_objective = (
            -0.5 * x @ Qx
            - b_eq_s @ state.dual_eq
            - b_ineq_s @ state.dual_ineq
            + bound_term
        )
        return (
            primal_objective,
            dual_residual / (1 + jnp.maximum(c_norm, _norm(Qx / d))),
            primal_residual / (1 + b_norm),
            jnp.abs(primal_objective - dual_objective)
            / (1 + jnp.abs(primal_objective) + jnp.abs(dual_objective)),
        )

    cp = JaddleCP(
        num_variables=n,
        objective=objective,
        constraints_eq=lambda x: constraints_stacked(x)[:m_eq],
        constraints_ineq=lambda x: constraints_stacked(x)[m_eq:],
        lower_bounds=lower_s,
        upper_bounds=upper_s,
        residuals=lambda state: residuals_with_obj(state)[1:],
    )
    cp._residuals_with_obj = residuals_with_obj
    cp._constraints_stacked = constraints_stacked
    cp._grad_primal = lambda x, y: _Q_mv(x) + c_s + _AT_mv(y, x)
    return cp


def _check_low_rank(Q, n):
    q = np.asarray(Q.q, dtype=np.float64)
    F = np.asarray(Q.F, dtype=np.float64)
    if q.shape != (n,) or F.ndim != 2 or F.shape[0] != n:
        raise ValueError(
            f"LowRankPSD needs q of shape ({n},) and F of shape ({n}, k), "
            f"got {q.shape} and {F.shape}"
        )
    if (q < 0).any():
        raise ValueError("LowRankPSD needs q >= 0 for Q to be PSD")
    return LowRankPSD(q, F)


def _scale_qp(
    Q,
    n,
    A_eq,
    A_ineq,
    lower_bounds,
    upper_bounds,
    ruiz_iterations,
    pc_iterations,
    factor_Q=False,
    force_batched_csr=False,
):
    """Check a QP's matrices and KKT-scale them. Returns the matrices as
    scipy CSR (``None`` blocks as empty ones; Q as a ``LowRankPSD`` if given
    as one with ``factor_Q``), the bounds as float arrays, the variable
    scales ``d`` and row scales ``e`` (eq rows first), and the scaled device
    data ``_scaled_qp_cp`` takes as ``matrices``.

    With ``factor_Q`` the device Q is a ``LowRankPSD``: ``Q`` itself if it is
    one, else ``Q``'s eigendecomposition truncated to its numerical rank, if
    that is cheaper to multiply by (else Q stays a matrix)."""
    import scipy.sparse as sp

    factor = None
    if isinstance(Q, LowRankPSD):
        Q = _check_low_rank(Q, n)
        if factor_Q:
            factor = Q
        else:
            Q = Q.toarray()
    if factor is None:
        Q = sp.csr_matrix(Q, dtype=np.float64)
        if Q.shape != (n, n):
            raise ValueError(f"Q has shape {Q.shape}, expected {(n, n)}")
        if abs(Q - Q.T).max() > 1e-12 * max(abs(Q).max(), 1.0):
            raise ValueError("Q must be symmetric")
        if factor_Q:
            factor = _factor_Q(Q)

    def block(A):
        if A is None:
            return sp.csr_matrix((0, n))
        return sp.csr_matrix(A, dtype=np.float64)

    A_eq, A_ineq = block(A_eq), block(A_ineq)
    m_eq = A_eq.shape[0]
    A_all = sp.vstack([A_eq, A_ineq], format="csr")
    lower = (
        np.full(n, -np.inf) if lower_bounds is None else np.asarray(lower_bounds, float)
    )
    upper = (
        np.full(n, np.inf) if upper_bounds is None else np.asarray(upper_bounds, float)
    )

    d, e = _equilibrate_kkt(
        Q if factor is None else factor,
        A_all,
        ruiz_iterations,
        pc_iterations,
    )
    D = sp.diags(d)
    # Under the float16 profile only the matrices are stored in half
    # precision; the vectors, and so the iterates, are at least float32.
    matrix_dtype = jo.jaddle_dtype()
    dtype = _wide(matrix_dtype)
    np_dtype = np.dtype(dtype)
    np_mat_dtype = np.dtype(matrix_dtype)
    if factor is None:
        Q_scipy = D @ Q @ D
        Q_dev = _device_matrix(Q_scipy, matrix_dtype)
        Q_csr = _scipy_to_gpu_csr(Q_scipy, Q_dev, matrix_dtype, force_batched_csr)
    else:
        Q_dev = LowRankPSD(
            *(jax.device_put(np.asarray(a, dtype=np_mat_dtype)) for a in factor.scaled(d))
        )
        Q_csr = None

    A_scipy = sp.diags(e) @ A_all @ D
    A_dev = _device_matrix(A_scipy, matrix_dtype)
    A_csr = _scipy_to_gpu_csr(A_scipy, A_dev, matrix_dtype, force_batched_csr)
    A_T_csr = (
        _scipy_to_gpu_csr(A_scipy.T, A_dev, matrix_dtype, force_batched=True)
        if A_csr is not None
        else None
    )
    matrices = (
        Q_dev,
        Q_csr,
        A_dev,
        A_csr,
        A_T_csr,
        m_eq,
        jax.device_put(np.asarray(lower / d, dtype=np_dtype)),
        jax.device_put(np.asarray(upper / d, dtype=np_dtype)),
        jax.device_put(np.asarray(d, dtype=np_dtype)),
        jax.device_put(np.asarray(e[:m_eq], dtype=np_dtype)),
        jax.device_put(np.asarray(e[m_eq:], dtype=np_dtype)),
    )
    return Q, A_eq, A_ineq, lower, upper, d, e, matrices


@jo._with_local_settings
def quadratic_program(
    Q,
    c,
    A_eq=None,
    b_eq=None,
    A_ineq=None,
    b_ineq=None,
    lower_bounds=None,
    upper_bounds=None,
    primal_feasibility_tolerance=1e-3,
    dual_feasibility_tolerance=1e-3,
    dual_gap_tolerance=1e-3,
    ruiz_iterations=10,
    pc_iterations=1,
    factor_Q=False,
    initial_solution=None,
    device=None,
    precision=None,
    **solve_options,
):
    """
    Solve the convex quadratic program

        minimise    ½ xᵀQx + cᵀx
        subject to  A_eq   x  = b_eq
                    A_ineq x <= b_ineq
                    lower_bounds <= x <= upper_bounds

    with ``solve()``, after scaling it from its matrices.

    ``Q`` is symmetric positive semidefinite; it and the constraint matrices
    are NumPy arrays or SciPy sparse matrices. Each is held on the device as a
    dense array if at least a quarter of its entries are nonzero and as a
    sparse one otherwise, whichever form it was passed in. A constraint block
    or a bound left as ``None`` is absent. Other keyword arguments go to
    ``solve()``.

    ``solve()`` sees a problem only through its functions, so it cannot scale
    one; here the entries are known. The KKT matrix ``[[Q, Aᵀ], [A, 0]]`` is
    equilibrated symmetrically with ``ruiz_iterations`` Ruiz sweeps and
    ``pc_iterations`` Pock-Chambolle sweeps (0 and 0 solve the problem as
    given), the scaled problem is solved, and the solution is mapped back.

    Termination is the linear solver's, tested in the problem's own units
    whatever the scaling, with l2 norms: primal feasibility relative to
    ``1 + ‖b‖``, dual feasibility (reduced costs ``Qx + c + Aᵀy`` that no
    finite bound absorbs) relative to ``1 + max(‖c‖, ‖Qx‖)``, and the duality
    gap relative to ``1 + |primal| + |dual|``, where the dual objective is the
    Lagrangian bound with the quadratic linearised at ``x``.

    Under the float16 profile the scaled matrices are stored in half precision
    (the vectors and iterates in float32), so the solver meets its tolerances
    on matrices rounded to about 3 significant digits. ``"converged"`` then
    also requires the ``"certificate"``, computed from the matrices as given,
    to meet them.

    Returns ``solve()``'s dict, with these keys replaced or added:

    * ``"solution"``: a ``SaddleState`` in the problem's own units. The
      Lagrangian is
      ``½xᵀQx + cᵀx + y_eqᵀ(A_eq x − b_eq) + y_ineqᵀ(A_ineq x − b_ineq)``
      with ``y_ineq >= 0``.
    * ``"objective"``: the objective there.
    * ``"certificate"``: the three residuals above, recomputed from the
      unscaled matrices (the keys of
      ``jaddle_linear.evaluate_lp_certificate``).

    ``initial_solution`` is a ``SaddleState`` in the problem's own units;
    ``initial_opt_state`` is passed to ``solve()`` unchanged. The KKT scaling
    already equilibrates the rows, so ``gradient_scaling`` defaults to
    ``False`` here.

    ``device`` and ``precision`` are as in ``solve()``, and also cover the
    scaled matrices built here (stored in half precision under
    ``"float16"``).

    ``factor_Q=True`` multiplies by Q as ``diag(q) + F Fᵀ``, at ``O(nk)`` a
    product. ``Q`` may then be a ``LowRankPSD(q, F)``, which is never formed;
    a matrix Q is eigendecomposed once on the host (dense, ``O(n³)``) and
    truncated to its numerical rank k, and kept as a matrix if ``n + 2nk``
    is not below its stored entries. Without it a ``LowRankPSD`` is formed
    and solved as a matrix.
    """
    c = np.asarray(c, dtype=np.float64)
    Q, A_eq, A_ineq, lower, upper, d, e, matrices = _scale_qp(
        Q,
        c.shape[0],
        A_eq,
        A_ineq,
        lower_bounds,
        upper_bounds,
        ruiz_iterations,
        pc_iterations,
        factor_Q,
    )
    m_eq = A_eq.shape[0]
    b_eq = np.asarray(b_eq, dtype=np.float64) if m_eq else np.zeros(0)
    b_ineq = np.asarray(b_ineq, dtype=np.float64) if A_ineq.shape[0] else np.zeros(0)
    dtype = _wide(jo.jaddle_dtype())  # iterates at least float32
    np_dtype = np.dtype(dtype)
    cp = _scaled_qp_cp(
        matrices,
        jax.device_put(np.asarray(d * c, dtype=np_dtype)),
        jax.device_put(np.asarray(e[:m_eq] * b_eq, dtype=np_dtype)),
        jax.device_put(np.asarray(e[m_eq:] * b_ineq, dtype=np_dtype)),
        float(np.linalg.norm(c)),
        float(np.linalg.norm(np.concatenate([b_eq, b_ineq]))),
    )
    if initial_solution is not None:
        initial_solution = SaddleState(
            primal=jax.device_put(
                np.asarray(np.asarray(initial_solution.primal) / d, dtype=np_dtype)
            ),
            dual_ineq=jax.device_put(
                np.asarray(
                    np.asarray(initial_solution.dual_ineq) / e[m_eq:], dtype=np_dtype
                )
            ),
            dual_eq=jax.device_put(
                np.asarray(
                    np.asarray(initial_solution.dual_eq) / e[:m_eq], dtype=np_dtype
                )
            ),
        )
    # The KKT scaling has already equilibrated the rows.
    solve_options.setdefault("gradient_scaling", False)
    result = solve(
        cp,
        initial_solution=initial_solution,
        primal_grad_norm_tolerance=dual_feasibility_tolerance,
        primal_feasibility_tolerance=primal_feasibility_tolerance,
        complementarity_slack_tolerance=dual_gap_tolerance,
        **solve_options,
    )
    scaled = result["solution"]
    solution = SaddleState(
        primal=jnp.asarray(d * np.asarray(scaled.primal, dtype=np.float64)),
        dual_ineq=jnp.asarray(
            e[m_eq:] * np.asarray(scaled.dual_ineq, dtype=np.float64)
        ),
        dual_eq=jnp.asarray(e[:m_eq] * np.asarray(scaled.dual_eq, dtype=np.float64)),
    )
    certificate = _qp_certificate(
        Q, c, A_eq, b_eq, A_ineq, b_ineq, lower, upper, solution
    )
    result.update(
        solution=solution, objective=certificate["objective"], certificate=certificate
    )
    if jnp.dtype(jo.jaddle_dtype()).itemsize < 4:
        # Under the float16 profile the solver met its tolerances on matrices
        # rounded to ~3 digits; judge the answer on the QP as given.
        result["converged"] = bool(
            result["converged"]
            and certificate["relative_primal_feasibility_residual"]
            <= primal_feasibility_tolerance
            and certificate["relative_dual_feasibility_residual"]
            <= dual_feasibility_tolerance
            and certificate["relative_gap"] <= dual_gap_tolerance
        )
    return result


def make_qp_solver(
    Q,
    A_eq=None,
    A_ineq=None,
    lower_bounds=None,
    upper_bounds=None,
    primal_feasibility_tolerance=1e-3,
    dual_feasibility_tolerance=1e-3,
    dual_gap_tolerance=1e-3,
    ruiz_iterations=10,
    pc_iterations=1,
    factor_Q=False,
    **settings,
):
    """
    Build a pure-JAX solve function for a family of quadratic programs that
    share their matrices and bounds and differ only in ``c`` and ``b``:

        minimise    ½ xᵀQx + cᵀx
        subject to  A_eq   x  = b_eq
                    A_ineq x <= b_ineq
                    lower_bounds <= x <= upper_bounds

    This is ``quadratic_program`` split in two. The matrices are checked and
    KKT-scaled once, here, on the host; the scaling depends only on them, so
    it serves every ``c`` and ``b``. The returned

        solve_fn(c, b_eq=None, b_ineq=None, initial_solution=None)
            -> SolveCoreResult

    is ``make_solver``'s, so it can be ``jax.jit``-ed and ``jax.vmap``-ed over
    a batch of vectors, as in model predictive control where the measured
    state enters only the right-hand side::

        solve_fn = jax.jit(jax.vmap(make_qp_solver(Q, A_ineq=G, max_epochs=50)))
        batch = solve_fn(c_batch, b_ineq=h_batch)

    ``b_eq`` (``b_ineq``) is required when ``A_eq`` (``A_ineq``) is given.
    ``initial_solution`` and the returned ``solution`` are ``SaddleState``-s
    in the problem's own units, with the multiplier signs of
    ``quadratic_program``. The termination test is ``quadratic_program``'s
    (relative, in the problem's own units). Other keyword arguments go to
    ``make_solver``; ``gradient_scaling`` defaults to ``False``, since the
    KKT scaling already equilibrates the rows. ``factor_Q`` is as in
    ``quadratic_program``.
    """
    n = Q.shape[0]
    _, A_eq, A_ineq, _, _, d, e, matrices = _scale_qp(
        Q,
        n,
        A_eq,
        A_ineq,
        lower_bounds,
        upper_bounds,
        ruiz_iterations,
        pc_iterations,
        factor_Q,
        force_batched_csr=True,
    )
    m_eq, m_ineq = A_eq.shape[0], A_ineq.shape[0]
    dtype = _wide(jo.jaddle_dtype())  # iterates at least float32
    d = jnp.asarray(d, dtype=dtype)
    e_eq, e_ineq = jnp.asarray(e[:m_eq], dtype=dtype), jnp.asarray(e[m_eq:], dtype=dtype)

    def build_cp(params):
        return _scaled_qp_cp(matrices, *params)

    settings.setdefault("gradient_scaling", False)
    scaled_solve = make_solver(
        build_cp,
        primal_grad_norm_tolerance=dual_feasibility_tolerance,
        primal_feasibility_tolerance=primal_feasibility_tolerance,
        complementarity_slack_tolerance=dual_gap_tolerance,
        **settings,
    )

    def rhs(b, m, name):
        if m == 0:
            return jnp.zeros(0, dtype)
        if b is None:
            raise ValueError(f"{name} is required when its matrix is given")
        b = jnp.asarray(b, dtype=dtype)
        if b.shape != (m,):
            raise ValueError(f"{name} has shape {b.shape}, expected {(m,)}")
        return b

    def solve_fn(c, b_eq=None, b_ineq=None, initial_solution=None):
        c = jnp.asarray(c, dtype=dtype)
        if c.shape != (n,):
            raise ValueError(f"c has shape {c.shape}, expected {(n,)}")
        b_eq = rhs(b_eq, m_eq, "b_eq")
        b_ineq = rhs(b_ineq, m_ineq, "b_ineq")
        params = (
            d * c,
            e_eq * b_eq,
            e_ineq * b_ineq,
            jnp.linalg.norm(c),
            jnp.linalg.norm(jnp.concatenate([b_eq, b_ineq])),
        )
        if initial_solution is not None:
            initial_solution = SaddleState(
                primal=jnp.asarray(initial_solution.primal, dtype) / d,
                dual_ineq=jnp.asarray(initial_solution.dual_ineq, dtype) / e_ineq,
                dual_eq=jnp.asarray(initial_solution.dual_eq, dtype) / e_eq,
            )
        result = scaled_solve(params, initial_solution)
        scaled = result.solution
        return result._replace(
            solution=SaddleState(
                primal=d * scaled.primal,
                dual_ineq=e_ineq * scaled.dual_ineq,
                dual_eq=e_eq * scaled.dual_eq,
            )
        )

    return solve_fn
