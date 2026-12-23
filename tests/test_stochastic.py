"""Tests for the stochastic solver, jaddle.jaddle_stochastic."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaddle.jaddle_convex as jc
import jaddle.jaddle_stochastic as js

TOLS = dict(
    primal_grad_norm_tolerance=1e-6,
    primal_feasibility_tolerance=1e-6,
    complementarity_slack_tolerance=1e-6,
)
LOOSE = dict(
    primal_grad_norm_tolerance=1e-3,
    primal_feasibility_tolerance=1e-3,
    complementarity_slack_tolerance=1e-3,
)


def solve(scp, **kwargs):
    kwargs.setdefault("max_epochs", 300)
    kwargs.setdefault("batch_size", 64)
    return js.solve(scp, **kwargs)


def fair_logistic(n=4000, c=0.02, seed=0):
    """Ridge logistic regression with a finite-sum covariance (demographic
    parity) constraint, as in examples/cp/fair_logistic_regression.py. The
    group shifts two features, so the constraint binds at this ``c``."""
    rng = np.random.default_rng(seed)
    group = rng.random(n) < 0.3
    skills = rng.standard_normal((n, 3))
    proxies = group[:, None] + 0.7 * rng.standard_normal((n, 2))
    merit = skills @ np.array([1.0, 0.7, 0.5]) + 0.5 * rng.standard_normal(n)
    data = dict(
        X=np.hstack([skills, proxies]),
        y=np.where(merit - group > 0, 1.0, -1.0),
        s=group - group.mean(),
    )
    m = data["X"].shape[1] + 1

    def score(p, ex):
        return ex["X"] @ p[:-1] + p[-1]

    def covariance(p, ex):
        return jnp.stack([ex["s"] * score(p, ex), -ex["s"] * score(p, ex)])

    return js.JaddleCPStochastic(
        num_variables=m,
        lower_bounds=jnp.full(m, -jnp.inf),
        upper_bounds=jnp.full(m, jnp.inf),
        objective=lambda p, ex: jax.nn.softplus(-ex["y"] * score(p, ex)),
        objective_data=data,
        objective_det=lambda p: 1e-3 * jnp.sum(p[:-1] ** 2),
        constraints_ineq=covariance,
        constraints_ineq_data=data,
        constraints_ineq_det=lambda p: jnp.array([-c, -c]),
    )


def simplex_least_squares(n=2000, m=10, seed=0):
    """Least squares over the probability simplex: a sampled objective with
    deterministic constraints (an equality row and the bounds)."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, m))
    b = A @ rng.dirichlet(np.ones(m)) + 0.1 * rng.standard_normal(n)
    return js.JaddleCPStochastic(
        num_variables=m,
        lower_bounds=jnp.zeros(m),
        upper_bounds=jnp.full(m, jnp.inf),
        objective=lambda x, ex: 0.5 * (ex["a"] @ x - ex["b"]) ** 2,
        objective_data=dict(a=A, b=b),
        constraints_eq_det=lambda x: jnp.array([jnp.sum(x) - 1.0]),
    )


def test_full_cp_matches_handwritten():
    rng = np.random.default_rng(1)
    n, m = 53, 4
    A, b, w = rng.standard_normal((n, m)), rng.standard_normal(n), rng.random(n)
    scp = js.JaddleCPStochastic(
        num_variables=m,
        lower_bounds=-jnp.ones(m),
        upper_bounds=jnp.ones(m),
        objective=lambda x, ex: jnp.log1p(jnp.exp(ex["a"] @ x - ex["b"])),
        objective_data=dict(a=A, b=b),
        objective_det=lambda x: jnp.sum(x**2),
        constraints_eq_det=lambda x: jnp.array([x[0] - x[1]]),
        constraints_ineq=lambda x, wi: jnp.stack([wi * x[2], wi * x[3] ** 2]),
        constraints_ineq_data=w,
    )
    assert scp.num_examples == {"objective": n, "constraints_ineq": n}
    assert (scp.num_eq_constraints(), scp.num_ineq_constraints()) == (1, 2)

    def objective(x):
        return jnp.mean(jnp.log1p(jnp.exp(A @ x - b))) + jnp.sum(x**2)

    def ineq(x):
        return jnp.stack([jnp.mean(w) * x[2], jnp.mean(w) * x[3] ** 2])

    x = jnp.asarray(rng.standard_normal(m))
    for chunk in [None, 7, 53, 100]:
        full = scp.full_cp(eval_chunk_size=chunk)
        np.testing.assert_allclose(full.objective(x), objective(x), rtol=1e-12)
        np.testing.assert_allclose(full.constraints_ineq(x), ineq(x), rtol=1e-12)
        np.testing.assert_allclose(full.constraints_eq(x), [x[0] - x[1]])
        np.testing.assert_allclose(
            jax.grad(full.objective)(x), jax.grad(objective)(x), rtol=1e-12
        )
        # Forward mode too: gradient scaling takes Jacobian-vector products.
        np.testing.assert_allclose(
            jax.jacfwd(full.constraints_ineq)(x), jax.jacfwd(ineq)(x), rtol=1e-12
        )


def test_oracle_is_unbiased():
    scp = fair_logistic(n=300)
    full = scp.full_cp()
    oracle = scp.oracle(batch_size=16)
    x = jnp.linspace(-0.5, 0.5, scp.num_variables)
    duals = (jnp.array([0.3, 0.7]), jnp.zeros(0))

    def primal_gradient(lagrangian_map):
        one = jnp.ones(())
        _, vjp = jax.vjp(lagrangian_map, x)
        return vjp((one,) + duals)[0]

    @jax.jit
    def sampled(key):
        sample = oracle.draw(key)
        values = oracle.lagrangian_map(x, sample)
        return values, primal_gradient(lambda z: oracle.lagrangian_map(z, sample))

    keys = jax.random.split(jax.random.PRNGKey(0), 20000)
    values, gradients = jax.vmap(sampled)(keys)
    exact = (full.objective(x), full.constraints_ineq(x), full.constraints_eq(x))
    exact_gradient = primal_gradient(
        lambda z: (full.objective(z), full.constraints_ineq(z), full.constraints_eq(z))
    )
    for estimate, target in zip(values, exact):
        np.testing.assert_allclose(jnp.mean(estimate, axis=0), target, atol=5e-3)
    np.testing.assert_allclose(jnp.mean(gradients, axis=0), exact_gradient, atol=5e-3)


@pytest.mark.parametrize("variance_reduction", ["svrg", None])
@pytest.mark.parametrize("update_mode", ["extragradient", "pdhg", "alternating"])
def test_exact_oracle_reproduces_convex_solve(
    monkeypatch, update_mode, variance_reduction
):
    """With an 'oracle' that returns the exact map, the stochastic iterations
    are the deterministic ones (the SVRG correction is zero up to rounding).
    The adaptive step amplifies the rounding: the start point moved by 1e-15
    changes ``jc.solve``'s own epoch count here (5 to 26 with ``pdhg``). So the
    iterates are compared over a few short epochs, and then the solutions."""
    scp = fair_logistic(n=500)
    full = scp.full_cp()

    def exact_map(x, sample):
        return full.objective(x), full.constraints_ineq(x), full.constraints_eq(x)

    exact = jc.GradientOracle(
        draw=lambda key: jnp.zeros(()),
        lagrangian_map=exact_map,
        constraints=lambda x, sample: exact_map(x, sample)[1:],
    )
    monkeypatch.setattr(scp, "oracle", lambda batch_size: exact)

    def both(**settings):
        settings.update(update_mode=update_mode, **TOLS)
        return jc.solve(full, **settings), solve(
            scp, variance_reduction=variance_reduction, step_decay=None, **settings
        )

    expected, result = both(iterations_per_epoch=10, max_epochs=3)
    assert result["epochs"] == expected["epochs"] == 3
    for a, b in zip(result["solution"], expected["solution"]):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)

    expected, result = both(iterations_per_epoch=50, max_epochs=200)
    assert result["stop_reason"] == expected["stop_reason"] == "certificate"
    for a, b in zip(result["solution"], expected["solution"]):
        np.testing.assert_allclose(a, b, atol=1e-4)


def test_sampled_constraint_matches_convex_solve():
    scp = fair_logistic()
    expected = jc.solve(scp.full_cp(), **TOLS)
    result = solve(scp, **TOLS)
    assert result["converged"]
    assert result["stop_reason"] == "certificate"
    # The covariance constraint binds, with a nonzero dual.
    assert float(jnp.max(expected["solution"].dual_ineq)) > 1e-2
    np.testing.assert_allclose(
        result["solution"].primal, expected["solution"].primal, atol=1e-4
    )
    np.testing.assert_allclose(
        result["solution"].dual_ineq, expected["solution"].dual_ineq, atol=1e-3
    )


@pytest.mark.parametrize("update_mode", ["extragradient", "pdhg", "alternating"])
def test_sampled_objective_every_update_mode(update_mode):
    scp = simplex_least_squares()
    expected = jc.solve(scp.full_cp(), **TOLS)
    result = solve(scp, update_mode=update_mode, **TOLS)
    assert result["stop_reason"] == "certificate"
    np.testing.assert_allclose(
        result["solution"].primal, expected["solution"].primal, atol=1e-5
    )


def test_plain_sgda_with_step_decay():
    scp = simplex_least_squares()
    expected = jc.solve(scp.full_cp(), **TOLS)
    result = solve(scp, variance_reduction=None, **LOOSE)
    assert result["stop_reason"] == "certificate"
    np.testing.assert_allclose(
        result["solution"].primal, expected["solution"].primal, atol=1e-2
    )


def sampled_correlation(n=8000, d=30, seed=0):
    """Logistic regression with a bound on the score's correlation with a
    noisy copy of the first feature: every term is sampled, and the features
    span a decade of scales."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d)) * np.logspace(0, -1, d)
    w = rng.standard_normal(d)
    y = np.where(X @ w + rng.standard_normal(n) > 0, 1.0, -1.0)
    z = np.sign(X[:, 0] + rng.standard_normal(n))

    def terms(p, ex):
        s = ex["x"] @ p
        return {
            "objective": jnp.logaddexp(0.0, -ex["y"] * s),
            "constraints_ineq": jnp.array([ex["z"] * s - 0.05, -ex["z"] * s - 0.05]),
        }

    return js.JaddleCPStochastic(
        num_variables=d,
        lower_bounds=jnp.full(d, -10.0),
        upper_bounds=jnp.full(d, 10.0),
        terms=terms,
        terms_data=dict(x=X, y=y, z=z),
        objective_det=lambda p: 1e-3 * p @ p,
    )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_plain_minibatches_with_sampled_constraints(seed):
    """step_decay shrinks the look-ahead step too: at full length it left a
    bias that held this problem's residuals above 2e-2."""
    scp = sampled_correlation()
    result = solve(
        scp,
        variance_reduction=None,
        seed=seed,
        batch_size=80,
        iterations_per_epoch=100,
        max_epochs=100,
        **TOLS,
    )
    residuals = jc._kkt_residuals(scp.full_cp(), result["solution"])[1:]
    assert max(float(r) for r in residuals) < 1e-2


@pytest.mark.parametrize("variance_reduction", ["svrg", "vreg", None])
def test_no_two_steps_share_a_minibatch_key(monkeypatch, variance_reduction):
    scp = fair_logistic(n=500)
    oracle = scp.oracle(64)
    keys = []

    def draw(key):
        jax.debug.callback(lambda k: keys.append(tuple(np.asarray(k).tolist())), key)
        return oracle.draw(key)

    monkeypatch.setattr(scp, "oracle", lambda batch_size: oracle._replace(draw=draw))
    result = solve(
        scp,
        variance_reduction=variance_reduction,
        iterations_per_epoch=100,
        max_epochs=6,
        **TOLS,
    )
    jax.effects_barrier()
    assert len(keys) == 100 * result["epochs"]
    assert len(set(keys)) == len(keys)


@pytest.mark.parametrize("gradient_scaling", [True, False])
@pytest.mark.parametrize("variance_reduction", ["svrg", "vreg"])
def test_variable_scaling(variance_reduction, gradient_scaling):
    """simplex_least_squares, with its variables in mismatched units."""
    rng = np.random.default_rng(0)
    n, m = 2000, 10
    units = 10.0 ** np.random.default_rng(1).uniform(-2, 2, m)
    A = rng.standard_normal((n, m))
    b = A @ rng.dirichlet(np.ones(m)) + 0.1 * rng.standard_normal(n)
    scp = js.JaddleCPStochastic(
        num_variables=m,
        lower_bounds=jnp.zeros(m),
        upper_bounds=jnp.full(m, jnp.inf),
        objective=lambda x, ex: 0.5 * (ex["a"] @ x - ex["b"]) ** 2,
        objective_data=dict(a=A * units, b=b),
        constraints_eq_det=lambda x: jnp.array([units @ x - 1.0]),
    )
    expected = jc.solve(simplex_least_squares().full_cp(), **TOLS)["solution"]
    settings = dict(
        variance_reduction=variance_reduction,
        gradient_scaling=gradient_scaling,
        max_epochs=150,
        **{key: 1e-4 for key in TOLS},
    )
    assert not solve(scp, **settings)["converged"]
    result = solve(scp, variable_scaling=True, **settings)
    assert result["stop_reason"] == "certificate"
    np.testing.assert_allclose(
        units * result["solution"].primal, expected.primal, atol=1e-2
    )


def test_eval_chunk_size_and_precision():
    scp = simplex_least_squares(n=500)
    result = solve(scp, eval_chunk_size=128, precision="float32", **LOOSE)
    assert result["stop_reason"] == "certificate"
    assert result["solution"].primal.dtype == jnp.float32


def test_shared_data_is_converted_once():
    # The objective and the constraints are given the same dict: one device
    # copy of each array, also after a precision cast.
    scp = fair_logistic(n=500)
    obj, con = scp._data()["objective"], scp._data()["constraints_ineq"]
    assert obj["X"] is con["X"] and obj["s"] is con["s"]
    cast = scp._with_data(lambda a: a.astype(jnp.float32))._data()
    assert cast["objective"]["X"] is cast["constraints_ineq"]["X"]


def _captured_constant_warnings(fn):
    """The 'constants were captured' warnings JAX gives while ``fn`` runs,
    with the threshold lowered below the test data's size."""
    import warnings

    old = jax.config.jax_captured_constants_warn_bytes
    jax.config.update("jax_captured_constants_warn_bytes", 50_000)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fn()
    finally:
        jax.config.update("jax_captured_constants_warn_bytes", old)
    # JAX < 0.12.1 reports "constants were captured"; later versions (with
    # simplified jaxpr constants) report each one as "Closed-over constant".
    markers = ("constants were captured", "Closed-over constant")
    return [w for w in caught if any(m in str(w.message) for m in markers)]


def test_data_is_passed_to_the_compiled_programs():
    # A dataset closed over by the problem's functions would be embedded in
    # every compiled program as a constant (copied, and for a large dataset
    # beyond device memory or the compilation cache's 2 GiB limit). The
    # solvers pass it as an argument instead. X is 4000 x 5 (160 kB).
    scp = fair_logistic()
    X = jnp.asarray(scp._terms["objective"][1]["X"])
    m = X.shape[1] + 1

    # Control: a hand-written JaddleCP closing over X does warn.
    closed = jc.JaddleCP(
        num_variables=m,
        objective=lambda p: jnp.mean(jax.nn.softplus(X @ p[:-1] + p[-1])),
        constraints_eq=lambda p: jnp.zeros(0),
        constraints_ineq=lambda p: jnp.zeros(0),
        lower_bounds=jnp.full(m, -jnp.inf),
        upper_bounds=jnp.full(m, jnp.inf),
    )
    assert _captured_constant_warnings(lambda: jc.solve(closed, max_epochs=2))

    assert not _captured_constant_warnings(
        lambda: solve(scp, max_epochs=2, verbose=True)
    )
    assert not _captured_constant_warnings(
        lambda: jc.solve(scp.full_cp(), max_epochs=2)
    )


def test_seed_reproducibility():
    scp = simplex_least_squares(n=500)
    settings = dict(max_epochs=3, iterations_per_epoch=20)
    first = solve(scp, seed=1, **settings, **TOLS)
    again = solve(scp, seed=1, **settings, **TOLS)
    other = solve(scp, seed=2, **settings, **TOLS)
    np.testing.assert_array_equal(first["solution"].primal, again["solution"].primal)
    assert not np.array_equal(first["solution"].primal, other["solution"].primal)


@pytest.mark.parametrize(
    "options",
    [
        dict(batch_size=0),
        dict(batch_size=1.5),
        dict(batch_size="large"),
        dict(variance_reduction="saga"),
        dict(variance_reduction="vreg", update_mode="pdhg"),
        dict(sampling="stratified"),
        dict(gradient_scaling_samples=0),
        dict(step_decay=0.0),
        dict(step_decay="fast"),
        dict(iterations_per_epoch=0),
        dict(eval_chunk_size=0),
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        solve(simplex_least_squares(n=50), **options)


def test_invalid_problems():
    m = 3
    box = dict(num_variables=m, lower_bounds=jnp.zeros(m), upper_bounds=jnp.ones(m))
    with pytest.raises(ValueError, match="together"):
        js.JaddleCPStochastic(**box, objective=lambda x, ex: x @ ex)
    with pytest.raises(ValueError, match="together"):
        js.JaddleCPStochastic(**box, terms=lambda x, ex: {"objective": x @ ex})
    with pytest.raises(ValueError, match="unknown keys"):
        js.JaddleCPStochastic(
            **box,
            terms=lambda x, ex: {"loss": x @ ex},
            terms_data=np.ones((4, m)),
        )
    with pytest.raises(ValueError, match="both terms"):
        js.JaddleCPStochastic(
            **box,
            objective=lambda x, ex: x @ ex,
            objective_data=np.ones((4, m)),
            terms=lambda x, ex: {"objective": x @ ex},
            terms_data=np.ones((4, m)),
        )
    with pytest.raises(ValueError, match="no term has data"):
        js.JaddleCPStochastic(**box, objective_det=lambda x: x @ x)
    with pytest.raises(ValueError, match="leading"):
        js.JaddleCPStochastic(
            **box,
            objective=lambda x, ex: x @ ex["a"],
            objective_data=dict(a=np.ones((4, m)), b=np.ones(5)),
        )
    with pytest.raises(TypeError):
        js.solve(jc.JaddleCP(m, jnp.sum, jnp.sum, jnp.sum, box["lower_bounds"], box["upper_bounds"]))


def fair_logistic_joint(n=4000, c=0.02, seed=0, as_tuple=False, dtype=None):
    """``fair_logistic`` expressed with the single-pass ``terms`` API."""
    rng = np.random.default_rng(seed)
    group = rng.random(n) < 0.3
    skills = rng.standard_normal((n, 3))
    proxies = group[:, None] + 0.7 * rng.standard_normal((n, 2))
    merit = skills @ np.array([1.0, 0.7, 0.5]) + 0.5 * rng.standard_normal(n)
    data = dict(
        X=np.hstack([skills, proxies]),
        y=np.where(merit - group > 0, 1.0, -1.0),
        s=group - group.mean(),
    )
    m = data["X"].shape[1] + 1

    def terms(p, ex):
        sc = ex["X"] @ p[:-1] + p[-1]
        obj = jax.nn.softplus(-ex["y"] * sc)
        ineq = jnp.stack([ex["s"] * sc, -ex["s"] * sc])
        if as_tuple:
            return obj, None, ineq
        return {"objective": obj, "constraints_ineq": ineq}

    return js.JaddleCPStochastic(
        num_variables=m,
        lower_bounds=jnp.full(m, -jnp.inf),
        upper_bounds=jnp.full(m, jnp.inf),
        terms=terms,
        terms_data=data,
        objective_det=lambda p: 1e-3 * jnp.sum(p[:-1] ** 2),
        constraints_ineq_det=lambda p: jnp.array([-c, -c]),
        dtype=dtype,
    )


@pytest.mark.parametrize("as_tuple", [False, True])
def test_joint_terms_matches_separate_and_solves(as_tuple):
    sep = fair_logistic(n=53)
    joint = fair_logistic_joint(n=53, as_tuple=as_tuple)
    assert joint.num_examples == sep.num_examples
    assert (joint.num_eq_constraints(), joint.num_ineq_constraints()) == (0, 2)

    x = jnp.linspace(-0.3, 0.3, sep.num_variables)
    for chunk in [None, 7, 53]:
        f_sep = sep.full_cp(eval_chunk_size=chunk)
        f_jnt = joint.full_cp(eval_chunk_size=chunk)
        np.testing.assert_allclose(f_jnt.objective(x), f_sep.objective(x), rtol=1e-12)
        np.testing.assert_allclose(
            f_jnt.constraints_ineq(x), f_sep.constraints_ineq(x), rtol=1e-12
        )
        np.testing.assert_allclose(
            jax.grad(f_jnt.objective)(x), jax.grad(f_sep.objective)(x), rtol=1e-12
        )
        np.testing.assert_allclose(
            jax.jacfwd(f_jnt.constraints_ineq)(x),
            jax.jacfwd(f_sep.constraints_ineq)(x),
            rtol=1e-12,
        )
        lmap_jnt = f_jnt._lagrangian_map(x)
        np.testing.assert_allclose(lmap_jnt[0], f_sep.objective(x), rtol=1e-12)
        np.testing.assert_allclose(lmap_jnt[1], f_sep.constraints_ineq(x), rtol=1e-12)

    joint_big = fair_logistic_joint(n=4000, as_tuple=as_tuple)
    expected = jc.solve(joint_big.full_cp(), **TOLS)
    result = solve(joint_big, **TOLS)
    assert result["stop_reason"] == "certificate"
    np.testing.assert_allclose(
        result["solution"].primal, expected["solution"].primal, atol=1e-4
    )
    assert not _captured_constant_warnings(
        lambda: solve(joint_big, max_epochs=2)
    )


def test_deduplicated_consts_and_shared_oracle_index():
    scp = fair_logistic(n=200)
    # objective_data and constraints_ineq_data share the 3 arrays (X, y, s):
    # _consts passes them once (3 buffers), and oracle.draw draws 1 index array.
    assert len(scp._consts().values) == 3
    sample = scp.oracle(batch_size=16).draw(jax.random.PRNGKey(0))
    assert len(sample) == 1


def test_block_sampling_is_unbiased_and_solves():
    # n=300 is not divisible by batch_size=16, exercising cyclic wrap-around.
    scp = fair_logistic(n=300)
    full = scp.full_cp()
    oracle = scp.oracle(batch_size=16, sampling="blocks")
    x = jnp.linspace(-0.5, 0.5, scp.num_variables)
    duals = (jnp.array([0.3, 0.7]), jnp.zeros(0))

    def primal_gradient(lagrangian_map):
        one = jnp.ones(())
        _, vjp = jax.vjp(lagrangian_map, x)
        return vjp((one,) + duals)[0]

    @jax.jit
    def sampled(key):
        sample = oracle.draw(key)
        values = oracle.lagrangian_map(x, sample)
        return values, primal_gradient(lambda z: oracle.lagrangian_map(z, sample))

    keys = jax.random.split(jax.random.PRNGKey(0), 20000)
    values, gradients = jax.vmap(sampled)(keys)
    exact = (full.objective(x), full.constraints_ineq(x), full.constraints_eq(x))
    exact_gradient = primal_gradient(
        lambda z: (full.objective(z), full.constraints_ineq(z), full.constraints_eq(z))
    )
    for estimate, target in zip(values, exact):
        np.testing.assert_allclose(jnp.mean(estimate, axis=0), target, atol=5e-3)
    np.testing.assert_allclose(jnp.mean(gradients, axis=0), exact_gradient, atol=5e-3)

    # Full-batch block sampling (batch_size >= n) returns exact values.
    full_block_oracle = scp.oracle(batch_size=500, sampling="blocks")
    s_full = full_block_oracle.draw(jax.random.PRNGKey(0))
    for est, target in zip(full_block_oracle.lagrangian_map(x, s_full), exact):
        np.testing.assert_allclose(est, target, rtol=1e-12)

    scp_big = fair_logistic(n=2000)
    expected = jc.solve(scp_big.full_cp(), **TOLS)
    result = solve(scp_big, sampling="blocks", **TOLS)
    assert result["stop_reason"] == "certificate"
    np.testing.assert_allclose(
        result["solution"].primal, expected["solution"].primal, atol=1e-4
    )


def test_vreg_converges():
    scp = simplex_least_squares(n=2000)
    expected = jc.solve(scp.full_cp(), **TOLS)
    result = solve(
        scp, variance_reduction="vreg", iterations_per_epoch=50, **LOOSE
    )
    assert result["stop_reason"] == "certificate"
    np.testing.assert_allclose(
        result["solution"].primal, expected["solution"].primal, atol=1e-2
    )

    # Also with sampled constraints and joint terms.
    scp_fair = fair_logistic_joint(n=2000)
    expected_fair = jc.solve(scp_fair.full_cp(), **TOLS)
    # At LOOSE the stopping point is 0.002 to 0.04 from the solution, depending
    # on the seed.
    res_fair = solve(
        scp_fair,
        variance_reduction="vreg",
        iterations_per_epoch=50,
        **{key: 1e-4 for key in LOOSE},
    )
    assert res_fair["stop_reason"] == "certificate"
    np.testing.assert_allclose(
        res_fair["solution"].primal, expected_fair["solution"].primal, atol=1e-2
    )


def test_auto_batch_size_subsampled_scaling_and_chunk_no_captured_consts():
    scp = fair_logistic_joint(n=4000, dtype=jnp.float32)
    assert scp._joint[1]["X"].dtype == jnp.float32
    # initial_solution uses eval_shape (no full-data execution).
    z0 = scp.initial_solution()
    assert z0.primal.shape == (scp.num_variables,)
    assert z0.dual_ineq.shape == (2,)
    assert z0.dual_eq.shape == (0,)

    # batch_size="auto" + subsampled gradient scaling + chunked eval emit zero
    # captured-constant warnings and converge.
    scp64 = fair_logistic(n=4000)
    assert not _captured_constant_warnings(
        lambda: js.solve(
            scp64,
            max_epochs=2,
            eval_chunk_size=256,
            gradient_scaling_samples=512,
        )
    )
    res = js.solve(
        scp64,
        max_epochs=200,
        gradient_scaling_samples=512,
        **LOOSE,
    )
    assert res["stop_reason"] == "certificate"
