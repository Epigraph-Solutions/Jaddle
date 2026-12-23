"""Stochastic saddle-point solver for convex problems whose objective and
constraints are means over data (finite sums).

``JaddleCPStochastic`` describes the problem term by term (or via a joint
``terms`` function that evaluates objective and constraints in a single pass);
``solve`` runs the algorithms of ``jaddle_convex.solve`` on minibatch estimates
of the Lagrangian's gradient, while the convergence test, the restart merits
and the reported residuals are computed on the full problem.
"""

import contextlib
import copy
import math
import time

import jax
import jax.numpy as jnp
import numpy as np
from optax.projections import projection_box

import jaddle.jaddle_convex as jc
import jaddle.jaddle_optimisers as jo
from jaddle.jaddle_basic_types import JaddleCP, SaddleState, _wide

_TERMS = ("objective", "constraints_eq", "constraints_ineq")
_VARIANCE_REDUCTIONS = ("svrg", "vreg", None)
_SAMPLINGS = ("iid", "blocks")


def _num_examples(data, name):
    """The common leading-axis length of the leaves of ``data``."""
    leaves = jax.tree.leaves(data)
    if not leaves:
        raise ValueError(f"{name}_data has no arrays")
    sizes = {np.shape(leaf)[0] if np.ndim(leaf) else None for leaf in leaves}
    if None in sizes or len(sizes) != 1:
        raise ValueError(
            f"every array in {name}_data needs the same leading (example) axis, "
            f"got leading sizes {sorted(s for s in sizes if s is not None)}"
        )
    (n,) = sizes
    if n == 0:
        raise ValueError(f"{name}_data has no examples")
    return n


def _map_shared(fn, trees):
    """``fn`` applied to every leaf of each tree in ``trees``, once per
    distinct leaf: an array shared by several terms' data (the same object)
    stays shared, rather than being copied once per term."""
    done = {}

    def once(leaf):
        if id(leaf) not in done:
            done[id(leaf)] = (leaf, fn(leaf))  # keep leaf alive: ids stay unique
        return done[id(leaf)][1]

    return [None if t is None else jax.tree.map(once, t) for t in trees]


def _gather(data, idx):
    return jax.tree.map(lambda a: a[idx], data)


def _slice_chunk(data, start, size):
    return jax.tree.map(
        lambda a: jax.lax.dynamic_slice_in_dim(a, start, size, axis=0), data
    )


def _per_example(fn, x, data):
    """``fn(x, example)`` for every example of ``data``, stacked."""
    return jax.vmap(lambda example: fn(x, example))(data)


def _parse_joint_output(out):
    """Normalise the return value of ``terms(x, example)`` to a dict with keys
    in ``_TERMS`` (either a dict or a 3-tuple ``(obj, eq, ineq)``)."""
    if isinstance(out, dict):
        unknown = set(out) - set(_TERMS)
        if unknown:
            raise ValueError(
                f"terms() returned unknown keys {sorted(unknown)}; "
                f"expected a subset of {_TERMS}"
            )
        parsed = {k: v for k, v in out.items() if v is not None}
    elif isinstance(out, tuple) and len(out) == 3:
        parsed = {k: v for k, v in zip(_TERMS, out) if v is not None}
    else:
        raise ValueError(
            "terms(x, example) must return a dict with keys in "
            f"{_TERMS} or a 3-tuple (objective, constraints_eq, constraints_ineq)"
        )
    if not parsed:
        raise ValueError("terms(x, example) returned no non-None entries")
    return parsed


def _make_to_device(dtype):
    def to_device(leaf):
        if isinstance(leaf, jax.Array):
            if dtype is not None and jnp.issubdtype(leaf.dtype, jnp.floating):
                return leaf.astype(dtype)
            return leaf
        arr = np.asarray(leaf)
        if dtype is not None and np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(np.dtype(dtype))
        return jax.device_put(arr)

    return to_device


class JaddleCPStochastic:
    """A convex problem whose objective and constraints are means over data:

        minimise    f₀(x) + mean_i f(x, a_i)
        subject to  h₀(x) + mean_j h(x, b_j)  = 0
                    g₀(x) + mean_k g(x, c_k) <= 0
                    lower_bounds <= x <= upper_bounds

    Each of ``objective``, ``constraints_eq`` and ``constraints_ineq`` is a
    per-example function ``fn(x, example)`` (a scalar for the objective, a
    vector of the block's rows for the constraints) with its data, a pytree
    of arrays whose leading axis indexes the examples (``example`` is one
    slice of it). The ``*_det`` functions of ``x`` alone are the
    deterministic parts (``f₀, h₀, g₀``, e.g. a ridge penalty). Every part is
    optional; a constraint block with neither part is empty. Each term has
    its own data, of any length.

    When multiple terms share the same per-example features (e.g. a linear
    score ``X @ w + b`` used in both the objective and constraints), pass a
    single ``terms(x, example)`` function with ``terms_data`` returning a dict
    with any subset of ``{"objective", "constraints_eq", "constraints_ineq"}``
    (or a 3-tuple ``(objective, constraints_eq, constraints_ineq)`` with
    ``None`` for omitted entries). Evaluating them together shares both the
    forward computation and the reverse-mode VJP across terms.

    ``dual_bound`` and ``residuals`` are as on ``JaddleCP`` and describe the
    full problem. Optional ``dtype`` casts floating-point data leaves on the
    host before transferring to device.
    """

    def __init__(
        self,
        num_variables,
        lower_bounds,
        upper_bounds,
        objective=None,
        objective_data=None,
        objective_det=None,
        constraints_eq=None,
        constraints_eq_data=None,
        constraints_eq_det=None,
        constraints_ineq=None,
        constraints_ineq_data=None,
        constraints_ineq_det=None,
        terms=None,
        terms_data=None,
        dual_bound=None,
        residuals=None,
        dtype=None,
    ):
        self.num_variables = num_variables
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds
        self.dual_bound = dual_bound
        self.residuals = residuals
        given = dict(
            objective=(objective, objective_data, objective_det),
            constraints_eq=(constraints_eq, constraints_eq_data, constraints_eq_det),
            constraints_ineq=(
                constraints_ineq,
                constraints_ineq_data,
                constraints_ineq_det,
            ),
        )
        for name, (fn, data, det) in given.items():
            if (fn is None) != (data is None):
                raise ValueError(
                    f"{name} and {name}_data must be given together "
                    f"(use {name}_det for a part without data)"
                )
        if (terms is None) != (terms_data is None):
            raise ValueError("terms and terms_data must be given together")

        # One device copy of an array several terms share (device_put avoids
        # per-shape XLA staging compilation overhead).
        all_data = [d for _, d, _ in given.values()] + [terms_data]
        converted = _map_shared(_make_to_device(dtype), all_data)
        term_data_list, joint_data = converted[:-1], converted[-1]

        # name -> (per-example fn or None, data or None, det fn or None)
        self._terms = {}
        self._num_examples = {}
        for (name, (fn, _, det)), data in zip(given.items(), term_data_list):
            if data is not None:
                self._num_examples[name] = _num_examples(data, name)
            self._terms[name] = (fn, data, det)

        self._joint = None
        if terms is not None:
            n_joint = _num_examples(joint_data, "terms")
            ex_struct = jax.tree.map(
                lambda a: jax.ShapeDtypeStruct(a.shape[1:], a.dtype), joint_data
            )
            joint_struct = _parse_joint_output(
                jax.eval_shape(terms, self._x_struct(), ex_struct)
            )
            joint_keys = tuple(k for k in _TERMS if k in joint_struct)
            for k in joint_keys:
                if self._terms[k][0] is not None:
                    raise ValueError(
                        f"{k} cannot be given in both terms and {k}/{k}_data"
                    )
                self._num_examples[k] = n_joint
            self._joint = (terms, joint_data, joint_keys)

        if not self._num_examples:
            raise ValueError(
                "no term has data: use jaddle_convex.JaddleCP for a deterministic "
                "problem"
            )

    @property
    def num_examples(self):
        """Examples per term with data, e.g. ``{"objective": 10000}``."""
        return dict(self._num_examples)

    def _with_data(self, fn):
        """A copy with ``fn`` applied to every data leaf (once per leaf the
        terms share)."""
        out = copy.copy(self)
        trees = [data for _, data, _ in self._terms.values()]
        if self._joint is not None:
            trees.append(self._joint[1])
        mapped = _map_shared(fn, trees)
        n_terms = len(self._terms)
        out._terms = {
            name: (f, data, det)
            for (name, (f, _, det)), data in zip(self._terms.items(), mapped[:n_terms])
        }
        if self._joint is not None:
            out._joint = (self._joint[0], mapped[n_terms], self._joint[2])
        return out

    def _subsample(self, max_samples):
        """A copy whose data trees are deterministically subsampled to at most
        ``max_samples`` evenly-spaced examples per dataset (returns ``self``
        when every dataset is already within ``max_samples``)."""
        if max(self._num_examples.values()) <= max_samples:
            return self
        idx_cache = {}

        def take(leaf):
            n = leaf.shape[0]
            if n <= max_samples:
                return leaf
            if n not in idx_cache:
                idx_cache[n] = jax.device_put(
                    np.linspace(0, n - 1, max_samples, dtype=np.int64)
                )
            return leaf[idx_cache[n]]

        out = self._with_data(take)
        out._num_examples = {
            k: min(n, max_samples) for k, n in self._num_examples.items()
        }
        return out

    def _data(self):
        """Each term's data, by term name (terms with data only)."""
        d = {
            name: data
            for name, (_, data, _) in self._terms.items()
            if data is not None
        }
        if self._joint is not None:
            d["terms"] = self._joint[1]
        return d

    @contextlib.contextmanager
    def _bound(self, values):
        """Within it, this problem's functions (``full_cp``'s and
        ``oracle``'s, which read the data when called) read ``values``, a
        ``_data()``-shaped dict, in place of the data. The solvers bind their
        compiled programs' arguments, so the data is passed to them rather
        than embedded as constants."""
        terms = self._terms
        joint = self._joint
        self._terms = {
            name: (fn, values[name] if data is not None else None, det)
            for name, (fn, data, det) in terms.items()
        }
        if joint is not None:
            self._joint = (joint[0], values["terms"], joint[2])
        try:
            yield
        finally:
            self._terms = terms
            self._joint = joint

    def _consts(self):
        """Deduplicated array leaves passed as a single set of arguments to
        compiled programs, so shared arrays become one XLA buffer parameter."""
        data = self._data()
        unique = []
        seen = {}
        specs = {}
        for key, tree in data.items():
            leaves, treedef = jax.tree.flatten(tree)
            idxs = []
            for leaf in leaves:
                lid = id(leaf)
                if lid not in seen:
                    seen[lid] = len(unique)
                    unique.append(leaf)
                idxs.append(seen[lid])
            specs[key] = (treedef, tuple(idxs))

        @contextlib.contextmanager
        def bind_unique(unique_vals):
            rebuilt = {
                key: jax.tree.unflatten(treedef, [unique_vals[i] for i in idxs])
                for key, (treedef, idxs) in specs.items()
            }
            with self._bound(rebuilt):
                yield

        return jc._Consts(bind=bind_unique, values=tuple(unique))

    # --- evaluation ---------------------------------------------------------

    def _empty(self, name, dtype):
        return jnp.zeros((), dtype) if name == "objective" else jnp.zeros(0, dtype)

    def _combine(self, name, x, data_part, det):
        parts = []
        if det is not None:
            parts.append(det(x))
        if data_part is not None:
            parts.append(data_part)
        if not parts:
            return self._empty(name, x.dtype)
        return parts[0] if len(parts) == 1 else parts[0] + parts[1]

    def _value(self, name, x, mean_of):
        """Term ``name`` at ``x``: its deterministic part plus ``mean_of``
        (a function of the per-example fn and its data) of the rest."""
        fn, data, det = self._terms[name]
        data_part = None
        if fn is not None:
            data_part = mean_of(fn, data)
        elif self._joint is not None and name in self._joint[2]:
            jfn, jdata, _ = self._joint
            data_part = mean_of(
                lambda p, ex: _parse_joint_output(jfn(p, ex))[name], jdata
            )
        return self._combine(name, x, data_part, det)

    def _full_mean(self, chunk):
        """``mean_of`` for the exact mean over all the data, in chunks of
        ``chunk`` examples (``None``: all at once). Uses ``lax.scan`` over
        contiguous ``dynamic_slice_in_dim`` windows with ``jax.checkpoint`` so
        there are zero O(N) HLO constants, O(chunk) activation memory under
        reverse-mode AD, and full forward-mode / ``vmap`` compatibility."""

        def mean_of(fn, data, x):
            n = _num_examples(data, "")
            if chunk is None or chunk >= n:
                vals = _per_example(fn, x, data)
                return jax.tree.map(lambda v: jnp.mean(v, axis=0), vals)

            n_full = n // chunk
            rem = n % chunk
            idx_dtype = jnp.int64 if n >= 2**31 else jnp.int32
            ex_struct = jax.tree.map(
                lambda a: jax.ShapeDtypeStruct(a.shape[1:], a.dtype), data
            )
            acc0 = jax.tree.map(
                lambda s: jnp.zeros(s.shape, s.dtype),
                jax.eval_shape(fn, x, ex_struct),
            )

            @jax.checkpoint
            def chunk_sum(start):
                batch = _slice_chunk(data, start, chunk)
                vals = _per_example(fn, x, batch)
                return jax.tree.map(lambda v: jnp.sum(v, axis=0), vals)

            def scan_body(carry, _):
                acc, start = carry
                s = chunk_sum(start)
                acc = jax.tree.map(jnp.add, acc, s)
                return (acc, start + chunk), None

            (total, _), _ = jax.lax.scan(
                scan_body,
                (acc0, jnp.asarray(0, dtype=idx_dtype)),
                None,
                length=n_full,
            )
            if rem > 0:

                @jax.checkpoint
                def rem_sum():
                    batch = _slice_chunk(data, n_full * chunk, rem)
                    vals = _per_example(fn, x, batch)
                    return jax.tree.map(lambda v: jnp.sum(v, axis=0), vals)

                total = jax.tree.map(jnp.add, total, rem_sum())
            return jax.tree.map(lambda v: v / n, total)

        return mean_of

    def full_cp(self, eval_chunk_size=None):
        """The full problem as a ``JaddleCP``: every mean is taken over all
        the data, ``eval_chunk_size`` examples at a time (``None``: all at
        once, which is fastest but holds every example's intermediates in
        memory). Its functions are differentiable in both modes and batch
        under ``vmap``."""
        if eval_chunk_size is not None and (
            isinstance(eval_chunk_size, bool)
            or not isinstance(eval_chunk_size, (int, np.integer))
            or eval_chunk_size <= 0
        ):
            raise ValueError(
                f"eval_chunk_size must be a positive int or None, got {eval_chunk_size!r}"
            )
        mean = self._full_mean(eval_chunk_size)

        def term(name):
            return lambda x: self._value(
                name, x, lambda fn, data: mean(fn, data, x)
            )

        cp = JaddleCP(
            num_variables=self.num_variables,
            objective=term("objective"),
            constraints_eq=term("constraints_eq"),
            constraints_ineq=term("constraints_ineq"),
            lower_bounds=self.lower_bounds,
            upper_bounds=self.upper_bounds,
            dual_bound=self.dual_bound,
            residuals=self.residuals,
        )
        if self._joint is not None:

            def fused_lagrangian_map(x):
                jfn, jdata, _ = self._joint
                joint_vals = mean(
                    lambda p, ex: _parse_joint_output(jfn(p, ex)), jdata, x
                )
                out = {}
                for name in _TERMS:
                    fn, data, det = self._terms[name]
                    if name in joint_vals:
                        data_part = joint_vals[name]
                    elif fn is not None:
                        data_part = mean(fn, data, x)
                    else:
                        data_part = None
                    out[name] = self._combine(name, x, data_part, det)
                return out["objective"], out["constraints_ineq"], out["constraints_eq"]

            cp._lagrangian_map = fused_lagrangian_map
        if eval_chunk_size is None and self.residuals is None and self.dual_bound is None:
            cp._batch_metrics = True
        # For jaddle_convex.solve: pass the data to its compiled programs.
        cp._consts = self._consts()
        return cp

    def oracle(self, batch_size, sampling="iid"):
        """A ``jaddle_convex.GradientOracle`` of minibatch estimates.

        Terms sharing underlying data arrays share one drawn sample per step.
        ``sampling="iid"`` (default) draws ``min(batch_size, N)`` examples
        uniformly with replacement; ``sampling="blocks"`` draws a uniformly
        random cyclic contiguous window of length ``min(batch_size, N)``
        (zero-copy contiguous slice for 99%+ of steps, exact unbiased mean for
        any ``N`` and ``batch_size``; assumes the dataset is not sorted)."""
        if sampling not in _SAMPLINGS:
            raise ValueError(
                f"sampling must be one of {_SAMPLINGS}, got {sampling!r}"
            )
        batch_size = int(batch_size)

        # Active data sources: separate terms plus optional joint "terms".
        sources = []
        for name in _TERMS:
            _, data, _ = self._terms[name]
            if data is not None:
                sources.append((name, data, self._num_examples[name]))
        if self._joint is not None:
            jdata = self._joint[1]
            sources.append(("terms", jdata, _num_examples(jdata, "terms")))

        # Group sources that share at least one array leaf (and have equal N)
        # so they share a single minibatch draw per iteration.
        groups = []  # list of (group_key, n, size, leaf_ids_set)
        source_group = {}
        for src_name, data, n in sources:
            leaf_ids = {id(leaf) for leaf in jax.tree.leaves(data)}
            matched = None
            for g_idx, (g_key, g_n, _, g_leaves) in enumerate(groups):
                if g_n == n and (leaf_ids & g_leaves):
                    matched = g_key
                    groups[g_idx] = (g_key, g_n, min(batch_size, g_n), g_leaves | leaf_ids)
                    break
            if matched is None:
                matched = src_name
                groups.append((matched, n, min(batch_size, n), leaf_ids))
            source_group[src_name] = matched

        group_meta = {g_key: (g_n, g_size) for g_key, g_n, g_size, _ in groups}
        group_keys = [g_key for g_key, _, _, _ in groups]

        def draw(key):
            keys = jax.random.split(key, len(group_keys))
            sample = {}
            for g_key, k in zip(group_keys, keys):
                n, size = group_meta[g_key]
                if sampling == "iid":
                    sample[g_key] = jax.random.randint(k, (size,), 0, n)
                else:
                    idx_dtype = jnp.int64 if n >= 2**31 else jnp.int32
                    if size >= n:
                        sample[g_key] = jnp.asarray(0, dtype=idx_dtype)
                    else:
                        sample[g_key] = jax.random.randint(
                            k, (), 0, n, dtype=idx_dtype
                        )
            return sample

        def take(data, src_name, sample):
            g_key = source_group[src_name]
            n, size = group_meta[g_key]
            s = sample[g_key]
            if sampling == "iid":
                return _gather(data, s)
            if size >= n:
                return data

            def contiguous(start):
                return _slice_chunk(data, start, size)

            def wrapped(start):
                idx = (start + jnp.arange(size, dtype=start.dtype)) % n
                return _gather(data, idx)

            return jax.lax.cond(s <= n - size, contiguous, wrapped, s)

        def eval_data_parts(x, sample, include_obj=True):
            joint_vals = {}
            if self._joint is not None:
                jfn, jdata, jkeys = self._joint
                if include_obj or any(k != "objective" for k in jkeys):
                    batch = take(jdata, "terms", sample)
                    vals = _per_example(
                        lambda p, ex: _parse_joint_output(jfn(p, ex)), x, batch
                    )
                    joint_vals = jax.tree.map(lambda v: jnp.mean(v, axis=0), vals)
            parts = {}
            target_names = _TERMS if include_obj else ("constraints_eq", "constraints_ineq")
            for name in target_names:
                fn, data, _ = self._terms[name]
                if name in joint_vals:
                    parts[name] = joint_vals[name]
                elif fn is not None:
                    batch = take(data, name, sample)
                    parts[name] = jnp.mean(_per_example(fn, x, batch), axis=0)
                else:
                    parts[name] = None
            return parts

        def constraints(x, sample):
            parts = eval_data_parts(x, sample, include_obj=False)
            ineq = self._combine(
                "constraints_ineq", x, parts["constraints_ineq"], self._terms["constraints_ineq"][2]
            )
            eq = self._combine(
                "constraints_eq", x, parts["constraints_eq"], self._terms["constraints_eq"][2]
            )
            return ineq, eq

        def lagrangian_map(x, sample):
            parts = eval_data_parts(x, sample, include_obj=True)
            obj = self._combine("objective", x, parts["objective"], self._terms["objective"][2])
            ineq = self._combine(
                "constraints_ineq", x, parts["constraints_ineq"], self._terms["constraints_ineq"][2]
            )
            eq = self._combine(
                "constraints_eq", x, parts["constraints_eq"], self._terms["constraints_eq"][2]
            )
            return obj, ineq, eq

        has_det = any(det is not None for _, _, det in self._terms.values())
        if has_det:
            m_eq = self.num_eq_constraints()
            m_ineq = self.num_ineq_constraints()

            def _zero_for(name, dtype):
                if name == "objective":
                    return jnp.zeros((), dtype)
                return jnp.zeros(
                    (m_eq if name == "constraints_eq" else m_ineq,), dtype
                )

            def lagrangian_map_stoch(x, sample):
                parts = eval_data_parts(x, sample, include_obj=True)
                obj = (
                    parts["objective"]
                    if parts["objective"] is not None
                    else _zero_for("objective", x.dtype)
                )
                ineq = (
                    parts["constraints_ineq"]
                    if parts["constraints_ineq"] is not None
                    else _zero_for("constraints_ineq", x.dtype)
                )
                eq = (
                    parts["constraints_eq"]
                    if parts["constraints_eq"] is not None
                    else _zero_for("constraints_eq", x.dtype)
                )
                return obj, ineq, eq

            def lagrangian_map_det(x):
                _, _, det_obj = self._terms["objective"]
                _, _, det_ineq = self._terms["constraints_ineq"]
                _, _, det_eq = self._terms["constraints_eq"]
                obj = det_obj(x) if det_obj is not None else _zero_for("objective", x.dtype)
                ineq = det_ineq(x) if det_ineq is not None else _zero_for("constraints_ineq", x.dtype)
                eq = det_eq(x) if det_eq is not None else _zero_for("constraints_eq", x.dtype)
                return obj, ineq, eq
        else:
            lagrangian_map_stoch = None
            lagrangian_map_det = None

        return jc.GradientOracle(
            draw=draw,
            lagrangian_map=lagrangian_map,
            constraints=constraints,
            lagrangian_map_stoch=lagrangian_map_stoch,
            lagrangian_map_det=lagrangian_map_det,
        )

    # --- shapes and start point ------------------------------------------------

    def _x_struct(self):
        dtype = jnp.result_type(float, jnp.asarray(self.lower_bounds).dtype)
        return jax.ShapeDtypeStruct((self.num_variables,), dtype)

    def num_eq_constraints(self):
        return jax.eval_shape(self.full_cp().constraints_eq, self._x_struct()).shape[0]

    def num_ineq_constraints(self):
        return jax.eval_shape(
            self.full_cp().constraints_ineq, self._x_struct()
        ).shape[0]

    def num_constraints(self):
        return self.num_eq_constraints() + self.num_ineq_constraints()

    def initial_solution(self):
        dtype = self._x_struct().dtype
        tracing = jc._is_tracing(self.lower_bounds, self.upper_bounds)
        m_eq = self.num_eq_constraints()
        m_ineq = self.num_ineq_constraints()
        return SaddleState(
            primal=jc._dev_zeros((self.num_variables,), dtype, tracing),
            dual_ineq=jc._dev_zeros((m_ineq,), dtype, tracing),
            dual_eq=jc._dev_zeros((m_eq,), dtype, tracing),
        )


def _variable_scaled_oracle(oracle, d):
    """``oracle`` in the variables ``u = x / d`` (see
    ``jaddle_convex._variable_scaled``)."""

    def scaled(fn):
        return None if fn is None else lambda u, *sample: fn(d * u, *sample)

    return jc.GradientOracle(
        draw=oracle.draw,
        lagrangian_map=scaled(oracle.lagrangian_map),
        constraints=scaled(oracle.constraints),
        lagrangian_map_stoch=scaled(oracle.lagrangian_map_stoch),
        lagrangian_map_det=scaled(oracle.lagrangian_map_det),
    )


def _scaled_oracle(oracle, sigma, e_eq, e_ineq):
    """``oracle`` for the gradient-scaled problem ``σf, e g`` (see
    ``jaddle_convex._gradient_scaled``)."""

    def constraints(x, sample):
        ineq, eq = oracle.constraints(x, sample)
        return e_ineq * ineq, e_eq * eq

    def lagrangian_map(x, sample):
        obj, ineq, eq = oracle.lagrangian_map(x, sample)
        return sigma * obj, e_ineq * ineq, e_eq * eq

    lmap_stoch = getattr(oracle, "lagrangian_map_stoch", None)
    lmap_det = getattr(oracle, "lagrangian_map_det", None)
    if lmap_stoch is not None and lmap_det is not None:

        def scaled_stoch(x, sample):
            obj, ineq, eq = lmap_stoch(x, sample)
            return sigma * obj, e_ineq * ineq, e_eq * eq

        def scaled_det(x):
            obj, ineq, eq = lmap_det(x)
            return sigma * obj, e_ineq * ineq, e_eq * eq
    else:
        scaled_stoch = None
        scaled_det = None

    return jc.GradientOracle(
        draw=oracle.draw,
        lagrangian_map=lagrangian_map,
        constraints=constraints,
        lagrangian_map_stoch=scaled_stoch,
        lagrangian_map_det=scaled_det,
    )


def _is_positive_int(value):
    return (
        isinstance(value, (int, np.integer))
        and not isinstance(value, bool)
        and value > 0
    )


def _auto_batch_size(scp, device=None):
    if device is not None:
        platform = getattr(device, "platform", "cpu")
    else:
        leaves = jax.tree.leaves(scp._data())
        if leaves and hasattr(leaves[0], "devices"):
            devs = leaves[0].devices()
            platform = next(iter(devs)).platform if devs else jax.default_backend()
        else:
            platform = jax.default_backend()
    base = 256 if platform == "cpu" else 1280
    return min(base, max(scp.num_examples.values()))


@jo._with_local_settings
def solve(
    scp: JaddleCPStochastic,
    optimiser=None,
    max_epochs=None,
    max_seconds=None,
    initial_solution=None,
    initial_opt_state=None,
    batch_size="auto",
    variance_reduction="svrg",
    sampling="iid",
    step_decay="auto",
    seed=0,
    eval_chunk_size=None,
    iterations_per_epoch=None,
    primal_grad_norm_tolerance=1e-2,
    primal_feasibility_tolerance=1e-3,
    complementarity_slack_tolerance=1e-3,
    weight_function=None,
    verbose=False,
    log_every=1,
    average=True,
    report_best=True,
    update_mode="extragradient",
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
    gradient_scaling_samples=4096,
    variable_scaling=False,
    precompile=True,
    device=None,
    precision=None,
):
    """
    Solve a ``JaddleCPStochastic`` with stochastic saddle-point optimisation.

    The algorithms are those of ``jaddle_convex.solve`` (same update modes,
    adaptive step, primal weight, restarts, averaging, ``diag_adapt`` and
    gradient scaling), but each iteration estimates the Lagrangian's gradient
    from a minibatch of ``batch_size`` examples per term instead of all the
    data. All gradient evaluations within one iteration share its minibatch,
    so the adaptive step's line search measures the Lipschitz constant of a
    single sampled operator. Everything evaluated between epochs uses the
    full problem: the convergence test (the same three residuals as
    ``jaddle_convex.solve``), the restart merits, and the verbose log. A
    ``"certificate"`` stop is therefore a certificate for the full problem.

    Arguments not listed here are as in ``jaddle_convex.solve``.

    Args:
        scp: The problem.
        batch_size: Examples drawn per term and iteration, or ``"auto"``
            (default: 256 on CPU, 1280 on GPU/TPU, capped at ``max N``).
        variance_reduction: ``"svrg"`` (default), ``"vreg"`` or ``None``.
            With ``"svrg"`` each epoch evaluates the full Lagrangian map at
            its start point z̃ and each iteration uses
            ``F_s(z) - F_s(z̃) + F(z̃)`` (3 minibatch VJPs per extragradient
            step). ``"vreg"`` uses Alacaoglu–Malitsky (2022) variance-reduced
            extragradient, whose look-ahead reuses the cached full anchor
            gradient ``F(z̃)`` and costs 2 minibatch VJPs per step (requires
            ``update_mode="extragradient"``). ``None`` uses plain minibatch
            gradients ``F_s(z)``.
        sampling: ``"iid"`` (default, uniform with replacement) or
            ``"blocks"`` (uniformly random cyclic contiguous window of
            length ``min(batch_size, N)``: exact unbiased mean, zero-copy
            sequential memory reads for 99%+ of steps; assumes the data is
            not sorted).
        step_decay: Shrinks each step by ``1 / sqrt(1 + i / step_decay)``
            after ``i`` iterations in all (not reset by restarts); for
            ``"extragradient"``, the look-ahead step as well as the update
            (with ``"vreg"``, the update alone). ``"auto"``
            (default) is ``None`` with ``"svrg"``/``"vreg"`` and
            ``iterations_per_epoch`` with ``None``.
        update_mode: As in ``jaddle_convex.solve``, default
            ``"extragradient"``.
        seed: Seed of the minibatch sampling; a solve is reproducible for a
            given seed.
        eval_chunk_size: Examples evaluated at a time in the full-problem
            passes (``None``, the default: all at once). Set it when one pass
            over all the data does not fit in device memory.
        iterations_per_epoch: Iterations per epoch. ``None`` (default) is
            ``max(100, ceil(max N / batch_size))``.
        gradient_scaling_samples: Maximum number of evenly-spaced examples
            used to estimate the ``gradient_scaling`` and
            ``variable_scaling`` scales and the initial primal weight
            ``k_init`` (default 4096; ``None`` uses the full dataset).

    Returns:
        dict: As ``jaddle_convex.solve``: ``"solution"`` (a ``SaddleState`` in
        the problem's own units), ``"converged"``, ``"stop_reason"``,
        ``"opt_state"``, ``"solve_seconds"`` and ``"epochs"``.
    """
    solve_entry_time = time.time()
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError("max_seconds must be > 0 (or None for no limit)")
    if log_every < 1:
        raise ValueError("log_every must be >= 1")
    if not isinstance(scp, JaddleCPStochastic):
        raise TypeError(
            f"scp must be a JaddleCPStochastic, got {type(scp).__name__}: "
            "use jaddle_convex.solve for a JaddleCP"
        )
    if batch_size == "auto":
        batch_size = _auto_batch_size(scp, device=device)
    elif not _is_positive_int(batch_size):
        raise ValueError(
            f"batch_size must be a positive int or 'auto', got {batch_size!r}"
        )
    if variance_reduction not in _VARIANCE_REDUCTIONS:
        raise ValueError(
            f"variance_reduction must be one of {_VARIANCE_REDUCTIONS}, "
            f"got {variance_reduction!r}"
        )
    if variance_reduction == "vreg" and update_mode != "extragradient":
        raise ValueError(
            "variance_reduction='vreg' requires update_mode='extragradient'"
        )
    if sampling not in _SAMPLINGS:
        raise ValueError(
            f"sampling must be one of {_SAMPLINGS}, got {sampling!r}"
        )
    if gradient_scaling_samples is not None and not _is_positive_int(
        gradient_scaling_samples
    ):
        raise ValueError(
            "gradient_scaling_samples must be a positive int or None, "
            f"got {gradient_scaling_samples!r}"
        )
    if iterations_per_epoch is None:
        largest = max(scp.num_examples.values())
        iterations_per_epoch = max(100, math.ceil(largest / batch_size))
    elif not _is_positive_int(iterations_per_epoch):
        raise ValueError(
            "iterations_per_epoch must be a positive int or None, "
            f"got {iterations_per_epoch!r}"
        )
    svrg = variance_reduction == "svrg"
    vreg = variance_reduction == "vreg"
    if isinstance(step_decay, str):
        if step_decay != "auto":
            raise ValueError(
                f"step_decay must be 'auto', None or a number > 0, got {step_decay!r}"
            )
        step_decay = None if (svrg or vreg) else iterations_per_epoch
    if step_decay is not None and not step_decay > 0:
        raise ValueError(
            f"step_decay must be 'auto', None or a number > 0, got {step_decay!r}"
        )

    if precision is not None:
        # The decorator set the profile; bring the caller's data to it.
        dtype = _wide(jo.jaddle_dtype())
        scp = scp._with_data(
            lambda a: a.astype(dtype) if jnp.issubdtype(a.dtype, jnp.floating) else a
        )
        scp.lower_bounds = jnp.asarray(scp.lower_bounds, dtype=dtype)
        scp.upper_bounds = jnp.asarray(scp.upper_bounds, dtype=dtype)
        if initial_solution is not None:
            initial_solution = SaddleState(
                *(jnp.asarray(v, dtype=dtype) for v in initial_solution)
            )

    if verbose:
        print("----------------------------------------------")

    optimiser, step_size, adaptive_step, k_scaling, k_lo, k_hi = jc._check_settings(
        optimiser, adaptive_eta, step_size, update_mode, k_scale
    )

    if verbose:
        print("====Starting Stochastic Solve====")
        print("----------------------------------------------")

    full = scp.full_cp(eval_chunk_size)
    oracle = (
        scp.oracle(batch_size)
        if sampling == "iid"
        else scp.oracle(batch_size, sampling=sampling)
    )
    # The data goes to the compiled programs as an argument, not a constant.
    consts = scp._consts()
    default_init = initial_solution is None
    if default_init:
        initial_solution = scp.initial_solution()

    m_eq = initial_solution.dual_eq.shape[0]
    m_ineq = initial_solution.dual_ineq.shape[0]
    m_total = m_eq + m_ineq

    sub_scp = (
        scp
        if gradient_scaling_samples is None
        else scp._subsample(gradient_scaling_samples)
    )
    need_k_init = k_scaling and k_init is None and m_total > 0

    solve_cp, obj_scale = full, 1.0
    steps = []  # (to_scaled, from_scaled) of each scaling, in order
    sub_full = full if sub_scp is scp else sub_scp.full_cp(eval_chunk_size)
    sub_consts = consts if sub_scp is scp else sub_scp._consts()
    if variable_scaling:
        unscaled = sub_full

        def _variable_setup(x_init, lb, ub):
            x0 = projection_box(x_init, lb, ub)
            return jc._variable_scales(unscaled, x0, gradient_scaling_probes)

        d = jc._jit_bound(_variable_setup, sub_consts)(
            initial_solution.primal, full.lower_bounds, full.upper_bounds
        )
        solve_cp, *step = jc._variable_scaled(full, d)
        sub_full = jc._variable_scaled(sub_full, d)[0]
        oracle = _variable_scaled_oracle(oracle, d)
        if not default_init:
            initial_solution = step[0](initial_solution)
        steps.append(step)
    if gradient_scaling:

        def _setup_scales_and_k(x_init, lb, ub):
            x0 = projection_box(x_init, lb, ub)
            sigma, e = jc._gradient_scales(sub_full, x0, gradient_scaling_probes)
            if not need_k_init:
                return sigma, e, jnp.asarray(1.0, x_init.dtype)
            zero = jnp.zeros_like(x_init)
            _, c_raw = jax.value_and_grad(sub_full.objective)(zero)
            c = sigma * c_raw
            b = e * jnp.concatenate(
                [sub_full.constraints_eq(zero), sub_full.constraints_ineq(zero)]
            )
            norm_c2 = jc._dot(c, c)
            norm_b2 = jc._dot(b, b)
            ratio = jnp.sqrt(norm_c2 / jnp.where(norm_b2 > 0, norm_b2, 1.0))
            k0 = jnp.where(
                (norm_c2 > 0) & (norm_b2 > 0), jnp.clip(ratio, k_lo, k_hi), 1.0
            )
            return sigma, e, k0

        sigma, e, k_est = jc._jit_bound(_setup_scales_and_k, sub_consts)(
            initial_solution.primal, solve_cp.lower_bounds, solve_cp.upper_bounds
        )
        if need_k_init:
            k_init = k_est
        solve_cp, *step, _ = jc._gradient_scaled_from(solve_cp, sigma, e)
        oracle = _scaled_oracle(oracle, sigma, e[:m_eq], e[m_eq:])
        if not default_init:
            initial_solution = step[0](initial_solution)
        steps.append(step)
        obj_scale = float(sigma)
    elif need_k_init and sub_scp is not scp:

        def _k_init_sub(zero):
            _, c = jax.value_and_grad(sub_full.objective)(zero)
            b = jnp.concatenate(
                [sub_full.constraints_eq(zero), sub_full.constraints_ineq(zero)]
            )
            norm_c2 = jc._dot(c, c)
            norm_b2 = jc._dot(b, b)
            ratio = jnp.sqrt(norm_c2 / jnp.where(norm_b2 > 0, norm_b2, 1.0))
            return jnp.where(
                (norm_c2 > 0) & (norm_b2 > 0), jnp.clip(ratio, k_lo, k_hi), 1.0
            )

        zero = jc._dev_zeros(
            initial_solution.primal.shape, initial_solution.primal.dtype, False
        )
        k_init = jc._jit_bound(_k_init_sub, sub_consts)(zero)

    def decay_fn(global_i):
        return 1.0 / jnp.sqrt(1.0 + global_i / float(step_decay))

    build_chunk, carry = jc._device_solver(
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
        oracle=oracle,
        key=jax.random.PRNGKey(seed),
        svrg=svrg,
        vreg=vreg,
        step_decay=None if step_decay is None else decay_fn,
        consts=consts,
    )
    return jc._run_host_loop(
        build_chunk,
        carry,
        iterations_per_epoch=iterations_per_epoch,
        precompile=precompile,
        verbose=verbose,
        max_epochs=max_epochs,
        max_seconds=max_seconds,
        solve_entry_time=solve_entry_time,
        obj_scale=obj_scale,
        k_scaling=k_scaling,
        diag_adapt=bool(diag_adapt and adaptive_step and restarts),
        average=average,
        from_scaled=jc._composed(steps)[1] if steps else None,
        objective=full.objective,
    )
