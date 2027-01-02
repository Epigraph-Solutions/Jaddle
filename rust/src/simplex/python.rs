//! The Python classes and functions of `jaddle._native.simplex`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::common::*;
use super::{boxes, plunge, tree};
use crate::simplex::node_cuts::{CutPace, CutRows};
use super::dual::{CompactBasis, SimplexSolver};
use super::matrix::TreeLp;
use super::plunge::{ConflictRows, PlungeChild, PlungeConfig, PropEngine};

type PackedBox = (Vec<i32>, boxes::Bounds, boxes::Bounds);

/// Bounds kept as `float32` or `float64` (`boxes::narrow`), as `f64`.
fn widened(values: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(a) = values.cast::<PyArray1<f32>>() {
        if let Ok(v) = a.readonly().as_slice() {
            return Ok(v.iter().map(|&x| x as f64).collect());
        }
    }
    Ok(slice(&f64s(values)?).to_vec())
}

/// Immutable shared LP matrix (`Arc<TreeLp>`), safe to share across worker
/// threads with zero matrix copies.
#[pyclass(name = "TreeLp")]
pub struct PyTreeLp {
    pub inner: Arc<TreeLp>,
}

#[pymethods]
impl PyTreeLp {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        m: usize,
        n: usize,
        n_eq: usize,
        c: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        csc_ptr: &Bound<'_, PyAny>,
        csc_idx: &Bound<'_, PyAny>,
        csc_val: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (c, b, ptr, idx, val) = (f64s(c)?, f64s(b)?, ixs(csc_ptr)?, ixs(csc_idx)?, f64s(csc_val)?);
        let (c_s, b_s, ptr_v, idx_v, val_s) =
            (slice(&c), slice(&b), ptr.view(), idx.view(), slice(&val));
        if c_s.len() != n || b_s.len() != m || ptr_v.len() != n + 1 {
            return Err(PyValueError::new_err("TreeLp dimension mismatch"));
        }
        let inner = py.detach(|| {
            let rp: Vec<usize> = (0..ptr_v.len()).map(|k| ptr_v.at(k)).collect();
            let ri: Vec<usize> = (0..idx_v.len()).map(|k| idx_v.at(k)).collect();
            Arc::new(TreeLp::from_csc(
                m,
                n,
                n_eq,
                c_s.to_vec(),
                b_s.to_vec(),
                &rp,
                &ri,
                val_s,
            ))
        });
        Ok(PyTreeLp { inner })
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.n
    }

    #[getter]
    fn m(&self) -> usize {
        self.inner.m
    }

    #[getter]
    fn n_eq(&self) -> usize {
        self.inner.n_eq
    }

    /// Return a new `TreeLp` with additional `<=` inequality rows appended
    /// (CSR format for the appended rows).
    fn with_appended_ineq_rows(
        &self,
        py: Python<'_>,
        new_b: &Bound<'_, PyAny>,
        row_ptr: &Bound<'_, PyAny>,
        row_idx: &Bound<'_, PyAny>,
        row_val: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (nb, rp, ri, rv) = (f64s(new_b)?, ixs(row_ptr)?, ixs(row_idx)?, f64s(row_val)?);
        let (nb_s, rp_v, ri_v, rv_s) = (slice(&nb), rp.view(), ri.view(), slice(&rv));
        if rp_v.len() != nb_s.len() + 1 {
            return Err(PyValueError::new_err("row_ptr length must equal len(new_b) + 1"));
        }
        let base = Arc::clone(&self.inner);
        let next = py.detach(|| {
            let p: Vec<usize> = (0..rp_v.len()).map(|k| rp_v.at(k)).collect();
            let idx: Vec<usize> = (0..ri_v.len()).map(|k| ri_v.at(k)).collect();
            Arc::new(base.with_appended_ineq_rows(nb_s, &p, &idx, rv_s))
        });
        Ok(PyTreeLp { inner: next })
    }
}

/// Compact simplex basis (1 byte per col + 1 byte per row in HiGHS status codes).
#[pyclass(name = "Basis")]
#[derive(Clone)]
pub struct PyBasis {
    pub inner: CompactBasis,
}

#[pymethods]
impl PyBasis {
    #[new]
    fn new(col_status: &Bound<'_, PyAny>, row_status: &Bound<'_, PyAny>) -> PyResult<Self> {
        let cs = ro::<u8>(col_status, "uint8")?;
        let rs = ro::<u8>(row_status, "uint8")?;
        Ok(PyBasis {
            inner: CompactBasis {
                col_status: slice(&cs).to_vec(),
                row_status: slice(&rs).to_vec(),
                weights: None,
                cuts: None,
            },
        })
    }

    #[getter]
    fn n_cols(&self) -> usize {
        self.inner.col_status.len()
    }

    #[getter]
    fn n_rows(&self) -> usize {
        self.inner.row_status.len()
    }

    /// Its steepest-edge weights, if it holds any (`drop_weights`).
    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f32>>> {
        self.inner.weights.as_ref().map(|w| out(py, w.as_ref().clone()))
    }

    /// The rows of node cuts it ends with (`run_plunge`, `node_cuts`).
    #[getter]
    fn cuts(&self) -> usize {
        self.inner.cuts.as_ref().map_or(0, |c| c.len())
    }

    /// It without those rows, for the shared LP, or `None` if one of them
    /// was tight.
    fn without_cuts(&self) -> Option<Self> {
        let Some(cuts) = &self.inner.cuts else {
            return Some(PyBasis { inner: self.inner.clone() });
        };
        let base_m = self.inner.row_status.len() - cuts.len();
        self.inner.compacted(base_m, &[], base_m).map(|inner| PyBasis { inner })
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.nbytes()
    }

    fn drop_weights(&mut self) {
        self.inner.weights = None;
    }

    #[getter]
    fn valid(&self) -> bool {
        true
    }

    /// HiGHS-compatible `col_status` view (list of uint8 status codes; also
    /// accepted by `len(basis.col_status)`).
    #[getter]
    fn col_status<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        out(py, self.inner.col_status.clone())
    }

    /// HiGHS-compatible `row_status` view (list of uint8 status codes; also
    /// accepted by `len(basis.row_status)`).
    #[getter]
    fn row_status<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        out(py, self.inner.row_status.clone())
    }

    fn col_status_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        out(py, self.inner.col_status.clone())
    }

    fn row_status_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u8>> {
        out(py, self.inner.row_status.clone())
    }

    fn widened(&self, new_m: usize) -> Self {
        PyBasis {
            inner: self.inner.widened(new_m),
        }
    }

    fn compacted(&self, base_m: usize, keep_cuts: &Bound<'_, PyAny>, new_m: usize) -> PyResult<Option<Self>> {
        let kc = ixs(keep_cuts)?;
        let kc_v = kc.view();
        let keep_vec: Vec<usize> = (0..kc_v.len()).map(|k| kc_v.at(k)).collect();
        Ok(self.inner.compacted(base_m, &keep_vec, new_m).map(|inner| PyBasis { inner }))
    }
}

/// The conflict pool's rows for `run_plunge` (`ConflictPool.native_rows`),
/// from CSR arrays: row `i` is `coef x <= offset[i]`, plus the cutoff where
/// `objective[i]`. Immutable, and shared by the worker threads.
#[pyclass(name = "ConflictRows", frozen)]
pub struct PyConflictRows {
    pub inner: Arc<ConflictRows>,
}

#[pymethods]
impl PyConflictRows {
    #[new]
    fn new(
        n: usize,
        indptr: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        coef: &Bound<'_, PyAny>,
        offset: &Bound<'_, PyAny>,
        objective: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (ptr, idx) = (ixs(indptr)?, ixs(indices)?);
        let (ptr, idx) = (ptr.view(), idx.view());
        let (coef, offset, objective) = (f64s(coef)?, f64s(offset)?, bools(objective)?);
        ConflictRows::new(
            n,
            (0..ptr.len()).map(|k| ptr.at(k)).collect(),
            (0..idx.len()).map(|k| idx.at(k) as u32).collect(),
            slice(&coef).to_vec(),
            slice(&offset).to_vec(),
            slice(&objective).to_vec(),
        )
        .map(|rows| PyConflictRows { inner: Arc::new(rows) })
        .ok_or_else(|| PyValueError::new_err("ConflictRows arrays do not fit together"))
    }

    /// `(lower, upper, infeasible, rows)`: the box tightened by the rows
    /// (all of them, or those of the `changed` columns) and the rows that
    /// did it.
    #[pyo3(signature = (is_int, lower, upper, cutoff, changed=None, passes=2, tol=1e-6))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn propagate<'py>(
        &self,
        py: Python<'py>,
        is_int: &Bound<'py, PyAny>,
        lower: &Bound<'py, PyAny>,
        upper: &Bound<'py, PyAny>,
        cutoff: f64,
        changed: Option<Vec<usize>>,
        passes: usize,
        tol: f64,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, bool, Vec<usize>)> {
        let (lo, up, ii) = (f64s(lower)?, f64s(upper)?, bools(is_int)?);
        let (mut lo, mut up) = (slice(&lo).to_vec(), slice(&up).to_vec());
        let n = self.inner.n;
        let changed_cols = changed.as_deref().unwrap_or(&[]);
        if lo.len() != n || up.len() != n || slice(&ii).len() != n || changed_cols.iter().any(|&j| j >= n) {
            return Err(PyValueError::new_err("ConflictRows.propagate dimension mismatch"));
        }
        let ub = self.inner.upper(cutoff);
        let mut engine = PropEngine::new(ub.len());
        let closed = engine.propagate_rows(
            &self.inner.view(&ub), slice(&ii), &mut lo, &mut up, changed_cols, changed.is_none(), passes, tol,
        );
        Ok((out(py, lo), out(py, up), closed, engine.acted))
    }
}

/// The cut pool's rows for `run_plunge` (`_CutPool.native_rows`), from CSR
/// arrays: `coef x <= rhs`. Immutable, and shared by the worker threads.
#[pyclass(name = "CutRows", frozen)]
pub struct PyCutRows {
    pub inner: Arc<CutRows>,
    n: usize,
}

#[pymethods]
impl PyCutRows {
    #[new]
    fn new(
        n: usize,
        indptr: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        coef: &Bound<'_, PyAny>,
        rhs: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (ptr, idx) = (ixs(indptr)?, ixs(indices)?);
        let (ptr, idx) = (ptr.view(), idx.view());
        let (coef, rhs) = (f64s(coef)?, f64s(rhs)?);
        let rhs_vec = slice(&rhs).to_vec();
        let rows = CutRows {
            ptr: (0..ptr.len()).map(|k| ptr.at(k)).collect(),
            idx: (0..idx.len()).map(|k| idx.at(k)).collect(),
            val: slice(&coef).to_vec(),
            local: vec![false; rhs_vec.len()],
            rhs: rhs_vec,
        };
        let fits = rows.ptr.len() == rows.rhs.len() + 1
            && rows.ptr[0] == 0
            && rows.ptr.windows(2).all(|w| w[0] <= w[1])
            && rows.ptr[rows.rhs.len()] == rows.idx.len()
            && rows.idx.len() == rows.val.len()
            && rows.idx.iter().all(|&j| j < n);
        if !fits {
            return Err(PyValueError::new_err("CutRows arrays do not fit together"));
        }
        Ok(PyCutRows { inner: Arc::new(rows), n })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }
}

/// Per-worker dual simplex session holding a reusable LU factorization,
/// PFI eta stack, DSE weights, and scratch buffers.
#[pyclass(name = "SimplexSession")]
pub struct PySimplexSession {
    solver: SimplexSolver,
    prop: PropEngine,
    conflict_prop: PropEngine,
    cut_pace: CutPace,
    last_strong_farkas: Vec<(usize, bool, f64, Vec<f64>)>,
}

type StrongSideTuple<'py> = (
    usize,
    bool,
    &'static str,
    Option<Bound<'py, PyArray1<f64>>>,
    Option<Bound<'py, PyArray1<f64>>>,
    Option<Bound<'py, PyArray1<f64>>>,
    Option<Py<PyBasis>>,
    Option<(f64, bool)>,
);

#[pymethods]
impl PySimplexSession {
    /// `seed` changes the random cost perturbation (and so the pivot path).
    #[new]
    #[pyo3(signature = (lp, seed=None))]
    fn new(lp: &PyTreeLp, seed: Option<u64>) -> Self {
        let m = lp.inner.m;
        let mut solver = SimplexSolver::new(Arc::clone(&lp.inner));
        if let Some(seed) = seed {
            solver.reseed(seed);
        }
        PySimplexSession {
            solver,
            prop: PropEngine::new(m),
            conflict_prop: PropEngine::new(0),
            cut_pace: CutPace::default(),
            last_strong_farkas: Vec::new(),
        }
    }

    /// Every later call, and one under way, ends as at its time limit once
    /// `flag` is set.
    fn stop_on(&mut self, flag: &PyStopFlag) {
        self.solver.stop = Some(Arc::clone(&flag.set));
    }

    /// Back to the shared LP, without node cuts. Returns whether it had any:
    /// it then has no basis.
    fn drop_cuts(&mut self) -> bool {
        let dropped = self.solver.set_cuts(None);
        self.prop.resize(self.solver.lp.m);
        dropped
    }

    fn set_lp(&mut self, lp: &PyTreeLp) {
        let m = lp.inner.m;
        self.solver.set_lp(Arc::clone(&lp.inner));
        self.prop.resize(m);
        self.last_strong_farkas.clear();
    }

    /// Work counters since the session was created, and the reason for the
    /// last `"failed"` solve (`None` if the last solve did not fail).
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = &self.solver.stats;
        let d = PyDict::new(py);
        d.set_item("pivots", st.pivots)?;
        d.set_item("degenerate", st.degenerate)?;
        d.set_item("flips", st.flips)?;
        d.set_item("refactors", st.refactors)?;
        d.set_item("perturbations", st.perturbations)?;
        d.set_item("dse_rejects", st.dse_rejects)?;
        d.set_item("primal_pivots", st.primal_pivots)?;
        d.set_item("backtracks", st.backtracks)?;
        d.set_item("push_pivots", st.push_pivots)?;
        d.set_item("fallbacks", st.fallbacks)?;
        d.set_item("push_drift", st.push_drift)?;
        d.set_item("last_fail", st.last_fail.map(|r| r.as_str()))?;
        Ok(d)
    }

    /// Dual steepest edge weights by basis position: those the solver holds,
    /// or with `exact=True` ones computed afresh (one BTRAN per row).
    #[pyo3(signature = (exact=false))]
    fn dse_weights<'py>(&mut self, py: Python<'py>, exact: bool) -> Bound<'py, PyArray1<f64>> {
        let held = self.solver.dse.clone();
        if !exact {
            return out(py, held);
        }
        self.solver.compute_exact_dse();
        out(py, std::mem::replace(&mut self.solver.dse, held))
    }

    /// Take verified normalized Farkas terms `(constant, r)` from the last
    /// `solve_node` infeasible result (if any).
    fn take_farkas_terms<'py>(&mut self, py: Python<'py>) -> Option<(f64, Bound<'py, PyArray1<f64>>)> {
        self.solver
            .last_farkas
            .take()
            .map(|(c, r)| (c, out(py, r)))
    }

    /// Take verified Farkas terms `[(var, is_down, constant, r), ...]` from
    /// infeasible sides of the last `strong_branch` call.
    #[allow(clippy::type_complexity)]
    fn take_strong_farkas<'py>(
        &mut self,
        py: Python<'py>,
    ) -> Vec<(usize, bool, f64, Bound<'py, PyArray1<f64>>)> {
        self.last_strong_farkas
            .drain(..)
            .map(|(v, d, c, r)| (v, d, c, out(py, r)))
            .collect()
    }

    /// Solve one node LP warm-started from `basis` (or from this session's
    /// current basis when `basis` is `None`).
    ///
    /// With `cutoff = (limit, roundoff, rc_tol)` it stops, as "cutoff" with
    /// its duals and no point, once they prove a bound above `limit`.
    ///
    /// Returns `(status, x, y_eq, y_ineq, basis, pivots, obj)`.
    #[pyo3(signature = (lower, upper, is_int, basis=None, max_iters=100_000, seconds=10.0, cutoff=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn solve_node<'py>(
        &mut self,
        py: Python<'py>,
        lower: &Bound<'py, PyAny>,
        upper: &Bound<'py, PyAny>,
        is_int: &Bound<'py, PyAny>,
        basis: Option<&PyBasis>,
        max_iters: usize,
        seconds: f64,
        cutoff: Option<(f64, f64, f64)>,
    ) -> PyResult<(
        &'static str,
        Option<Bound<'py, PyArray1<f64>>>,
        Option<Bound<'py, PyArray1<f64>>>,
        Option<Bound<'py, PyArray1<f64>>>,
        Option<Py<PyBasis>>,
        usize,
        f64,
    )> {
        let (lo, up, ii) = (f64s(lower)?, f64s(upper)?, bools(is_int)?);
        let (lo_s, up_s, ii_s) = (slice(&lo), slice(&up), slice(&ii));
        let b_ref = basis.map(|b| &b.inner);
        let res = py.detach(|| {
            tree::solve_node(
                &mut self.solver,
                b_ref,
                lo_s,
                up_s,
                ii_s,
                max_iters,
                seconds,
                cutoff,
            )
        });
        let py_basis = match res.basis {
            Some(b) => Some(Py::new(py, PyBasis { inner: b })?),
            None => None,
        };
        Ok((
            res.status,
            res.x.map(|v| out(py, v)),
            res.y_eq.map(|v| out(py, v)),
            res.y_ineq.map(|v| out(py, v)),
            py_basis,
            res.pivots,
            res.obj,
        ))
    }

    /// After an optimal solve: pivots inside the optimal face towards the
    /// rounding of the vertex (`SimplexSolver::face_moves`). Returns the
    /// pivots and the basis, or `None` if they failed (solve again from the
    /// last basis then).
    fn face_moves(
        &mut self,
        py: Python<'_>,
        is_int: &Bound<'_, PyAny>,
        max_pivots: usize,
        seconds: f64,
    ) -> PyResult<Option<(usize, Py<PyBasis>)>> {
        let ii = bools(is_int)?;
        let ii_s = slice(&ii);
        let moved = py.detach(|| {
            let deadline = Instant::now() + Duration::from_secs_f64(seconds.clamp(0.0, 1e6));
            let k = self.solver.face_moves(ii_s, max_pivots, Some(deadline)).ok()?;
            Some((k, self.solver.get_basis()))
        });
        Ok(match moved {
            Some((k, inner)) => Some((k, Py::new(py, PyBasis { inner })?)),
            None => None,
        })
    }

    /// Solve a root/node LP cold (without an initial basis) using triangular
    /// equality crash + Dual Phase I/II.
    ///
    /// Returns `(status, x, y_eq, y_ineq, basis, pivots, obj)`.
    #[pyo3(signature = (lower, upper, is_int, max_iters=50_000, seconds=5.0))]
    #[allow(clippy::type_complexity)]
    fn solve_cold<'py>(
        &mut self,
        py: Python<'py>,
        lower: &Bound<'py, PyAny>,
        upper: &Bound<'py, PyAny>,
        is_int: &Bound<'py, PyAny>,
        max_iters: usize,
        seconds: f64,
    ) -> PyResult<(
        &'static str,
        Option<Bound<'py, PyArray1<f64>>>,
        Option<Bound<'py, PyArray1<f64>>>,
        Option<Bound<'py, PyArray1<f64>>>,
        Option<Py<PyBasis>>,
        usize,
        f64,
    )> {
        let (lo, up, ii) = (f64s(lower)?, f64s(upper)?, bools(is_int)?);
        let (lo_s, up_s, ii_s) = (slice(&lo), slice(&up), slice(&ii));
        let res = py.detach(|| {
            tree::solve_cold(&mut self.solver, lo_s, up_s, ii_s, max_iters, seconds)
        });
        let py_basis = match res.basis {
            Some(b) => Some(Py::new(py, PyBasis { inner: b })?),
            None => None,
        };
        Ok((
            res.status,
            res.x.map(|v| out(py, v)),
            res.y_eq.map(|v| out(py, v)),
            res.y_ineq.map(|v| out(py, v)),
            py_basis,
            res.pivots,
            res.obj,
        ))
    }

    /// Cross an approximate primal-dual point (e.g. `jaddle_linear.solve`'s)
    /// over to an optimal basic solution. After `cleanup_budget` primal
    /// cleanup pivots (default `10 m + 1000`) it solves from cold instead.
    ///
    /// Returns `(status, x, y_eq, y_ineq, basis, pivots, obj)`.
    #[pyo3(signature = (lower, upper, x, y_eq, y_ineq, max_iters=10_000_000, seconds=60.0, cleanup_budget=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn crossover<'py>(
        &mut self,
        py: Python<'py>,
        lower: &Bound<'py, PyAny>,
        upper: &Bound<'py, PyAny>,
        x: &Bound<'py, PyAny>,
        y_eq: &Bound<'py, PyAny>,
        y_ineq: &Bound<'py, PyAny>,
        max_iters: usize,
        seconds: f64,
        cleanup_budget: Option<usize>,
    ) -> PyResult<(
        &'static str,
        Option<Bound<'py, PyArray1<f64>>>,
        Option<Bound<'py, PyArray1<f64>>>,
        Option<Bound<'py, PyArray1<f64>>>,
        Option<Py<PyBasis>>,
        usize,
        f64,
    )> {
        let (lo, up, xv) = (f64s(lower)?, f64s(upper)?, f64s(x)?);
        let (ye, yi) = (f64s(y_eq)?, f64s(y_ineq)?);
        let (lo_s, up_s, x_s) = (slice(&lo), slice(&up), slice(&xv));
        let (ye_s, yi_s) = (slice(&ye), slice(&yi));
        let res = py.detach(|| {
            tree::crossover(
                &mut self.solver,
                lo_s,
                up_s,
                x_s,
                ye_s,
                yi_s,
                max_iters,
                seconds,
                cleanup_budget,
            )
        });
        let py_basis = match res.basis {
            Some(b) => Some(Py::new(py, PyBasis { inner: b })?),
            None => None,
        };
        Ok((
            res.status,
            res.x.map(|v| out(py, v)),
            res.y_eq.map(|v| out(py, v)),
            res.y_ineq.map(|v| out(py, v)),
            py_basis,
            res.pivots,
            res.obj,
        ))
    }

    /// Strong branching on `chosen` variables from this session's current
    /// optimal node (or from `basis` when provided), using O(1) snapshot/rollback.
    ///
    /// Returns `(sides, pivots)` where each side is
    /// `(var, is_down, status, x, y_eq, y_ineq, basis_or_none, bound_or_none)`.
    #[pyo3(signature = (
        lower,
        upper,
        x,
        chosen,
        is_int,
        max_iters=1000,
        seconds=None,
        lookahead=None,
        objective_bound=None,
        basis=None,
        keep_bases=false,
        compute_bounds=false,
        roundoff=1e-9,
        rc_tol=1e-9
    ))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn strong_branch<'py>(
        &mut self,
        py: Python<'py>,
        lower: &Bound<'py, PyAny>,
        upper: &Bound<'py, PyAny>,
        x: &Bound<'py, PyAny>,
        chosen: &Bound<'py, PyAny>,
        is_int: &Bound<'py, PyAny>,
        max_iters: usize,
        seconds: Option<f64>,
        lookahead: Option<usize>,
        objective_bound: Option<f64>,
        basis: Option<&PyBasis>,
        keep_bases: bool,
        compute_bounds: bool,
        roundoff: f64,
        rc_tol: f64,
    ) -> PyResult<(Vec<StrongSideTuple<'py>>, usize)> {
        let (lo, up, xv, ch, ii) = (f64s(lower)?, f64s(upper)?, f64s(x)?, ixs(chosen)?, bools(is_int)?);
        let (lo_s, up_s, x_s, ch_v, ii_s) = (slice(&lo), slice(&up), slice(&xv), ch.view(), slice(&ii));
        let chosen_vec: Vec<usize> = (0..ch_v.len()).map(|k| ch_v.at(k)).collect();
        let b_ref = basis.map(|b| &b.inner);

        let result = py.detach(|| {
            tree::strong_branch(
                &mut self.solver,
                b_ref,
                lo_s,
                up_s,
                x_s,
                &chosen_vec,
                ii_s,
                max_iters,
                seconds,
                lookahead,
                objective_bound,
                keep_bases,
                compute_bounds,
                roundoff,
                rc_tol,
            )
        });

        let (sides, pivots) = result.map_err(PyValueError::new_err)?;
        self.last_strong_farkas.clear();
        let mut py_sides = Vec::with_capacity(sides.len());
        for s in sides {
            if let Some((fc, fr)) = s.farkas {
                self.last_strong_farkas.push((s.var, s.is_down, fc, fr));
            }
            let py_b = match s.basis {
                Some(b) => Some(Py::new(py, PyBasis { inner: b })?),
                None => None,
            };
            py_sides.push((
                s.var,
                s.is_down,
                s.status,
                s.x.map(|v| out(py, v)),
                s.y_eq.map(|v| out(py, v)),
                s.y_ineq.map(|v| out(py, v)),
                py_b,
                s.bound,
            ));
        }
        Ok((py_sides, pivots))
    }

    /// Extract globally-valid GMI cuts directly from this session's current
    /// factored LU basis, shifted to the root box `[root_lower, root_upper]`.
    ///
    /// Returns a list of `(idx, coef, rhs, efficacy)` tuples (`coef · x[idx] <= rhs`).
    #[pyo3(signature = (root_lower, root_upper, is_int, max_cuts=64, max_nnz=256, min_efficacy=1e-4))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn gomory_cuts<'py>(
        &mut self,
        py: Python<'py>,
        root_lower: &Bound<'py, PyAny>,
        root_upper: &Bound<'py, PyAny>,
        is_int: &Bound<'py, PyAny>,
        max_cuts: usize,
        max_nnz: usize,
        min_efficacy: f64,
    ) -> PyResult<Vec<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>, f64, f64)>> {
        let (rlo, rup, ii) = (f64s(root_lower)?, f64s(root_upper)?, bools(is_int)?);
        let (rlo_s, rup_s, ii_s) = (slice(&rlo), slice(&rup), slice(&ii));
        let raw = py.detach(|| {
            self.solver
                .gomory_cuts(rlo_s, rup_s, ii_s, max_cuts, max_nnz, min_efficacy)
        });
        let mut py_cuts = Vec::with_capacity(raw.len());
        for (idx, coef, rhs, eff) in raw {
            py_cuts.push((out(py, idx), out(py, coef), rhs, eff));
        }
        Ok(py_cuts)
    }

    /// Execute up to `max_steps` consecutive lean-tree plunge nodes completely
    /// inside GIL-released Rust (solve_node -> fused exact_side_bound + RC fix
    /// -> lazy incremental propagation -> warm-DSE strong branching -> hybrid
    /// branching -> child propagation -> plunge). Returns a Python dict of
    /// batched stats, closed leaves, siblings, continuation/fallback, proofs,
    /// and cut candidates.
    #[pyo3(signature = (
        lower,
        upper,
        bound,
        proven,
        depth,
        branch,
        basis,
        hot_start,
        is_int,
        root_lower,
        root_upper,
        pc_sum_down,
        pc_sum_up,
        pc_cnt_down,
        pc_cnt_up,
        conflict_score,
        branch_cutoffs_down,
        branch_cutoffs_up,
        branch_children_down,
        branch_children_up,
        inference_sum_down,
        inference_sum_up,
        inference_cnt_down,
        inference_cnt_up,
        cutoff,
        cutoff_bound,
        objective_step,
        int_tol,
        roundoff,
        rc_tol,
        prop_tol,
        base_ineq,
        max_steps,
        strong_candidates,
        strong_iters,
        reliable,
        strong_lookahead,
        strong_cutoff,
        plunge_child_mode,
        do_propagate,
        do_conflicts,
        want_cuts,
        gmi_max_nnz,
        gmi_max_cuts,
        gmi_min_eff,
        node_seconds,
        total_seconds, conflicts, conflict_cutoff, conflict_budget,
        node_pivots, strong_pivots, strong_share, strong_free,
        node_cuts=false, cut_pool=None, incumbent=None,
        live_cutoff=None, batch_seconds=f64::INFINITY, changes=None, compact=false,
        hunting=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn run_plunge<'py>(
        &mut self,
        py: Python<'py>,
        lower: &Bound<'py, PyAny>,
        upper: &Bound<'py, PyAny>,
        bound: f64,
        proven: f64,
        depth: usize,
        branch: Option<(usize, bool, f64, f64)>,
        basis: Option<&PyBasis>,
        hot_start: bool,
        is_int: &Bound<'py, PyAny>,
        root_lower: &Bound<'py, PyAny>,
        root_upper: &Bound<'py, PyAny>,
        pc_sum_down: &Bound<'py, PyAny>,
        pc_sum_up: &Bound<'py, PyAny>,
        pc_cnt_down: &Bound<'py, PyAny>,
        pc_cnt_up: &Bound<'py, PyAny>,
        conflict_score: &Bound<'py, PyAny>,
        branch_cutoffs_down: &Bound<'py, PyAny>,
        branch_cutoffs_up: &Bound<'py, PyAny>,
        branch_children_down: &Bound<'py, PyAny>,
        branch_children_up: &Bound<'py, PyAny>,
        inference_sum_down: &Bound<'py, PyAny>,
        inference_sum_up: &Bound<'py, PyAny>,
        inference_cnt_down: &Bound<'py, PyAny>,
        inference_cnt_up: &Bound<'py, PyAny>,
        cutoff: f64,
        cutoff_bound: f64,
        objective_step: f64,
        int_tol: f64,
        roundoff: f64,
        rc_tol: f64,
        prop_tol: f64,
        base_ineq: usize,
        max_steps: usize,
        strong_candidates: usize,
        strong_iters: usize,
        reliable: usize,
        strong_lookahead: usize,
        strong_cutoff: bool,
        plunge_child_mode: u8,
        do_propagate: bool,
        do_conflicts: bool,
        want_cuts: bool,
        gmi_max_nnz: usize,
        gmi_max_cuts: usize,
        gmi_min_eff: f64,
        node_seconds: f64,
        total_seconds: f64,
        conflicts: Option<&PyConflictRows>,
        conflict_cutoff: f64,
        conflict_budget: f64,
        node_pivots: f64,
        strong_pivots: f64,
        strong_share: f64,
        strong_free: f64,
        node_cuts: bool,
        cut_pool: Option<&PyCutRows>,
        incumbent: Option<&Bound<'py, PyAny>>,
        live_cutoff: Option<&PyLiveCutoff>,
        batch_seconds: f64,
        changes: Option<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)>,
        compact: bool,
        hunting: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        // `changes`: the node's box is `lower` and `upper` with these
        // (`boxes::expand`). `compact`: the boxes of the siblings and the
        // continuation come back as such changes against the root box, with
        // `None` for the upper bounds.
        let changes = changes
            .map(|(idx, lo, up)| -> PyResult<_> {
                let idx: Vec<usize> = match ixs(&idx)?.view() {
                    Ix::I32(v) => v.iter().map(|&j| j as usize).collect(),
                    Ix::I64(v) => v.iter().map(|&j| j as usize).collect(),
                };
                Ok((idx, widened(&lo)?, widened(&up)?))
            })
            .transpose()?;
        let live = live_cutoff.map(|l| Arc::clone(&l.inner));
        let conflict_rows = conflicts.map(|c| Arc::clone(&c.inner));
        let n = self.solver.lp.n;
        if conflict_rows.as_ref().is_some_and(|c| c.n != n) {
            return Err(PyValueError::new_err("run_plunge dimension mismatch"));
        }
        let pool = cut_pool.map(|p| Arc::clone(&p.inner));
        let best = incumbent.map(f64s).transpose()?;
        let best_s = best.as_ref().map(|b| slice(b));
        if cut_pool.is_some_and(|p| p.n != n) || best_s.is_some_and(|b| b.len() != n) {
            return Err(PyValueError::new_err("run_plunge dimension mismatch"));
        }
        let (lo, up, ii, rlo, rup) = (
            f64s(lower)?,
            f64s(upper)?,
            bools(is_int)?,
            f64s(root_lower)?,
            f64s(root_upper)?,
        );
        let (psd, psu, pcd, pcu) = (
            f64s(pc_sum_down)?,
            f64s(pc_sum_up)?,
            f64s(pc_cnt_down)?,
            f64s(pc_cnt_up)?,
        );
        let (cs, bcd, bcu, bchd, bchu) = (
            f64s(conflict_score)?,
            f64s(branch_cutoffs_down)?,
            f64s(branch_cutoffs_up)?,
            f64s(branch_children_down)?,
            f64s(branch_children_up)?,
        );
        let (isd, isu, icd, icu) = (
            f64s(inference_sum_down)?,
            f64s(inference_sum_up)?,
            f64s(inference_cnt_down)?,
            f64s(inference_cnt_up)?,
        );
        let (lo_s, up_s, ii_s, rlo_s, rup_s) =
            (slice(&lo), slice(&up), slice(&ii), slice(&rlo), slice(&rup));
        let (psd_s, psu_s, pcd_s, pcu_s) =
            (slice(&psd), slice(&psu), slice(&pcd), slice(&pcu));
        let (cs_s, bcd_s, bcu_s, bchd_s, bchu_s) =
            (slice(&cs), slice(&bcd), slice(&bcu), slice(&bchd), slice(&bchu));
        let (isd_s, isu_s, icd_s, icu_s) =
            (slice(&isd), slice(&isu), slice(&icd), slice(&icu));
        let b_clone = basis.map(|b| b.inner.clone());

        if [up_s.len(), ii_s.len(), rlo_s.len(), rup_s.len(), lo_s.len()].iter().any(|&k| k != n)
            || changes.as_ref().is_some_and(|(idx, lo, up)| {
                lo.len() != idx.len() || up.len() != idx.len() || idx.iter().any(|&j| j >= n)
            })
        {
            return Err(PyValueError::new_err("run_plunge dimension mismatch"));
        }

        let (prop_seconds, prop_work) = (self.prop.seconds, self.prop.work);
        let (mut res, sibling_boxes, next_box) = py.detach(|| {
            let (mut lo_x, mut up_x) = (Vec::new(), Vec::new());
            let (lo_s, up_s) = match &changes {
                Some((idx, lo, up)) => {
                    lo_x.extend_from_slice(lo_s);
                    up_x.extend_from_slice(up_s);
                    boxes::expand(idx, lo, up, ii_s, prop_tol, &mut lo_x, &mut up_x);
                    (&lo_x[..], &up_x[..])
                }
                None => (lo_s, up_s),
            };
            let cfg = PlungeConfig {
                is_int: ii_s,
                root_lower: rlo_s,
                root_upper: rup_s,
                pc_sum_down: psd_s,
                pc_sum_up: psu_s,
                pc_cnt_down: pcd_s,
                pc_cnt_up: pcu_s,
                conflict_score: cs_s,
                branch_cutoffs_down: bcd_s,
                branch_cutoffs_up: bcu_s,
                branch_children_down: bchd_s,
                branch_children_up: bchu_s,
                inference_sum_down: isd_s,
                inference_sum_up: isu_s,
                inference_cnt_down: icd_s,
                inference_cnt_up: icu_s,
                cutoff,
                cutoff_bound,
                objective_step,
                int_tol,
                roundoff,
                rc_tol,
                prop_tol,
                base_ineq,
                max_steps,
                strong_candidates,
                strong_iters,
                reliable,
                strong_lookahead,
                strong_cutoff,
                plunge_child_mode,
                do_propagate,
                do_conflicts,
                want_cuts,
                gmi_max_nnz,
                gmi_max_cuts,
                gmi_min_eff,
                node_seconds,
                total_seconds,
                conflicts: conflict_rows.as_deref(),
                conflict_cutoff,
                conflict_budget,
                node_pivots,
                strong_pivots,
                strong_share,
                strong_free,
                hunting,
                node_cuts,
                cut_pool: pool.as_deref(),
                incumbent: best_s,
                live: live.as_deref(),
                batch_seconds,
            };
            let res = plunge::run_plunge(
                &mut self.solver,
                &mut self.prop,
                &mut self.conflict_prop,
                &mut self.cut_pace,
                lo_s,
                up_s,
                bound,
                proven,
                depth,
                branch,
                b_clone,
                hot_start,
                &cfg,
            );
            let pack = |c: &PlungeChild| boxes::compress(rlo_s, rup_s, &c.lower, &c.upper);
            let (mut siblings, mut next) = (Vec::new(), None);
            if compact {
                siblings = res.siblings.iter().map(pack).collect();
                next = res.continuation.as_ref().map(|(c, _)| pack(c));
            }
            (res, siblings, next)
        });

        let pack_compact = |c: PlungeChild, held: PackedBox| -> PyResult<Py<PyAny>> {
            let pb = c.basis.map(|b| Py::new(py, PyBasis { inner: b })).transpose()?;
            let bounds = |b: boxes::Bounds| match b {
                boxes::Bounds::Narrow(v) => out(py, v).into_any(),
                boxes::Bounds::Wide(v) => out(py, v).into_any(),
            };
            let changes = (out(py, held.0), bounds(held.1), bounds(held.2));
            let tup =
                (changes, py.None(), c.bound, c.proven, c.estimate, c.depth, c.branch, pb);
            Ok(tup.into_pyobject(py)?.into_any().unbind())
        };
        let pack_child = |c: PlungeChild| -> PyResult<Py<PyAny>> {
            let pb = match c.basis {
                Some(b) => Some(Py::new(py, PyBasis { inner: b })?),
                None => None,
            };
            let tup = (
                out(py, c.lower),
                out(py, c.upper),
                c.bound,
                c.proven,
                c.estimate,
                c.depth,
                c.branch,
                pb,
            );
            Ok(tup.into_pyobject(py)?.into_any().unbind())
        };

        let d = PyDict::new(py);
        d.set_item("nodes", res.nodes)?;
        d.set_item("leaves", res.leaves)?;
        d.set_item("plunges", res.plunges)?;
        d.set_item("lps", res.lps)?;
        d.set_item("lp_seconds", res.lp_seconds)?;
        d.set_item("pivots", res.pivots)?;
        d.set_item("cutoff_stops", res.cutoff_stops)?;
        d.set_item("node_cut_rounds", res.node_cut_rounds)?;
        d.set_item("node_cuts", res.node_cuts)?;
        d.set_item("strong_lps", res.strong_lps)?;
        d.set_item("strong_seconds", res.strong_seconds)?;
        d.set_item("strong_pivots", res.strong_pivots)?;
        d.set_item("strong_skipped", res.strong_skipped)?;
        d.set_item("conflict_pruned", res.conflict_pruned)?;
        d.set_item("conflict_tightened", res.conflict_tightened)?;
        d.set_item("conflict_seconds", res.conflict_seconds)?;
        let mut acted = res.conflict_acted;
        acted.sort_unstable();
        acted.dedup();
        d.set_item("conflict_acted", acted)?;
        d.set_item("infeasible", res.infeasible)?;
        d.set_item("prop_infeasible", res.prop_infeasible)?;
        d.set_item("prop_seconds", self.prop.seconds - prop_seconds)?;
        d.set_item("prop_work", self.prop.work - prop_work)?;
        d.set_item("rc_fixings", res.rc_fixings)?;
        d.set_item("fixings", res.fixings)?;
        d.set_item("closed_leaves", res.closed_leaves)?;
        match res.incumbent {
            Some((xv, b, rig, prov)) => d.set_item("incumbent", (out(py, xv), b, rig, prov))?,
            None => d.set_item("incumbent", py.None())?,
        }
        d.set_item("incumbent_node", res.incumbent_node.map(pack_child).transpose()?)?;
        let mut py_sibs = Vec::with_capacity(res.siblings.len());
        if compact {
            for (s, held) in res.siblings.drain(..).zip(sibling_boxes) {
                py_sibs.push(pack_compact(s, held)?);
            }
        }
        for s in res.siblings {
            py_sibs.push(pack_child(s)?);
        }
        d.set_item("siblings", py_sibs)?;
        match res.continuation {
            Some((c, hot)) => {
                let child = match next_box {
                    Some(held) => pack_compact(c, held)?,
                    None => pack_child(c)?,
                };
                d.set_item("continuation", (child, hot))?
            }
            None => d.set_item("continuation", py.None())?,
        }
        match res.fallback {
            Some(fb) => {
                let pb = match fb.basis {
                    Some(b) => Some(Py::new(py, PyBasis { inner: b })?),
                    None => None,
                };
                d.set_item(
                    "fallback",
                    (
                        out(py, fb.lower),
                        out(py, fb.upper),
                        fb.bound,
                        fb.proven,
                        fb.depth,
                        fb.branch,
                        pb,
                        fb.is_timeout,
                        fb.lp_seconds,
                    ),
                )?;
            }
            None => d.set_item("fallback", py.None())?,
        }
        match res.last_x {
            Some(xv) => d.set_item("last_x", out(py, xv))?,
            None => d.set_item("last_x", py.None())?,
        }
        d.set_item("pc_obs", res.pc_obs)?;
        d.set_item("branch_stats", res.branch_stats)?;

        let mut py_farkas = Vec::with_capacity(res.farkas_proofs.len());
        for (flo, fup, fc, fr) in res.farkas_proofs {
            py_farkas.push((out(py, flo), out(py, fup), fc, out(py, fr)));
        }
        d.set_item("farkas_proofs", py_farkas)?;

        let mut py_objp = Vec::with_capacity(res.obj_proofs.len());
        for (olo, oup, oc, or) in res.obj_proofs {
            py_objp.push((out(py, olo), out(py, oup), oc, out(py, or)));
        }
        d.set_item("obj_proofs", py_objp)?;

        let mut py_ng = Vec::with_capacity(res.prop_nogoods.len());
        for (nlo, nup) in res.prop_nogoods {
            py_ng.push((out(py, nlo), out(py, nup)));
        }
        d.set_item("prop_nogoods", py_ng)?;

        let mut py_cb = Vec::with_capacity(res.conflict_boxes.len());
        for (clo, cup) in res.conflict_boxes {
            py_cb.push((out(py, clo), out(py, cup)));
        }
        d.set_item("conflict_boxes", py_cb)?;

        d.set_item("active_cuts", res.active_cuts)?;
        let mut py_cp = Vec::with_capacity(res.cut_points.len());
        for (cb, cx) in res.cut_points {
            py_cp.push((cb, out(py, cx)));
        }
        d.set_item("cut_points", py_cp)?;

        let mut py_gmi = Vec::with_capacity(res.gmi_cuts.len());
        for (gb, gcuts) in res.gmi_cuts {
            let mut glist = Vec::with_capacity(gcuts.len());
            for (gi, gc, gr, ge) in gcuts {
                glist.push((out(py, gi), out(py, gc), gr, ge));
            }
            py_gmi.push((gb, glist));
        }
        d.set_item("gmi_cuts", py_gmi)?;
        Ok(d)
    }
}

/// The lean tree's cutoff for plunges under way (`plunge::LiveCutoff`).
#[pyclass(name = "LiveCutoff", module = "jaddle._native.simplex", frozen)]
#[derive(Default)]
struct PyLiveCutoff {
    inner: Arc<plunge::LiveCutoff>,
}

#[pymethods]
impl PyLiveCutoff {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    /// Lower the cutoff, with the bound of a region that holds nothing
    /// below it. A cutoff no lower than the one held changes nothing.
    fn lower(&self, cutoff: f64, bound: f64) {
        self.inner.lower(cutoff, bound);
    }

    fn get(&self) -> (f64, f64) {
        self.inner.get()
    }
}

/// A flag that another thread sets to stop a call that runs without the GIL.
#[pyclass(name = "StopFlag", module = "jaddle._native.simplex", frozen)]
#[derive(Default)]
struct PyStopFlag {
    set: Arc<std::sync::atomic::AtomicBool>,
}

#[pymethods]
impl PyStopFlag {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn set(&self) {
        self.set.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Multi-threaded cutoff probing (Milestone 1: `_ProbeLane`). `stop`, once set,
/// ends it before the next column, as its time limit does.
///
/// Returns `(status, upper_cols, upper_vals, lower_cols, lower_vals, probed, lps, pivots)`.
#[pyfunction]
#[pyo3(signature = (
    lp,
    basis,
    lower,
    upper,
    cols,
    cutoff,
    is_int,
    roundoff,
    rc_tol,
    max_iters,
    seconds,
    refresh_fixes=32,
    threads=1,
    stop=None
))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn cutoff_probe<'py>(
    py: Python<'py>,
    lp: &PyTreeLp,
    basis: &PyBasis,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    cols: &Bound<'py, PyAny>,
    cutoff: f64,
    is_int: &Bound<'py, PyAny>,
    roundoff: f64,
    rc_tol: f64,
    max_iters: usize,
    seconds: f64,
    refresh_fixes: usize,
    threads: usize,
    stop: Option<&PyStopFlag>,
) -> PyResult<(
    &'static str,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    usize,
    usize,
    usize,
)> {
    let (lo, up, c_arr, ii) = (f64s(lower)?, f64s(upper)?, ixs(cols)?, bools(is_int)?);
    let (lo_s, up_s, c_v, ii_s) = (slice(&lo), slice(&up), c_arr.view(), slice(&ii));
    let cols_vec: Vec<usize> = (0..c_v.len()).map(|k| c_v.at(k)).collect();
    let lp_arc = Arc::clone(&lp.inner);
    let basis_ref = &basis.inner;
    let stop = stop.map_or_else(Default::default, |s| Arc::clone(&s.set));

    let res = py.detach(|| {
        tree::cutoff_probe_parallel(
            lp_arc,
            basis_ref,
            lo_s,
            up_s,
            &cols_vec,
            cutoff,
            ii_s,
            roundoff,
            rc_tol,
            max_iters,
            seconds,
            refresh_fixes,
            threads,
            &stop,
        )
    });

    Ok((
        res.status,
        out(py, res.upper_cols),
        out(py, res.upper_vals),
        out(py, res.lower_cols),
        out(py, res.lower_vals),
        res.probed,
        res.lps,
        res.pivots,
    ))
}

pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTreeLp>()?;
    m.add_class::<PyBasis>()?;
    m.add_class::<PyStopFlag>()?;
    m.add_class::<PyLiveCutoff>()?;
    m.add_class::<PyConflictRows>()?;
    m.add_class::<PyCutRows>()?;
    m.add_class::<PySimplexSession>()?;
    m.add_function(wrap_pyfunction!(cutoff_probe, m)?)?;
    Ok(())
}
