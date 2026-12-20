//! `jaddle._native.simplex`: hyper-sparse Dual Revised Simplex engine for
//! Jaddle's MIP tree (`_ProbeLane`, `_exact_strong`, `_ExactLane`, `_lean_tree`).

pub mod dual;
pub mod lu;
pub mod matrix;
pub mod tree;

use std::sync::Arc;

use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::common::*;
use dual::{CompactBasis, SimplexSolver};
use matrix::TreeLp;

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

/// Per-worker dual simplex session holding a reusable LU factorization,
/// PFI eta stack, DSE weights, and scratch buffers.
#[pyclass(name = "SimplexSession")]
pub struct PySimplexSession {
    solver: SimplexSolver,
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
    #[new]
    fn new(lp: &PyTreeLp) -> Self {
        PySimplexSession {
            solver: SimplexSolver::new(Arc::clone(&lp.inner)),
            last_strong_farkas: Vec::new(),
        }
    }

    fn set_lp(&mut self, lp: &PyTreeLp) {
        self.solver.set_lp(Arc::clone(&lp.inner));
        self.last_strong_farkas.clear();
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
    /// Returns `(status, x, y_eq, y_ineq, basis, pivots, obj)`.
    #[pyo3(signature = (lower, upper, is_int, basis=None, max_iters=100_000, seconds=10.0))]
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
}

/// Multi-threaded cutoff probing (Milestone 1: `_ProbeLane`).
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
    threads=1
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
    m.add_class::<PySimplexSession>()?;
    m.add_function(wrap_pyfunction!(cutoff_probe, m)?)?;
    Ok(())
}
