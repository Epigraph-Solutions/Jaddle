//! `jaddle._native.solver`: the native search for `jaddle.native_mip`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::conflicts::{proof, Within};
use super::cliques::{ConflictGraph, RowsOf, binaries};
use super::search::{Event, Options, solve};
use super::separators::{Cut, select};
use crate::common::*;
use crate::presolve::Arrays;

/// Solves `min cost·x + offset, row_lower <= A x <= row_upper, lower <= x <=
/// upper` (`A` in CSR, its columns sorted). `line(text)` takes the log, and
/// `incumbent(x, objective, bound, nodes, seconds, source)` each better point;
/// both are called on this thread, which also sees Ctrl-C.
#[pyfunction]
#[pyo3(signature = (
    indptr, indices, data, row_lower, row_upper, lower, upper, cost, integer, offset, *,
    threads, seconds, max_nodes, rel_gap, abs_gap, int_tol, feas_tol, presolve, cuts, heuristics, verbose,
    cutoff=None, start=None, line=None, incumbent=None
))]
#[allow(clippy::too_many_arguments)]
fn solve_mip<'py>(
    py: Python<'py>,
    indptr: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
    data: &Bound<'py, PyAny>,
    row_lower: &Bound<'py, PyAny>,
    row_upper: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    cost: &Bound<'py, PyAny>,
    integer: &Bound<'py, PyAny>,
    offset: f64,
    threads: usize,
    seconds: Option<f64>,
    max_nodes: Option<usize>,
    rel_gap: f64,
    abs_gap: f64,
    int_tol: f64,
    feas_tol: f64,
    presolve: u32,
    cuts: bool,
    heuristics: bool,
    verbose: bool,
    cutoff: Option<f64>,
    start: Option<&Bound<'py, PyAny>>,
    line: Option<&Bound<'py, PyAny>>,
    incumbent: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (ptr, idx) = (ixs(indptr)?, ixs(indices)?);
    let (ptr, idx) = (ptr.view(), idx.view());
    let copy = |v: &Bound<'py, PyAny>| -> PyResult<Vec<f64>> { Ok(slice(&f64s(v)?).to_vec()) };
    let given = Arrays {
        ptr: (0..ptr.len()).map(|k| ptr.at(k)).collect(),
        idx: (0..idx.len()).map(|k| idx.at(k) as u32).collect(),
        val: copy(data)?,
        row_lower: copy(row_lower)?,
        row_upper: copy(row_upper)?,
        lower: copy(lower)?,
        upper: copy(upper)?,
        cost: copy(cost)?,
        integer: slice(&bools(integer)?).to_vec(),
        offset,
    };
    let (m, n) = (given.row_lower.len(), given.cost.len());
    let fits = given.ptr.len() == m + 1
        && given.ptr.windows(2).all(|w| w[0] <= w[1])
        && given.ptr.last() == Some(&given.val.len())
        && given.idx.len() == given.val.len()
        && given.row_upper.len() == m
        && [given.lower.len(), given.upper.len(), given.integer.len()] == [n; 3]
        && given.idx.iter().all(|&j| (j as usize) < n);
    if !fits {
        return Err(PyValueError::new_err("the arrays do not fit together"));
    }
    let options = Options {
        threads: threads.max(1),
        seconds: seconds.unwrap_or(f64::INFINITY),
        max_nodes: max_nodes.unwrap_or(usize::MAX),
        rel_gap,
        abs_gap,
        int_tol,
        feas_tol,
        presolve,
        cuts,
        heuristics,
        cutoff,
        verbose,
        start: start.map(copy).transpose()?,
    };
    let stop = Arc::new(AtomicBool::new(false));
    let (sender, events) = channel();
    let mut failed: Option<PyErr> = None;
    let outcome = std::thread::scope(|scope| {
        let (stop, options) = (&stop, &options);
        let search = scope.spawn(move || solve(given, options, stop, Some(&sender)));
        // The channel closes when the search ends.
        loop {
            let event = match events.recv_timeout(Duration::ZERO) {
                Err(RecvTimeoutError::Timeout) => {
                    // The receiver is not `Sync`: it stays here, without the GIL.
                    struct Here<T>(T);
                    unsafe impl<T> Send for Here<T> {}
                    let held = Here(&events);
                    py.detach(move || {
                        let held = held;
                        held.0.recv_timeout(Duration::from_millis(50))
                    })
                }
                event => event,
            };
            let told = match event {
                Ok(Event::Line(text)) => line.map(|f| f.call1((text,))).transpose(),
                Ok(Event::Incumbent { x, objective, bound, nodes, seconds, source }) => incumbent
                    .map(|f| f.call1((out(py, x), objective, bound, nodes, seconds, source)))
                    .transpose(),
                Err(RecvTimeoutError::Timeout) => Ok(None),
                Err(RecvTimeoutError::Disconnected) => break,
            };
            if let Err(error) = told.map(|_| ()).and_then(|()| py.check_signals()) {
                // Ctrl-C ends the search with what it has; any other error is
                // the callback's, and is raised once the threads are done.
                if !error.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py) {
                    failed.get_or_insert(error);
                }
                stop.store(true, Ordering::Relaxed);
            }
        }
        py.detach(|| search.join())
    });
    if let Some(error) = failed {
        return Err(error);
    }
    let o = outcome
        .map_err(|_| PyRuntimeError::new_err("the native search panicked"))?
        .map_err(PyValueError::new_err)?;
    let c = &o.counters;
    let d = PyDict::new(py);
    d.set_item("status", o.status)?;
    d.set_item("x", o.x.map(|x| out(py, x)))?;
    d.set_item("objective", o.objective)?;
    d.set_item("bound", o.bound)?;
    d.set_item("search_bound", o.search_bound)?;
    d.set_item("nodes", o.nodes)?;
    d.set_item("open_nodes", o.open_nodes)?;
    d.set_item("unresolved_nodes", o.unresolved)?;
    d.set_item("root_bound", o.root_bound)?;
    d.set_item("points_refused", o.refused)?;
    d.set_item("start_accepted", o.start_accepted)?;
    d.set_item("presolve", o.presolve)?;
    d.set_item("presolved", o.presolved)?;
    d.set_item("seconds", o.seconds)?;
    d.set_item("lps", c.lps)?;
    d.set_item("pivots", c.pivots)?;
    d.set_item("lp_seconds", c.lp_seconds)?;
    d.set_item("strong_lps", c.strong_lps)?;
    d.set_item("strong_pivots", c.strong_pivots)?;
    d.set_item("infeasible_nodes", c.infeasible)?;
    d.set_item("leaves", c.leaves)?;
    d.set_item("lp_failures", c.failures)?;
    d.set_item("cut_rounds", c.cut_rounds)?;
    d.set_item("root_cuts", c.root_cuts)?;
    d.set_item("node_cut_rounds", c.node_cut_rounds)?;
    d.set_item("node_cuts", c.node_cuts)?;
    d.set_item("root_seconds", c.root_seconds)?;
    d.set_item("conflicts", c.conflicts)?;
    d.set_item("heuristics", c.heuristics)?;
    d.set_item("heuristic_wins", c.heuristic_wins)?;
    d.set_item("heuristic_seconds", c.heuristic_seconds)?;
    d.set_item("conflict_pruned", c.conflict_pruned)?;
    d.set_item("conflict_seconds", c.conflict_seconds)?;
    Ok(d)
}

type Lists = (Vec<Vec<i64>>, Vec<Vec<f64>>, Vec<f64>);

/// The clique cuts `x` violates, for the tests: of the rows `A x <= b` (the
/// first `n_eq` equations) over the box.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn clique_cuts<'py>(
    indptr: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
    data: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    n_eq: usize,
    integer: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    x: &Bound<'py, PyAny>,
) -> PyResult<Lists> {
    let (ptr, idx) = (ixs(indptr)?, ixs(indices)?);
    let wide = |v: &Ix| v.range(0, v.len());
    let (ptr, idx, val, b) = (wide(&ptr.view()), wide(&idx.view()), f64s(data)?, f64s(b)?);
    let (integer, lower, upper, x) = (bools(integer)?, f64s(lower)?, f64s(upper)?, f64s(x)?);
    let (lower, upper) = (slice(&lower), slice(&upper));
    let rows = RowsOf { ptr: &ptr, idx: &idx, val: slice(&val), b: slice(&b), n_eq };
    let binary = binaries(slice(&integer), lower, upper);
    let cuts = ConflictGraph::new(rows, &binary, lower, upper, 1e-6).cuts(slice(&x));
    let mut out: Lists = Default::default();
    for (idx, coef, rhs) in cuts {
        out.0.push(idx);
        out.1.push(coef);
        out.2.push(rhs);
    }
    Ok(out)
}

/// `separators::select`'s choice, for the tests: cut `k` is `coef[k] ·
/// x[idx[k]] <= rhs[k]`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn select_cuts<'py>(
    idx: Vec<Vec<i64>>,
    coef: Vec<Vec<f64>>,
    rhs: Vec<f64>,
    x: &Bound<'py, PyAny>,
    cost: &Bound<'py, PyAny>,
    integer: &Bound<'py, PyAny>,
    incumbent: Option<&Bound<'py, PyAny>>,
    most: usize,
) -> PyResult<Vec<usize>> {
    let cuts: Vec<Cut> =
        idx.into_iter().zip(coef).zip(rhs).map(|((idx, coef), rhs)| Cut { idx, coef, rhs }).collect();
    let (x, cost, integer) = (f64s(x)?, f64s(cost)?, bools(integer)?);
    let best = incumbent.map(f64s).transpose()?;
    Ok(select(&cuts, slice(&x), slice(&cost), slice(&integer), best.as_ref().map(|b| slice(b)), most))
}

/// `conflicts::proof`'s row, for the tests: `(idx, coef, offset)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn conflict_proof<'py>(
    constant: f64,
    r: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    root_lower: &Bound<'py, PyAny>,
    root_upper: &Bound<'py, PyAny>,
    cutoff: Option<f64>,
    max_nnz: usize,
) -> PyResult<Option<(Vec<u32>, Vec<f64>, f64)>> {
    let (r, lower, upper) = (f64s(r)?, f64s(lower)?, f64s(upper)?);
    let (root_lower, root_upper) = (f64s(root_lower)?, f64s(root_upper)?);
    let at = Within {
        lower: slice(&lower),
        upper: slice(&upper),
        root_lower: slice(&root_lower),
        root_upper: slice(&root_upper),
    };
    Ok(proof(constant, slice(&r), &at, cutoff, max_nnz).map(|row| (row.idx, row.coef, row.offset)))
}

/// An MPS file as `mps::read` has it, for the tests: its columns' names, the
/// objective's sign, and the arrays.
#[pyfunction]
fn read_mps<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let held = crate::mps::read(std::fs::File::open(path)?).map_err(PyValueError::new_err)?;
    let (a, d) = (held.arrays, PyDict::new(py));
    d.set_item("columns", held.columns)?;
    d.set_item("sign", held.sign)?;
    d.set_item("offset", a.offset)?;
    d.set_item("indptr", out(py, a.ptr.iter().map(|&p| p as i64).collect()))?;
    d.set_item("indices", out(py, a.idx.iter().map(|&j| j as i64).collect()))?;
    d.set_item("integer", out(py, a.integer))?;
    for (name, v) in [
        ("data", a.val), ("row_lower", a.row_lower), ("row_upper", a.row_upper),
        ("lower", a.lower), ("upper", a.upper), ("cost", a.cost),
    ] {
        d.set_item(name, out(py, v))?;
    }
    Ok(d)
}

pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve_mip, m)?)?;
    m.add_function(wrap_pyfunction!(clique_cuts, m)?)?;
    m.add_function(wrap_pyfunction!(select_cuts, m)?)?;
    m.add_function(wrap_pyfunction!(conflict_proof, m)?)?;
    m.add_function(wrap_pyfunction!(read_mps, m)?)
}
