//! `jaddle._native.solver`: the native search for `jaddle.native_mip`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::search::{Event, Options, solve};
use crate::common::*;
use crate::presolve::Arrays;

/// Solves `min cost·x + offset, row_lower <= A x <= row_upper, lower <= x <=
/// upper` (`A` in CSR, its columns sorted). `line(text)` takes the log, and
/// `incumbent(x, objective, bound, nodes, seconds, source)` each better point;
/// both are called on this thread, which also sees Ctrl-C.
#[pyfunction]
#[pyo3(signature = (
    indptr, indices, data, row_lower, row_upper, lower, upper, cost, integer, offset, *,
    threads, seconds, max_nodes, rel_gap, abs_gap, int_tol, feas_tol, presolve, verbose,
    start=None, line=None, incumbent=None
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
    verbose: bool,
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
    Ok(d)
}

pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(solve_mip, m)?)
}
