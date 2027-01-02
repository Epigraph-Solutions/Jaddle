//! `jaddle._native.solver`: the native search for `jaddle.native_mip`.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::cliques::{ConflictGraph, Limits, RowsOf, binaries};
use super::conflicts::{Within, proof};
use super::link::Link;
use super::search::{Event, Options, solve};
use super::separators::{Cut, select};
use crate::common::*;
use crate::presolve::Arrays;
use crate::simplex::python::PyBasis;

/// A line into a running `solve_mip` (`solver::link`), from any thread.
#[pyclass(name = "Link", frozen)]
struct PyLink {
    inner: Arc<Link>,
}

#[pymethods]
impl PyLink {
    #[new]
    #[pyo3(signature = (threads=0))]
    fn new(threads: usize) -> Self {
        let inner = Arc::new(Link::default());
        inner.threads.store(threads, Ordering::Relaxed);
        PyLink { inner }
    }

    fn offer(&self, x: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner.offer(slice(&f64s(x)?).to_vec());
        Ok(())
    }

    /// `coef · x[idx] <= rhs`, which must hold for every point of the model.
    fn offer_cut(&self, idx: Vec<i64>, coef: Vec<f64>, rhs: f64) -> PyResult<()> {
        if idx.len() != coef.len() {
            return Err(PyValueError::new_err("a cut's columns and coefficients must be as many"));
        }
        let mut entries: Vec<(i64, f64)> = idx.into_iter().zip(coef).collect();
        entries.sort_by_key(|entry| entry.0);
        let (idx, coef) = entries.into_iter().unzip();
        self.inner.offer_cuts(vec![Cut { idx, coef, rhs }]);
        Ok(())
    }

    /// A basis of the root LP to start from.
    fn start_from(&self, basis: &Bound<'_, PyBasis>) -> PyResult<()> {
        self.inner.start_from(basis.try_borrow()?.inner.clone());
        Ok(())
    }

    /// Passes this search's points on to `twin`'s, a search on the same model.
    fn tell(&self, twin: &Bound<'_, PyLink>) {
        self.inner.tell(&twin.get().inner);
    }

    fn park(&self, parked: bool) {
        self.inner.parked.store(parked, Ordering::Relaxed);
    }

    /// The workers to run on, up to the search's `threads`.
    fn run_on(&self, threads: usize) {
        self.inner.threads.store(threads, Ordering::Relaxed);
    }

    fn stop(&self) {
        self.inner.stop.store(true, Ordering::Relaxed);
    }
}

/// `jaddle_mip.ConflictGraph`'s cliques and edges, to separate from without
/// the GIL: clique `k` is `clique_idx[clique_ptr[k]..clique_ptr[k + 1]]`, and
/// literal `l`'s conflicts outside the cliques likewise.
#[pyclass(name = "Cliques", frozen)]
struct PyCliques {
    graph: ConflictGraph,
    columns: usize,
}

#[pymethods]
impl PyCliques {
    #[new]
    fn new(
        columns: usize, clique_ptr: &Bound<'_, PyAny>, clique_idx: &Bound<'_, PyAny>,
        edge_ptr: &Bound<'_, PyAny>, edge_idx: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let lists = |ptr: &Bound<'_, PyAny>, idx: &Bound<'_, PyAny>| -> PyResult<Vec<Vec<u32>>> {
            let (ptr, idx) = (ixs(ptr)?, ixs(idx)?);
            let (ptr, idx) = (ptr.view(), idx.view());
            let (ptr, idx) = (ptr.range(0, ptr.len()), idx.range(0, idx.len()));
            if idx.iter().any(|&l| l < 0 || l as usize >= 2 * columns)
                || ptr.windows(2).any(|w| w[0] < 0 || w[0] > w[1] || w[1] as usize > idx.len())
            {
                return Err(PyValueError::new_err("literals or pointers out of range"));
            }
            Ok(ptr
                .windows(2)
                .map(|w| idx[w[0] as usize..w[1] as usize].iter().map(|&l| l as u32).collect())
                .collect())
        };
        let edges = lists(edge_ptr, edge_idx)?;
        if edges.len() != 2 * columns {
            return Err(PyValueError::new_err("edges for each of the 2n literals are needed"));
        }
        let graph = ConflictGraph::from_parts(columns, lists(clique_ptr, clique_idx)?, edges);
        Ok(PyCliques { graph, columns })
    }

    #[allow(clippy::too_many_arguments)]
    fn cuts(
        &self, py: Python<'_>, x: &Bound<'_, PyAny>, cuts: usize, violation: f64, starts: usize,
        lift_checks: i64, round_checks: i64, mask_bytes: usize,
    ) -> PyResult<Lists> {
        let x = slice(&f64s(x)?).to_vec();
        if x.len() != self.columns {
            return Err(PyValueError::new_err("x has another number of columns"));
        }
        let limits = Limits { starts, lift_checks, round_checks, mask_bytes, cuts, violation };
        let mut out: Lists = Default::default();
        for (idx, coef, rhs) in py.detach(|| self.graph.cuts(&x, limits)) {
            out.0.push(idx);
            out.1.push(coef);
            out.2.push(rhs);
        }
        Ok(out)
    }
}

/// Solves `min cost·x + offset, row_lower <= A x <= row_upper, lower <= x <=
/// upper` (`A` in CSR, its columns sorted). `line(text)` takes the log, and
/// `incumbent(x, objective, bound, nodes, seconds, source)` each better point;
/// both are called on this thread, which also sees Ctrl-C. With a `link` it
/// also calls `cuts_found([(idx, coef, rhs), ...])`, cuts that hold for every
/// point, and `progress(bound, nodes, open, leaves)`. `stopped()` is asked at
/// least every 50 ms, and ends the search once true.
#[pyfunction]
#[pyo3(signature = (
    indptr, indices, data, row_lower, row_upper, lower, upper, cost, integer, offset, *,
    threads, seconds, max_nodes, rel_gap, abs_gap, int_tol, feas_tol, presolve, cuts, heuristics, verbose,
    cutoff=None, start=None, line=None, incumbent=None, cuts_found=None, progress=None, link=None, stopped=None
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
    cuts_found: Option<&Bound<'py, PyAny>>,
    progress: Option<&Bound<'py, PyAny>>,
    link: Option<&Bound<'py, PyLink>>,
    stopped: Option<&Bound<'py, PyAny>>,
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
    let link = link.map(|link| Arc::clone(&link.get().inner));
    let stop = link.as_ref().map_or_else(Default::default, |link| Arc::clone(&link.stop));
    let (sender, events) = channel();
    let mut failed: Option<PyErr> = None;
    let outcome = std::thread::scope(|scope| {
        let (stop, options, link) = (&stop, &options, link.as_deref());
        let search = scope.spawn(move || solve(given, options, stop, Some(&sender), link));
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
                Ok(Event::Cuts(cuts)) => cuts_found
                    .map(|f| {
                        let rows = cuts.into_iter().map(|cut| (out(py, cut.idx), out(py, cut.coef), cut.rhs));
                        f.call1((rows.collect::<Vec<_>>(),))
                    })
                    .transpose(),
                Ok(Event::Progress { bound, nodes, open, leaves }) => {
                    progress.map(|f| f.call1((bound, nodes, open, leaves))).transpose()
                }
                Err(RecvTimeoutError::Timeout) => Ok(None),
                Err(RecvTimeoutError::Disconnected) => break,
            };
            let told = told.and_then(|_| match stopped {
                Some(f) if f.call0()?.is_truthy()? => Ok(stop.store(true, Ordering::Relaxed)),
                _ => Ok(()),
            });
            if let Err(error) = told.and_then(|()| py.check_signals()) {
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
    let cuts = ConflictGraph::new(rows, &binary, lower, upper, 1e-6).cuts(slice(&x), Limits::default());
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
    m.add_class::<PyLink>()?;
    m.add_class::<PyCliques>()?;
    m.add_function(wrap_pyfunction!(solve_mip, m)?)?;
    m.add_function(wrap_pyfunction!(clique_cuts, m)?)?;
    m.add_function(wrap_pyfunction!(select_cuts, m)?)?;
    m.add_function(wrap_pyfunction!(conflict_proof, m)?)?;
    m.add_function(wrap_pyfunction!(read_mps, m)?)
}
