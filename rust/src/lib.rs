//! `jaddle._native`: the CPU kernels of Jaddle's MIP search (bound
//! propagation, probing, Lagrangian bounds, cut separation, feasibility
//! jump and local search), one submodule per family. Each function takes
//! numpy arrays (no copies when their dtypes already match) and releases
//! the GIL while it runs.
//!
//! All of that is behind the `python` feature. Without it the crate is a
//! plain Rust library.
#![cfg_attr(not(feature = "python"), allow(dead_code, unused_imports))]

#[cfg(feature = "python")]
use pyo3::prelude::*;

#[cfg(feature = "python")]
mod batch;
mod bound;
mod common;
mod dicut;
mod jump;
mod local_search;
pub mod mps;
pub mod presolve;
mod probe;
mod propagate;
mod separate;
mod simplex;
pub mod solver;

#[cfg(feature = "python")]
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    for (name, init) in [
        ("batch", batch::init as fn(&Bound<'_, PyModule>) -> PyResult<()>),
        ("bound", bound::init),
        ("dicut", dicut::init),
        ("jump", jump::init),
        ("local_search", local_search::init),
        ("presolve", presolve::init),
        ("probe", probe::init),
        ("propagate", propagate::init),
        ("separate", separate::init),
        ("simplex", simplex::init),
        ("solver", solver::init),
    ] {
        let sub = PyModule::new(py, name)?;
        init(&sub)?;
        m.add_submodule(&sub)?;
        // `from jaddle._native import bound` and `jaddle._native.bound`.
        py.import("sys")?
            .getattr("modules")?
            .set_item(format!("jaddle._native.{name}"), &sub)?;
    }
    Ok(())
}
