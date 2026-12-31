//! `jaddle._native`: the CPU kernels of Jaddle's MIP search (bound
//! propagation, probing, Lagrangian bounds, cut separation, feasibility
//! jump and local search), one submodule per family. Each function takes
//! numpy arrays (no copies when their dtypes already match) and releases
//! the GIL while it runs.

use pyo3::prelude::*;

mod batch;
mod bound;
mod common;
mod dicut;
mod jump;
mod local_search;
mod presolve;
mod probe;
mod propagate;
mod separate;
mod simplex;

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
