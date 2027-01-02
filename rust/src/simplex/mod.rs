//! `jaddle._native.simplex`: hyper-sparse Dual Revised Simplex engine for
//! Jaddle's MIP tree (`_ProbeLane`, `_exact_strong`, `_ExactLane`, `_lean_tree`).

pub mod boxes;
pub mod dual;
pub mod lu;
pub mod matrix;
pub mod node_cuts;
pub mod plunge;
pub mod tree;

#[cfg(feature = "python")]
pub(crate) mod python;
#[cfg(feature = "python")]
pub use python::init;
