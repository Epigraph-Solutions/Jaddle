//! Branch and bound in one call: presolve, root, tree, incumbents and the
//! way back to the given model, with no Python in it
//! (`jaddle_mip.solve(engine="native")`). `search::solve` is the entry.

pub mod cliques;
pub mod conflicts;
pub mod cuts;
pub mod heuristics;
pub mod link;
pub mod model;
pub mod queue;
pub mod search;
pub mod separators;
pub mod structure;
pub mod tree;

#[cfg(feature = "python")]
mod python;
#[cfg(feature = "python")]
pub use python::init;
