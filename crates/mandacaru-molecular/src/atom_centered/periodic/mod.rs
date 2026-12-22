//! The all-electron numerical-orbital basis on a crystal: the atom-centered grid of one cell with
//! the cell functions taken among the lattice images, Bloch sums of the basis, the lattice
//! multipole/Ewald electrostatics, and the k-point Kohn-Sham solution.
pub mod bloch;
pub mod ewald;
mod exchange;
pub mod grid;
pub mod lattice;
pub mod nonlocal;
pub mod solid;
pub mod symmetry;
pub use lattice::Cell;
pub use solid::{EmbeddingReport, Options, Output, Solid, State};
pub mod driver;
pub mod gradient;
