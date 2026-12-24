//! The all-electron numerical-orbital basis on a crystal: the atom-centered grid of one cell with
//! the cell functions taken among the lattice images, Bloch sums of the basis, the lattice
//! multipole/Ewald electrostatics, and the k-point Kohn-Sham solution.
pub mod bloch;
pub mod ewald;
mod exchange;
mod ri;
mod ri_local;
mod ri_virial;
mod flip;
pub mod grid;
pub mod lattice;
pub mod nonlocal;
pub mod solid;
pub mod symmetry;
pub mod response;
pub use lattice::Cell;
pub use solid::{
    EmbeddingReport, HubbardOccupation, Options, Output, ShellGroup, Solid, SpinorState, State,
};
pub mod driver;
pub mod gradient;
pub mod spinor_gradient;
mod spinor_exchange;
