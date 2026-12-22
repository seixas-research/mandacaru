//! Atom-centered integration of an all-electron numerical-orbital basis: radial and angular rules
//! per atom, a smooth partition of space among the atoms, a partitioned-multipole Hartree
//! potential, and the one- and two-electron integrals by quadrature on that grid. The route of
//! `basis="NAO-AE"`; the uniform grid of the other bases does not resolve a nuclear cusp.
pub mod angular;
pub mod engine;
pub mod exchange;
pub mod grid;
pub mod hartree;
pub mod nonlocal;
pub(crate) mod kohn_sham;
pub mod partition;
pub mod periodic;
pub mod gradient;
pub mod radial;
pub mod screened;
pub(crate) mod spinor;
pub(crate) mod spinor_gradient;
pub mod spinor_so;
pub use engine::Engine;
pub use grid::{Grid, Level};
