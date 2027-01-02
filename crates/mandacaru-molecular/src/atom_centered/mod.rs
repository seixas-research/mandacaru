//! Atom-centered integration of an all-electron numerical-orbital basis: radial and angular rules
//! per atom, a smooth partition of space among the atoms, a partitioned-multipole Hartree
//! potential, and the one- and two-electron integrals by quadrature on that grid. The route of
//! `basis="NAO"`; the uniform grid of the other bases does not resolve a nuclear cusp.
pub mod angular;
pub mod double_group;
pub mod engine;
pub mod exchange;
pub(crate) mod exchange_energy;
pub(crate) mod exchange_sweep;
pub mod frame;
pub mod gradient;
pub mod grid;
pub mod groups;
pub mod hartree;
pub mod kernel;
pub(crate) mod kohn_sham;
pub mod nonlocal;
pub mod nonlocal_curve;
pub mod nonlocal_kernel;
pub(crate) mod pair_classes;
pub mod partition;
pub mod periodic;
pub(crate) mod quadrature;
pub mod radial;
pub(crate) mod ri;
pub(crate) mod ri_gradient;
pub(crate) mod ri_local;
pub mod screened;
pub(crate) mod spinor;
pub mod spinor_curve;
pub(crate) mod spinor_exchange;
pub(crate) mod spinor_gradient;
pub mod spinor_meta;
pub mod spinor_so;
pub use engine::Engine;
pub use grid::{Grid, Level};
