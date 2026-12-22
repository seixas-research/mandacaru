//! The ground state of a crystal in a basis of plane waves (the PAW method of the crystal's own
//! dataset, over the medium of [`crate::setup::medium`]).
//!
//! The Kohn-Sham problem of one k-point is `H c = e S c` in the plane waves `exp(i (k + G) . r)
//! / sqrt(Omega)` with `|k + G|^2 / 2 <= E_cut`:
//!
//! ```text
//! S = 1 + P dS P^H
//! H = T + v(r) + P (D_ion + sum_a w_a B_a) P^H
//! ```
//!
//! the operators of the orbital crystal with the orbitals replaced by plane waves. `P[G, (a, i,
//! l, m)] = <chi_G | p_(a,i,l,m)>` is the projection of the plane wave on the projector, from the
//! reciprocal tables of the record ([`mandacaru_paw::reciprocal_tables`]); `dS`, `D_ion` and the
//! multipole blocks `B_a` are the crystal's own ([`crate::setup::PeriodicSetup::operators`],
//! `Crystal::blocks`); `v(r)` is the local potential of the SCF (the electrostatics of the
//! pseudo density and the compensation moments, the exchange-correlation potential) plus the
//! short-range part of the ionic potential on the grid, which the orbital crystal integrates on
//! spheres. The energy is the orbital crystal's: the one-body part `sum f <psi| T + V_sr + P D_ion
//! P^H |psi>`, the electrostatics, the exchange-correlation and the constants of the medium.
//!
//! The k mesh is the medium's: whole, halved by time reversal, or reduced by the symmetry of the
//! crystal. A reduced mesh is completed by the group average of the density (`sym_field`), of the
//! moments (`qsym`), of the forces and of the stress.

mod bands;
mod basis;
mod density;
mod exchange;
mod fields;
mod forces;
mod gather;
mod guess;
mod operator;
mod projectors;
mod scf;
mod spinor;
mod stars;
mod state;
mod stress;

pub use bands::{bands, bands_on, Ground, PathBands};
pub use basis::{cutoff_widths, fitting_shape, Basis};
pub use density::{Accumulator, States};
pub use exchange::{
    build as build_exchange, build_at as build_exchange_at, build_on as build_exchange_on,
    forces as exchange_forces, one_center_terms as exchange_one_center, Divergence, Fock, Occupied,
    Targets,
};
pub use fields::{orbital_density, total_density, Field};
pub use operator::KOperator;
pub use projectors::{species_tables, species_tables_in, Projections};
pub use scf::{solve, solve_from, solve_from_on, solve_on, PlaneWaveResult, Request, Start};
pub use spinor::{SpinOrbit, SpinorOperator};
pub use state::{load_state, save_state, save_state_on};
pub use stress::STRESS_CUTOFF;
