//! Periodic engine and portable crystal snapshots. Atomic units throughout.
pub mod analysis;
pub mod atom_scf;
pub mod berry;
pub mod bloch_mesh;
mod derivative_terms;
pub mod description;
pub mod elastic;
pub mod electric_field;
pub mod electrochemistry;
pub mod ewald;
pub mod exchange_state;
pub mod fatbands;
pub mod fields;
pub mod finite_size;
pub mod fock_at;
pub mod gradient;
pub mod gw;
pub mod hubbard;
pub mod hubbard_gradient;
pub mod hubbard_response;
pub mod hubbard_symmetry;
pub mod hubbard_table;
pub mod hybrid_gradient;
pub mod hybrid_setup;
pub mod input;
pub mod irreps;
mod kept_bands;
pub mod kpath;
pub mod node_map;
pub mod optics;
pub mod pairing;
pub mod plane_waves;
pub mod point_group;
mod projector_carry;
pub mod ranks;
pub mod real;
pub mod response;
pub mod response_scf;
pub mod scope;
pub mod screened_augmentation;
pub mod screened_exchange;
pub mod screened_onecenter;
pub mod screening;
pub mod setup;
pub mod solvation;
pub mod solver;
pub mod space_group;
pub mod spectrum;
pub mod sphere_hartree;
pub mod sphere_xc;
pub mod spinor;
mod star;
pub mod unfolding;
#[doc(hidden)]
pub use star::ImageCensus;
pub mod stress;
pub mod stress_terms;
mod terms;
pub mod tetrahedron;
pub mod unfold;
pub mod wannier;
use mandacaru_math::Error;
/// The bytes of one block of a streamed sum: the arrays of a block of the mesh of a Pulay or
/// strain pass, of the k-points one call of the setup forms at once, and of the points of a
/// sphere table's chunk. Every sum over such blocks is cut where the block ends, so the value is a
/// function of the problem alone: no context's memory limit may change it.
pub(crate) const BLOCK_BYTES: usize = 256 << 20;
pub fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}
pub use hubbard_response::{hubbard_response, PeriodicProbe, ResponseResult};
pub use input::{Crystal, KPoint};
pub use ranks::{Distributed, SharedState};
pub use solver::{Eigensolver, Options, PeriodicResult, ScfAlgorithm};
