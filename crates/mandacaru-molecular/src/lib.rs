//! All-electron molecular engine. Atomic units and physicists' ERI notation.
pub mod active;
mod active_spinor;
pub mod bloch_path;
pub mod cholesky_force;
pub mod correlation;
pub mod dft;
pub mod double_factorized;
mod exchange_pieces;
pub mod excitations;
pub mod forces;
pub mod frame;
mod growing_rows;
pub mod hubbard;
pub mod hubbard_response;
pub mod integrals;
pub mod irreps;
pub mod kramers_frame;
pub mod local_correlation;
pub mod multipoles;
pub mod observables;
pub mod occupation;
pub mod paw;
pub mod paw_forces;
pub mod periodic;
pub mod point_group;
pub mod real;
pub mod realtime;
pub mod scf;
mod shared_cholesky;
pub mod spectral;
pub mod spinor_dft;
pub mod spinor_factorized;
mod spinor_irreps;
mod spinor_terms;
pub mod symmetry;
mod terms;
pub mod transform;
pub mod two_body;
pub mod variational_gradient;
pub use exchange_pieces::ExchangePieces;
pub use integrals::MolecularIntegrals;
use mandacaru_math::Error;
use mandacaru_math::SpatialGrid;
pub use scf::{FockBlocking, MeanField, ProjectionGroup, ScfOptions};
pub use shared_cholesky::SharedCholesky;
pub fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}
