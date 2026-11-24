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
pub mod kramers_frame;
pub mod local_correlation;
pub mod multipoles;
pub mod observables;
pub mod occupation;
pub mod pair_leaves;
mod paw_forces;
pub mod periodic;
pub mod realtime;
pub mod response;
pub mod scf;
pub mod spinor_dft;
pub mod spinor_factorized;
pub mod symmetry;
pub mod transform;
pub mod variational_gradient;
use crate::math::SpatialGrid;
use crate::Error;
pub use exchange_pieces::ExchangePieces;
pub use integrals::MolecularIntegrals;
pub use scf::{MeanField, ScfOptions};
pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}
