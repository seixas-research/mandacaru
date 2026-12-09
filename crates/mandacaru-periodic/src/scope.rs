//! The scope of the crystal's analytic derivatives, one list for the force and the stress.
//! [`forces`] and [`stress`] refuse a crystal the engines do not differentiate,
//! from the crystal itself; [`check_request`] is the provider-level guard both engines run on
//! the request of any provider (the crystal's or a test's).
//!
//! What is refused, in this order (a crystal with two faults raises the first):
//! - an unknown functional ([`check_request`]);
//! - a DFT+U hybrid that is a spinor ([`require_hubbard_hybrid_scope`]);
//! - a hybrid without the PAW spheres of its sites block;
//! - more than two spin channels;
//! - a k mesh reduced by space-group symmetry whose operations the snapshot does not carry
//!   ([`reduced_mesh`]; with them the engines average the k-sum over the group).
//!
//! A DFT+U crystal, a collinear spin-polarized crystal and a spinor, magnetic or not, hybrid or
//! not, are differentiated; with a hybrid the +U layer is differentiated for the collinear
//! crystal (one or two spin channels, the whole mesh, its time-reversal half or the space-group
//! wedge).
use crate::gradient::scf::{is_reduced, reduced_mesh, request, require_hubbard_hybrid_scope};
use crate::gradient::Request;
use crate::Crystal;
use mandacaru_math::{Error, Real, Result};
use mandacaru_models::hubbard_request::Use;

/// The derivative a scope is asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Derivative {
    Force,
    Stress,
}

impl Derivative {
    fn refusal(self, what: &str) -> Error {
        Error::Unsupported(match self {
            Derivative::Force => format!("crystal forces are not available for {what}"),
            Derivative::Stress => {
                format!("the analytic crystal stress is not available for {what}")
            }
        })
    }
    fn hubbard_scope(self) -> Use {
        match self {
            Derivative::Force => Use::CrystalForce,
            Derivative::Stress => Use::CrystalStress,
        }
    }
}

/// Refuses a crystal whose analytic forces the engine does not differentiate (module docs).
pub fn forces<R: Real>(c: &Crystal<R>) -> Result<()> {
    require(c, Derivative::Force)
}

/// Refuses a crystal whose analytic stress the engine does not differentiate (module docs).
pub fn stress<R: Real>(c: &Crystal<R>) -> Result<()> {
    require(c, Derivative::Stress)
}

fn require<R: Real>(c: &Crystal<R>, derivative: Derivative) -> Result<()> {
    check_request(&request(c), derivative)?;
    require_hubbard_hybrid_scope(c, derivative.hubbard_scope())?;
    if c.screened_exchange()?.is_some() && c.hybrid.is_none() {
        return Err(
            derivative.refusal("a hybrid crystal without the PAW spheres of its sites block")
        );
    }
    if c.spins != 1 && c.spins != 2 {
        return Err(Error::Invalid(format!(
            "crystal spin channel count must be 1 or 2, got {}",
            c.spins
        )));
    }
    if is_reduced(c) {
        reduced_mesh(c).map_err(|cause| derivative.refusal(&cause))?;
    }
    Ok(())
}

/// The provider-level guard of both engines: an unknown functional raises. Every known
/// functional is differentiated (a meta-GGA through its kinetic-density terms, spinor included; rVV10 needs no term
/// of its own: its kernel depends on the positions only through the density, and its partials join
/// the semilocal ones in `v_xc`, which the Local and core terms contract). Single-precision
/// crystals widen their per-k orbital samples to float64 on the fly during contraction.
pub fn check_request(request: &Request, _derivative: Derivative) -> Result<()> {
    mandacaru_models::functional(&request.functional)?;
    Ok(())
}
