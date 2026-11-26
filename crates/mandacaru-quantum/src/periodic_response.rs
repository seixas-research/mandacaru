//! Central-difference forces for periodic quantum (VQE / ADAPT-VQE) methods.
use mandacaru_math::{Error, Result};

fn invalid(msg: &str) -> Error {
    Error::Invalid(msg.into())
}

/// Results of a periodic quantum forces calculation.
#[derive(Clone, Debug)]
pub struct QuantumForces {
    /// Force per atom in Hartree/Bohr: F_ia.
    pub forces: Vec<[f64; 3]>,
    /// Calculation scheme ("Central-finite-difference").
    pub scheme: &'static str,
}

/// The central-difference step (Bohr) of a crystal force: each atom moves by plus and minus this
/// along each axis, and the force is the difference of the two energies over twice the step.
pub const FORCE_STEP: f64 = 1e-3;

/// Computes periodic quantum forces using the central finite difference algorithm.
///
/// `energies_plus[atom][axis]` is E(R_{atom, axis} + h),
/// `energies_minus[atom][axis]` is E(R_{atom, axis} - h).
///
/// F_{atom, axis} = - (E(+) - E(-)) / (2 * h).
pub fn periodic_quantum_forces_fd(
    energies_plus: &[[f64; 3]],
    energies_minus: &[[f64; 3]],
    h: f64,
) -> Result<QuantumForces> {
    if h <= 0. || !h.is_finite() {
        return Err(invalid("displacement step h must be positive and finite"));
    }
    if energies_plus.len() != energies_minus.len() {
        return Err(invalid(
            "energies_plus and energies_minus must have same atom count",
        ));
    }
    let n_atoms = energies_plus.len();
    let mut forces = Vec::with_capacity(n_atoms);
    for a in 0..n_atoms {
        let mut f_atom = [0.0; 3];
        for axis in 0..3 {
            let ep = energies_plus[a][axis];
            let em = energies_minus[a][axis];
            if !ep.is_finite() || !em.is_finite() {
                return Err(invalid(
                    "non-finite energy encountered in finite difference force",
                ));
            }
            f_atom[axis] = -(ep - em) / (2.0 * h);
        }
        forces.push(f_atom);
    }
    Ok(QuantumForces {
        forces,
        scheme: "Central-finite-difference",
    })
}
