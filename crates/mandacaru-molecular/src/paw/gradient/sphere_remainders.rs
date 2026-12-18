//! The nuclear gradient of the spheres' exact Hartree and exchange-correlation remainders
//! ([`crate::sphere_terms`]), `sphere_remainders/projection`: the energy depends on the atoms
//! through the projections `x = Q^T c` of the occupied orbitals only, and its derivative with
//! respect to them is `2 f O x` with the operator `O = dE/dP` at the converged projected matrix of
//! the atom (as the frozen one-body matrix contributes `2 f K x`).
//!
//! The force is bilinear in the density and the operators: [`operator_force`] contracts any
//! symmetric density (its eigenvectors with signed weights) with operators it is given, which is
//! how the excited-state Lagrangian takes its explicit derivative along a density direction
//! (`excitations::gradient`): the operators of the shifted density, and the density itself.
use super::{projections, Occupied};
use crate::{real::MolecularReal, MolecularIntegrals};
use mandacaru_math::Result;
use nalgebra::{DMatrix, DVector};

/// The spheres' operators `O_s = dE/dP_s` of every atom and spin, in each atom's projector layout:
/// `[atom][spin]`.
pub(crate) type Operators<R> = Vec<Vec<DMatrix<R>>>;

/// The collinear Kohn-Sham gradient of the sphere remainders, or `None` for a molecule without
/// them. `unrestricted` is whether the state carries two spin channels.
pub(super) fn projection_force<R: MolecularReal>(
    setup: &super::Setup,
    integrals: &MolecularIntegrals<R>,
    occupied: &[Occupied<R>],
    projected: &[Vec<DVector<R>>],
    samples: &[[DMatrix<R>; 3]],
    (unrestricted, functional): (bool, &str),
) -> Result<Option<Vec<R>>> {
    let Some(spheres) = integrals
        .corrections
        .as_ref()
        .and_then(|c| c.spheres.as_ref())
    else {
        return Ok(None);
    };
    let spins = if unrestricted { 2 } else { 1 };
    let mut pi: Vec<Vec<DVector<R>>> = Vec::with_capacity(setup.atoms.len());
    for (atom, &s) in setup.atoms.iter().enumerate() {
        let size = setup.species_terms[s].projectors.len();
        let orbitals: Vec<(usize, R, &DVector<R>)> = occupied
            .iter()
            .zip(&projected[atom])
            .map(|(o, x)| (o.spin, o.weight, x))
            .collect();
        let operators =
            spheres.atom_operators(&integrals.context, functional, atom, spins, &orbitals)?;
        pi.push(
            occupied
                .iter()
                .zip(&projected[atom])
                .map(|(o, x)| match operators.get(o.spin) {
                    Some(operator) if o.weight != R::ZERO => {
                        operator * x * (R::constant(2.) * o.weight)
                    }
                    _ => DVector::zeros(size),
                })
                .collect(),
        );
    }
    Ok(Some(projections::force(integrals, occupied, samples, &pi)))
}

/// The derivative samples of the projections ([`operator_force`] takes them, so a caller that
/// contracts many densities forms them once).
pub(crate) fn derivative_samples<R: MolecularReal>(
    setup: &super::Setup,
    integrals: &MolecularIntegrals<R>,
) -> Result<Vec<[DMatrix<R>; 3]>> {
    projections::derivative_samples(setup, integrals)
}

/// The nuclear gradient `sum_a O_a : d(Q_a^T X Q_a)/dR` of the operators `operators` contracted
/// with the symmetric density `X = sum_j f_j a_j a_j^T` of `occupied` (signed weights `f_j`, the
/// raw-AO vectors `a_j`): the sphere force at a fixed density and fixed operators.
pub(crate) fn operator_force<R: MolecularReal>(
    setup: &super::Setup,
    integrals: &MolecularIntegrals<R>,
    occupied: &[Occupied<R>],
    operators: &Operators<R>,
    samples: &[[DMatrix<R>; 3]],
) -> Result<Vec<R>> {
    let (_, projected) = projections::project(setup, integrals, occupied)?;
    let pi: Vec<Vec<DVector<R>>> = operators
        .iter()
        .zip(&projected)
        .map(|(operator, x)| {
            occupied
                .iter()
                .zip(x)
                .map(|(o, x)| match operator.get(o.spin) {
                    Some(operator) if o.weight != R::ZERO => {
                        operator * x * (R::constant(2.) * o.weight)
                    }
                    _ => DVector::zeros(x.len()),
                })
                .collect()
        })
        .collect();
    Ok(projections::force(integrals, occupied, samples, &pi))
}

/// The nuclear gradient of the sphere remainders of a spinor state at its AO-frame density `d_ao`
/// (`2 ao x 2 ao`, alpha block first), or `None` for a molecule without them. The energy depends
/// on the atoms through the projected Pauli channels `P_c = C^T Re(D_c) C` of every atom
/// (`C` the AO projections), so `dE/dC = 2 sum_c Re(D_c) C O_c` with the operators `O_c = dE/dP_c`
/// of [`crate::sphere_terms::MolecularSpheres::atom_pauli`].
pub(crate) fn spinor_force<R: MolecularReal>(
    setup: &super::Setup,
    integrals: &MolecularIntegrals<R>,
    d_ao: &DMatrix<num_complex::Complex<R>>,
    functional: &str,
) -> Result<Option<Vec<R>>> {
    let Some(spheres) = integrals
        .corrections
        .as_ref()
        .and_then(|c| c.spheres.as_ref())
    else {
        return Ok(None);
    };
    let ao = setup.basis.orbitals.len();
    if d_ao.shape() != (2 * ao, 2 * ao) {
        return Err(mandacaru_math::Error::Invalid(
            "the spinor sphere force needs a 2m x 2m AO-frame density".into(),
        ));
    }
    let channels: [DMatrix<R>; 4] = std::array::from_fn(|c| {
        mandacaru_models::noncollinear::component(d_ao, ao, c).map(|z| z.re)
    });
    let (projections_c, _) = projections::project::<R>(setup, integrals, &[])?;
    let samples = projections::derivative_samples(setup, integrals)?;
    let mut operators: Vec<[DMatrix<R>; 4]> = Vec::with_capacity(projections_c.len());
    for (atom, c) in projections_c.iter().enumerate() {
        let c = c.map(R::constant);
        let p: [DMatrix<R>; 4] = std::array::from_fn(|k| c.transpose() * &channels[k] * &c);
        let (_, _, ops) = spheres.atom_pauli(&integrals.context, functional, atom, &p)?;
        operators.push(ops);
    }
    Ok(Some(spinor_operator_force(
        integrals,
        &projections_c,
        &samples,
        &channels,
        &operators,
    )))
}

/// `sum_a sum_c O_{a,c} : d(C_a^T D_c C_a)/dR` for the AO-frame real channel matrices `channels`
/// (`D_c`) and operators `operators[atom][c]`: the spinor sphere force at fixed density and
/// operators.
fn spinor_operator_force<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    projections_c: &[DMatrix<f64>],
    samples: &[[DMatrix<R>; 3]],
    channels: &[DMatrix<R>; 4],
    operators: &[[DMatrix<R>; 4]],
) -> Vec<R> {
    let mut pi: Vec<Vec<DVector<R>>> = Vec::with_capacity(projections_c.len());
    for (c, ops) in projections_c.iter().zip(operators) {
        let c = c.map(R::constant);
        let mut gamma = DMatrix::<R>::zeros(c.nrows(), c.ncols());
        for k in 0..4 {
            gamma += &channels[k] * &c * &ops[k] * R::constant(2.);
        }
        pi.push(
            (0..c.nrows())
                .map(|mu| DVector::from_iterator(c.ncols(), gamma.row(mu).iter().copied()))
                .collect(),
        );
    }
    let basis = super::hubbard::unit_basis::<R>(integrals.m());
    projections::force(integrals, &basis, samples, &pi)
}

/// The spinor sphere force at the fixed AO-frame density `d_ao` (`2 ao x 2 ao`) with the operators
/// `operators[atom][c]` it is given (not those of `d_ao`): the explicit derivative of the spinor
/// Lagrangian along a density direction takes the operators of the shifted density.
pub(crate) fn spinor_operator_force_at<R: MolecularReal>(
    setup: &super::Setup,
    integrals: &MolecularIntegrals<R>,
    d_ao: &DMatrix<num_complex::Complex<R>>,
    operators: &[[DMatrix<R>; 4]],
) -> Result<Vec<R>> {
    let ao = setup.basis.orbitals.len();
    if d_ao.shape() != (2 * ao, 2 * ao) {
        return Err(mandacaru_math::Error::Invalid(
            "the spinor sphere force needs a 2m x 2m AO-frame density".into(),
        ));
    }
    let channels: [DMatrix<R>; 4] = std::array::from_fn(|c| {
        mandacaru_models::noncollinear::component(d_ao, ao, c).map(|z| z.re)
    });
    let (projections_c, _) = projections::project::<R>(setup, integrals, &[])?;
    let samples = projections::derivative_samples(setup, integrals)?;
    Ok(spinor_operator_force(
        integrals,
        &projections_c,
        &samples,
        &channels,
        operators,
    ))
}
