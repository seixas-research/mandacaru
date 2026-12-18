//! The occupied orbitals of a converged state in the atomic-orbital basis.
//!
//! The state is a pair of orthonormal-frame densities `D` and the Fock matrix
//! `F` rebuilt from them. A converged state has `[F, D] = 0`; the occupied
//! orbitals are the eigenvectors of `F` within each occupation group of `D` (so a
//! degenerate partially filled shell is rotated, never re-chosen), scaled by
//! `sqrt(f_i)`, and their energy-weighted density `sum_i f_i eps_i |i><i| = F D`
//! is the Pulay weight. An aufbau state has one group (`f = 1`);
//! Fermi-Dirac occupations add one group per fractional value. At fixed
//! occupations the fixed-density formula is the derivative of the Mermin free
//! energy `E - width S`, which the SCF minimizes.
use crate::paw::gradient::Occupied;
use crate::real::MolecularReal;
use crate::{invalid, MeanField, MolecularIntegrals};
use mandacaru_math::{linalg::real_eigen, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// Largest element of `(1 - D) F D` the state may have: the envelope theorem
/// is exact at zero and linear in it otherwise.
pub(crate) fn stationarity_limit(float32: bool) -> f64 {
    // Measured: 5e-11 (water, default tolerance) to 1e-7 (a synthetic H2 at a 1e-6
    // tolerance) in float32 with the spheres' linear terms; 1e-13 and below in float64. The
    // spheres' exact exchange-correlation is a float32 sum over the sphere's nodes (its potential
    // and its Hessian agree with float64 to float32 accuracy of their scale only,
    // `paw_onecenter_xc`), and the same H2 state reaches 1.25e-5; the limit is eight times that.
    if float32 {
        1e-4
    } else {
        1e-6
    }
}

/// Distance (float64) within which two occupations of a state are one: the eigenvalues of its
/// density are exact to about 1e-13, so a separate fractional occupation is never merged.
const OCCUPATION_RESOLUTION: f64 = 1e-10;

pub(super) struct Frame<R: MolecularReal = f64> {
    pub orbitals: Vec<Occupied<R>>,
    pub stationarity: f64,
}
fn real<R: MolecularReal>(matrix: &DMatrix<Complex<R>>) -> DMatrix<R> {
    matrix.map(|v| v.re)
}
pub(super) fn occupied<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    state: &MeanField<R>,
    fock: &[DMatrix<Complex<R>>],
) -> Result<Frame<R>> {
    let m = integrals.m();
    let restricted = state.method == mandacaru_models::spin::SpinRep::Restricted;
    let float32 = integrals.precision() == mandacaru_math::storage::Precision::Float32;
    let limit = stationarity_limit(float32);
    let mut orbitals = Vec::new();
    let mut stationarity = 0f64;
    for (spin, f) in fock.iter().enumerate() {
        let count = if restricted {
            state.particles[0]
        } else {
            state.particles[spin]
        };
        if count == 0 {
            continue;
        }
        let density = real(&state.densities[spin]);
        let half = R::constant(0.5);
        let (values, vectors) = real_eigen((&density + density.transpose()) * half)?;
        // Occupation groups of the density (ascending eigenvalues): an aufbau state has one,
        // its eigenvalues 1; an ensemble adds the degenerate shell's shared value. Each group
        // must be one of the state's own occupations, and no eigenvalue may lie between them.
        // Occupations are told apart to the density's own accuracy, not to the stationarity
        // limit: a frontier tail of 1e-7 (water's 3 mHa gap at the default width) is an
        // occupation of its own, the empty orbitals do not join it, and the full ones stay at 1.
        let resolution = R::constant(if float32 {
            limit
        } else {
            OCCUPATION_RESOLUTION
        });
        let occupations = &state.occupations[if restricted { 0 } else { spin }];
        let mut levels: Vec<R> = occupations
            .iter()
            .copied()
            .filter(|&o| o > resolution)
            .collect();
        levels.sort_by(|a, b| a.total_order(*b));
        levels.dedup_by(|a, b| (*a - *b).mag() <= resolution);
        let mut groups: Vec<(R, Vec<usize>)> = levels.iter().map(|&o| (o, vec![])).collect();
        for (j, &value) in values.iter().enumerate() {
            match groups
                .iter_mut()
                .find(|(o, _)| (value - *o).mag() <= resolution)
            {
                Some((_, members)) => members.push(j),
                None if value.mag() <= resolution => {}
                None => {
                    return Err(invalid(
                        "the density of the state is not built from its occupations",
                    ))
                }
            }
        }
        let expected: R = occupations.iter().fold(R::ZERO, |a, &o| a + o);
        let held: R = groups.iter().fold(R::ZERO, |a, (o, members)| {
            a + *o * R::constant(members.len() as f64)
        });
        if (held - expected).mag() > R::constant(limit * m as f64)
            || (expected - R::constant(count as f64)).mag() > R::constant(limit)
        {
            return Err(invalid(
                "the density of the state is not built from its occupations",
            ));
        }
        let fock = real(f);
        let fock = (&fock + fock.transpose()) * half;
        // [F, D] = 0 makes F block-diagonal across occupation groups, and F is diagonalized
        // inside each group. The stationarity is the commutator itself, which does not depend on
        // how the density's eigenvectors split groups whose occupations differ by a small tail
        // (a group of 1 - 1e-7 against one of 1 is resolved only to rounding over 1e-7).
        let commutator = &fock * &density - &density * &fock;
        let worst = commutator.iter().fold(R::ZERO, |a, v| a.larger(v.mag()));
        stationarity = stationarity.max(worst.report());
        if stationarity > limit {
            return Err(invalid(format!(
                "the SCF state is not stationary: [F, D] reaches {stationarity:.2e}, above the {limit:.0e} that its precision allows"
            )));
        }
        for (occupation, members) in groups {
            if members.is_empty() {
                continue;
            }
            let space = DMatrix::from_fn(m, members.len(), |r, c| vectors[(r, members[c])]);
            let block = space.transpose() * &fock * &space;
            let (energies, rotation) = real_eigen((&block + block.transpose()) * half)?;
            let rotated = &integrals.lowdin * (&space * rotation);
            // A fractional orbital enters as `sqrt(f) a` with the channel's whole weight: every
            // term quadratic in the orbitals (density, kinetic, projections, `W`) then carries
            // `f`, and the exchange pairs of a hybrid `f_i f_j`, as the energy has them. An
            // integer orbital is unchanged.
            let degeneracy = R::constant(if restricted { 2. } else { 1. });
            let scale = occupation.root();
            for (i, energy) in energies.into_iter().enumerate() {
                orbitals.push(Occupied {
                    spin,
                    weight: degeneracy,
                    energy,
                    w_weight: degeneracy * energy,
                    ao: rotated.column(i).iter().map(|v| scale * *v).collect(),
                });
            }
        }
    }
    Ok(Frame {
        orbitals,
        stationarity,
    })
}
