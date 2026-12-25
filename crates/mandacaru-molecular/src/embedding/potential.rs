//! The embedding potential `v_emb^s = F^s[gamma_A + gamma_B] - F^s[gamma_A]` and the Huzinaga
//! projector of the environment.
//!
//! `F^s[gamma]` is the Kohn-Sham Fock matrix of a density, whatever the functional puts in it:
//! the Hartree term `J[gamma^a + gamma^b]`, the exchange-correlation potential `v_xc^s`, the
//! exact-exchange `K^s` of a hybrid and the one-center terms of a PAW set. The one-body part
//! `h` cancels in the difference, so no part of the Fock build is written twice: the potential is
//! two calls of the one build the SCF itself uses.
use super::operators::{build_projector, hermitian_part, metric_roots, Matrix, ProjectorKind};
use super::partition::{weighted_trace, Partition};
use crate::real::MolecularReal;
use crate::{invalid, MolecularIntegrals};
use mandacaru_math::{linalg::eigen, Result};

/// How far (Hartree) above the highest occupied level of the whole system the projector pushes
/// an orbital of the environment at least.
const PROJECTOR_GAP: f64 = 0.5;

/// The embedding of A in B, evaluated at the partition of a converged state.
#[derive(Clone, Debug)]
pub struct EmbeddingPotential<R: MolecularReal> {
    pub functional: String,
    /// `F^s[gamma_A + gamma_B]`: the Fock matrix of the whole system, held fixed in `P_B`.
    pub fock_total: Vec<Matrix<R>>,
    /// `F^s[gamma_A]`.
    pub fock_a: Vec<Matrix<R>>,
    /// `v_emb^s = F^s[gamma_A + gamma_B] - F^s[gamma_A]`.
    pub v_emb: Vec<Matrix<R>>,
    /// The projector `P_B^s` (Huzinaga or Manby-Miller).
    pub p_b: Vec<Matrix<R>>,
    /// Which projector generated `p_b`.
    pub projector: ProjectorKind,
    /// The electronic Kohn-Sham energy of the whole system, `E[gamma_A + gamma_B]`.
    pub energy_total: R,
    /// The electronic Kohn-Sham energy of A alone, `E[gamma_A]`.
    pub energy_a: R,
    /// The level `mu` the Fock matrix is measured from in the projector: `P_B` is built from
    /// `F - mu S`.
    pub reference_level: R,
}

impl<R: MolecularReal> EmbeddingPotential<R> {
    /// Evaluate the potential and the Huzinaga projector of `partition`. `metric` is the overlap
    /// of the frame the matrices are in (the identity for the orthonormal frame).
    pub fn new(
        integrals: &MolecularIntegrals<R>,
        functional: &str,
        partition: &Partition<R>,
        metric: &Matrix<R>,
    ) -> Result<Self> {
        Self::new_with_projector(
            integrals,
            functional,
            partition,
            metric,
            ProjectorKind::Huzinaga,
        )
    }

    /// Evaluate the potential and the requested projector (`Huzinaga` or `ManbyMiller`) of
    /// `partition` for an arbitrary Hermitian positive-definite `metric`.
    pub fn new_with_projector(
        integrals: &MolecularIntegrals<R>,
        functional: &str,
        partition: &Partition<R>,
        metric: &Matrix<R>,
        projector: ProjectorKind,
    ) -> Result<Self> {
        if integrals.has_spin_orbit() {
            return Err(mandacaru_math::Error::Unsupported(
                "embedding a molecule with spin-orbit datasets is not available: the partition \
                 is collinear"
                    .into(),
            ));
        }
        let channels = partition.channels;
        let total: Vec<Matrix<R>> = (0..channels)
            .map(|c| &partition.gamma_a[c] + &partition.gamma_b[c])
            .collect();
        let (fock_total, energy_total) = integrals.kohn_sham_fock(functional, &total)?;
        let (fock_a, energy_a) = integrals.kohn_sham_fock(functional, &partition.gamma_a)?;
        if fock_total.len() != channels || fock_a.len() != channels {
            return Err(invalid(
                "the Fock build returned the wrong number of channels",
            ));
        }
        let v_emb = fock_total
            .iter()
            .zip(&fock_a)
            .map(|(t, a)| hermitian_part(&(t - a)))
            .collect();
        // Covariant reference level: in the S-orthonormal frame S^(1/2) C, the occupied projected
        // Fock matrix is S^(1/2) gamma F gamma S^(1/2), whose nonzero eigenvalues are the exact
        // occupied eigenvalues for any positive-definite metric S (reducing to gamma F gamma when
        // S = I).
        let (root, _) = metric_roots(metric)?;
        let reference = (0..channels)
            .map(|c| {
                let occupied = &root * &total[c] * &fock_total[c] * &total[c] * &root;
                eigen(hermitian_part(&occupied)).map(|(levels, _)| {
                    levels
                        .into_iter()
                        .fold(R::ZERO, |highest, level| highest.larger(level))
                })
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .fold(R::ZERO, |highest, level| highest.larger(level))
            + R::constant(PROJECTOR_GAP);
        let p_b = (0..channels)
            .map(|c| {
                hermitian_part(&build_projector(
                    projector,
                    &fock_total[c],
                    &partition.gamma_b[c],
                    metric,
                    reference,
                ))
            })
            .collect();
        Ok(Self {
            functional: functional.to_string(),
            fock_total,
            fock_a,
            v_emb,
            p_b,
            projector,
            energy_total,
            energy_a,
            reference_level: reference,
        })
    }

    /// `Tr[v_emb gamma]` over the channels (spin weight 2 for a restricted channel).
    pub fn embedding_trace(&self, density: &[Matrix<R>]) -> R {
        weighted_trace(&self.v_emb, density)
    }

    /// `Tr[P_B gamma]`: the Huzinaga residual of a density, zero when the density is orthogonal
    /// to the environment.
    pub fn projector_trace(&self, density: &[Matrix<R>]) -> R {
        weighted_trace(&self.p_b, density)
    }

    /// The constant of the embedded energy, `E[gamma_A + gamma_B] - E[gamma_A] - Tr[gamma_A v_emb]`
    /// (electronic): what a solver of A adds to the energy of its embedded Hamiltonian
    /// `h + v_emb + P_B + V_ee` to give the energy of the whole system.
    pub fn constant(&self, gamma_a: &[Matrix<R>]) -> R {
        self.energy_total - self.energy_a - self.embedding_trace(gamma_a)
    }
}
