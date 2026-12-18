//! The embedded Kohn-Sham problem of the active subsystem: the SCF of A in the field of B,
//! `F_A^s[gamma] = F^s[gamma] + v_emb^s + P_B^s`, with `v_emb` and `P_B` held fixed.
//!
//! This is the DFT-in-DFT of the embedding. With the density functional of the environment also
//! describing A it must return the whole system, whatever the partition: the energy of the
//! embedded problem plus the constant of [`EmbeddingPotential::constant`] is the Kohn-Sham energy
//! of the whole molecule. It also gives the orbitals of A in which a wavefunction method
//! ([`super::hamiltonian`]) is built.
use super::operators::{hermitian_part, largest, scaled, trace_product, Matrix};
use super::partition::{Partition, SpinKind};
use super::potential::EmbeddingPotential;
use crate::real::MolecularReal;
use crate::roks::Configuration;
use crate::{MolecularIntegrals, ScfOptions};
use mandacaru_math::{linalg::eigen, Result};
use num_complex::Complex;

/// The converged embedded Kohn-Sham state of A.
#[derive(Clone, Debug)]
pub struct EmbeddedState<R: MolecularReal> {
    /// The canonical orbitals of the embedded operator per channel (columns, ascending levels).
    pub coefficients: Vec<Matrix<R>>,
    pub levels: Vec<Vec<R>>,
    pub densities: Vec<Matrix<R>>,
    /// `F_A^s` at the final density.
    pub fock: Vec<Matrix<R>>,
    /// `E_KS[gamma] + Tr[(v_emb + P_B) gamma]`: the electronic energy of A in the field of B,
    /// without the constant of the embedding.
    pub energy: R,
    pub converged: bool,
    pub iterations: usize,
    /// Electrons of A per channel.
    pub electrons: Vec<usize>,
}

impl<R: MolecularReal> EmbeddingPotential<R> {
    /// `v_emb^s + P_B^s` per channel: the one-body operator the embedding adds to `h`.
    pub fn one_body_shift(&self) -> Vec<Matrix<R>> {
        self.v_emb
            .iter()
            .zip(&self.p_b)
            .map(|(v, p)| v + p)
            .collect()
    }

    /// Solve the embedded Kohn-Sham problem of A from the core guess of the embedded operator
    /// (`h + v_emb + P_B`, no density), so that the result is a solution of the equations and not
    /// the partition handed back.
    pub fn solve(
        &self,
        integrals: &MolecularIntegrals<R>,
        partition: &Partition<R>,
        kind: SpinKind,
        options: &ScfOptions,
    ) -> Result<EmbeddedState<R>> {
        if kind == SpinKind::RestrictedOpenShell {
            return self.solve_open_shell(integrals, partition, options);
        }
        let channels = partition.channels;
        let electrons: Vec<usize> = (0..channels).map(|c| partition.electrons_a(c)).collect();
        let shift = self.one_body_shift();
        let core = integrals.kohn_sham_core();
        let weight = R::constant(if channels == 1 { 2. } else { 1. });
        let start = (0..channels)
            .map(|c| {
                eigen(integrals.fock_hermitian(hermitian_part(&(&core + &shift[c]))))
                    .map(|(_, c)| c)
            })
            .collect::<Result<Vec<_>>>()?;
        let evaluate = |d: &[Matrix<R>]| -> Result<(Vec<Matrix<R>>, R)> {
            let (mut f, mut energy) = integrals.kohn_sham_fock(&self.functional, d)?;
            for c in 0..channels {
                energy += weight * trace_product(&shift[c], &d[c]);
                f[c] += &shift[c];
            }
            Ok((f, energy))
        };
        // A cold start runs on the linearized sphere terms until it settles.
        let _cold = integrals.defer_sphere_terms();
        let run = integrals.iterate_start(&start, &electrons, None, options, None, evaluate)?;
        let (fock, energy) = evaluate(&run.densities)?;
        let mut coefficients = Vec::with_capacity(channels);
        let mut levels = Vec::with_capacity(channels);
        for f in &fock {
            let (e, c) = eigen(integrals.fock_hermitian(f.clone()))?;
            levels.push(e);
            coefficients.push(c);
        }
        Ok(EmbeddedState {
            coefficients,
            levels,
            densities: run.densities,
            fock,
            energy,
            converged: run.converged,
            iterations: run.history.len(),
            electrons,
        })
    }

    /// The restricted open-shell embedded problem of A: one orbital set, the doubly and singly
    /// occupied counts of A. The two `fock` entries and the two coefficient sets of the state are
    /// the effective Fock matrix and its orbitals.
    fn solve_open_shell(
        &self,
        integrals: &MolecularIntegrals<R>,
        partition: &Partition<R>,
        options: &ScfOptions,
    ) -> Result<EmbeddedState<R>> {
        let counts = [
            partition.electrons_a(1),
            partition.electrons_a(0) - partition.electrons_a(1),
        ];
        let shift = self.one_body_shift();
        let core = integrals.kohn_sham_core();
        let mean = (&shift[0] + &shift[1]) * Complex::new(R::constant(0.5), R::ZERO);
        let start = open_shell_start(integrals, partition, &(&core + mean), counts)?;
        let evaluate = |d: &[Matrix<R>]| -> Result<(Vec<Matrix<R>>, R)> {
            let (mut f, mut energy) = integrals.kohn_sham_fock(&self.functional, d)?;
            for c in 0..2 {
                energy += trace_product(&shift[c], &d[c]);
                f[c] += &shift[c];
            }
            Ok((f, energy))
        };
        let run = integrals.roks_iterate(&start, counts, options, Configuration::Keep, evaluate)?;
        let (fock, energy) = evaluate(&run.densities)?;
        let effective = crate::roks::effective_fock_of(&fock, &run.coefficients, counts);
        Ok(EmbeddedState {
            coefficients: vec![run.coefficients.clone(), run.coefficients],
            levels: vec![run.levels.clone(), run.levels],
            densities: run.densities,
            fock: vec![effective.clone(), effective],
            energy,
            converged: run.converged,
            iterations: run.iterations,
            electrons: vec![partition.electrons_a(0), partition.electrons_a(1)],
        })
    }

    /// The electronic energy of the whole system that the embedded state of A gives:
    /// `E_A[gamma] + E[gamma_A + gamma_B] - E[gamma_A] - Tr[gamma_A v_emb]`.
    pub fn electronic_energy(&self, state: &EmbeddedState<R>, partition: &Partition<R>) -> R {
        state.energy + self.constant(&partition.gamma_a)
    }
}

/// The orbitals the restricted open-shell iteration of A starts from: the doubly occupied
/// orbitals of A (its beta density), the singly occupied ones (alpha minus beta) and, for the
/// empty block, the lowest eigenvectors of `operator` in the complement. A restricted open-shell
/// state of a radical has near-degenerate orbitals of the doubly and singly occupied shells (the
/// pi pair of a hydroxyl), whose roles an aufbau start from the core operator may swap into
/// another stationary state, one that is not the whole system's: the start is the partition.
fn open_shell_start<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    partition: &Partition<R>,
    operator: &Matrix<R>,
    counts: [usize; 2],
) -> Result<Matrix<R>> {
    let m = operator.nrows();
    let doubly = &partition.gamma_a[1];
    let singly = &partition.gamma_a[0] - &partition.gamma_a[1];
    // The `count` eigenvectors of a projector with the largest eigenvalue span its range.
    let range = |projector: &Matrix<R>, count: usize| -> Result<Matrix<R>> {
        let (_, vectors) = eigen(integrals.fock_hermitian(hermitian_part(projector)))?;
        Ok(vectors.columns(m - count, count).into_owned())
    };
    let occupied = doubly + &singly;
    let complement = Matrix::<R>::identity(m, m) - &occupied;
    let lift = largest(operator) * R::constant(2.) + R::constant(1.);
    let restricted = &complement * operator * &complement + scaled(&occupied, lift);
    let (_, empty) = eigen(integrals.fock_hermitian(hermitian_part(&restricted)))?;
    let blocks = [
        range(doubly, counts[0])?,
        range(&singly, counts[1])?,
        empty.columns(0, m - counts[0] - counts[1]).into_owned(),
    ];
    let columns: Vec<_> = blocks.iter().flat_map(|b| b.column_iter()).collect();
    Ok(Matrix::<R>::from_columns(&columns))
}
