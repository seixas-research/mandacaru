//! Projection-based embedding of a Gamma, spin-restricted, closed-shell crystal state: the
//! occupied orbitals of the Kohn-Sham solution are localized (Pipek-Mezey, Lowdin populations),
//! the ones that sit on the active atoms form `gamma_A` and the rest `gamma_B`, and the active
//! subsystem is the second-quantized model of `h + v_emb + P_B` with the two-body tensor of the
//! lattice-summed Coulomb kernel,
//!
//! `v_emb = F[gamma_A + gamma_B] - F[gamma_A]`, `P_B = -(F' gamma_B S + S gamma_B F')`,
//! `F' = F - mu S`, `mu` 0.5 Hartree above the highest occupied level (the Huzinaga projector),
//!
//! and the constant `E[gamma_A + gamma_B] - E[gamma_A] - 2 Tr[gamma_A v_emb]` plus the ion-ion
//! energy and the isolated-hole term of the active electrons. With every atom active `gamma_B`
//! is empty, `v_emb` and `P_B` vanish and the model is that of the Kohn-Sham orbitals. The
//! Fock matrices are those the self-consistent loop builds ([`Solid::fock_pass`]).
use super::{real_phase, Matrix, Options, Solid, State};
use crate::embedding::{LocalizationFrame, Localizer, PipekMezey};
use crate::{invalid, real::MolecularReal, transform::Model};
use mandacaru_math::{linalg::eigen, Context, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// What the partition and the energies of an embedded crystal say.
#[derive(Clone, Debug)]
pub struct EmbeddingReport {
    /// The occupied localized orbitals on the active atoms and in the environment.
    pub active_orbitals: usize,
    pub environment_orbitals: usize,
    /// The Kohn-Sham electronic energy of the whole system, of the active density alone, and the
    /// constant the embedded energy adds to the expectation value of the embedded Hamiltonian.
    pub energy_total: f64,
    pub energy_active: f64,
    pub constant: f64,
    /// The population of each localized orbital on the active atoms.
    pub weights: Vec<f64>,
}

fn real_part<R: MolecularReal>(a: &Matrix<R>) -> DMatrix<R> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)].re)
}

fn complex<R: MolecularReal>(a: &DMatrix<R>) -> Matrix<R> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| {
        Complex::new(a[(i, j)], R::ZERO)
    })
}

/// `sum_ij a_ij b_ji`, real part.
fn trace_of_product<R: MolecularReal>(a: &Matrix<R>, b: &Matrix<R>) -> R {
    let mut t = R::ZERO;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            t += (a[(i, j)] * b[(j, i)]).re;
        }
    }
    t
}

impl<R: MolecularReal> Solid<R> {
    /// The Fock matrix and the electronic energy (no ion-ion term) of the closed-shell density
    /// of the orbitals `columns` (each doubly occupied).
    fn fock_of(
        &self,
        options: &Options,
        state: &State<R>,
        columns: &Matrix<R>,
    ) -> Result<(Matrix<R>, R)> {
        let m = self.m();
        let k = columns.ncols();
        let padded = Matrix::<R>::from_fn(m, m, |i, j| {
            if j < k {
                columns[(i, j)]
            } else {
                Complex::new(R::ZERO, R::ZERO)
            }
        });
        let occupation: Vec<R> = (0..m)
            .map(|j| if j < k { R::constant(2.) } else { R::ZERO })
            .collect();
        let pass = self.fock_pass(
            options,
            (state.exchange_fraction, state.exchange_omega),
            &[padded],
            &[occupation],
            (1, 2.),
            None,
        )?;
        let energy = pass.e_kin + pass.e_en + pass.e_h + pass.e_xc + pass.e_exact;
        Ok((super::hermitian(&pass.next[0]), energy))
    }

    /// The embedded model of the restricted closed-shell `state` at Gamma with the atoms
    /// `active` (indices of this cell) as subsystem A: every occupied orbital whose population on
    /// them is at least `threshold` belongs to A.
    pub fn embedded_model(
        &self,
        ctx: &Context,
        options: &Options,
        state: &State<R>,
        (active, threshold): (&[usize], f64),
    ) -> Result<(Model<R>, EmbeddingReport)> {
        if self.kpoints.len() != 1 || state.channels != 1 {
            return Err(invalid(
                "the embedding of a NAO-AE crystal is built at Gamma, spin-restricted (fold the mesh into a supercell)",
            ));
        }
        if let Some(&bad) = active.iter().find(|&&a| a >= self.numbers.len()) {
            return Err(invalid(format!(
                "active atom {bad} is not an atom of the cell"
            )));
        }
        let m = self.m();
        let filled: Vec<usize> = (0..m)
            .filter(|&i| state.occupations[0][i] > R::constant(0.5))
            .collect();
        let nocc = filled.len();
        if nocc == 0
            || state.occupations[0]
                .iter()
                .any(|&o| o > R::constant(1e-6) && (o - R::constant(2.)).mag() > R::constant(1e-6))
        {
            return Err(invalid(
                "the embedding of a NAO-AE crystal needs a closed-shell solution (fixed filling)",
            ));
        }
        let mut c = state.coefficients[0].clone();
        real_phase(&mut c);
        let x = self.orthogonalizer(0)?;
        let overlap = &self.overlap[0];
        let root = overlap * &x;
        let occupied = Matrix::<R>::from_fn(m, nocc, |i, j| c[(i, j)]);
        let orthonormal = real_part(&(&root * &occupied));
        let frame = LocalizationFrame {
            atoms: self.function_atom.clone(),
            n_atoms: self.numbers.len(),
            lowdin: real_part(&x),
            overlap: real_part(overlap),
        };
        let localized = PipekMezey::default().localize(&frame, &orthonormal)?;
        let weights: Vec<R> = (0..nocc)
            .map(|i| active.iter().map(|&a| localized.populations[(i, a)]).sum())
            .collect();
        let in_a: Vec<usize> = (0..nocc)
            .filter(|&i| weights[i] >= R::constant(threshold))
            .collect();
        let in_b: Vec<usize> = (0..nocc).filter(|i| !in_a.contains(i)).collect();
        if in_a.is_empty() {
            return Err(invalid(
                "no occupied orbital sits on the active atoms: the active region holds no electrons",
            ));
        }
        let ao = |rows: &[usize]| -> Matrix<R> {
            let o = DMatrix::from_fn(m, rows.len(), |i, j| localized.orbitals[(i, rows[j])]);
            &x * complex(&o)
        };
        let (ca, cb) = (ao(&in_a), ao(&in_b));
        let both = Matrix::<R>::from_fn(m, nocc, |i, j| {
            if j < in_a.len() {
                ca[(i, j)]
            } else {
                cb[(i, j - in_a.len())]
            }
        });
        let (f_total, e_total) = self.fock_of(options, state, &both)?;
        let (f_a, e_a) = self.fock_of(options, state, &ca)?;
        let gamma_a = &ca * ca.adjoint();
        let gamma_b = &cb * cb.adjoint();
        let v_emb = &f_total - &f_a;
        let mu = state.eigenvalues[0][nocc - 1] + R::constant(0.5);
        let shifted = &f_total - overlap.map(|z| z * Complex::new(mu, R::ZERO));
        let projector = if in_b.is_empty() {
            Matrix::<R>::zeros(m, m)
        } else {
            let left = &shifted * &gamma_b * overlap;
            (&left + left.adjoint()).map(|z| -z)
        };
        let embedded_fock = super::hermitian(&(&f_total + &projector));
        let (_, vectors) = eigen(super::hermitian(&(x.adjoint() * &embedded_fock * &x)))?;
        let mut orbitals = &x * vectors;
        real_phase(&mut orbitals);
        let one_body = &self.kinetic[0] + &self.nuclear[0] + &v_emb + &projector;
        let trace = R::constant(2.) * trace_of_product(&gamma_a, &v_emb);
        let extra = e_total - e_a - trace;
        let model = self.model_in(ctx, &orbitals, &one_body, 2 * in_a.len(), extra)?;
        Ok((
            model,
            EmbeddingReport {
                active_orbitals: in_a.len(),
                environment_orbitals: in_b.len(),
                energy_total: e_total.report(),
                energy_active: e_a.report(),
                constant: extra.report(),
                weights: weights.iter().map(|w| w.report()).collect(),
            },
        ))
    }
}
