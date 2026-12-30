//! The reaction field in the excited-state gradient of a solvated crystal. The excitation is formed
//! with the reaction field of the ground state (its kernel does not polarize the solvent), so the
//! orbitals of the ground state, and with them the excitation energy, respond through it: the
//! orbital Hessian of the Z-vector gains the derivative of the reaction-field potential along a
//! density, and the explicit derivative of the relaxed density is that of the reaction field's
//! derivative terms along it. The derivative along a density is a central difference of two solves
//! of the continuum model, each to a residual far below the step; it is exact in the coordinates.
use super::{Matrix, Solid};
use crate::atom_centered::periodic::solvation::CrystalSolvationEval;
use crate::{invalid, real::MolecularReal};
use mandacaru_math::Result;
use nalgebra::{linalg::Cholesky, Dyn};
use num_complex::Complex;

/// The residual of the continuum solves the difference is taken of.
const SOLVE_TOLERANCE: f64 = 1e-12;
/// The steps of the conjugate gradients of the coupled Z-vector.
const MAX_STEPS: usize = 60;

fn largest<R: MolecularReal>(x: &[Matrix<R>]) -> f64 {
    x.iter()
        .flat_map(|m| m.iter())
        .map(|z| z.re.mag().larger(z.im.mag()).report())
        .fold(0., f64::max)
}

/// The total (both spins) density matrices per k-point of `x`: two collinear channels are summed,
/// and the spin blocks of a spinor matrix (of `2m` rows) are traced.
fn total<R: MolecularReal>(x: &[Matrix<R>], nk: usize, m: usize) -> Vec<Matrix<R>> {
    (0..nk)
        .map(|k| {
            if x[k].nrows() == m {
                let mut sum = x[k].clone();
                if x.len() == 2 * nk {
                    sum += &x[nk + k];
                }
                sum
            } else {
                x[k].view((0, 0), (m, m)) + x[k].view((m, m), (m, m))
            }
        })
        .collect()
}

impl<R: MolecularReal> Solid<R> {
    /// The derivative of the reaction field of the ground density matrices `ground` along the
    /// density matrices `x`: of its potential (on the atom-centered points and on the box), of
    /// the gradient of the potential, of the force on the nuclei and of the strain derivative.
    pub(super) fn solvent_change(
        &self,
        ground: &[Matrix<R>],
        x: &[Matrix<R>],
    ) -> Result<CrystalSolvationEval> {
        if std::mem::size_of::<R>() != std::mem::size_of::<f64>() {
            return Err(invalid(
                "the excited-state forces of a solvated crystal are built at float64, not float32",
            ));
        }
        let Some(workspace) = self.solvation.get() else {
            return Err(invalid("the reaction field of the ground state is missing"));
        };
        let (nk, m) = (self.kpoints.len(), self.m());
        let (d, x) = (total(ground, nk, m), total(x, nk, m));
        let size = largest(&x);
        // The densities move by a thousandth of the largest ground matrix element.
        let step = if size == 0. {
            0.
        } else {
            1e-3 * largest(&d) / size
        };
        let at = |sign: f64| -> Result<CrystalSolvationEval> {
            let h = Complex::new(R::constant(sign * step), R::ZERO);
            let moved: Vec<Matrix<R>> = d.iter().zip(&x).map(|(d, x)| d + x * h).collect();
            let rho = self.channel_density(&moved, false)?.0;
            workspace.evaluate(&self.ctx, self, &rho, &moved, SOLVE_TOLERANCE)
        };
        let mut plus = at(1.)?;
        let minus = at(-1.)?;
        let scale = if step == 0. { 0. } else { 0.5 / step };
        for (p, m) in plus
            .v_solv_atom
            .iter_mut()
            .zip(&minus.v_solv_atom)
            .chain(plus.box_potential.iter_mut().zip(&minus.box_potential))
        {
            *p = (*p - *m) * scale;
        }
        for (p, m) in plus
            .grad_v_solv_atom
            .iter_mut()
            .zip(&minus.grad_v_solv_atom)
            .chain(plus.nuclear_forces.iter_mut().zip(&minus.nuclear_forces))
            .chain(
                plus.continuum_virial
                    .iter_mut()
                    .zip(&minus.continuum_virial),
            )
        {
            for k in 0..3 {
                p[k] = (p[k] - m[k]) * scale;
            }
        }
        Ok(plus)
    }

    /// Add the matrices of the potential of `change` to the orbital-basis matrices `f` of the
    /// orbitals `c` (collinear blocks of `m` rows, channel after channel, or spinor blocks of
    /// `2m` rows).
    pub(super) fn add_solvent_fock(
        &self,
        f: &mut [Matrix<R>],
        c: &[Matrix<R>],
        change: &CrystalSolvationEval,
    ) -> Result<()> {
        let Some(workspace) = self.solvation.get() else {
            return Err(invalid("the reaction field of the ground state is missing"));
        };
        let (nk, n, m) = (self.kpoints.len(), self.grid.len(), self.m());
        let scalar: Vec<R> = change.v_solv_atom.iter().map(|v| R::constant(*v)).collect();
        let none: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; n]);
        let zero = vec![R::ZERO; n];
        let matrices: Vec<Matrix<R>> = (0..nk)
            .map(|k| {
                Ok(self.potential_matrix(k, &scalar, &none, &zero)
                    + workspace.box_fock::<R>(k, &change.box_potential)?)
            })
            .collect::<Result<_>>()?;
        for (b, f) in f.iter_mut().enumerate() {
            let fock = &matrices[b % nk];
            if c[b].nrows() == m {
                *f += c[b].adjoint() * fock * &c[b];
            } else {
                let mut full = Matrix::<R>::zeros(2 * m, 2 * m);
                full.view_mut((0, 0), (m, m)).copy_from(fock);
                full.view_mut((m, m), (m, m)).copy_from(fock);
                *f += c[b].adjoint() * full * &c[b];
            }
        }
        Ok(())
    }
}

fn dot<R: MolecularReal>(a: &Matrix<R>, b: &Matrix<R>) -> R {
    a.iter().zip(b.iter()).map(|(a, b)| (a.conj() * b).re).sum()
}

/// The solution of `(H + S) z = rhs` by conjugate gradients preconditioned with `H`: `hessian`
/// is `H`, `factor` its Cholesky factor and `extra` applies `S`, the reaction field's part.
pub(super) fn coupled_solve<R: MolecularReal>(
    hessian: &Matrix<R>,
    factor: &Cholesky<Complex<R>, Dyn>,
    rhs: &Matrix<R>,
    extra: impl Fn(&Matrix<R>) -> Result<Matrix<R>>,
) -> Result<Matrix<R>> {
    let tolerance = R::constant(1e-8);
    let mut z = factor.solve(rhs);
    let target = tolerance * tolerance * dot(rhs, rhs);
    let mut residual = -extra(&z)?;
    let mut preconditioned = factor.solve(&residual);
    let mut direction = preconditioned.clone();
    let mut product = dot(&residual, &preconditioned);
    for _ in 0..MAX_STEPS {
        if dot(&residual, &residual) <= target {
            return Ok(z);
        }
        let applied = hessian * &direction + extra(&direction)?;
        let step = Complex::new(product / dot(&direction, &applied), R::ZERO);
        z += &direction * step;
        residual -= applied * step;
        preconditioned = factor.solve(&residual);
        let next = dot(&residual, &preconditioned);
        direction = &preconditioned + direction * Complex::new(next / product, R::ZERO);
        product = next;
    }
    Err(invalid(
        "the Z-vector of the solvated crystal did not converge",
    ))
}
