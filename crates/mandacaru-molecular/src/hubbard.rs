//! DFT+U on-site correction for molecular PAW-LCAO Kohn-Sham states.
use super::invalid;
use crate::real::MolecularReal;
use mandacaru_math::{raised_tolerance, Context, Result};
use mandacaru_models::{
    hubbard as model, hubbard::Form, hubbard::Hubbard, hubbard::Projector, hubbard::Spin,
    hubbard_liechtenstein as liechtenstein_model, hubbard_slater::Basis, hubbard_slater::Ratios,
    hubbard_spinor as spinor_model, hubbard_spinor::Layout as SpinorLayout,
    hubbard_spinor::Occupation as SpinorOcc,
};
use mandacaru_paw::shell::RealOrthonormalMetric;
use nalgebra::DMatrix;
use num_complex::{Complex, Complex64 as C64};

/// The matrices of a report, always float64 (the record of a run).
type Matrix = DMatrix<C64>;
/// A matrix of the arithmetic `R` of the run.
type MatrixIn<R> = DMatrix<Complex<R>>;

/// Largest imaginary part of a +U potential of a real occupation matrix, relative to the
/// largest entry (and 1): rounding of the basis change is 1e-15 at float64; at float32 it is
/// never below this many units of the rounding of `R`.
const POTENTIAL_IMAGINARY: f64 = 1e-10;
const POTENTIAL_IMAGINARY_UNITS: u32 = 64;

/// The table `m` (float64: a projector, a unitary) rounded once into `R`.
fn rounded<R: MolecularReal>(m: &DMatrix<f64>) -> DMatrix<R> {
    m.map(R::constant)
}
fn rounded_complex<R: MolecularReal>(m: &DMatrix<C64>) -> MatrixIn<R> {
    m.map(|z| Complex::new(R::constant(z.re), R::constant(z.im)))
}
/// A matrix of the run widened exactly into a report's float64.
fn reported<R: MolecularReal>(m: &MatrixIn<R>) -> Matrix {
    m.map(|z| C64::new(z.re.report(), z.im.report()))
}

/// One correlated atomic shell of a molecule.
#[derive(Clone)]
pub struct MolecularHubbardShell {
    pub atom: usize,
    pub symbol: String,
    pub l: usize,
    /// Hartree.
    pub u: f64,
    /// Hartree.
    pub j: f64,
    pub ratios: Ratios,
    pub weights: Vec<f64>,
    /// Sphere norm fraction of the reference partial wave inside `r_cut` (`U8-a`).
    pub sphere_fraction: Option<f64>,
    /// Subspace projector in the AO basis, shape `(m, 2l+1)`.
    pub q_ao: DMatrix<f64>,
    /// Subspace projector in the Loewdin orthonormal basis, shape `(m, 2l+1)`.
    /// When `projector == Projector::Orthonormal`, this already carries `M^{-1/2}`:
    /// `q = X^T q_ao M^{-1/2}` with `q^T q = I`.
    pub q: DMatrix<f64>,
    /// Löwdin Gram metric `M = q_ao^T S^{-1} q_ao` when `projector == Projector::Orthonormal`;
    /// `None` for `Projector::Raw`.
    pub metric: Option<RealOrthonormalMetric>,
}

impl MolecularHubbardShell {
    pub fn size(&self) -> usize {
        2 * self.l + 1
    }
    pub fn u_eff(&self) -> f64 {
        self.u - self.j
    }
}

/// The molecular Hubbard correction container.
#[derive(Clone)]
pub struct MolecularHubbard {
    pub form: Form,
    pub projector: Projector,
    pub shells: Vec<MolecularHubbardShell>,
}

/// The converged report data of one shell for snapshot export.
#[derive(Clone)]
pub struct MolecularHubbardReport {
    pub atom: usize,
    pub symbol: String,
    pub l: usize,
    pub u_ha: f64,
    pub j_ha: f64,
    pub u_eff_ha: f64,
    pub energy_ha: f64,
    pub trace: Vec<f64>,
    /// Occupation matrix in the complex spherical harmonic basis `m = -l..l`.
    /// Shape `(spins, 2l+1, 2l+1)`.
    pub n: Vec<Matrix>,
    /// Sphere norm fraction of the reference partial wave inside `r_cut` (`U8-a`).
    pub sphere_fraction: Option<f64>,
    /// Subspace projector mode (`"raw"` or `"orthonormal"`).
    pub projector: Projector,
}

/// Unitary matrix `U` converting real (Cartesian) spherical harmonics `m = -l..l`
/// into Condon-Shortley complex spherical harmonics `m = -l..l`, such that
/// `Y_lm = sum_{m'} U_{m, m'} S_lm'`.
pub fn unitary_real_to_complex(l: usize) -> DMatrix<C64> {
    let p = 2 * l + 1;
    let mut u = DMatrix::<C64>::zeros(p, p);
    let inv_sqrt2 = 1.0 / 2.0f64.sqrt();
    for m in -(l as i32)..=(l as i32) {
        let row = (m + l as i32) as usize;
        if m == 0 {
            u[(row, l)] = C64::new(1.0, 0.0);
        } else if m > 0 {
            let sign = if m % 2 == 0 { 1.0 } else { -1.0 };
            let col_pos = (m + l as i32) as usize;
            let col_neg = (-m + l as i32) as usize;
            u[(row, col_pos)] = C64::new(sign * inv_sqrt2, 0.0);
            u[(row, col_neg)] = C64::new(0.0, sign * inv_sqrt2);
        } else {
            let k = m.abs();
            let col_pos = (k + l as i32) as usize;
            let col_neg = (-k + l as i32) as usize;
            u[(row, col_pos)] = C64::new(inv_sqrt2, 0.0);
            u[(row, col_neg)] = C64::new(0.0, -inv_sqrt2);
        }
    }
    u
}

impl MolecularHubbard {
    /// The model's [`Hubbard`] of `shell`, in this container's form.
    fn parameters(&self, shell: &MolecularHubbardShell) -> Result<Hubbard> {
        Hubbard::with_form(shell.u, shell.j, self.form)
    }

    /// The model evaluated at occupation matrices given in the **real** (Cartesian) harmonics
    /// of the shell's projector, the one place that bridges the two bases. `E_U` and `V` come
    /// back in the same real harmonics.
    ///
    /// The Liechtenstein tensor is written in the complex harmonics (`models::hubbard`), so its
    /// `n` is `U n U^dagger` and its `V` returns as `U^dagger V U`, `U` being
    /// [`unitary_real_to_complex`]; without the rotation the energy of a molecule depends on its
    /// orientation (`J != 0`). The Dudarev form is invariant under a unitary change of basis and
    /// is evaluated on the matrices as they are, so its numbers are untouched.
    fn evaluate_real_harmonics<R: MolecularReal>(
        &self,
        ctx: &Context,
        shell: &MolecularHubbardShell,
        spin: Spin,
        channels: &[MatrixIn<R>],
    ) -> Result<(R, Vec<MatrixIn<R>>)> {
        let p = shell.size();
        let rotation = self
            .form
            .uses_slater_tensor()
            .then(|| rounded_complex::<R>(&unitary_real_to_complex(shell.l)));
        let flat: Vec<Vec<Complex<R>>> = channels
            .iter()
            .map(|n| {
                let n = match &rotation {
                    Some(u) => u * n * u.adjoint(),
                    None => n.clone(),
                };
                (0..p * p).map(|i| n[(i / p, i % p)]).collect()
            })
            .collect();
        let refs: Vec<&[Complex<R>]> = flat.iter().map(|v| v.as_slice()).collect();
        let hubbard = self.parameters(shell)?;
        let eval = match self.form {
            Form::Dudarev => model::evaluate(ctx, &hubbard, shell.l, spin, &refs)?,
            Form::Liechtenstein | Form::Amf => liechtenstein_model::evaluate_with_form_and_ratios(
                ctx,
                &hubbard,
                shell.l,
                &shell.ratios,
                Basis::Complex,
                spin,
                &refs,
            )?,
        };
        let potentials = eval
            .potentials
            .iter()
            .map(|v| {
                let v = DMatrix::from_fn(p, p, |a, b| v.as_slice()[a * p + b]);
                match &rotation {
                    Some(u) => u.adjoint() * v * u,
                    None => v,
                }
            })
            .collect();
        Ok((eval.energy, potentials))
    }

    /// The energy of one shell and its per-spin potential `V^s = dE / dn^s` (real, `(2l+1)^2`)
    /// at the real occupation matrices `n` of its spins (one for a restricted state, two for an
    /// unrestricted one): the single evaluation the Fock matrix and the nuclear gradient share.
    pub fn shell_response<R: MolecularReal>(
        &self,
        ctx: &Context,
        shell: &MolecularHubbardShell,
        n: &[DMatrix<R>],
    ) -> Result<(R, Vec<DMatrix<R>>)> {
        let spin = if n.len() == 1 {
            Spin::Restricted
        } else {
            Spin::Unrestricted
        };
        let channels: Vec<MatrixIn<R>> = n
            .iter()
            .map(|m| m.map(|x| Complex::new(x, R::ZERO)))
            .collect();
        let (energy, potentials) = self.evaluate_real_harmonics(ctx, shell, spin, &channels)?;
        // A real symmetric `n` is invariant under complex conjugation of the real orbitals, and so
        // is `E_U`: `V` is real. An imaginary part is a defect, never something to drop.
        let scale = potentials
            .iter()
            .fold(R::ONE, |t, v| if v.camax() > t { v.camax() } else { t });
        let limit = raised_tolerance::<R>(POTENTIAL_IMAGINARY, POTENTIAL_IMAGINARY_UNITS) * scale;
        let potentials = potentials
            .iter()
            .map(|v| {
                if v.iter().any(|z| z.im.mag() > limit) {
                    return Err(invalid(
                        "the +U potential of a real occupation matrix has an imaginary part",
                    ));
                }
                Ok(v.map(|z| z.re))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((energy, potentials))
    }

    /// The change of one shell's per-spin potentials along the occupation changes `changes`
    /// (complex Hermitian; one matrix for a restricted state, two for an unrestricted one):
    /// `V(changes) - V(0)`. Exact, because the energy is quadratic in the occupations (Dudarev and
    /// Liechtenstein) and the potential affine. A complex change is the antisymmetric response
    /// channel: the same expression in a Hermitian occupation matrix.
    pub(crate) fn shell_linear<R: MolecularReal>(
        &self,
        ctx: &Context,
        shell: &MolecularHubbardShell,
        changes: &[MatrixIn<R>],
    ) -> Result<Vec<MatrixIn<R>>> {
        let spin = if changes.len() == 1 {
            Spin::Restricted
        } else {
            Spin::Unrestricted
        };
        let zeros: Vec<MatrixIn<R>> = changes
            .iter()
            .map(|c| DMatrix::zeros(c.nrows(), c.ncols()))
            .collect();
        let (_, moved) = self.evaluate_real_harmonics(ctx, shell, spin, changes)?;
        let (_, origin) = self.evaluate_real_harmonics(ctx, shell, spin, &zeros)?;
        Ok(moved.iter().zip(&origin).map(|(a, b)| a - b).collect())
    }
    /// The potentials `V^s = dE / dn^s` of one shell's complex Hermitian occupation matrices in
    /// the shell's real harmonics (one matrix per spin channel; the crystal's real-time step
    /// forms the occupations of its Loewdin shells and needs the potentials of their imaginary,
    /// antisymmetric part too), through the real-harmonics bridge of the SCF.
    pub(crate) fn shell_potentials<R: MolecularReal>(
        &self,
        ctx: &Context,
        shell: &MolecularHubbardShell,
        occupations: &[MatrixIn<R>],
    ) -> Result<Vec<MatrixIn<R>>> {
        let spin = if occupations.len() == 1 {
            Spin::Restricted
        } else {
            Spin::Unrestricted
        };
        Ok(self
            .evaluate_real_harmonics(ctx, shell, spin, occupations)?
            .1)
    }

    /// The Hubbard energy `E_U` and the per-spin Fock additions `Delta F_s = Q V^s Q^T` at
    /// orthonormal densities `d` that may be complex (real-time propagation). The occupations
    /// `n^s = Q^T D_s Q` keep their imaginary (antisymmetric) part, which a current through the
    /// shell carries, and the potentials `V^s = dE / dn^s` come back complex Hermitian, through
    /// the same real-harmonics bridge as the SCF ([`Self::evaluate_real_harmonics`]). The energy
    /// is real for Hermitian `n`; an imaginary part is a defect and raises.
    pub fn evaluate_complex<R: MolecularReal>(
        &self,
        ctx: &Context,
        d: &[MatrixIn<R>],
    ) -> Result<(R, Vec<MatrixIn<R>>)> {
        let spin = if d.len() == 1 {
            Spin::Restricted
        } else {
            Spin::Unrestricted
        };
        let m = d[0].nrows();
        let mut total = R::ZERO;
        let mut focks = vec![MatrixIn::<R>::zeros(m, m); d.len()];
        let limit = raised_tolerance::<R>(POTENTIAL_IMAGINARY, POTENTIAL_IMAGINARY_UNITS);
        for shell in &self.shells {
            let q = rounded::<R>(&shell.q).map(|v| Complex::new(v, R::ZERO));
            let n: Vec<MatrixIn<R>> = d.iter().map(|ds| q.transpose() * ds * &q).collect();
            let (energy, potentials) = self.evaluate_real_harmonics(ctx, shell, spin, &n)?;
            if !energy.is_finite_value() {
                return Err(invalid(
                    "the +U energy of a complex occupation is not finite",
                ));
            }
            total += energy;
            let scale = potentials
                .iter()
                .fold(R::ONE, |t, v| if v.camax() > t { v.camax() } else { t });
            for (fock, v) in focks.iter_mut().zip(&potentials) {
                if (v - v.adjoint()).camax() > limit * scale {
                    return Err(invalid(
                        "the +U potential of a Hermitian occupation matrix is not Hermitian",
                    ));
                }
                *fock += &q * v * q.transpose();
            }
        }
        Ok((total, focks))
    }
    /// Evaluates the Hubbard energy `E_U`, per-spin Fock additions `Delta F_s = Q V^s Q^T`,
    /// and per-shell report data at the orthonormal Loewdin densities `d`.
    pub fn evaluate<R: MolecularReal>(
        &self,
        ctx: &Context,
        d: &[MatrixIn<R>],
    ) -> Result<(R, Vec<DMatrix<R>>, Vec<MolecularHubbardReport>)> {
        let spins = d.len();
        let m = d[0].nrows();
        let mut total_energy = R::ZERO;
        let mut delta_focks = vec![DMatrix::<R>::zeros(m, m); spins];
        let mut reports = Vec::with_capacity(self.shells.len());

        for shell in &self.shells {
            let p = shell.size();
            let q = rounded::<R>(&shell.q);
            let shell_n_real: Vec<DMatrix<R>> = d
                .iter()
                .map(|ds| q.transpose() * ds.map(|v| v.re) * &q)
                .collect();
            let (energy, potentials) = self.shell_response(ctx, shell, &shell_n_real)?;
            total_energy += energy;
            for (delta, v) in delta_focks.iter_mut().zip(&potentials) {
                *delta += &q * v * q.transpose();
            }

            // Report in complex spherical harmonics (float64: the record of the run)
            let u_mat = rounded_complex::<R>(&unitary_real_to_complex(shell.l));
            let mut complex_n = Vec::with_capacity(spins);
            let mut traces = Vec::with_capacity(spins);
            for n_real in &shell_n_real {
                let nc = &u_mat * n_real.map(|v| Complex::new(v, R::ZERO)) * u_mat.adjoint();
                traces.push((0..p).map(|i| nc[(i, i)].re.report()).sum());
                complex_n.push(reported(&nc));
            }

            reports.push(MolecularHubbardReport {
                atom: shell.atom,
                symbol: shell.symbol.clone(),
                l: shell.l,
                u_ha: shell.u,
                j_ha: shell.j,
                u_eff_ha: shell.u_eff(),
                energy_ha: energy.report(),
                trace: traces,
                n: complex_n,
                sphere_fraction: shell.sphere_fraction,
                projector: self.projector,
            });
        }

        Ok((total_energy, delta_focks, reports))
    }

    /// Evaluates one spinor shell from its four `(p x p)` spin blocks `[uu, ud, du, dd]` in
    /// the real-harmonic basis (`shell.q` / `shell.q_ao`): the shared evaluator for spinor Fock
    /// matrices and analytic nuclear gradients.
    pub fn spinor_shell_response<R: MolecularReal>(
        &self,
        ctx: &Context,
        shell: &MolecularHubbardShell,
        blocks: &[MatrixIn<R>; 4],
    ) -> Result<spinor_model::Evaluation<R>> {
        let p = shell.size();
        let layout = SpinorLayout::new(shell.l, true)?;
        let flat: [Vec<Complex<R>>; 4] =
            std::array::from_fn(|k| (0..p * p).map(|i| blocks[k][(i / p, i % p)]).collect());
        let refs = [&flat[0][..], &flat[1][..], &flat[2][..], &flat[3][..]];
        let occ = SpinorOcc::from_blocks(ctx, layout, refs)?;
        let hubbard = self.parameters(shell)?;
        match self.form {
            Form::Dudarev => spinor_model::evaluate(ctx, &hubbard, &occ),
            Form::Liechtenstein | Form::Amf => {
                spinor_model::evaluate_with_ratios(ctx, &hubbard, &shell.ratios, &occ)
            }
        }
    }

    /// First-order change `F_U(D + dD) - F_U(D) = F_U(dD) - F_U(0)` of the `2m x 2m` spinor
    /// Hubbard Fock matrix under a Hermitian spinor perturbation `change` (exact because both
    /// Dudarev and Liechtenstein spinor DFT+U functionals are quadratic in `n`).
    pub fn spinor_linear<R: MolecularReal>(
        &self,
        ctx: &Context,
        change: &MatrixIn<R>,
    ) -> Result<MatrixIn<R>> {
        let zeros = MatrixIn::<R>::zeros(change.nrows(), change.ncols());
        let (_, origin, _) = self.evaluate_spinor(ctx, &zeros)?;
        let (_, moved, _) = self.evaluate_spinor(ctx, change)?;
        Ok(moved - origin)
    }

    /// Evaluates the Hubbard energy `E_U`, the `2m x 2m` spin-major Fock addition
    /// `Delta F = Q_2 V Q_2^T`, and per-shell report data at the orthonormal spinor density `d`.
    pub fn evaluate_spinor<R: MolecularReal>(
        &self,
        ctx: &Context,
        d: &MatrixIn<R>,
    ) -> Result<(R, MatrixIn<R>, Vec<MolecularHubbardReport>)> {
        let m = d.nrows() / 2;
        if d.shape() != (2 * m, 2 * m) {
            return Err(invalid("spinor Hubbard evaluation needs a 2m x 2m density"));
        }
        let mut total_energy = R::ZERO;
        let mut delta_fock = MatrixIn::<R>::zeros(2 * m, 2 * m);
        let mut reports = Vec::with_capacity(self.shells.len());

        for shell in &self.shells {
            let p = shell.size();
            let q = rounded::<R>(&shell.q).map(|v| Complex::new(v, R::ZERO));
            let blocks: [MatrixIn<R>; 4] = std::array::from_fn(|k| {
                let (s, t) = (k / 2, k % 2);
                q.transpose() * d.view((s * m, t * m), (m, m)) * &q
            });
            let eval = self.spinor_shell_response(ctx, shell, &blocks)?;
            if !eval.energy.is_finite_value() {
                return Err(invalid("the spinor +U energy is not finite"));
            }
            total_energy += eval.energy;

            let v_slice = eval.potential.as_slice();
            let side = 2 * p;
            for s in 0..2 {
                for t in 0..2 {
                    let v_st = MatrixIn::<R>::from_fn(p, p, |a, b| {
                        v_slice[(s * p + a) * side + t * p + b]
                    });
                    let added = &q * v_st * q.transpose();
                    let mut target = delta_fock.view_mut((s * m, t * m), (m, m));
                    target += &added;
                }
            }

            let u_mat = rounded_complex::<R>(&unitary_real_to_complex(shell.l));
            let n_up = &u_mat * &blocks[0] * u_mat.adjoint();
            let n_dn = &u_mat * &blocks[3] * u_mat.adjoint();
            let traces = vec![
                (0..p).map(|i| n_up[(i, i)].re.report()).sum(),
                (0..p).map(|i| n_dn[(i, i)].re.report()).sum(),
            ];
            reports.push(MolecularHubbardReport {
                atom: shell.atom,
                symbol: shell.symbol.clone(),
                l: shell.l,
                u_ha: shell.u,
                j_ha: shell.j,
                u_eff_ha: shell.u_eff(),
                energy_ha: eval.energy.report(),
                trace: traces,
                n: vec![reported(&n_up), reported(&n_dn)],
                sphere_fraction: shell.sphere_fraction,
                projector: self.projector,
            });
        }

        Ok((total_energy, delta_fock, reports))
    }
}
