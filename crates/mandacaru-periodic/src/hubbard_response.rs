//! Linear-response determination of Hubbard U parameters for crystals.
//!
//! Evaluates the screened interaction matrix $U = (\chi^0)^{-1} - \chi^{-1}$
//! from the response of correlated shell occupations to potential shifts $\pm \alpha$,
//! following Cococcioni & de Gironcoli (Phys. Rev. B 71, 035105 (2005)).
//!
//! $\chi^0$ is the non-interacting response (frozen Kohn-Sham potential), which can also
//! be evaluated analytically via sum-over-states from the ground-state eigenpairs.
//! $\chi$ is the self-consistent response obtained by converging the SCF under the
//! shell potential shifts.

use super::{invalid, Crystal, Options as PeriodicOptions, PeriodicResult};
use crate::hubbard::Spec;
use crate::real::PeriodicReal;
use crate::solver::Solvable;
use mandacaru_math::archive::Scalar;
use mandacaru_math::storage::MatrixSource;
use mandacaru_math::Result;
use mandacaru_models::hubbard::Form;
use mandacaru_models::{
    hubbard_response as model_hr, hubbard_response::sum_over_states,
    hubbard_response::ColumnSource, hubbard_response::Fit, hubbard_response::Group,
    hubbard_response::Kernel, hubbard_response::Options, hubbard_response::Probe,
    hubbard_response::Response, hubbard_response::StateBlock, hubbard_response::DEGENERATE,
    hubbard_response::NO_SLOPE,
};
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R> = DMatrix<Complex<R>>;

/// The linear response of the shell occupations is refused for a hybrid, by name: its exchange
/// kernel responds, so the Kohn-Sham `chi^0` is not defined
/// ([`Use::Response`](mandacaru_models::hubbard_request::Use::Response); permanent). Both entries
/// of this module check it, before the crystal's table is read.
fn require_scope<R: PeriodicReal>(crystal: &Crystal<R>) -> Result<()> {
    mandacaru_models::hubbard_request::check_scope(
        &crystal.functional,
        crystal.precision.name(),
        mandacaru_models::hubbard_request::Use::Response,
    )
}

/// Number of response channels per Hubbard shell: `2` for collinear spin-polarized or magnetic
/// spinor crystals (`!crystal.time_reversal`), `1` for restricted or time-reversal spinor crystals.
pub(crate) fn response_channels<R: PeriodicReal>(c: &Crystal<R>) -> usize {
    if c.spinor && !c.time_reversal {
        2
    } else {
        c.spins
    }
}

/// Unit magnetization direction $\hat{\mathbf{m}}_I$ for each spinor shell (`[0, 0, 1]` fallback),
/// formed in the scalar of the crystal.
fn shell_spin_axes<R: PeriodicReal>(
    c: &Crystal<R>,
    spec: &Spec,
    result: &PeriodicResult<R>,
) -> Vec<[R; 3]> {
    let shells = spec.shells.len();
    let up = [R::ZERO, R::ZERO, R::ONE];
    if !c.spinor || c.time_reversal {
        return vec![up; shells];
    }
    let Some(report) = &result.hubbard else {
        return vec![up; shells];
    };
    (0..shells)
        .map(|i| {
            let p = spec.shells[i].size();
            let d = 2 * p;
            let occ = report.occupation(0, i);
            if occ.len() != d * d {
                return up;
            }
            let (mut mx, mut my, mut mz) = (R::ZERO, R::ZERO, R::ZERO);
            for a in 0..p {
                let ud = occ[a * d + (p + a)];
                let du = occ[(p + a) * d + a];
                let uu = occ[a * d + a].re;
                let dd = occ[(p + a) * d + (p + a)].re;
                mx += (ud + du).re;
                // Re[i (ud - du)] = -Im(ud - du)
                my -= (ud - du).im;
                mz += uu - dd;
            }
            let norm = (mx * mx + my * my + mz * mz).root();
            if norm > R::constant(1e-4) {
                [mx / norm, my / norm, mz / norm]
            } else {
                up
            }
        })
        .collect()
}

/// Spinor `2x2` matrix for `alpha_+ P_+ + alpha_- P_-` along unit axis `axis`; the shifts are the
/// finite-difference steps of the response kernel, already in the scalar.
fn spin_shift_matrix<R: PeriodicReal>(
    channels: usize,
    shifts: &[R],
    shell_idx: usize,
    axis: [R; 3],
) -> [Complex<R>; 4] {
    let zero = Complex::new(R::ZERO, R::ZERO);
    if channels == 1 {
        let a = Complex::new(shifts[shell_idx], R::ZERO);
        return [a, zero, zero, a];
    }
    let (ap, am) = (shifts[2 * shell_idx], shifts[2 * shell_idx + 1]);
    let half = R::constant(0.5);
    let avg = half * (ap + am);
    let diff = half * (ap - am);
    let [mx, my, mz] = axis;
    [
        Complex::new(avg + diff * mz, R::ZERO),
        Complex::new(diff * mx, -(diff * my)),
        Complex::new(diff * mx, diff * my),
        Complex::new(avg - diff * mz, R::ZERO),
    ]
}

/// Assembles PAW projector shift operators (`p x p` scalar, `2p x 2p` spinor).
/// For `Projector::Raw`, returns `c.spins` k-independent matrices; for `Projector::Orthonormal`,
/// returns `c.spins * nk` per-k matrices (`spin * nk + k`) with `W (alpha M(k)^{-1}) W^T`.
fn shift_operators<R: PeriodicReal>(
    c: &Crystal<R>,
    spec: &Spec,
    axes: &[[R; 3]],
    shifts: &[R],
) -> Result<Vec<Matrix<R>>> {
    let p = c.p;
    let channels = response_channels(c);
    if spec.projector == mandacaru_models::hubbard::Projector::Orthonormal {
        let nk = c.points.len();
        if c.spinor {
            let mut per_k = Vec::with_capacity(nk);
            for point in &c.points {
                let mut op = Matrix::<R>::zeros(2 * p, 2 * p);
                for (shell_idx, shell) in spec.shells.iter().enumerate() {
                    let v = spin_shift_matrix(channels, shifts, shell_idx, axes[shell_idx]);
                    if v.iter().all(|z| z.re == R::ZERO && z.im == R::ZERO) {
                        continue;
                    }
                    let metric = Spec::shell_metric(shell, point)?;
                    let m_inv = &metric.inv_sqrt * &metric.inv_sqrt;
                    let (p_shell, w) = (shell.size(), shell.weights.len());
                    for a in 0..p_shell {
                        for b in 0..p_shell {
                            let mij = m_inv[(a, b)];
                            for i in 0..w {
                                for j in 0..w {
                                    let pi = shell.projectors[a * w + i];
                                    let pj = shell.projectors[b * w + j];
                                    let weight = R::constant(shell.weights[i] * shell.weights[j]);
                                    for s in 0..2 {
                                        for t in 0..2 {
                                            op[(s * p + pi, t * p + pj)] +=
                                                v[s * 2 + t] * mij * weight;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                per_k.push(op);
            }
            return Ok(per_k);
        }
        let mut operators = Vec::with_capacity(c.spins * nk);
        for spin in 0..c.spins {
            for point in &c.points {
                let mut op = Matrix::<R>::zeros(p, p);
                for (shell_idx, shell) in spec.shells.iter().enumerate() {
                    let alpha = if channels == 1 {
                        shifts[shell_idx]
                    } else {
                        shifts[shell_idx * channels + spin]
                    };
                    if alpha == R::ZERO {
                        continue;
                    }
                    let metric = Spec::shell_metric(shell, point)?;
                    let m_inv = &metric.inv_sqrt * &metric.inv_sqrt;
                    let (p_shell, w) = (shell.size(), shell.weights.len());
                    for a in 0..p_shell {
                        for b in 0..p_shell {
                            let val = m_inv[(a, b)] * alpha;
                            for i in 0..w {
                                for j in 0..w {
                                    let pi = shell.projectors[a * w + i];
                                    let pj = shell.projectors[b * w + j];
                                    let weight = R::constant(shell.weights[i] * shell.weights[j]);
                                    op[(pi, pj)] += val * weight;
                                }
                            }
                        }
                    }
                }
                operators.push(op);
            }
        }
        return Ok(operators);
    }
    if c.spinor {
        let mut op = Matrix::<R>::zeros(2 * p, 2 * p);
        for (shell_idx, shell) in spec.shells.iter().enumerate() {
            let v = spin_shift_matrix(channels, shifts, shell_idx, axes[shell_idx]);
            if v.iter().all(|z| z.re == R::ZERO && z.im == R::ZERO) {
                continue;
            }
            let (p_shell, w) = (shell.size(), shell.weights.len());
            for a in 0..p_shell {
                for i in 0..w {
                    for j in 0..w {
                        let pi = shell.projectors[a * w + i];
                        let pj = shell.projectors[a * w + j];
                        let weight = R::constant(shell.weights[i] * shell.weights[j]);
                        for s in 0..2 {
                            for t in 0..2 {
                                op[(s * p + pi, t * p + pj)] += v[s * 2 + t] * weight;
                            }
                        }
                    }
                }
            }
        }
        return Ok(vec![op]);
    }
    let mut operators = vec![Matrix::<R>::zeros(p, p); c.spins];
    for (shell_idx, shell) in spec.shells.iter().enumerate() {
        let (p_shell, w) = (shell.size(), shell.weights.len());
        for spin in 0..c.spins {
            let alpha = if channels == 1 {
                shifts[shell_idx]
            } else {
                shifts[shell_idx * channels + spin]
            };
            if alpha == R::ZERO {
                continue;
            }
            let op = &mut operators[spin];
            for a in 0..p_shell {
                for i in 0..w {
                    for j in 0..w {
                        let pi = shell.projectors[a * w + i];
                        let pj = shell.projectors[a * w + j];
                        let weight = R::constant(shell.weights[i] * shell.weights[j]);
                        op[(pi, pj)] += Complex::new(alpha * weight, R::ZERO);
                    }
                }
            }
        }
    }
    Ok(operators)
}

/// Extracts scalar occupations matching the `Probe` convention (formed in the scalar of the
/// crystal, which is the scalar the response kernel runs in):
/// - Restricted ($c.spins == 1$, non-spinor): $2 \times \mathrm{Tr}(n)$.
/// - Time-reversal spinor: $\mathrm{Tr}(n)$ (`channels = 1`).
/// - Magnetic spinor: $(N_+, N_-)$ projected along $\hat{\mathbf{m}}_I$ (`channels = 2`).
/// - Collinear spin-polarized ($c.spins == 2$): per-spin $\mathrm{Tr}(n_s)$ (`channels = 2`).
fn extract_scalar_occupations<R: PeriodicReal>(
    c: &Crystal<R>,
    spec: &Spec,
    axes: &[[R; 3]],
    matrices: &[Vec<Complex<R>>],
) -> Result<Vec<R>> {
    let shells = spec.shells.len();
    let channels = response_channels(c);
    let mut out = Vec::with_capacity(shells * channels);
    if c.spinor && channels == 2 {
        for (shell_idx, shell) in spec.shells.iter().enumerate() {
            let p = shell.size();
            let d = 2 * p;
            let occ = &matrices[shell_idx];
            let (mut n_tot, mut mx, mut my, mut mz) = (R::ZERO, R::ZERO, R::ZERO, R::ZERO);
            for a in 0..p {
                let uu = occ[a * d + a].re;
                let dd = occ[(p + a) * d + (p + a)].re;
                let ud = occ[a * d + (p + a)];
                let du = occ[(p + a) * d + a];
                n_tot += uu + dd;
                mx += (ud + du).re;
                my -= (ud - du).im;
                mz += uu - dd;
            }
            let [hx, hy, hz] = axes[shell_idx];
            let m_proj = hx * mx + hy * my + hz * mz;
            let half = R::constant(0.5);
            out.push(half * (n_tot + m_proj));
            out.push(half * (n_tot - m_proj));
        }
        return Ok(out);
    }
    for shell_idx in 0..shells {
        let p = spec.shells[shell_idx].size();
        let d = if c.spinor { 2 * p } else { p };
        for spin in 0..channels {
            let occ = &matrices[spin * shells + shell_idx];
            let trace = (0..d).fold(R::ZERO, |sum, a| sum + occ[a * d + a].re);
            out.push(R::constant(c.degeneracy()) * trace);
        }
    }
    Ok(out)
}

/// A linear-response probe evaluating crystal shell occupations under potential shifts.
pub struct PeriodicProbe<'a, R: PeriodicReal = f64> {
    pub crystal: &'a Crystal<R>,
    pub ground_state: &'a PeriodicResult<R>,
    pub options: PeriodicOptions,
    hubbard_override: Option<Spec>,
    axes: Vec<[R; 3]>,
}

impl<'a, R: Solvable> PeriodicProbe<'a, R>
where
    Complex<R>: Scalar,
{
    pub fn new(crystal: &'a Crystal<R>, ground_state: &'a PeriodicResult<R>) -> Result<Self> {
        Self::with_hubbard(crystal, ground_state, None)
    }

    pub fn with_hubbard(
        crystal: &'a Crystal<R>,
        ground_state: &'a PeriodicResult<R>,
        hubbard_override: Option<Spec>,
    ) -> Result<Self> {
        require_scope(crystal)?;
        let hub = hubbard_override
            .as_ref()
            .or(crystal.hubbard.as_ref())
            .ok_or_else(|| {
                invalid("PeriodicProbe requires a crystal with a hubbard specification")
            })?;
        if !ground_state.converged {
            return Err(invalid(
                "PeriodicProbe requires a converged ground-state result",
            ));
        }
        super::hubbard_symmetry::require_fixed_atoms(hub, crystal)?;
        let axes = shell_spin_axes(crystal, hub, ground_state);
        Ok(Self {
            crystal,
            ground_state,
            options: ground_state.options.clone(),
            hubbard_override,
            axes,
        })
    }

    fn hubbard_spec(&self) -> Result<&Spec> {
        self.hubbard_override
            .as_ref()
            .or(self.crystal.hubbard.as_ref())
            .ok_or_else(|| invalid("PeriodicProbe requires a crystal with a hubbard specification"))
    }
}

impl<'a, R: Solvable> Probe<R> for PeriodicProbe<'a, R>
where
    Complex<R>: Scalar,
{
    fn shells(&self) -> usize {
        self.hubbard_override
            .as_ref()
            .or(self.crystal.hubbard.as_ref())
            .map_or(0, |h| h.shells.len())
    }

    fn channels(&self) -> usize {
        response_channels(self.crystal)
    }

    fn frozen(&mut self, shifts: &[R]) -> Result<Vec<R>> {
        let hub = self.hubbard_spec()?;
        let s_ops = shift_operators(self.crystal, hub, &self.axes, shifts)?;
        let occ_matrices = self.crystal.frozen_occupations_with(
            self.ground_state,
            Some(&s_ops),
            self.hubbard_override.as_ref(),
        )?;
        extract_scalar_occupations(self.crystal, hub, &self.axes, &occ_matrices)
    }

    fn scf(&mut self, shifts: &[R]) -> Result<Vec<R>> {
        let hub = self.hubbard_spec()?;
        let s_ops = shift_operators(self.crystal, hub, &self.axes, shifts)?;
        let res = self.crystal.solve_with_hubbard(
            &self.options,
            Some(self.ground_state),
            Some(&s_ops),
            self.hubbard_override.as_ref(),
        )?;
        if !res.converged {
            return Err(invalid(format!(
                "SCF under Hubbard shift failed to converge after {} iterations",
                self.options.max_iterations
            )));
        }
        let occ_matrices = match &res.hubbard {
            Some(rep) => rep.occupations.clone(),
            None => hub.occupations(self.crystal, &res.matrices)?,
        };
        extract_scalar_occupations(self.crystal, hub, &self.axes, &occ_matrices)
    }
}

/// The result of linear-response Hubbard U measurement on a crystal.
#[derive(Clone, Debug)]
pub struct ResponseResult {
    /// Full interaction matrix $U = (\chi^0)^{-1} - \chi^{-1}$.
    pub u_matrix: DMatrix<f64>,
    /// Charge-screened interaction matrix.
    pub u_charge: DMatrix<f64>,
    /// Symmetrized non-interacting response matrix $\chi^0$.
    pub chi0: DMatrix<f64>,
    /// Symmetrized interacting response matrix $\chi$.
    pub chi: DMatrix<f64>,
    /// Shifts $\alpha$ (Hartree) used for finite difference.
    pub alphas: Vec<f64>,
    /// Per-shell exchange component $J = F_{ud} - F_{uu}$ (collinear or magnetic spinor).
    pub j_response: Option<Vec<f64>>,
    /// Element symbol per shell.
    pub symbols: Vec<String>,
    /// Whether this response came from a self-consistent outer U loop.
    pub self_consistent: bool,
    /// The full underlying `Response` object.
    pub response: Response,
}

impl ResponseResult {
    /// Off-diagonal opposite-spin block `0.5 * (F_ud + F_du)` across shells when `channels == 2`.
    pub fn u_cross(&self) -> Option<DMatrix<f64>> {
        if self.response.channels != 2 {
            return None;
        }
        let s = self.response.shells;
        Some(DMatrix::from_fn(s, s, |i, j| {
            0.5 * (self.u_matrix[(2 * i, 2 * j + 1)] + self.u_matrix[(2 * i + 1, 2 * j)])
        }))
    }

    /// Reduces the response matrix onto per-element `(Group, effective_u_or_u, j)` checking shell spread.
    pub fn hubbard_u(
        &self,
        form: Form,
        kernel: Kernel,
        j_override: Option<f64>,
        tolerance: f64,
    ) -> Result<Vec<(Group, f64, f64)>> {
        if let Some(jv) = j_override {
            if !jv.is_finite() || jv < 0. {
                return Err(invalid("Hubbard J must be finite and non-negative"));
            }
        }
        let keys: Vec<&str> = self.symbols.iter().map(String::as_str).collect();
        let groups = self.response.hubbard_u(kernel, &keys, tolerance)?;
        let j_vec = self.j_response.as_deref();
        groups
            .into_iter()
            .map(|g| {
                let j_val = match (form, j_override) {
                    (Form::Dudarev, _) => j_override.unwrap_or(0.0),
                    (Form::Liechtenstein | Form::Amf, Some(jv)) => jv,
                    (Form::Liechtenstein | Form::Amf, None) => match j_vec {
                        Some(jv) => {
                            let vals: Vec<f64> = g.shells.iter().map(|&s| jv[s].max(0.0)).collect();
                            vals.iter().sum::<f64>() / vals.len() as f64
                        }
                        None => 0.0,
                    },
                };
                if form == Form::Dudarev && j_val > g.u.max(0.0) {
                    return Err(invalid(format!(
                        "Hubbard J ({j_val:.4} Ha) exceeds extracted U ({:.4} Ha) for {:?}",
                        g.u, g.key
                    )));
                }
                Ok((g.clone(), g.u, j_val))
            })
            .collect()
    }
}

/// The matrix elements of a shell over the bands, row-major, as the complex numbers the sum over
/// states takes.
fn shell_elements<R: PeriodicReal>(
    matrix: &Matrix<R>,
    bands: usize,
    transposed: bool,
) -> Vec<Complex<R>> {
    (0..bands)
        .flat_map(|n| (0..bands).map(move |m| (n, m)))
        .map(|(n, m)| {
            if transposed {
                matrix[(m, n)]
            } else {
                matrix[(n, m)]
            }
        })
        .collect()
}

/// The slopes `f'` of the levels, formed in the scalar of the crystal.
fn slopes_of<R: PeriodicReal>(levels: &[R], result: &PeriodicResult<R>) -> Vec<R> {
    let width = R::constant(result.options.width);
    levels
        .iter()
        .map(|e| result.options.smearing.slope((*e - result.fermi) / width) / width)
        .collect()
}

/// The shell projector of `shell` at k-point `k`, orthonormalized when the spec asks for it.
fn effective_projector<R: PeriodicReal>(
    hub: &Spec,
    shell: &crate::hubbard::Shell,
    point: &crate::KPoint<R>,
) -> Result<Matrix<R>> {
    let q_raw = Spec::shell_q_raw(shell, &point.projections);
    if hub.projector == mandacaru_models::hubbard::Projector::Orthonormal {
        let metric = Spec::shell_metric(shell, point)?;
        Ok(&q_raw * &metric.inv_sqrt)
    } else {
        Ok(q_raw)
    }
}

/// Evaluates the non-interacting response matrix $\chi^0$ analytically via sum-over-states: the
/// shell matrices over the bands are formed in the scalar of the crystal from its eigenvectors, and
/// the levels, occupations and slopes enter the sum over states of the response kernel in the same
/// scalar.
pub fn sum_over_states_chi0<R: PeriodicReal>(
    crystal: &Crystal<R>,
    result: &PeriodicResult<R>,
) -> Result<DMatrix<R>>
where
    Complex<R>: Scalar,
{
    require_scope(crystal)?;
    let hub = crystal.hubbard.as_ref().ok_or_else(|| {
        invalid("sum_over_states_chi0 requires a crystal with a hubbard specification")
    })?;
    let shells = hub.shells.len();
    let channels = response_channels(crystal);
    let nk = crystal.points.len();
    let m = crystal.bands();
    let degeneracy = crystal.degeneracy();
    let axes = shell_spin_axes(crystal, hub, result);
    let zero = Complex::new(R::ZERO, R::ZERO);
    let half = R::constant(0.5);

    if crystal.spins == 1 {
        let mut all_elements: Vec<Vec<Vec<Complex<R>>>> = Vec::with_capacity(nk);
        for k in 0..nk {
            let coeff = result.coefficients[k].matrix(&crystal.context)?;
            let mut shell_matrices = Vec::with_capacity(shells * channels);
            for (shell_idx, shell) in hub.shells.iter().enumerate() {
                let q_eff = effective_projector(hub, shell, &crystal.points[k])?;
                if crystal.spinor && channels == 2 {
                    let u_mat = coeff.rows(0, crystal.m).adjoint() * &q_eff;
                    let d_mat = coeff.rows(crystal.m, crystal.m).adjoint() * &q_eff;
                    let uu = &u_mat * u_mat.adjoint();
                    let dd = &d_mat * d_mat.adjoint();
                    let ud = &u_mat * d_mat.adjoint();
                    let du = &d_mat * u_mat.adjoint();
                    let [mx, my, mz] = axes[shell_idx];
                    for ch in 0..2 {
                        let sign = if ch == 0 { R::ONE } else { -R::ONE };
                        let p00 = Complex::new(half * (R::ONE + sign * mz), R::ZERO);
                        let p11 = Complex::new(half * (R::ONE - sign * mz), R::ZERO);
                        let p01 = Complex::new(half * sign * mx, -(half * sign * my));
                        let p10 = Complex::new(half * sign * mx, half * sign * my);
                        let mat = &uu * p00 + &ud * p01 + &du * p10 + &dd * p11;
                        shell_matrices.push(shell_elements(&mat, m, false));
                    }
                } else {
                    let mat = if crystal.spinor {
                        let u_mat = coeff.rows(0, crystal.m).adjoint() * &q_eff;
                        let d_mat = coeff.rows(crystal.m, crystal.m).adjoint() * &q_eff;
                        &u_mat * u_mat.adjoint() + &d_mat * d_mat.adjoint()
                    } else {
                        let a_mat = coeff.adjoint() * &q_eff;
                        &a_mat * a_mat.adjoint()
                    };
                    shell_matrices.push(shell_elements(&mat, m, true));
                }
            }
            all_elements.push(shell_matrices);
        }
        let _ = zero;

        let mut levels = Vec::with_capacity(nk);
        let mut occ_storage = Vec::with_capacity(nk);
        let mut slope_storage = Vec::with_capacity(nk);
        for k in 0..nk {
            levels.push(result.eigenvalues[k].clone());
            occ_storage.push(
                result.occupations[k]
                    .iter()
                    .map(|f| *f / R::constant(degeneracy))
                    .collect::<Vec<R>>(),
            );
            slope_storage.push(slopes_of(&result.eigenvalues[k], result));
        }
        let block_slices: Vec<Vec<&[Complex<R>]>> = all_elements
            .iter()
            .map(|shell| shell.iter().map(Vec::as_slice).collect())
            .collect();
        let blocks: Vec<StateBlock<R>> = (0..nk)
            .map(|k| StateBlock {
                weight: crystal.points[k].weight,
                levels: &levels[k],
                occupations: &occ_storage[k],
                slopes: &slope_storage[k],
                elements: &block_slices[k],
            })
            .collect();
        let sum = sum_over_states(&blocks, degeneracy)?;
        Ok(sum.total())
    } else {
        let n_dim = shells * channels;
        let mut pairs = DMatrix::<R>::zeros(n_dim, n_dim);
        let mut s_vec = vec![R::ZERO; n_dim];
        let mut total_slope = R::ZERO;

        for spin in 0..2 {
            for k in 0..nk {
                let weight = crystal.points[k].weight;
                let coeff = result.coefficients[spin * nk + k].matrix(&crystal.context)?;
                let levels = result.eigenvalues[spin * nk + k].clone();
                let occ = result.occupations[spin * nk + k].clone();
                let slopes = slopes_of(&result.eigenvalues[spin * nk + k], result);

                let mut shell_matrices = Vec::with_capacity(shells);
                for shell in &hub.shells {
                    let q_eff = effective_projector(hub, shell, &crystal.points[k])?;
                    let a_mat = coeff.adjoint() * &q_eff;
                    let mat = &a_mat * a_mat.adjoint();
                    shell_matrices.push(shell_elements(&mat, m, true));
                }

                for n_idx in 0..m {
                    total_slope += weight * slopes[n_idx];
                    for i in 0..shells {
                        let idx_i = i * 2 + spin;
                        s_vec[idx_i] +=
                            weight * slopes[n_idx] * shell_matrices[i][n_idx * m + n_idx].re;
                    }
                    for m_idx in 0..m {
                        let gap = levels[n_idx] - levels[m_idx];
                        let c = if gap.mag() < R::constant(DEGENERATE) {
                            half * (slopes[n_idx] + slopes[m_idx])
                        } else {
                            (occ[n_idx] - occ[m_idx]) / gap
                        };
                        for i in 0..shells {
                            let idx_i = i * 2 + spin;
                            let a = shell_matrices[i][n_idx * m + m_idx];
                            for j in 0..shells {
                                let idx_j = j * 2 + spin;
                                let b = shell_matrices[j][m_idx * m + n_idx];
                                pairs[(idx_i, idx_j)] += weight * c * (a * b).re;
                            }
                        }
                    }
                }
            }
        }

        // `NO_SLOPE`, or the smallest normal number where `R` cannot hold it.
        let floor = if R::constant(NO_SLOPE) > R::TINY {
            R::constant(NO_SLOPE)
        } else {
            R::TINY
        };
        let fermi = if total_slope.mag() < floor {
            DMatrix::zeros(n_dim, n_dim)
        } else {
            DMatrix::from_fn(n_dim, n_dim, |i, j| -s_vec[i] * s_vec[j] / total_slope)
        };

        Ok(pairs + fermi)
    }
}

/// Evaluates the linear-response Hubbard interaction matrix using the converged ground state of `crystal`.
pub fn hubbard_response<R: Solvable>(
    crystal: &Crystal<R>,
    result: &PeriodicResult<R>,
    alphas: &[f64],
) -> Result<ResponseResult>
where
    Complex<R>: Scalar,
{
    if alphas.is_empty() {
        return Err(invalid("alphas cannot be empty"));
    }
    let fit = if alphas.len() >= 2 {
        Fit::Richardson
    } else {
        Fit::Central
    };
    let options = Options::new(alphas, fit)?;
    hubbard_response_with_options(crystal, result, &options)
}

/// Identifies symmetry-equivalent full-mesh shell columns when crystal space-group
/// operations map Hubbard shells bijectively with matching species, `l`, `U`, `J`, total charge,
/// and magnetic moment magnitude (`flip` if moments reverse sign).
pub fn detect_column_sources<R: PeriodicReal>(
    crystal: &Crystal<R>,
    result: &PeriodicResult<R>,
) -> Vec<ColumnSource> {
    let Some(spec) = &crystal.hubbard else {
        return Vec::new();
    };
    let n = spec.shells.len();
    let default_out = || vec![ColumnSource::Direct; n];
    if n <= 1 {
        return default_out();
    }
    let Some(desc) = &crystal.description else {
        return default_out();
    };
    if desc.point_group.is_some() {
        return default_out();
    }
    let Some(ops) = &desc.operations else {
        return default_out();
    };
    let Some(report) = &result.hubbard else {
        return default_out();
    };
    let charges: Vec<f64> = (0..n)
        .map(|i| {
            let p = spec.shells[i].size();
            (0..crystal.spins)
                .fold(R::ZERO, |sum, s| {
                    sum + R::constant(crystal.degeneracy()) * report.occupation_trace(s, i, p)
                })
                .report()
        })
        .collect();
    let moments: Vec<f64> = if crystal.spins == 2 {
        (0..n)
            .map(|i| {
                let p = spec.shells[i].size();
                (report.occupation_trace(0, i, p) - report.occupation_trace(1, i, p)).report()
            })
            .collect()
    } else if crystal.spinor && !crystal.time_reversal {
        let axes = shell_spin_axes(crystal, spec, result);
        (0..n)
            .map(|i| {
                let p = spec.shells[i].size();
                let d = 2 * p;
                let occ = report.occupation(0, i);
                let (mut mx, mut my, mut mz) = (R::ZERO, R::ZERO, R::ZERO);
                for a in 0..p {
                    let ud = occ[a * d + (p + a)];
                    let du = occ[(p + a) * d + a];
                    mx += (ud + du).re;
                    my -= (ud - du).im;
                    mz += occ[a * d + a].re - occ[(p + a) * d + (p + a)].re;
                }
                (mx * axes[i][0] + my * axes[i][1] + mz * axes[i][2]).report()
            })
            .collect()
    } else {
        vec![0.0; n]
    };

    let mut atom_to_shell = std::collections::HashMap::new();
    for (s, shell) in spec.shells.iter().enumerate() {
        atom_to_shell
            .entry(shell.atom)
            .or_insert_with(Vec::new)
            .push(s);
    }
    let mut out = vec![ColumnSource::Direct; n];
    'shell: for j in 1..n {
        for (op_idx, atom_map) in ops.atom_maps.iter().enumerate() {
            let anti = ops
                .anti_unitary
                .as_ref()
                .and_then(|v| v.get(op_idx).copied())
                .unwrap_or(false);
            let mut rows = vec![(0usize, false); n];
            let mut valid = true;
            for dst in 0..n {
                // Find src atom mapped to spec.shells[dst].atom under ops[op_idx]
                let target_atom = spec.shells[dst].atom;
                let Some((src_atom, _)) = atom_map
                    .iter()
                    .enumerate()
                    .find(|&(_, &mapped)| mapped == target_atom)
                else {
                    valid = false;
                    break;
                };
                let Some(src_list) = atom_to_shell.get(&src_atom) else {
                    valid = false;
                    break;
                };
                let Some(&src) = src_list.iter().find(|&&s| {
                    let a = &spec.shells[s];
                    let b = &spec.shells[dst];
                    a.symbol == b.symbol
                        && a.l == b.l
                        && (a.u - b.u).abs() < 1e-10
                        && (a.j - b.j).abs() < 1e-10
                }) else {
                    valid = false;
                    break;
                };
                if (charges[src] - charges[dst]).abs() > 1e-4 {
                    valid = false;
                    break;
                }
                let flip = if (moments[src] - moments[dst]).abs() <= 1e-4 {
                    false
                } else if (moments[src] + moments[dst]).abs() <= 1e-4 {
                    true
                } else {
                    valid = false;
                    break;
                };
                let _ = anti;
                rows[dst] = (src, flip);
            }
            if !valid {
                continue;
            }
            // A global space-group operation either preserves every shell's spin orientation
            // (`flip == false`) or reverses all of them uniformly (`flip == true`, anti-unitary).
            let global_flip = rows[0].1;
            if rows.iter().any(|&(_, f)| f != global_flip) {
                continue;
            }
            let (rep, _) = rows[j];
            if rep < j && matches!(out[rep], ColumnSource::Direct) {
                out[j] = ColumnSource::Mapped { rep, rows };
                continue 'shell;
            }
        }
    }
    out
}

/// Evaluates linear-response Hubbard parameters with custom response options.
pub fn hubbard_response_with_options<R: Solvable>(
    crystal: &Crystal<R>,
    result: &PeriodicResult<R>,
    options: &Options,
) -> Result<ResponseResult>
where
    Complex<R>: Scalar,
{
    let column_sources = detect_column_sources(crystal, result);
    hubbard_response_with_symmetry(crystal, result, options, &column_sources)
}

/// Evaluates linear-response Hubbard parameters with an explicit `Spec` and `ColumnSource` map.
pub fn hubbard_response_with_spec_and_symmetry<R: Solvable>(
    crystal: &Crystal<R>,
    result: &PeriodicResult<R>,
    hubbard_override: Option<&Spec>,
    options: &Options,
    column_sources: &[ColumnSource],
) -> Result<ResponseResult>
where
    Complex<R>: Scalar,
{
    let mut probe = PeriodicProbe::with_hubbard(crystal, result, hubbard_override.cloned())?;
    let response =
        model_hr::measure_with_symmetry(&crystal.context, &mut probe, options, column_sources)?;
    let u_charge = if response.channels == 1 {
        response.kernel(Kernel::SpinSummed)?
    } else {
        response.kernel(Kernel::Charge)?
    };
    let j_response = if response.channels == 2 {
        Some(response.j_response()?)
    } else {
        None
    };
    let symbols = hubbard_override
        .or(crystal.hubbard.as_ref())
        .map(|h| h.shells.iter().map(|s| s.symbol.clone()).collect())
        .unwrap_or_default();
    // The report boundary: the kernel ran in the crystal's scalar; each number is an exact `R`
    // value, widened once into the `f64` the result (Python floats, Hubbard parameters) holds.
    let wide = |m: &DMatrix<R>| m.map(|x| x.report());
    Ok(ResponseResult {
        u_matrix: wide(&response.u),
        u_charge: wide(&u_charge),
        chi0: wide(&response.chi0),
        chi: wide(&response.chi),
        alphas: options.alphas.clone(),
        j_response: j_response.map(|j| j.into_iter().map(|x| x.report()).collect()),
        symbols,
        self_consistent: false,
        response: response.reported(),
    })
}

/// Evaluates linear-response Hubbard parameters with explicit `ColumnSource` symmetry map.
pub fn hubbard_response_with_symmetry<R: Solvable>(
    crystal: &Crystal<R>,
    result: &PeriodicResult<R>,
    options: &Options,
    column_sources: &[ColumnSource],
) -> Result<ResponseResult>
where
    Complex<R>: Scalar,
{
    hubbard_response_with_spec_and_symmetry(crystal, result, None, options, column_sources)
}
