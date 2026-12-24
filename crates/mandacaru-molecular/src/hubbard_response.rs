//! Linear-response determination of Hubbard `U` parameters for molecules.
//!
//! Uses [`mandacaru_models::hubbard_response`] (`Probe`, `measure`, `sum_over_states`) on top of
//! [`MolecularIntegrals::kohn_sham_from`] (collinear) and
//! [`MolecularIntegrals::spinor_kohn_sham_shifted`] (spinor), holding particle count fixed via
//! Fermi-Dirac chemical-potential re-solving in both frozen and restarted SCF passes.

use super::{
    hubbard::MolecularHubbard,
    integrals::MolecularIntegrals,
    invalid, occupation,
    real::MolecularReal,
    scf::{MeanField, ScfOptions},
};
use mandacaru_math::smearing::Smearing;
use mandacaru_math::{raised_tolerance, Result};
use mandacaru_models::{
    hubbard::Form, hubbard_response as model_hr, hubbard_response::sum_over_states,
    hubbard_response::Fit, hubbard_response::Group, hubbard_response::Kernel,
    hubbard_response::Options, hubbard_response::Probe, hubbard_response::Response,
    hubbard_response::StateBlock, hubbard_response::DEGENERATE, hubbard_response::NO_SLOPE,
    spin::SpinRep,
};
use nalgebra::DMatrix;
use num_complex::Complex;

mod analytic;
mod atomic;

type Matrix<R> = DMatrix<Complex<R>>;

/// The multiples of the rounding unit the spin-axis threshold of a spinor reference is never
/// under (float64: the threshold as entered).
const AXIS_UNITS: u32 = 64;

/// The shell projector `q` (a float64 table of the Loewdin basis) rounded once into `R`.
fn projector<R: MolecularReal>(q: &DMatrix<f64>) -> Matrix<R> {
    q.map(|v| Complex::new(R::constant(v), R::ZERO))
}

/// Returns `(is_spinor, channels_per_shell, degeneracy, shell_spin_axes)`; the axes are reported
/// (float64) from the state's density at `R`.
fn response_layout<R: MolecularReal>(
    hub: &MolecularHubbard,
    gs: &MeanField<R>,
    m: usize,
) -> (bool, usize, f64, Vec<[f64; 3]>) {
    let spinor = gs.method == SpinRep::Spinor;
    if !spinor {
        let channels = if gs.method == SpinRep::Unrestricted {
            2
        } else {
            1
        };
        let degen = if channels == 1 { 2.0 } else { 1.0 };
        return (false, channels, degen, vec![[0., 0., 1.]; hub.shells.len()]);
    }
    let d = &gs.densities[0];
    let mut axes = Vec::with_capacity(hub.shells.len());
    let mut magnetic = false;
    for shell in &hub.shells {
        let q = projector::<R>(&shell.q);
        let uu = (&q.transpose() * d.view((0, 0), (m, m)) * &q).trace().re;
        let dd = (&q.transpose() * d.view((m, m), (m, m)) * &q).trace().re;
        let ud = (&q.transpose() * d.view((0, m), (m, m)) * &q).trace();
        let du = (&q.transpose() * d.view((m, 0), (m, m)) * &q).trace();
        let mx = (ud + du).re;
        let my = (Complex::new(R::ZERO, R::ONE) * (ud - du)).re;
        let mz = uu - dd;
        let norm = (mx * mx + my * my + mz * mz).root();
        if norm > raised_tolerance::<R>(1e-4, AXIS_UNITS) {
            magnetic = true;
            axes.push([
                (mx / norm).report(),
                (my / norm).report(),
                (mz / norm).report(),
            ]);
        } else {
            axes.push([0., 0., 1.]);
        }
    }
    let channels = if magnetic { 2 } else { 1 };
    (true, channels, 1.0, axes)
}

fn build_shift_matrices<R: MolecularReal>(
    hub: &MolecularHubbard,
    m: usize,
    spinor: bool,
    channels: usize,
    axes: &[[f64; 3]],
    shifts: &[R],
) -> Vec<Matrix<R>> {
    // The shifts are the finite-difference steps in `R`; the axes are geometry, rounded once.
    let c = |re: R, im: R| Complex::new(re, im);
    if spinor {
        let mut op = Matrix::<R>::zeros(2 * m, 2 * m);
        for (i, shell) in hub.shells.iter().enumerate() {
            let q = projector::<R>(&shell.q);
            let proj = &q * q.transpose();
            let add_block = |op: &mut Matrix<R>, r0: usize, c0: usize, s: Complex<R>| {
                let mut block = op.view_mut((r0, c0), (m, m));
                block += &proj * s;
            };
            if channels == 1 {
                let a = c(shifts[i], R::ZERO);
                add_block(&mut op, 0, 0, a);
                add_block(&mut op, m, m, a);
            } else {
                let (ap, am) = (shifts[2 * i], shifts[2 * i + 1]);
                let half = R::constant(0.5);
                let avg = half * (ap + am);
                let diff = half * (ap - am);
                let [mx, my, mz] = axes[i].map(R::constant);
                add_block(&mut op, 0, 0, c(avg + diff * mz, R::ZERO));
                add_block(&mut op, m, m, c(avg - diff * mz, R::ZERO));
                add_block(&mut op, 0, m, c(diff * mx, -diff * my));
                add_block(&mut op, m, 0, c(diff * mx, diff * my));
            }
        }
        return vec![op];
    }
    let mut ops = vec![Matrix::<R>::zeros(m, m); channels];
    for (i, shell) in hub.shells.iter().enumerate() {
        let q = projector::<R>(&shell.q);
        let proj = &q * q.transpose();
        for s in 0..channels {
            let alpha = shifts[i * channels + s];
            if alpha != R::ZERO {
                ops[s] += &proj * c(alpha, R::ZERO);
            }
        }
    }
    ops
}

fn extract_shell_occupations<R: MolecularReal>(
    hub: &MolecularHubbard,
    d: &[Matrix<R>],
    m: usize,
    spinor: bool,
    channels: usize,
    degen: f64,
    axes: &[[f64; 3]],
) -> Vec<R> {
    let mut out = Vec::with_capacity(hub.shells.len() * channels);
    if spinor {
        let dm = &d[0];
        for (i, shell) in hub.shells.iter().enumerate() {
            let q = projector::<R>(&shell.q);
            let uu = (&q.transpose() * dm.view((0, 0), (m, m)) * &q).trace().re;
            let dd = (&q.transpose() * dm.view((m, m), (m, m)) * &q).trace().re;
            if channels == 1 {
                out.push(uu + dd);
            } else {
                let ud = (&q.transpose() * dm.view((0, m), (m, m)) * &q).trace();
                let du = (&q.transpose() * dm.view((m, 0), (m, m)) * &q).trace();
                let mx = (ud + du).re;
                let my = (Complex::new(R::ZERO, R::ONE) * (ud - du)).re;
                let mz = uu - dd;
                let n_tot = uu + dd;
                let [hx, hy, hz] = axes[i].map(R::constant);
                let m_proj = hx * mx + hy * my + hz * mz;
                let half = R::constant(0.5);
                out.push(half * (n_tot + m_proj));
                out.push(half * (n_tot - m_proj));
            }
        }
        return out;
    }
    for shell in &hub.shells {
        let q = projector::<R>(&shell.q);
        for ds in d.iter().take(channels) {
            out.push(R::constant(degen) * (&q.transpose() * ds * &q).trace().re);
        }
    }
    out
}

/// A linear-response probe measuring molecular Hubbard shell occupations under shifts. The
/// reference, the shifted Fock matrices, the densities and the SCF are `R`; the shifts, the
/// occupations it reports and the response it measures are float64 reports.
pub struct MolecularProbe<'a, R: MolecularReal = f64> {
    pub integrals: &'a MolecularIntegrals<R>,
    pub ground_state: &'a MeanField<R>,
    pub functional: &'a str,
    pub width: f64,
    pub options: ScfOptions,
    spinor: bool,
    channels: usize,
    degen: f64,
    axes: Vec<[f64; 3]>,
    ground_fock: Vec<Matrix<R>>,
    ground_integer: bool,
}

impl<'a, R: MolecularReal> MolecularProbe<'a, R> {
    pub fn new(
        integrals: &'a MolecularIntegrals<R>,
        ground_state: &'a MeanField<R>,
        functional: &'a str,
    ) -> Result<Self> {
        let hub = integrals.hubbard().ok_or_else(|| {
            invalid("molecular hubbard_response requires a molecule with hubbard_u shells")
        })?;
        if !ground_state.converged {
            return Err(invalid(
                "molecular hubbard_response requires a converged SCF reference",
            ));
        }
        integrals
            .require_hubbard_scope(functional, mandacaru_models::hubbard_request::Use::Response)?;

        let m = integrals.m();
        let (spinor, channels, degen, axes) = response_layout(hub, ground_state, m);
        let ground_fock = if spinor {
            vec![
                integrals
                    .spinor_kohn_sham_fock(functional, &ground_state.densities[0])?
                    .0,
            ]
        } else {
            integrals
                .kohn_sham_fock(functional, &ground_state.densities)?
                .0
        };
        let width = ground_state
            .smearing_width
            .map_or(occupation::DEFAULT_WIDTH, |w| w.report());
        let ground_integer = ground_state
            .occupations
            .iter()
            .all(|o| occupation::is_integer(o));
        Ok(Self {
            integrals,
            ground_state,
            functional,
            width,
            options: ScfOptions {
                tolerance: 1e-8,
                guesses: 1,
                ..ScfOptions::default()
            },
            spinor,
            channels,
            degen,
            axes,
            ground_fock,
            ground_integer,
        })
    }
}

impl<'a, R: MolecularReal> Probe<R> for MolecularProbe<'a, R> {
    fn shells(&self) -> usize {
        self.integrals.hubbard().map_or(0, |h| h.shells.len())
    }

    fn channels(&self) -> usize {
        self.channels
    }

    fn frozen(&mut self, shifts: &[R]) -> Result<Vec<R>> {
        let hub = self
            .integrals
            .hubbard()
            .ok_or_else(|| invalid("Hubbard response requires Hubbard corrections"))?;
        let m = self.integrals.m();
        let s_ops =
            build_shift_matrices::<R>(hub, m, self.spinor, self.channels, &self.axes, shifts);
        let occ_counts: Vec<usize> = if self.spinor {
            vec![self.ground_state.particles[0] + self.ground_state.particles[1]]
        } else if self.channels == 1 {
            vec![self.ground_state.particles[0]]
        } else {
            self.ground_state.particles.to_vec()
        };
        let mut densities = Vec::with_capacity(self.ground_fock.len());
        for ((f0, sh), &n) in self.ground_fock.iter().zip(&s_ops).zip(&occ_counts) {
            let (levels, coeff) = mandacaru_math::linalg::eigen(f0 + sh)?;
            let occ = occupation::fermi_dirac(&levels, n, R::constant(self.width))?;
            densities.push(occupation::density(&coeff, &occ));
        }
        Ok(extract_shell_occupations(
            hub,
            &densities,
            m,
            self.spinor,
            self.channels,
            self.degen,
            &self.axes,
        ))
    }

    fn scf(&mut self, shifts: &[R]) -> Result<Vec<R>> {
        let hub = self
            .integrals
            .hubbard()
            .ok_or_else(|| invalid("Hubbard response requires Hubbard corrections"))?;
        let m = self.integrals.m();
        let s_ops =
            build_shift_matrices::<R>(hub, m, self.spinor, self.channels, &self.axes, shifts);
        let res = if self.spinor {
            self.integrals.spinor_kohn_sham_shifted(
                self.functional,
                self.ground_state,
                Some(&s_ops[0]),
                Some(self.width),
                &self.options,
            )?
        } else {
            self.integrals.kohn_sham_from(
                self.functional,
                self.ground_state,
                Some(&s_ops),
                Some(self.width),
                &self.options,
            )?
        };
        if !res.converged {
            return Err(invalid(format!(
                "molecular SCF under Hubbard shift failed to converge after {} iterations",
                self.options.max_iterations
            )));
        }
        if self.ground_integer && res.aufbau_inversion.is_some() {
            return Err(invalid(
                "Hubbard shift alpha crossed a frontier gap on an integer-occupied molecule; use smaller alphas or a smeared reference",
            ));
        }
        Ok(extract_shell_occupations(
            hub,
            &res.densities,
            m,
            self.spinor,
            self.channels,
            self.degen,
            &self.axes,
        ))
    }
}

/// Result of molecular linear-response Hubbard U measurement.
#[derive(Clone, Debug)]
pub struct ResponseResult {
    pub u_matrix: DMatrix<f64>,
    pub u_charge: DMatrix<f64>,
    pub chi0: DMatrix<f64>,
    pub chi: DMatrix<f64>,
    pub alphas: Vec<f64>,
    pub j_response: Option<Vec<f64>>,
    pub symbols: Vec<String>,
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

    /// Groups shells by element symbol checking spread tolerance via `models::hubbard_response`.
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

/// The elements of a shell's matrix over the states, row-major.
fn shell_elements<R: MolecularReal>(matrix: &Matrix<R>, n_orb: usize) -> Vec<Complex<R>> {
    (0..n_orb)
        .flat_map(|r| (0..n_orb).map(move |s| (r, s)))
        .map(|(r, s)| matrix[(r, s)])
        .collect()
}

/// Analytic non-interacting response $\chi^0$ via sum-over-states (`StateBlock`) on a molecule:
/// the shell matrices over the states are formed at `R` from the state's orbitals, and the
/// states, levels and occupations enter the sum over states in the same scalar.
pub fn sum_over_states_chi0<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    ground_state: &MeanField<R>,
    width: f64,
) -> Result<DMatrix<R>> {
    let hub = integrals
        .hubbard()
        .ok_or_else(|| invalid("sum_over_states_chi0 requires a molecule with hubbard_u shells"))?;
    if let Some(name) = ground_state.functional.as_deref() {
        integrals.require_hubbard_scope(name, mandacaru_models::hubbard_request::Use::Response)?;
    }
    let m = integrals.m();
    let (spinor, channels, degen, axes) = response_layout(hub, ground_state, m);
    let shells = hub.shells.len();
    let width = R::constant(width);
    let (half, ten) = (R::constant(0.5), R::constant(10.));
    let mu_fermi = |levels: &[R], occ: &[R]| -> R {
        let mut pairs: Vec<(R, R)> = levels.iter().copied().zip(occ.iter().copied()).collect();
        pairs.sort_by(|a, b| a.0.total_order(b.0));
        if let Some(pos) = pairs.iter().position(|(_, f)| *f < half) {
            if pos > 0 {
                half * (pairs[pos - 1].0 + pairs[pos].0)
            } else {
                pairs[0].0 - ten * width
            }
        } else {
            pairs.last().map_or(R::ZERO, |(e, _)| *e + ten * width)
        }
    };

    let c64 = |re: f64, im: f64| Complex::new(R::constant(re), R::constant(im));
    if ground_state.densities.len() == 1 {
        let c = &ground_state.coefficients[0];
        let levels = ground_state.energies[0].clone();
        let levels = &levels;
        let n_orb = levels.len();
        let occ = ground_state.occupations[0].clone();
        let occ = &occ;
        let mu = mu_fermi(levels, occ);
        let slopes: Vec<R> = levels
            .iter()
            .map(|e| Smearing::FermiDirac.slope((*e - mu) / width) / width)
            .collect();
        let mut matrices = Vec::with_capacity(shells * channels);
        for (i, shell) in hub.shells.iter().enumerate() {
            let q = projector::<R>(&shell.q);
            if !spinor {
                let a = c.adjoint() * &q;
                let mat = &a * a.adjoint();
                matrices.push(shell_elements(&mat, n_orb));
            } else {
                let u_a = c.rows(0, m).adjoint() * &q;
                let d_a = c.rows(m, m).adjoint() * &q;
                let uu = &u_a * u_a.adjoint();
                let dd = &d_a * d_a.adjoint();
                if channels == 1 {
                    let mat = &uu + &dd;
                    matrices.push(shell_elements(&mat, n_orb));
                } else {
                    let ud = &u_a * d_a.adjoint();
                    let du = &d_a * u_a.adjoint();
                    let [mx, my, mz] = axes[i];
                    for ch in 0..2 {
                        let sgn = if ch == 0 { 1.0 } else { -1.0 };
                        let mat = (&uu + &dd) * c64(0.5, 0.0)
                            + (&uu - &dd) * c64(0.5 * sgn * mz, 0.0)
                            + &ud * c64(0.5 * sgn * mx, -0.5 * sgn * my)
                            + &du * c64(0.5 * sgn * mx, 0.5 * sgn * my);
                        matrices.push(shell_elements(&mat, n_orb));
                    }
                }
            }
        }
        let slices: Vec<&[Complex<R>]> = matrices.iter().map(Vec::as_slice).collect();
        let blocks = [StateBlock {
            weight: R::ONE,
            levels,
            occupations: occ,
            slopes: &slopes,
            elements: &slices,
        }];
        return Ok(sum_over_states(&blocks, degen)?.total());
    }

    // Collinear unrestricted (two spin channels, one coupled chemical potential is spin-independent
    // because particle numbers per spin are held fixed independently -> two separate StateBlock runs
    // placed on the block-diagonal channels in `2*shells x 2*shells`? Wait: in Probe each spin N_s is
    // held fixed separately, so each spin solves its own chemical potential -> chi0_spin is diagonal in
    // spin, identically matching two independent single-spin sum-over-states calls!).
    let mut chi0 = DMatrix::<R>::zeros(shells * 2, shells * 2);
    for spin in 0..2 {
        let c = &ground_state.coefficients[spin];
        let levels = ground_state.energies[spin].clone();
        let levels = &levels;
        let n_orb = levels.len();
        let occ = ground_state.occupations[spin].clone();
        let occ = &occ;
        let mu = mu_fermi(levels, occ);
        let slopes: Vec<R> = levels
            .iter()
            .map(|e| Smearing::FermiDirac.slope((*e - mu) / width) / width)
            .collect();
        let mut matrices = Vec::with_capacity(shells);
        for shell in &hub.shells {
            let q = projector::<R>(&shell.q);
            let a = c.adjoint() * &q;
            let mat = &a * a.adjoint();
            matrices.push(shell_elements(&mat, n_orb));
        }
        let slices: Vec<&[Complex<R>]> = matrices.iter().map(Vec::as_slice).collect();
        let blocks = [StateBlock {
            weight: R::ONE,
            levels,
            occupations: occ,
            slopes: &slopes,
            elements: &slices,
        }];
        let chi_s = sum_over_states(&blocks, 1.0)?.total();
        for i in 0..shells {
            for j in 0..shells {
                chi0[(i * 2 + spin, j * 2 + spin)] = chi_s[(i, j)];
            }
        }
    }
    let _ = (DEGENERATE, NO_SLOPE);
    Ok(chi0)
}

/// Evaluates molecular linear-response Hubbard `U` parameters with default fit options.
pub fn hubbard_response<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    ground_state: &MeanField<R>,
    functional: &str,
    alphas: &[f64],
) -> Result<ResponseResult> {
    let options = default_options::<R>(alphas)?;
    hubbard_response_with_options(integrals, ground_state, functional, &options)
}

/// The fit of a list of shifts: a central difference of one, Richardson over several.
fn default_options<R: MolecularReal>(alphas: &[f64]) -> Result<Options> {
    if alphas.is_empty() {
        return Err(invalid("alphas cannot be empty"));
    }
    let fit = if alphas.len() >= 2 {
        Fit::Richardson
    } else {
        Fit::Central
    };
    let mut options = Options::new(alphas, fit)?;
    // The occupation quotients of a float32 cycle carry its rounding noise divided by the shift:
    // the asymmetry gate is set per type (a float32 response is solved, never refused).
    if std::mem::size_of::<R>() == 4 {
        options.asymmetry_limit = 1e-2;
    }
    Ok(options)
}

/// Evaluates molecular linear-response Hubbard `U` parameters with custom response options. A
/// float32 reference, or an all-electron `+U` shell reference at any precision, that the analytic
/// route covers ([`hubbard_response_analytic`]) is solved by it; every other reference measures
/// the response by the finite difference of shifted SCFs.
pub fn hubbard_response_with_options<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    ground_state: &MeanField<R>,
    functional: &str,
    options: &Options,
) -> Result<ResponseResult> {
    if (R::ANALYTIC_HUBBARD_RESPONSE || integrals.atomic_hubbard.is_some())
        && analytic::refusal(integrals, ground_state, functional).is_none()
    {
        return analytic_with_options(integrals, ground_state, functional, options);
    }
    let mut probe = MolecularProbe::new(integrals, ground_state, functional)?;
    let response = model_hr::measure(&integrals.context, &mut probe, options)?;
    finish(integrals, response, options)
}

/// The linear-response Hubbard `U` parameters from the analytic coupled-perturbed response
/// (`analytic`), at any precision; the reference is refused, by the reason, when the route does
/// not cover it. The shifts only select the fit: the response of a linear probe does not depend
/// on them.
pub fn hubbard_response_analytic<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    ground_state: &MeanField<R>,
    functional: &str,
    alphas: &[f64],
) -> Result<ResponseResult> {
    let options = default_options::<R>(alphas)?;
    analytic_with_options(integrals, ground_state, functional, &options)
}

fn analytic_with_options<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    ground_state: &MeanField<R>,
    functional: &str,
    options: &Options,
) -> Result<ResponseResult> {
    if !ground_state.converged {
        return Err(invalid(
            "molecular hubbard_response requires a converged SCF reference",
        ));
    }
    integrals
        .require_hubbard_scope(functional, mandacaru_models::hubbard_request::Use::Response)?;
    if let Some(reason) = analytic::refusal(integrals, ground_state, functional) {
        return Err(analytic::refused(reason));
    }
    let mut probe = analytic::linearize(integrals, ground_state)?;
    let response = model_hr::measure(&integrals.context, &mut probe, options)?;
    finish(integrals, response, options)
}

/// The result of a measured response: the kernels and the symbols of the shells.
fn finish<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    response: Response<R>,
    options: &Options,
) -> Result<ResponseResult> {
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
    let symbols = integrals
        .hubbard()
        .map(|h| h.shells.iter().map(|s| s.symbol.clone()).collect())
        .unwrap_or_default();
    // The report boundary: the kernel ran in the scalar of the reference; each number is an exact
    // `R` value, widened once into the `f64` the result (Python floats, Hubbard parameters) holds.
    let wide = |m: &DMatrix<R>| m.map(|x| x.report());
    Ok(ResponseResult {
        u_matrix: wide(&response.u),
        u_charge: wide(&u_charge),
        chi0: wide(&response.chi0),
        chi: wide(&response.chi),
        alphas: options.alphas.clone(),
        j_response: j_response.map(|j| j.into_iter().map(|x| x.report()).collect()),
        symbols,
        response: response.reported(),
    })
}
