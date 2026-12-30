//! Real-time propagation of a crystal in the velocity gauge. A uniform vector potential
//! `A(t) = A0 theta(t) e` enters the Fock matrix of each k-point of the full mesh as
//! `F(k) + A e.P(k) + (A^2 / 2) S(k)` (`P` the momentum matrix of the basis on the grid), the
//! density, Hartree, exchange-correlation (and, at Gamma, exact-exchange) fields are those of the
//! SCF at the propagated orbitals ([`Solid::fock_pass`]), and the macroscopic current
//! `j = -(1/V) sum_k w f <psi| p + A |psi>` gives the dielectric function
//! `epsilon(w) = 1 - 4 pi i j(w) / (w A0)`. The orbitals are propagated with the enforced
//! time-reversal symmetry of the gauge (the SCF list must hold both `k` and `-k`: the kick is odd
//! under time reversal), each full step with the exponential of the Fock matrix at the beginning
//! and at the end of the step (enforced time-reversal symmetry), the end matrix from a predictor
//! step.
mod spinor;

use super::{hermitian, Matrix, Options, Solid, State};
use crate::atom_centered::periodic::bloch::Cx;
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{linalg::eigen, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::f64::consts::PI;

/// Driving vector potential waveform $A(t)$ for velocity-gauge real-time propagation.
#[derive(Clone, Copy, Debug, Default)]
pub enum Waveform {
    /// Impulse kick $A(t) = A_0 \theta(t)$ (linear optics / dielectric function).
    #[default]
    Step,
    /// Smoothly ramped continuous-wave laser $A(t) = A_0 \, s(t/\tau_{\text{ramp}}) \sin(\omega t)$
    /// where $s(u) = \sin^2(\frac{\pi}{2} \min(u, 1))$, suited for harmonic extraction ($\chi^{(2)}, \chi^{(3)}$).
    ContinuousWave { frequency_ha: f64, ramp_au: f64 },
    /// Gaussian-enveloped laser pulse $A(t) = A_0 \exp\!\left(-\frac{(t - t_0)^2}{2\sigma^2}\right) \sin(\omega (t - t_0))$.
    GaussianPulse {
        frequency_ha: f64,
        center_au: f64,
        width_au: f64,
    },
}

impl Waveform {
    /// Dimensionless envelope value $f(t)$ such that $A(t) = A_0 f(t)$.
    pub fn evaluate(&self, t: f64) -> f64 {
        match *self {
            Waveform::Step => 1.0,
            Waveform::ContinuousWave {
                frequency_ha,
                ramp_au,
            } => {
                let env = if ramp_au > 0.0 && t < ramp_au {
                    let s = (0.5 * PI * (t / ramp_au).clamp(0.0, 1.0)).sin();
                    s * s
                } else {
                    1.0
                };
                env * (frequency_ha * t).sin()
            }
            Waveform::GaussianPulse {
                frequency_ha,
                center_au,
                width_au,
            } => {
                let dt = t - center_au;
                let w = width_au.max(1e-6);
                (-0.5 * (dt / w).powi(2)).exp() * (frequency_ha * dt).sin()
            }
        }
    }
}

/// Extracted optical harmonics from a real-time laser-driven current $j(t)$.
#[derive(Clone, Debug)]
pub struct HarmonicResponse {
    pub frequency_ha: f64,
    /// Fundamental current Fourier amplitude $j(\omega)$ (a.u.).
    pub j1: [Complex<f64>; 3],
    /// Second-harmonic current Fourier amplitude $j(2\omega)$ (a.u.).
    pub j2: [Complex<f64>; 3],
    /// Third-harmonic current Fourier amplitude $j(3\omega)$ (a.u.).
    pub j3: [Complex<f64>; 3],
    /// Effective $\chi^{(1)}_{a, e}(\omega)$ (a.u.).
    pub chi1: [Complex<f64>; 3],
    /// Effective $\chi^{(2)}_{a, e, e}(-2\omega; \omega, \omega)$ (a.u.).
    pub chi2_au: [Complex<f64>; 3],
    /// Effective $\chi^{(2)}_{a, e, e}(-2\omega; \omega, \omega)$ (pm/V).
    pub chi2_pm_per_v: [Complex<f64>; 3],
    /// Effective $\chi^{(3)}_{a, e, e, e}(-3\omega; \omega, \omega, \omega)$ (a.u.).
    pub chi3_au: [Complex<f64>; 3],
}

/// What to propagate.
#[derive(Clone, Debug)]
pub struct Request {
    /// The unit vector of the vector potential.
    pub direction: [f64; 3],
    /// Peak amplitude `A0` (atomic units).
    pub strength: f64,
    /// Atomic units of time.
    pub time_step: f64,
    pub steps: usize,
}

/// The macroscopic current after the step.
#[derive(Clone, Debug)]
pub struct RealTime {
    pub times: Vec<f64>,
    /// `j(t)` per unit volume, Cartesian.
    pub current: Vec<[f64; 3]>,
    pub direction: [f64; 3],
    pub strength: f64,
    pub volume: f64,
    /// The largest `|C^+ S C - 1|` at each step.
    pub norm_errors: Vec<f64>,
    /// The largest of them.
    pub norm_error: f64,
    /// The electrons of the cell.
    pub electrons: f64,
    /// The static paramagnetic response of the basis along the kick, `sum 2 f |<i|p|a>|^2 /
    /// (e_a - e_i)` per cell: the electron count `N` for a complete basis. The current of the finite
    /// basis carries the static deficit `A (N - N_dia) / V`, which the dielectric function
    /// removes.
    pub diamagnetic: f64,
    /// The Fock builds of the run.
    pub passes: usize,
    /// `W = e_max - e_min` of the reference levels, the largest over the k-points that hold an
    /// electron (Hartree): `dt W` sets the longest stable step.
    pub width: f64,
    /// The k-points propagated.
    pub kpoints: usize,
    /// The operations of the little group of the field the run used (1: none).
    pub operations: usize,
}

/// `W` of [`RealTime::width`] from the levels and occupations of each block.
fn level_width<R: MolecularReal>(levels: &[Vec<R>], occupations: &[Vec<R>]) -> f64 {
    let mut width = 0f64;
    for (values, occupied) in levels.iter().zip(occupations) {
        if occupied.iter().all(|f| *f < R::constant(1e-7)) {
            continue;
        }
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for e in values {
            (low, high) = (low.min(e.report()), high.max(e.report()));
        }
        width = width.max(high - low);
    }
    width
}

impl RealTime {
    /// The current along the kick without the static deficit of the finite basis:
    /// `e . j + A (N - N_dia) / V`.
    pub fn corrected(&self) -> Vec<f64> {
        self.current
            .iter()
            .map(|j| {
                (0..3).map(|a| j[a] * self.direction[a]).sum::<f64>()
                    + self.strength * (self.electrons - self.diamagnetic) / self.volume
            })
            .collect()
    }

    /// `epsilon_{dd}(E + i damping)` along the kick direction `d` at the real frequency `energy`
    /// (Hartree) with the exponential damping window `exp(-damping t)`, from the corrected
    /// current (the other components of `j` are `epsilon_{a d}` with the deficit on their own
    /// axis and are left as they are).
    pub fn epsilon(&self, energy: f64, damping: f64) -> [Complex<f64>; 3] {
        let dt = self.times.get(1).copied().unwrap_or(1.) - self.times[0];
        let corrected = self.corrected();
        let mut out = [Complex::new(0., 0.); 3];
        for a in 0..3 {
            let mut sum = Complex::new(0., 0.);
            for (n, (t, j)) in self.times.iter().zip(&self.current).enumerate() {
                let w = if n == 0 || n + 1 == self.times.len() {
                    0.5
                } else {
                    1.
                };
                let phase = Complex::from_polar((-damping * t).exp(), energy * t);
                let value = if self.direction[a].abs() > 0.5 {
                    corrected[n] * self.direction[a]
                } else {
                    j[a]
                };
                sum += phase * (value * w * dt);
            }
            // epsilon = delta - 4 pi i j(w) / (w A0)
            out[a] = Complex::new(self.direction[a], 0.)
                - Complex::new(0., 4. * PI) * sum / (energy * self.strength);
        }
        out
    }

    /// Extract nonlinear harmonic susceptibilities $\chi^{(1)}(\omega)$, $\chi^{(2)}(-2\omega;\omega,\omega)$,
    /// and $\chi^{(3)}(-3\omega;\omega,\omega,\omega)$ from a monochromatic/CW laser-driven run
    /// with vector potential $A(t) = A_0 \sin(\omega t)$ (electric field $E(t) = -\partial_t A = -\omega A_0 \cos(\omega t)$).
    ///
    /// Integrates over $t \ge t_{\text{start}}$ using a Hann window to suppress turn-on transients.
    pub fn harmonic_susceptibilities(
        &self,
        frequency_ha: f64,
        window_start_au: f64,
    ) -> Result<HarmonicResponse> {
        if !(frequency_ha.is_finite() && frequency_ha > 0.0) {
            return Err(invalid("driving frequency must be positive and finite"));
        }
        let t_end = self.times.last().copied().unwrap_or(0.0);
        let t0 = window_start_au.clamp(0.0, t_end);
        let span = t_end - t0;
        if span <= 0.0 {
            return Err(invalid("harmonic demodulation window is empty"));
        }
        let dt = self.times.get(1).copied().unwrap_or(1.0) - self.times[0];
        let mut w_sum = 0.0f64;
        let mut j1 = [Complex::new(0.0, 0.0); 3];
        let mut j2 = [Complex::new(0.0, 0.0); 3];
        let mut j3 = [Complex::new(0.0, 0.0); 3];
        for (&t, j) in self.times.iter().zip(&self.current) {
            if t < t0 {
                continue;
            }
            let u = (t - t0) / span;
            let hann = 0.5 * (1.0 - (2.0 * PI * u).cos());
            w_sum += hann * dt;
            let e1 = Complex::from_polar(hann * dt, frequency_ha * t);
            let e2 = Complex::from_polar(hann * dt, 2.0 * frequency_ha * t);
            let e3 = Complex::from_polar(hann * dt, 3.0 * frequency_ha * t);
            for a in 0..3 {
                j1[a] += e1 * j[a];
                j2[a] += e2 * j[a];
                j3[a] += e3 * j[a];
            }
        }
        if w_sum > 1e-15 {
            let norm = 2.0 / w_sum;
            for a in 0..3 {
                j1[a] *= norm;
                j2[a] *= norm;
                j3[a] *= norm;
            }
        }
        // Electric field amplitude E0 = -omega * A0 (complex positive-frequency amplitude E(w) = E0 / 2).
        // Polarization P(n w) = i j(n w) / (n w).
        let e0 = -frequency_ha * self.strength;
        let to_pm = mandacaru_periodic::optics::nlo::AU_TO_PM_PER_V;
        let chi1 = std::array::from_fn(|a| {
            let p1 = Complex::new(0.0, 1.0) * j1[a] / frequency_ha;
            p1 / e0
        });
        // P(2w) = (1/2) chi^(2) E0^2  => chi^(2) = 2 P(2w) / E0^2 = i j(2w) / (w E0^2)
        let chi2_au = std::array::from_fn(|a| {
            let p2 = Complex::new(0.0, 1.0) * j2[a] / (2.0 * frequency_ha);
            (2.0 * p2) / (e0 * e0)
        });
        let chi2_pm_per_v = std::array::from_fn(|a| chi2_au[a] * to_pm);
        // P(3w) = (1/4) chi^(3) E0^3 => chi^(3) = 4 P(3w) / E0^3
        let chi3_au = std::array::from_fn(|a| {
            let p3 = Complex::new(0.0, 1.0) * j3[a] / (3.0 * frequency_ha);
            (4.0 * p3) / (e0 * e0 * e0)
        });
        Ok(HarmonicResponse {
            frequency_ha,
            j1,
            j2,
            j3,
            chi1,
            chi2_au,
            chi2_pm_per_v,
            chi3_au,
        })
    }
}

impl<R: MolecularReal> Solid<R> {
    /// The momentum matrix `P_a(k) = <chi| -i d_a |chi>` of the basis at k-point `k` on the grid.
    pub(crate) fn momentum_matrices(&self, k: usize) -> [Matrix<R>; 3] {
        let bloch = self.bloch_k(k);
        std::array::from_fn(|a| {
            let cross = Cx::cross(&bloch.value, &bloch.gradient[a], &self.weight);
            hermitian(&cross.map(|z| Complex::new(z.im, -z.re)))
        })
    }

    /// The exponentials `exp(-i dt F)` for each of the steps `dts` acting on `orbitals` in the
    /// non-orthogonal basis of overlap factors `x = S^{-1/2}` and `xinv = S^{1/2}`: the
    /// eigenproblem of the matrix is solved once for all of them.
    fn evolve(
        fock: &Matrix<R>,
        (x, xinv): (&Matrix<R>, &Matrix<R>),
        orbitals: &Matrix<R>,
        dts: &[R],
    ) -> Result<Vec<Matrix<R>>> {
        let transformed = hermitian(&(x.adjoint() * fock * x));
        let (values, vectors) = eigen(transformed)?;
        let m = values.len();
        let start = xinv * orbitals;
        Ok(dts
            .iter()
            .map(|&dt| {
                let phases = DMatrix::from_fn(m, m, |i, j| {
                    if i == j {
                        let angle = -dt * values[i];
                        Complex::new(
                            <R as nalgebra::ComplexField>::cos(angle),
                            <R as nalgebra::ComplexField>::sin(angle),
                        )
                    } else {
                        Complex::new(R::ZERO, R::ZERO)
                    }
                });
                let u = &vectors * phases * vectors.adjoint();
                x * (u * &start)
            })
            .collect())
    }

    /// The current of the whole mesh from the sum `j` over the irreducible points of the little
    /// group of the field `e`: the mean of its images under the operations that keep `e`.
    pub(super) fn field_average(&self, j: [R; 3], e: [R; 3]) -> [R; 3] {
        if self.sym.is_none() {
            return j;
        }
        let turn = |s: &[[f64; 3]; 3], v: [R; 3]| -> [R; 3] {
            std::array::from_fn(|a| (0..3).map(|b| R::constant(s[a][b]) * v[b]).sum::<R>())
        };
        let close = R::constant(1e-4);
        let mut sum = [R::ZERO; 3];
        let mut count = 0usize;
        for op in &self.operations {
            let turned = turn(&op.rotation, e);
            if (0..3).all(|a| (turned[a] - e[a]).mag() < close) {
                let image = turn(&op.rotation, j);
                for a in 0..3 {
                    sum[a] += image[a];
                }
                count += 1;
            }
        }
        if count == 0 {
            return j;
        }
        let inverse = R::ONE / R::constant(count as f64);
        sum.map(|v| v * inverse)
    }

    /// Propagate the converged state under the step kick `A(t) = A0 theta(t) e`.
    pub fn real_time(
        &self,
        state: &State<R>,
        options: &Options,
        request: &Request,
    ) -> Result<RealTime> {
        self.real_time_with_waveform(state, options, request, Waveform::Step)
    }

    /// Propagate the converged state under an arbitrary driving vector-potential [`Waveform`]
    /// (step kick for linear optics, or CW / Gaussian laser pulse for real-time NLO harmonics).
    pub fn real_time_with_waveform(
        &self,
        state: &State<R>,
        options: &Options,
        request: &Request,
        waveform: Waveform,
    ) -> Result<RealTime> {
        let definition = mandacaru_models::functional(&options.functional)?;
        if definition.nonlocal_b.is_some() || definition.semilocal.meta() {
            return Err(invalid(
                "the real-time propagation of a NAO crystal is built for LDA, GGA and hybrid functionals (meta-GGA and rVV10 need the gauge-invariant kinetic density and the nonlocal kernel)",
            ));
        }
        let (omega, exact) = definition.screened_exchange.unwrap_or((0., 0.));
        if exact > 0.
            && !self.exact_on_mesh()
            && (self.kpoints.len() != 1 || self.kpoints[0].fraction.iter().any(|f| f.abs() > 1e-12))
        {
            return Err(invalid(
                "the exact exchange of a NAO crystal is built for the Gamma point: fold the mesh into a supercell",
            ));
        }
        // Two Fock builds per step at one geometry: the map of the Hartree potential keeps the
        // geometry-only tables of its image sums (the SCF's own arithmetic is not changed).
        self.es.cache_images();
        let channels = state.channels;
        let degeneracy = state.degeneracy;
        let nk = self.kpoints.len();
        let m = self.m();
        let blocks = channels * nk;
        let norm = request.direction.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(norm > 0.) || !(request.strength != 0.) || !(request.time_step > 0.) {
            return Err(invalid(
                "the kick needs a direction, a nonzero strength and a positive time step",
            ));
        }
        let e: [R; 3] = std::array::from_fn(|a| R::constant(request.direction[a] / norm));
        let a0 = R::constant(request.strength);
        let dt = R::constant(request.time_step);
        // Whole occupied bands only.
        for occ in &state.occupations {
            for f in occ {
                let f = f.report();
                if f > 1e-7 && f < degeneracy - 1e-7 {
                    return Err(invalid(
                        "the propagation needs whole occupied bands (an insulator)",
                    ));
                }
            }
        }
        // Per k-point: the overlap factors and the momentum matrices.
        let mut factors = vec![];
        let mut momenta = vec![];
        for k in 0..nk {
            let (values, vectors) = eigen(self.overlap[k].clone())?;
            let scale = |p: i32| -> Matrix<R> {
                let diagonal = DMatrix::from_fn(m, m, |i, j| {
                    if i == j {
                        let v = if p == -1 {
                            R::ONE / values[i].root()
                        } else {
                            values[i].root()
                        };
                        Complex::new(v, R::ZERO)
                    } else {
                        Complex::new(R::ZERO, R::ZERO)
                    }
                });
                &vectors * diagonal * vectors.adjoint()
            };
            factors.push((scale(-1), scale(1)));
            momenta.push(self.momentum_matrices(k));
        }
        let along = |p: &[Matrix<R>; 3]| -> Matrix<R> {
            let mut out = &p[0] * Complex::new(e[0], R::ZERO);
            out += &p[1] * Complex::new(e[1], R::ZERO);
            out += &p[2] * Complex::new(e[2], R::ZERO);
            out
        };
        let kick: Vec<Matrix<R>> = (0..nk).map(|k| along(&momenta[k])).collect();
        let half = R::constant(0.5);
        let a_at = |t: f64| -> R { a0 * R::constant(waveform.evaluate(t)) };
        let mut coefficients = state.coefficients.clone();
        let occupations = state.occupations.clone();
        let weight_of = |b: usize| R::constant(self.kpoints[b % nk].weight);
        let mut electrons = R::ZERO;
        for (b, occ) in occupations.iter().enumerate() {
            for f in occ {
                electrons += weight_of(b) * *f;
            }
        }
        // The static paramagnetic response of the basis along the kick, from the ground state.
        let mut diamagnetic = R::ZERO;
        for (b, occ) in occupations.iter().enumerate() {
            let (cb, levels, k) = (&state.coefficients[b], &state.eigenvalues[b], b % nk);
            let o = occ
                .iter()
                .filter(|f| **f > R::constant(0.5 * degeneracy))
                .count();
            let pk = cb.adjoint() * &kick[k] * cb;
            for i in 0..o {
                for a in o..m {
                    diamagnetic += weight_of(b) * occ[i] * R::constant(2.) * pk[(i, a)].norm_sqr()
                        / (levels[a] - levels[i]);
                }
            }
        }
        let pass = |c: &[Matrix<R>], a_val: R| -> Result<Vec<Matrix<R>>> {
            let pass = self.fock_pass(
                options,
                (exact, omega),
                c,
                &occupations,
                (channels, degeneracy),
                None,
            )?;
            // The fock pass applied the real shell potentials: a propagated density adds the
            // potentials of the imaginary part of its shell occupations.
            let imaginary = self.hubbard_imaginary_potentials(c, &occupations, channels, exact)?;
            Ok(pass
                .next
                .iter()
                .enumerate()
                .map(|(b, f)| {
                    let k = b % nk;
                    let v = &kick[k] * Complex::new(a_val, R::ZERO)
                        + &self.overlap[k] * Complex::new(half * a_val * a_val, R::ZERO);
                    let mut matrix = f + v;
                    if !imaginary.is_empty() {
                        matrix += self.hubbard_fock_complex(k, &imaginary[b / nk]);
                    }
                    hermitian(&matrix)
                })
                .collect())
        };
        // The cell as given: the current per volume of the linear response.
        let volume = self.grid.cell.given_volume();
        let inverse_volume = R::constant(1. / volume);
        let current_of = |c: &[Matrix<R>], a_val: R| -> [f64; 3] {
            let mut j = [R::ZERO; 3];
            for (b, (cb, occ)) in c.iter().zip(&occupations).enumerate() {
                let k = b % nk;
                for (i, f) in occ.iter().enumerate() {
                    if *f < R::constant(1e-7) {
                        continue;
                    }
                    let column = cb.column(i);
                    for (a, direction) in j.iter_mut().enumerate() {
                        let p = (column.adjoint() * &momenta[k][a] * column)[(0, 0)].re;
                        *direction += weight_of(b) * *f * p;
                    }
                }
            }
            let j = self.field_average(j, e);
            std::array::from_fn(|a| (-(j[a] + a_val * e[a] * electrons) * inverse_volume).report())
        };
        let norm_error = |c: &[Matrix<R>]| -> f64 {
            let mut worst = R::ZERO;
            for (b, cb) in c.iter().enumerate() {
                let g = cb.adjoint() * &self.overlap[b % nk] * cb;
                for i in 0..m {
                    for j in 0..m {
                        let target = if i == j { R::ONE } else { R::ZERO };
                        let d = g[(i, j)] - Complex::new(target, R::ZERO);
                        let size = d.re.mag().larger(d.im.mag());
                        if size > worst {
                            worst = size;
                        }
                    }
                }
            }
            worst.report()
        };
        let a_init = a_at(0.0);
        let mut times = vec![0.];
        let mut currents = vec![current_of(&coefficients, a_init)];
        let mut worst = norm_error(&coefficients);
        let mut errors = vec![worst];
        let mut passes = 0;
        let mut f_now = pass(&coefficients, a_init)?;
        passes += 1;
        // `result[s][b]` is block `b` advanced by `dts[s]` with its matrix `f[b]`.
        let step = |f: &[Matrix<R>], c: &[Matrix<R>], dts: &[R]| -> Result<Vec<Vec<Matrix<R>>>> {
            let mut out: Vec<Vec<Matrix<R>>> =
                dts.iter().map(|_| Vec::with_capacity(blocks)).collect();
            for b in 0..blocks {
                let k = b % nk;
                let done = Self::evolve(&f[b], (&factors[k].0, &factors[k].1), &c[b], dts)?;
                for (target, matrix) in out.iter_mut().zip(done) {
                    target.push(matrix);
                }
            }
            Ok(out)
        };
        for n in 0..request.steps {
            let t_next = (n + 1) as f64 * request.time_step;
            let a_next = a_at(t_next);
            // Predictor: a whole step with the matrix at the beginning.
            // The same matrix serves the predictor and the first half step: one eigenproblem.
            let mut first = step(&f_now, &coefficients, &[dt, half * dt])?.into_iter();
            let predicted = first.next().unwrap_or_default();
            let middle = first.next().unwrap_or_default();
            let f_next = pass(&predicted, a_next)?;
            passes += 1;
            // Enforced time-reversal symmetry: half a step with each matrix.
            coefficients = step(&f_next, &middle, &[half * dt])?
                .pop()
                .unwrap_or_default();
            f_now = pass(&coefficients, a_next)?;
            passes += 1;
            times.push(t_next);
            currents.push(current_of(&coefficients, a_next));
            let error = norm_error(&coefficients);
            errors.push(error);
            worst = worst.max(error);
        }
        Ok(RealTime {
            times,
            current: currents,
            direction: std::array::from_fn(|a| request.direction[a] / norm),
            strength: request.strength,
            volume,
            norm_errors: errors,
            norm_error: worst,
            electrons: electrons.report(),
            diamagnetic: diamagnetic.report(),
            passes,
            width: level_width(&state.eigenvalues, &state.occupations),
            kpoints: nk,
            operations: self.sym.as_ref().map_or(1, |s| s.len()),
        })
    }
}
