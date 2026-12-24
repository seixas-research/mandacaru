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

/// What to propagate.
#[derive(Clone, Debug)]
pub struct Request {
    /// The unit vector of the vector potential's step.
    pub direction: [f64; 3],
    /// `A0` (atomic units).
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
}

impl<R: MolecularReal> Solid<R> {
    /// The momentum matrix `P_a(k) = <chi| -i d_a |chi>` of the basis at k-point `k` on the grid.
    fn momentum_matrices(&self, k: usize) -> [Matrix<R>; 3] {
        std::array::from_fn(|a| {
            let cross = Cx::cross(
                &self.bloch[k].value,
                &self.bloch[k].gradient[a],
                &self.weight,
            );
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

    /// Propagate the converged state under the kick.
    pub fn real_time(
        &self,
        state: &State<R>,
        options: &Options,
        request: &Request,
    ) -> Result<RealTime> {
        let definition = mandacaru_models::functional(&options.functional)?;
        if definition.nonlocal_b.is_some() || definition.semilocal.meta() {
            return Err(invalid(
                "the real-time propagation of a NAO-AE crystal is built for LDA, GGA and hybrid functionals (meta-GGA and rVV10 need the gauge-invariant kinetic density and the nonlocal kernel)",
            ));
        }
        let (omega, exact) = definition.screened_exchange.unwrap_or((0., 0.));
        if exact > 0.
            && (self.kpoints.len() != 1 || self.kpoints[0].fraction.iter().any(|f| f.abs() > 1e-12))
        {
            return Err(invalid(
                "the exact exchange of a NAO-AE crystal is built for the Gamma point: fold the mesh into a supercell",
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
        // The field part of the Fock matrix of every block at the (constant) vector potential.
        let field: Vec<Matrix<R>> = (0..blocks)
            .map(|b| {
                let k = b % nk;
                &kick[k] * Complex::new(a0, R::ZERO)
                    + &self.overlap[k] * Complex::new(half * a0 * a0, R::ZERO)
            })
            .collect();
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
        let pass = |c: &[Matrix<R>]| -> Result<Vec<Matrix<R>>> {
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
            let imaginary = self.hubbard_imaginary_potentials(c, &occupations, channels)?;
            Ok(pass
                .next
                .iter()
                .zip(&field)
                .enumerate()
                .map(|(b, (f, v))| {
                    let mut matrix = f + v;
                    if !imaginary.is_empty() {
                        matrix += self.hubbard_fock_complex(b % nk, &imaginary[b / nk]);
                    }
                    hermitian(&matrix)
                })
                .collect())
        };
        let volume = self.grid.cell.volume;
        let inverse_volume = R::constant(1. / volume);
        let current_of = |c: &[Matrix<R>]| -> [f64; 3] {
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
            std::array::from_fn(|a| (-(j[a] + a0 * e[a] * electrons) * inverse_volume).report())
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
        let mut times = vec![0.];
        let mut currents = vec![current_of(&coefficients)];
        let mut worst = norm_error(&coefficients);
        let mut errors = vec![worst];
        let mut passes = 0;
        let mut f_now = pass(&coefficients)?;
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
            // Predictor: a whole step with the matrix at the beginning.
            // The same matrix serves the predictor and the first half step: one eigenproblem.
            let mut first = step(&f_now, &coefficients, &[dt, half * dt])?.into_iter();
            let predicted = first.next().unwrap_or_default();
            let middle = first.next().unwrap_or_default();
            let f_next = pass(&predicted)?;
            passes += 1;
            // Enforced time-reversal symmetry: half a step with each matrix.
            coefficients = step(&f_next, &middle, &[half * dt])?
                .pop()
                .unwrap_or_default();
            f_now = pass(&coefficients)?;
            passes += 1;
            times.push((n + 1) as f64 * request.time_step);
            currents.push(current_of(&coefficients));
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
        })
    }
}
