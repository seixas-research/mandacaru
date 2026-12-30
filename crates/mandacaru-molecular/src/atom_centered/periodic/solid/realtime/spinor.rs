//! Real-time propagation of a spinor (spin-orbit or noncollinear) crystal in the velocity gauge:
//! [`Solid::real_time`] with two-component orbitals. The vector potential enters every spin block
//! alike (`F + A e.P + A^2/2 S` with `P` and `S` block diagonal in spin); the Fock matrix of the
//! propagated spinors is that of the SCF at their four-component density (charge-only Hartree
//! potential, noncollinear point functional, the scalar-relativistic spin-orbit operator, and for
//! a hybrid the exchange of the spinor pair factors at Gamma). The spin-orbit operator does not
//! carry the vector potential, so the current is the one of the momentum `p + A` (the response
//! of [`super::super::super::response`] has the same velocity). The step is the enforced
//! time-reversal scheme of the collinear propagation.
use super::{level_width, RealTime, Request};
use crate::atom_centered::periodic::bloch::Cx;
use crate::atom_centered::periodic::solid::{
    fock::{average_scalar, average_vector},
    hermitian,
    spinor::{assemble, average_axial, blkdiag},
    Matrix, Options, Solid, SpinorState,
};
use crate::atom_centered::spinor::xc_point_fields_weighted;
use crate::{invalid, real::MolecularReal};
use mandacaru_basis::Basis;
use mandacaru_math::{linalg::eigen, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

impl<R: MolecularReal> Solid<R> {
    /// Propagate the converged spinor state under the kick.
    pub fn real_time_spinor(
        &self,
        state: &SpinorState<R>,
        basis: &Basis,
        options: &Options,
        request: &Request,
    ) -> Result<RealTime> {
        let definition = mandacaru_models::functional(&options.functional)?;
        if definition.nonlocal_b.is_some() || definition.semilocal.meta() {
            return Err(invalid(
                "the real-time propagation of a spinor NAO crystal is built for LDA, GGA and hybrid functionals (meta-GGA and rVV10 need the gauge-invariant kinetic density and the nonlocal kernel)",
            ));
        }
        if self.has_hubbard() {
            return Err(invalid(
                "the real-time propagation of a spinor NAO crystal has no +U shells yet: use a crystal without hubbard_u",
            ));
        }
        let gradient = definition.semilocal.gradient();
        let (omega, exact) = definition.screened_exchange.unwrap_or((0., 0.));
        if exact > 0.
            && !self.exact_on_mesh()
            && (self.kpoints.len() != 1 || self.kpoints[0].fraction.iter().any(|f| f.abs() > 1e-12))
        {
            return Err(invalid(
                "the exact exchange of a NAO crystal is built for the Gamma point: fold the mesh into a supercell",
            ));
        }
        self.es.cache_images();
        let nk = self.kpoints.len();
        let (m, n) = (self.m(), self.grid.len());
        let m2 = 2 * m;
        let norm = request.direction.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(norm > 0.) || !(request.strength != 0.) || !(request.time_step > 0.) {
            return Err(invalid(
                "the kick needs a direction, a nonzero strength and a positive time step",
            ));
        }
        let e: [R; 3] = std::array::from_fn(|a| R::constant(request.direction[a] / norm));
        let a0 = R::constant(request.strength);
        let dt = R::constant(request.time_step);
        for occ in &state.occupations {
            for f in occ {
                let f = f.report();
                if f > 1e-7 && f < 1. - 1e-7 {
                    return Err(invalid(
                        "the propagation needs whole occupied bands (an insulator)",
                    ));
                }
            }
        }
        let mut factors = vec![];
        let mut momenta: Vec<[Matrix<R>; 3]> = vec![];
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
            factors.push((blkdiag(&scale(-1)), blkdiag(&scale(1))));
            let p = self.momentum_matrices(k);
            momenta.push(std::array::from_fn(|a| blkdiag(&p[a])));
        }
        let s2: Vec<Matrix<R>> = self.overlap.iter().map(blkdiag).collect();
        let kick: Vec<Matrix<R>> = (0..nk)
            .map(|k| {
                let mut out = &momenta[k][0] * Complex::new(e[0], R::ZERO);
                out += &momenta[k][1] * Complex::new(e[1], R::ZERO);
                out += &momenta[k][2] * Complex::new(e[2], R::ZERO);
                out
            })
            .collect();
        let half = R::constant(0.5);
        let field: Vec<Matrix<R>> = (0..nk)
            .map(|k| {
                &kick[k] * Complex::new(a0, R::ZERO)
                    + &s2[k] * Complex::new(half * a0 * a0, R::ZERO)
            })
            .collect();
        let channels = self.spin_orbit_channels(basis);
        let weight_of = |k: usize| R::constant(self.kpoints[k].weight);
        let occupations = state.occupations.clone();
        let mut electrons = R::ZERO;
        for (k, occ) in occupations.iter().enumerate() {
            for f in occ {
                electrons += weight_of(k) * *f;
            }
        }
        let mut diamagnetic = R::ZERO;
        for (k, occ) in occupations.iter().enumerate() {
            let (cb, levels) = (&state.coefficients[k], &state.eigenvalues[k]);
            let o = occ.iter().filter(|f| **f > R::constant(0.5)).count();
            let pk = cb.adjoint() * &kick[k] * cb;
            for i in 0..o {
                for a in o..m2 {
                    diamagnetic += weight_of(k) * occ[i] * R::constant(2.) * pk[(i, a)].norm_sqr()
                        / (levels[a] - levels[i]);
                }
            }
        }
        let one = vec![R::ONE; n];
        let pass = |c: &[Matrix<R>]| -> Result<Vec<Matrix<R>>> {
            let (mut rho, mut slope, _) = self.spinor_density(c, &occupations, gradient, false);
            // The irreducible points of the little group of the field: the densities of the
            // whole mesh are their group averages (a field may polarize the spins).
            if let Some(sym) = self.sym.as_ref() {
                average_scalar(sym, &mut rho[0]);
                if gradient {
                    average_vector(sym, &mut slope[0]);
                }
                average_axial(sym, &mut rho, &mut slope, gradient);
            }
            let (a, b) = (
                self.es.hartree(&self.grid, &rho[0])?,
                self.es.hartree_adjoint(&self.grid, &rho[0])?,
            );
            let v_h: Vec<R> = a.iter().zip(&b).map(|(a, b)| (*a + *b) * half).collect();
            let xc = xc_point_fields_weighted(
                &self.weight,
                &options.functional,
                gradient,
                &rho,
                &slope,
                &[],
            )?;
            let exchange = if exact > 0. {
                self.spinor_exchange_matrices(c, &occupations, (exact, omega))?
                    .0
            } else {
                vec![]
            };
            let mut next = Vec::with_capacity(nk);
            for k in 0..nk {
                let b = self.bloch_k(k);
                let mut parts: Vec<Matrix<R>> = vec![];
                for ch in 0..4 {
                    let potential: Vec<R> = (0..n)
                        .map(|g| {
                            let v = xc.potential[ch][g] + if ch == 0 { v_h[g] } else { R::ZERO };
                            v * self.weight[g]
                        })
                        .collect();
                    let mut f = Cx::cross(&b.value, &b.value, &potential);
                    if gradient {
                        let u: [Vec<R>; 3] = std::array::from_fn(|a| {
                            (0..n).map(|g| xc.flux[ch][a][g] * self.weight[g]).collect()
                        });
                        let grad = Cx::combine(&b.gradient, &u);
                        f += Cx::cross(&b.value, &grad, &one);
                        f += Cx::cross(&grad, &b.value, &one);
                    }
                    parts.push(f);
                }
                let f0 = hermitian(&(&parts[0] + &self.kinetic[k] + &self.nuclear[k]));
                let so = &channels[k];
                let mut full = assemble(&[
                    f0,
                    hermitian(&(&parts[1] + &so[0])),
                    hermitian(&(&parts[2] + &so[1])),
                    hermitian(&(&parts[3] + &so[2])),
                ]);
                if exact > 0. {
                    full += &exchange[k];
                }
                next.push(hermitian(&(full + &field[k])));
            }
            Ok(next)
        };
        // The cell as given: the current per volume of the linear response.
        let volume = self.grid.cell.given_volume();
        let inverse_volume = R::constant(1. / volume);
        let current_of = |c: &[Matrix<R>]| -> [f64; 3] {
            let mut j = [R::ZERO; 3];
            for (k, (cb, occ)) in c.iter().zip(&occupations).enumerate() {
                for (i, f) in occ.iter().enumerate() {
                    if *f < R::constant(1e-7) {
                        continue;
                    }
                    let column = cb.column(i);
                    for (a, direction) in j.iter_mut().enumerate() {
                        let p = (column.adjoint() * &momenta[k][a] * column)[(0, 0)].re;
                        *direction += weight_of(k) * *f * p;
                    }
                }
            }
            let j = self.field_average(j, e);
            std::array::from_fn(|a| (-(j[a] + a0 * e[a] * electrons) * inverse_volume).report())
        };
        let norm_error = |c: &[Matrix<R>]| -> f64 {
            let mut worst = R::ZERO;
            for (k, cb) in c.iter().enumerate() {
                let g = cb.adjoint() * &s2[k] * cb;
                for i in 0..m2 {
                    for j in 0..m2 {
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
        let mut coefficients = state.coefficients.clone();
        let mut times = vec![0.];
        let mut currents = vec![current_of(&coefficients)];
        let mut worst = norm_error(&coefficients);
        let mut errors = vec![worst];
        let mut passes = 0;
        let mut f_now = pass(&coefficients)?;
        passes += 1;
        let step = |f: &[Matrix<R>], c: &[Matrix<R>], dts: &[R]| -> Result<Vec<Vec<Matrix<R>>>> {
            let mut out: Vec<Vec<Matrix<R>>> = dts.iter().map(|_| Vec::with_capacity(nk)).collect();
            for k in 0..nk {
                let done = Self::evolve(&f[k], (&factors[k].0, &factors[k].1), &c[k], dts)?;
                for (target, matrix) in out.iter_mut().zip(done) {
                    target.push(matrix);
                }
            }
            Ok(out)
        };
        for n_step in 0..request.steps {
            let mut first = step(&f_now, &coefficients, &[dt, half * dt])?.into_iter();
            let predicted = first.next().unwrap_or_default();
            let middle = first.next().unwrap_or_default();
            let f_next = pass(&predicted)?;
            passes += 1;
            coefficients = step(&f_next, &middle, &[half * dt])?
                .pop()
                .unwrap_or_default();
            f_now = pass(&coefficients)?;
            passes += 1;
            times.push((n_step + 1) as f64 * request.time_step);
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
            width: level_width(&state.eigenvalues, &state.occupations),
            kpoints: nk,
            operations: self.sym.as_ref().map_or(1, |s| s.len()),
        })
    }
}
