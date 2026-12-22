//! Exact exchange of a crystal solved at one k-point (the Gamma-centered mesh of one point). The
//! pair densities `conj(psi_j) psi_i` of Bloch functions of one k-point are periodic, so each is
//! the density of the lattice multipole/Ewald Hartree map; the exchange energy
//! `-f sum_ij f_i n_j E_H[conj(psi_j) psi_i]` (`n = f / degeneracy` the occupation per spin) is
//! the sum of their Hartree energies. The Hartree map drops the average of the potential, so a
//! unit pair density `i = j` sees a neutralizing background; the one-charge Madelung term of the
//! lattice restores the potential of an isolated hole: `E += f/2 v_M sum_i f_i n_i`.
use super::{ewald::Electrostatics, grid::PeriodicGrid};
use super::{
    ewald::{ALPHA, NUCLEAR_REACH},
    lattice::Cell,
    solid::{Solid, State},
};
use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::f64::consts::PI;

type Matrix<R> = DMatrix<Complex<R>>;

/// The potential of a unit charge at the origin in its neutralizing lattice, `v_M` (Hartree, the
/// Madelung constant over the cell: `-2.8373 / L` for a cube of edge `L`), and the strain
/// derivative `d (v_M / 2) / d eps` of the half of it that is the energy of that charge.
pub(super) fn madelung(cell: &Cell, gvectors: &[([i32; 3], [f64; 3])]) -> (f64, [[f64; 3]; 3]) {
    let sa = ALPHA.sqrt();
    let volume = cell.volume;
    let (mut energy, mut vir) = (0., [[0.; 3]; 3]);
    for t in cell.translations_around([0.; 3], NUCLEAR_REACH) {
        let r = t.vector;
        let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        if d < 1e-9 || d >= NUCLEAR_REACH {
            continue;
        }
        energy += 0.5 * libm::erfc(sa * d) / d;
        let f =
            libm::erfc(sa * d) / (d * d) + 2. * (ALPHA / PI).sqrt() * (-ALPHA * d * d).exp() / d;
        for i in 0..3 {
            for k in 0..3 {
                vir[i][k] -= 0.5 * f * r[i] * r[k] / d;
            }
        }
    }
    for (_, g) in gvectors {
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        let e = 4. * PI / volume * (-g2 / (4. * ALPHA)).exp() / g2;
        energy += e;
        for i in 0..3 {
            for k in 0..3 {
                let delta = if i == k { 1. } else { 0. };
                vir[i][k] += e * (-delta + 2. * g[i] * g[k] / g2 + g[i] * g[k] / (2. * ALPHA));
            }
        }
    }
    energy += -PI / (2. * ALPHA * volume) - (ALPHA / PI).sqrt();
    for (i, row) in vir.iter_mut().enumerate() {
        row[i] += PI / (2. * ALPHA * volume);
    }
    (2. * energy, vir)
}

/// What the gradient of the exchange needs, at the points.
pub(super) struct Terms<R> {
    /// Per block, the action `A_i(g)` of the exchange operator on each used band (`points x used`,
    /// real and imaginary parts), the constant of the isolated hole included.
    pub action: Vec<(DMatrix<R>, DMatrix<R>)>,
    /// `sum_ij gamma_ij Re[conj(rho_ij) V_ij]` at every point (twice the exchange energy density).
    pub density: Vec<R>,
    /// `sum_ij gamma_ij Re[conj(rho_ij) field_ij]` per atom (the potential's own motion).
    pub field: Vec<Vec<[R; 3]>>,
    /// The strain derivative of the explicit image sums of the pair Hartree energies and of the
    /// isolated-hole constant.
    pub virial: [[R; 3]; 3],
}

impl<R: MolecularReal> Solid<R> {
    /// The electrostatics of the exchange kernel: the Coulomb one, or the short-range one of
    /// range `omega`.
    fn exchange_es(&self, omega: f64) -> &Electrostatics<R> {
        if omega > 0. {
            self.screened
                .get()
                .expect("the screened kernel is built before the exchange")
        } else {
            &self.es
        }
    }

    fn mean_potential(es: &Electrostatics<R>, grid: &PeriodicGrid, x: &[R]) -> Result<Vec<R>> {
        let v = es.hartree(grid, x)?;
        let u = es.hartree_adjoint(grid, x)?;
        let half = R::constant(0.5);
        Ok(v.iter().zip(&u).map(|(a, b)| (*a + *b) * half).collect())
    }

    /// The potential of a complex pair density `(re, im)`; the imaginary part is skipped when the
    /// density is real.
    fn pair_potential(
        es: &Electrostatics<R>,
        grid: &PeriodicGrid,
        re: &[R],
        im: &[R],
    ) -> Result<(Vec<R>, Vec<R>)> {
        let small = R::constant(1e-9);
        let vr = Self::mean_potential(es, grid, re)?;
        let vi = if im.iter().any(|v| v.mag() > small) {
            Self::mean_potential(es, grid, im)?
        } else {
            vec![R::ZERO; im.len()]
        };
        Ok((vr, vi))
    }

    fn used_bands(occupation: &[R]) -> Vec<usize> {
        (0..occupation.len())
            .filter(|&i| occupation[i] > R::constant(1e-14))
            .collect()
    }

    /// The exchange matrices of the blocks (the operator, not yet added to a Fock matrix) and the
    /// exchange energy, from the orbitals `coefficients` and occupations (spin degeneracy
    /// included). `fraction` is the exact-exchange fraction.
    pub(super) fn exchange_matrices(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (fraction, omega): (f64, f64),
        degeneracy: f64,
    ) -> Result<(Vec<Matrix<R>>, R)> {
        let n = self.grid.len();
        let m = self.m();
        let es = self.exchange_es(omega);
        // A screened kernel is integrable: no neutralizing background, no isolated-hole term.
        let vm = if omega > 0. {
            0.
        } else {
            madelung(&self.grid.cell, &self.es.gvectors).0
        };
        let frac = R::constant(fraction);
        let mut matrices = vec![];
        let mut energy = R::ZERO;
        for (b, c) in coefficients.iter().enumerate() {
            let (pr, pi) = self.bloch[0].value.bands(c);
            let used = Self::used_bands(&occupations[b]);
            let mut op = Matrix::<R>::zeros(m, m);
            for &j in &used {
                let nj = occupations[b][j] / R::constant(degeneracy);
                // rho_ja = conj(psi_j) psi_a for every band a, and its potential.
                let mut rho: Vec<(Vec<R>, Vec<R>)> = Vec::with_capacity(m);
                let mut pot: Vec<(Vec<R>, Vec<R>)> = Vec::with_capacity(m);
                for a in 0..m {
                    let re: Vec<R> = (0..n)
                        .map(|g| pr[(g, j)] * pr[(g, a)] + pi[(g, j)] * pi[(g, a)])
                        .collect();
                    let im: Vec<R> = (0..n)
                        .map(|g| pr[(g, j)] * pi[(g, a)] - pi[(g, j)] * pr[(g, a)])
                        .collect();
                    pot.push(Self::pair_potential(es, &self.grid, &re, &im)?);
                    rho.push((re, im));
                }
                for a in 0..m {
                    for bb in 0..m {
                        let (mut re, mut im) = (R::ZERO, R::ZERO);
                        for g in 0..n {
                            let w = self.weight[g];
                            re += w * (rho[a].0[g] * pot[bb].0[g] + rho[a].1[g] * pot[bb].1[g]);
                            im += w * (rho[a].0[g] * pot[bb].1[g] - rho[a].1[g] * pot[bb].0[g]);
                        }
                        op[(a, bb)] += Complex::new(-frac * nj * re, -frac * nj * im);
                    }
                }
            }
            // The potential of an isolated hole: a constant per unit overlap.
            for &a in &used {
                op[(a, a)] += Complex::new(
                    frac * R::constant(vm) * occupations[b][a] / R::constant(degeneracy),
                    R::ZERO,
                );
            }
            let hermitian =
                (&op + op.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO));
            for &i in &used {
                energy += R::constant(0.5) * occupations[b][i] * hermitian[(i, i)].re;
            }
            // The operator on the basis: S C F C^dagger S.
            let s = self.one_body(b % self.kpoints.len()).0;
            matrices.push(s * c * &hermitian * c.adjoint() * s);
        }
        Ok((matrices, energy))
    }

    /// The terms of the gradient of the exchange of a converged state.
    pub(super) fn exchange_terms(&self, state: &State<R>) -> Result<Terms<R>> {
        let n = self.grid.len();
        let atoms = self.grid.rules.len();
        let frac = R::constant(state.exchange_fraction);
        let degeneracy = R::constant(state.degeneracy);
        let omega = state.exchange_omega;
        let es = self.exchange_es(omega);
        let (vm, vir1) = if omega > 0. {
            (0., [[0.; 3]; 3])
        } else {
            madelung(&self.grid.cell, &self.es.gvectors)
        };
        let none = vec![0.; atoms];
        let mut density = vec![R::ZERO; n];
        let mut field = vec![vec![[R::ZERO; 3]; n]; atoms];
        let mut virial = [[R::ZERO; 3]; 3];
        let mut action = vec![];
        for (b, c) in state.coefficients.iter().enumerate() {
            let used = Self::used_bands(&state.occupations[b]);
            let cu = DMatrix::from_fn(c.nrows(), used.len(), |a, i| c[(a, used[i])]);
            let (pr, pi) = self.bloch[0].value.bands(&cu);
            let mut ar = DMatrix::<R>::zeros(n, used.len());
            let mut ai = DMatrix::<R>::zeros(n, used.len());
            for (ji, &j) in used.iter().enumerate() {
                let nj = state.occupations[b][j] / degeneracy;
                for (ii, &i) in used.iter().enumerate() {
                    let fi = state.occupations[b][i];
                    let re: Vec<R> = (0..n)
                        .map(|g| pr[(g, ji)] * pr[(g, ii)] + pi[(g, ji)] * pi[(g, ii)])
                        .collect();
                    let im: Vec<R> = (0..n)
                        .map(|g| pr[(g, ji)] * pi[(g, ii)] - pi[(g, ji)] * pr[(g, ii)])
                        .collect();
                    let (vr, vi) = Self::pair_potential(es, &self.grid, &re, &im)?;
                    let gamma = -frac * fi * nj;
                    let imaginary = im.iter().any(|v| v.mag() > R::constant(1e-9));
                    for g in 0..n {
                        // A_i += -f n_j psi_j V_ji with psi_j = pr + i pi, V = vr + i vi.
                        let (xr, xi) = (
                            pr[(g, ji)] * vr[g] - pi[(g, ji)] * vi[g],
                            pr[(g, ji)] * vi[g] + pi[(g, ji)] * vr[g],
                        );
                        ar[(g, ii)] -= frac * nj * xr;
                        ai[(g, ii)] -= frac * nj * xi;
                        density[g] += gamma * (re[g] * vr[g] + im[g] * vi[g]);
                    }
                    for (a, f) in es.hartree_fields(&self.grid, &re).iter().enumerate() {
                        for g in 0..n {
                            for k in 0..3 {
                                field[a][g][k] += gamma * re[g] * f[g][k];
                            }
                        }
                    }
                    let v_re = es.virial(&self.grid, &re, &none);
                    let mut v_im = [[R::ZERO; 3]; 3];
                    if imaginary {
                        for (a, f) in es.hartree_fields(&self.grid, &im).iter().enumerate() {
                            for g in 0..n {
                                for k in 0..3 {
                                    field[a][g][k] += gamma * im[g] * f[g][k];
                                }
                            }
                        }
                        v_im = es.virial(&self.grid, &im, &none);
                    }
                    for p in 0..3 {
                        for q in 0..3 {
                            virial[p][q] += gamma * (v_re[p][q] + v_im[p][q]);
                        }
                    }
                }
                // The isolated-hole constant: a potential v_M per unit overlap of band j.
                let weight = frac * R::constant(vm) * nj;
                for g in 0..n {
                    ar[(g, ji)] += weight * pr[(g, ji)];
                    ai[(g, ji)] += weight * pi[(g, ji)];
                    density[g] += state.occupations[b][j]
                        * weight
                        * (pr[(g, ji)] * pr[(g, ji)] + pi[(g, ji)] * pi[(g, ji)]);
                }
                for p in 0..3 {
                    for q in 0..3 {
                        virial[p][q] +=
                            frac * state.occupations[b][j] * nj * R::constant(vir1[p][q]);
                    }
                }
            }
            action.push((ar, ai));
        }
        Ok(Terms {
            action,
            density,
            field,
            virial,
        })
    }
}
