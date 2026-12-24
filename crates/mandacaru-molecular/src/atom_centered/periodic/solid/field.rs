//! The electron density of a solved crystal at arbitrary points (a regular grid of the cell for a
//! volumetric file): `rho_s(r) = sum_k w_k sum_n f_n |psi_nk(r)|^2` per spin channel from the
//! Bloch sums of the basis at those points, the same sum the self-consistent loop does on its own
//! integration points.
use super::{Solid, State};
use crate::real::MolecularReal;
use mandacaru_basis::{Basis, RadialMemo};
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;

impl<R: MolecularReal> Solid<R> {
    /// The density per spin channel (electrons per cubic Bohr; the spin-summed density for one
    /// restricted channel) at `points`.
    pub fn density_at(
        &self,
        basis: &Basis,
        state: &State<R>,
        points: &[[f64; 3]],
    ) -> Result<Vec<Vec<f64>>> {
        // The orbitals are those of the irreducible k-points: the density of the whole mesh is
        // the average over the operations of the density at the images of the point.
        let Some(sym) = self
            .sym
            .as_ref()
            .filter(|_| self.kpoints.len() < self.full_kpoints.len())
        else {
            return self.density_of_orbitals_at(basis, state, points);
        };
        let images: Vec<[f64; 3]> = points
            .iter()
            .flat_map(|p| {
                sym.rotations.iter().zip(&sym.translations).map(|(s, t)| {
                    std::array::from_fn(|i| (0..3).map(|j| s[i][j] * p[j]).sum::<f64>() + t[i])
                })
            })
            .collect();
        let rows = self.density_of_orbitals_at(basis, state, &images)?;
        let inverse = 1. / sym.len() as f64;
        Ok(rows
            .iter()
            .map(|channel| {
                channel
                    .chunks(sym.len())
                    .map(|c| c.iter().sum::<f64>() * inverse)
                    .collect()
            })
            .collect())
    }

    fn density_of_orbitals_at(
        &self,
        basis: &Basis,
        state: &State<R>,
        points: &[[f64; 3]],
    ) -> Result<Vec<Vec<f64>>> {
        let m = self.m();
        let nk = self.kpoints.len();
        // The density matrix of each block: `sum_n f_n w_k c_n c_n^dagger`.
        let densities: Vec<DMatrix<Complex<R>>> = (0..state.channels * nk)
            .map(|b| {
                let (c, f) = (&state.coefficients[b], &state.occupations[b]);
                let weight = R::constant(self.kpoints[b % nk].weight);
                DMatrix::from_fn(m, m, |a, d| {
                    let mut s = Complex::new(R::ZERO, R::ZERO);
                    for n in 0..m {
                        s += c[(a, n)] * c[(d, n)].conj() * (weight * f[n]);
                    }
                    s
                })
            })
            .collect();
        let radius: Vec<f64> = basis
            .orbitals
            .iter()
            .map(|o| match &o.radial {
                mandacaru_basis::Radial::Numerical(t) => t.radius(),
                _ => f64::INFINITY,
            })
            .collect();
        let mut by_atom: Vec<Vec<usize>> = vec![vec![]; self.grid.rules.len()];
        for (o, orbital) in basis.orbitals.iter().enumerate() {
            by_atom[orbital.atom].push(o);
        }
        let largest: Vec<f64> = by_atom
            .iter()
            .map(|orbs| orbs.iter().map(|&o| radius[o]).fold(0., f64::max))
            .collect();
        let rows: Vec<Vec<f64>> = points
            .par_iter()
            .map(|p| {
                // chi[k][a] = sum_T e^{i k.T} phi_a(p - T)
                let mut chi = vec![vec![Complex::new(R::ZERO, R::ZERO); m]; nk];
                let mut memo = RadialMemo::<R>::default();
                for (at, orbs) in by_atom.iter().enumerate() {
                    let c = &self.grid.rules[at].center;
                    let delta: [f64; 3] = std::array::from_fn(|i| p[i] - c[i]);
                    for t in self.grid.cell.translations_around(delta, largest[at]) {
                        let q: [f64; 3] = std::array::from_fn(|i| p[i] - t.vector[i]);
                        for &o in orbs {
                            let orbital = &basis.orbitals[o];
                            let d: f64 = (0..3).map(|i| (q[i] - orbital.center[i]).powi(2)).sum();
                            if d > radius[o] * radius[o] {
                                continue;
                            }
                            let v = orbital.evaluate_with_in(q.map(R::constant), &mut memo);
                            for (k, point) in self.kpoints.iter().enumerate() {
                                let angle = 2.
                                    * PI
                                    * (0..3)
                                        .map(|i| point.fraction[i] * t.n[i] as f64)
                                        .sum::<f64>();
                                chi[k][o] += Complex::new(
                                    R::constant(angle.cos()) * v,
                                    R::constant(angle.sin()) * v,
                                );
                            }
                        }
                    }
                }
                (0..state.channels)
                    .map(|ch| {
                        (0..nk)
                            .map(|k| {
                                let x = &chi[k];
                                let d = &densities[ch * nk + k];
                                let mut s = R::ZERO;
                                for a in 0..m {
                                    for b in 0..m {
                                        s += (x[a].conj() * d[(a, b)] * x[b]).re;
                                    }
                                }
                                s
                            })
                            .sum::<R>()
                            .report()
                    })
                    .collect()
            })
            .collect();
        Ok((0..state.channels)
            .map(|ch| rows.iter().map(|r| r[ch]).collect())
            .collect())
    }
}
