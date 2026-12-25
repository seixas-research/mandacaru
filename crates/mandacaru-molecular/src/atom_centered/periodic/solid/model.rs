//! The second-quantized model of a converged crystal state at Gamma: the one-body matrix
//! `h = C^dagger (T + V_nuc) C`, the two-body tensor `<pq|rs> = (pr|qs)` from the periodic pair
//! potentials of the orbital pair densities (the same zero-average map the exchange of a hybrid
//! uses), and the constant (the Ewald ion-ion energy and the isolated-hole term `v_M N / 2` the
//! hybrid route adds, so that the Hartree-Fock energy of the determinant is the `hf` one).
use super::{real_phase, Solid, State};
use crate::{invalid, real::MolecularReal, transform::Model};
use mandacaru_math::{product, Context, Result};
use num_complex::Complex;

impl<R: MolecularReal> Solid<R> {
    /// The model of every orbital of `state` (a Gamma, spin-restricted, closed-shell solution).
    /// `Model::with_active_space` selects the frozen core and the active orbitals from it.
    pub fn model(&self, ctx: &Context, state: &State<R>) -> Result<Model<R>> {
        if self.kpoints.len() != 1 || state.channels != 1 {
            return Err(invalid(
                "the quantum model of a NAO-AE crystal is built at Gamma, spin-restricted (fold the mesh into a supercell)",
            ));
        }
        let electrons: R = state.occupations[0].iter().copied().sum();
        let count = electrons.report().round();
        if (electrons.report() - count).abs() > 1e-6 || count as usize % 2 != 0 {
            return Err(invalid(
                "the quantum model of a NAO-AE crystal needs a closed-shell solution with an even integer electron count (no smearing)",
            ));
        }
        let mut c = state.coefficients[0].clone();
        real_phase(&mut c);
        let one_body = &self.kinetic[0] + &self.nuclear[0];
        self.model_in(ctx, &c, &one_body, count as usize, R::ZERO)
    }

    /// The opposite-spin and same-spin second-order correlation `(os, ss)` of a converged
    /// closed-shell Gamma state over its whole virtual space, from the Kohn-Sham orbitals and
    /// levels of a double hybrid (`fraction` the exact-exchange fraction of its functional):
    /// `os = sum g_ijab^2 / D`, `ss = sum g_ijab (g_ijab - g_ijba) / D` with `g_ijab = (ia|jb)` and
    /// `D = e_i + e_j - e_a - e_b`. The occupied levels carry the isolated-hole constant
    /// `fraction v_M` of the exchange operator, which the isolated system does not: it is removed.
    pub fn second_order(&self, ctx: &Context, state: &State<R>, fraction: f64) -> Result<(R, R)> {
        if self.kpoints.len() != 1 || state.channels != 1 {
            return Err(invalid(
                "the second-order correlation of a NAO-AE crystal is built at Gamma, spin-restricted (fold the mesh into a supercell)",
            ));
        }
        let electrons: R = state.occupations[0].iter().copied().sum();
        let count = electrons.report().round();
        if (electrons.report() - count).abs() > 1e-6 || count as usize % 2 != 0 {
            return Err(invalid(
                "the second-order correlation of a NAO-AE crystal needs a closed-shell solution with an even integer electron count (no smearing)",
            ));
        }
        let (m, o) = (self.m(), count as usize / 2);
        if o == 0 || o >= m {
            return Ok((R::ZERO, R::ZERO));
        }
        let mut c = state.coefficients[0].clone();
        real_phase(&mut c);
        let two = self.pair_tensor(ctx, &c)?;
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let shift = R::constant(fraction * vm);
        let eps: Vec<R> = state.eigenvalues[0]
            .iter()
            .enumerate()
            .map(|(p, e)| if p < o { *e - shift } else { *e })
            .collect();
        let g = two.as_slice();
        let index = |i: usize, j: usize, a: usize, b: usize| ((i * m + j) * m + a) * m + b;
        let (mut os, mut ss) = (R::ZERO, R::ZERO);
        for i in 0..o {
            for j in 0..o {
                for a in o..m {
                    for b in o..m {
                        let denominator = eps[i] + eps[j] - eps[a] - eps[b];
                        if denominator.mag() < R::constant(1e-6) {
                            return Err(invalid(
                                "a second-order denominator is below 1e-6 Ha: the occupied and virtual levels touch",
                            ));
                        }
                        let direct = g[index(i, j, a, b)].re;
                        let exchange = g[index(i, j, b, a)].re;
                        os += direct * direct / denominator;
                        ss += direct * (direct - exchange) / denominator;
                    }
                }
            }
        }
        Ok((os, ss))
    }

    /// The model of the orbitals `c` (columns, any `S`-orthonormal set of `n = c.ncols()` orbitals)
    /// with the one-body operator `one_body` (atomic orbital basis), `count` electrons and `extra`
    /// added to the constant: the Hartree-Fock constant `E_nn + v_M count / 2` plus `extra`.
    pub(super) fn model_in(
        &self,
        ctx: &Context,
        c: &super::Matrix<R>,
        one_body: &super::Matrix<R>,
        count: usize,
        extra: R,
    ) -> Result<Model<R>> {
        let m = c.ncols();
        let count = count as f64;
        let mut one = ctx.allocate::<Complex<R>>(product(&[m, m])?)?;
        let h = c.adjoint() * one_body * c;
        for p in 0..m {
            for q in 0..m {
                one.as_mut_slice()[p * m + q] = h[(p, q)];
            }
        }
        let two = self.pair_tensor(ctx, c)?;
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let constant = R::constant(self.es.nuclear_repulsion + vm * count / 2.) + extra;
        let occupied = count as usize / 2;
        Model::new(ctx, m, [occupied, occupied], one, two, constant, false)
    }

    /// The two-body tensor `<pq|rs> = (pr|qs)` (row-major `n^4`, `n = c.ncols()`) of the orbitals
    /// `c` (columns).
    pub(super) fn pair_tensor(
        &self,
        ctx: &Context,
        c: &super::Matrix<R>,
    ) -> Result<mandacaru_math::Buffer<Complex<R>>> {
        let m = c.ncols();
        let n = self.grid.len();
        let (pr, pi) = self.bloch_k(0).value.bands(c);
        // The pair densities rho_pr = conj(psi_p) psi_r and the potentials of the pairs q <= s.
        let pair = |p: usize, r: usize| -> (Vec<R>, Vec<R>) {
            let re = (0..n)
                .map(|g| pr[(g, p)] * pr[(g, r)] + pi[(g, p)] * pi[(g, r)])
                .collect();
            let im = (0..n)
                .map(|g| pr[(g, p)] * pi[(g, r)] - pi[(g, p)] * pr[(g, r)])
                .collect();
            (re, im)
        };
        let half = R::constant(0.5);
        let mean = |x: &[R]| -> Result<Vec<R>> {
            let v = self.es.hartree(&self.grid, x)?;
            let u = self.es.hartree_adjoint(&self.grid, x)?;
            Ok(v.iter().zip(&u).map(|(a, b)| (*a + *b) * half).collect())
        };
        let small = R::constant(1e-9);
        let mut two = ctx.allocate::<Complex<R>>(product(&[m, m, m, m])?)?;
        let densities: Vec<(Vec<R>, Vec<R>)> = (0..m * m).map(|k| pair(k / m, k % m)).collect();
        for q in 0..m {
            ctx.check_cancelled()?;
            for s in q..m {
                let (re, im) = &densities[q * m + s];
                let vr = mean(re)?;
                let vi = if im.iter().any(|v| v.mag() > small) {
                    mean(im)?
                } else {
                    vec![R::ZERO; n]
                };
                for p in 0..m {
                    for r in 0..m {
                        let (dr, di) = &densities[p * m + r];
                        let (mut a, mut b, mut a2, mut b2) = (R::ZERO, R::ZERO, R::ZERO, R::ZERO);
                        for g in 0..n {
                            let w = self.weight[g];
                            a += w * (dr[g] * vr[g] - di[g] * vi[g]);
                            b += w * (dr[g] * vi[g] + di[g] * vr[g]);
                            // The pair (s, q) is the conjugate density, so its potential is too.
                            a2 += w * (dr[g] * vr[g] + di[g] * vi[g]);
                            b2 += w * (di[g] * vr[g] - dr[g] * vi[g]);
                        }
                        // <pq|rs> = (pr|qs) and <ps|rq> = (pr|sq).
                        two.as_mut_slice()[((p * m + q) * m + r) * m + s] = Complex::new(a, b);
                        if s != q {
                            two.as_mut_slice()[((p * m + s) * m + r) * m + q] =
                                Complex::new(a2, b2);
                        }
                    }
                }
            }
        }
        Ok(two)
    }
}
