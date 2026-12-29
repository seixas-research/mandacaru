//! The bands of a crystal at k-points other than the ones it was solved on (a path through the
//! Brillouin zone): one non-self-consistent pass that builds the Fock matrix of each k-point from
//! the converged point fields of a solved state (Hartree, scalar and gradient exchange-correlation,
//! and the meta-GGA kinetic slope) on this solid's own Bloch sums, then diagonalizes it.
use super::super::bloch::{Bloch, Cx, CHUNK};
use super::{hermitian, Matrix, Solid, State};
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{linalg::eigen, Result};
use rayon::prelude::*;

impl<R: MolecularReal> Solid<R> {
    /// The eigenvalues (Hartree) of every channel and k-point of this solid, from the fields of
    /// `state`, which must come from a solid on the same atoms, cell and grid. A hybrid state
    /// (exact exchange needs the density matrix at the new k-points) raises.
    pub fn bands(&self, state: &State<R>) -> Result<Vec<Vec<Vec<f64>>>> {
        let states = self.bloch_states(state)?;
        Ok(states
            .into_iter()
            .map(|ch| ch.into_iter().map(|(vals, _)| vals).collect())
            .collect())
    }

    /// The eigenvalues (Hartree) and raw-AO Bloch eigenvectors `C(k)` (`C^+ S C = I`) of every
    /// channel and k-point of this solid, built non-self-consistently from the converged point
    /// fields of `state`.
    pub fn bloch_states(&self, state: &State<R>) -> Result<Vec<Vec<(Vec<f64>, Matrix<R>)>>> {
        let widen = |(values, vectors): (Vec<R>, Matrix<R>)| {
            (values.iter().map(|v| v.report()).collect(), vectors)
        };
        Ok(self
            .bloch_levels(state)?
            .into_iter()
            .map(|channel| channel.into_iter().map(widen).collect())
            .collect())
    }

    /// [`Self::bloch_states`] with the eigenvalues in the run's scalar.
    pub fn bloch_levels(&self, state: &State<R>) -> Result<Vec<Vec<(Vec<R>, Matrix<R>)>>> {
        if state.exchange_fraction > 0. {
            return Err(invalid(
                "the bands along a path need the point fields of the state: a hybrid functional's exact exchange has no such field",
            ));
        }
        let n = self.grid.len();
        if state.hartree.len() != n {
            return Err(invalid(
                "the state belongs to another grid than this solid's",
            ));
        }
        let half = R::constant(0.5);
        let nk = self.kpoints.len();
        let need_grad =
            state.vector.first().is_some_and(|v| v[0].len() == n) || !state.tau_slope.is_empty();
        let mut out = vec![];
        for ch in 0..state.channels {
            let v_eff: Vec<R> = (0..n)
                .map(|g| (state.hartree[g] + state.scalar[ch][g]) * self.weight[g])
                .collect();
            let field: Option<[Vec<R>; 3]> =
                state.vector.get(ch).filter(|v| v[0].len() == n).map(|v| {
                    std::array::from_fn(|a| (0..n).map(|g| v[a][g] * self.weight[g]).collect())
                });
            let tau_w: Vec<R> = if state.tau_slope.is_empty() {
                vec![]
            } else {
                (0..n)
                    .map(|g| half * state.tau_slope[ch][g] * self.weight[g])
                    .collect()
            };
            let n_chunks = n.div_ceil(CHUNK);
            let batch = (rayon::current_num_threads() * 2).clamp(4, 32);
            let mut focks: Vec<Matrix<R>> = (0..nk)
                .map(|k| &self.kinetic[k] + &self.nuclear[k])
                .collect();
            for base in (0..n_chunks).step_by(batch) {
                let stop = (base + batch).min(n_chunks);
                let partials: Vec<Vec<Matrix<R>>> = (base..stop)
                    .into_par_iter()
                    .map(|ci| {
                        let first = ci * CHUNK;
                        let end = (first + CHUNK).min(n);
                        let count = end - first;
                        let pts: Vec<usize> = (first..end).collect();
                        let real = self.bloch.eval_real(&self.grid, &pts, need_grad);
                        let mut buf = Bloch::zeros([0.; 3], 0, 0, false, false);
                        let ones = vec![R::ONE; count];
                        (0..nk)
                            .map(|k| {
                                self.bloch.project_k(&real, k, &mut buf);
                                let mut f = Cx::cross(&buf.value, &buf.value, &v_eff[first..end]);
                                if let Some(u) = &field {
                                    let grad = Cx::combine_slices(
                                        &buf.gradient,
                                        [&u[0][first..end], &u[1][first..end], &u[2][first..end]],
                                    );
                                    let cross = Cx::cross(&buf.value, &grad, &ones);
                                    f += &cross + cross.adjoint();
                                }
                                if !tau_w.is_empty() {
                                    let w = &tau_w[first..end];
                                    for ax in 0..3 {
                                        f += Cx::cross(&buf.gradient[ax], &buf.gradient[ax], w);
                                    }
                                }
                                f
                            })
                            .collect()
                    })
                    .collect();
                for part in partials {
                    for (dst, src) in focks.iter_mut().zip(part) {
                        *dst += src;
                    }
                }
            }
            let mut channel = vec![];
            for (k, f) in focks.iter().enumerate() {
                let x = self.orthogonalizer(k)?;
                let transformed: Matrix<R> = hermitian(&(x.adjoint() * hermitian(f) * &x));
                let (values, vectors) = eigen(transformed)?;
                let ao_vectors = &x * vectors;
                channel.push((values, ao_vectors));
            }
            out.push(channel);
        }
        Ok(out)
    }

    /// Build the raw-AO Fock matrix `F(k)`, overlap `S(k)`, and Hermitian momentum matrices
    /// `P_alpha(k) = -i/2 * int w_g [chi_mu^* d_alpha chi_nu - (d_alpha chi_mu)^* chi_nu]`
    /// for spin channel 0 at every k-point of `self`, non-self-consistently from the converged
    /// point fields of `state`. Used to construct the real-space NAO tight-binding interpolator
    /// for dense-mesh Double-Resonance Raman calculations.
    #[allow(clippy::type_complexity)]
    pub fn ao_fock_overlap_momentum(
        &self,
        state: &State<R>,
    ) -> Result<Vec<(Matrix<R>, Matrix<R>, [Matrix<R>; 3])>> {
        if state.exchange_fraction > 0. {
            return Err(invalid(
                "NAO Fourier interpolation for double-resonance Raman requires semilocal/meta-GGA point fields",
            ));
        }
        let n = self.grid.len();
        if state.hartree.len() != n {
            return Err(invalid("state grid does not match solid grid"));
        }
        let half = R::constant(0.5);
        let nk = self.kpoints.len();
        let m = self.m();
        let v_eff: Vec<R> = (0..n)
            .map(|g| (state.hartree[g] + state.scalar[0][g]) * self.weight[g])
            .collect();
        let field: Option<[Vec<R>; 3]> =
            state.vector.first().filter(|v| v[0].len() == n).map(|v| {
                std::array::from_fn(|a| (0..n).map(|g| v[a][g] * self.weight[g]).collect())
            });
        let tau_w: Vec<R> = if state.tau_slope.is_empty() {
            vec![]
        } else {
            (0..n)
                .map(|g| half * state.tau_slope[0][g] * self.weight[g])
                .collect()
        };
        let n_chunks = n.div_ceil(CHUNK);
        let batch = (rayon::current_num_threads() * 2).clamp(4, 32);
        let mut focks: Vec<Matrix<R>> = (0..nk)
            .map(|k| &self.kinetic[k] + &self.nuclear[k])
            .collect();
        let mut grad_raw: Vec<[Matrix<R>; 3]> = (0..nk)
            .map(|_| std::array::from_fn(|_| Matrix::<R>::zeros(m, m)))
            .collect();

        for base in (0..n_chunks).step_by(batch) {
            self.ctx.check_cancelled()?;
            let stop = (base + batch).min(n_chunks);
            let partials: Vec<Vec<(Matrix<R>, [Matrix<R>; 3])>> = (base..stop)
                .into_par_iter()
                .map(|ci| {
                    let first = ci * CHUNK;
                    let end = (first + CHUNK).min(n);
                    let count = end - first;
                    let pts: Vec<usize> = (first..end).collect();
                    let real = self.bloch.eval_real(&self.grid, &pts, true);
                    let mut buf = Bloch::zeros([0.; 3], 0, 0, false, false);
                    let ones = vec![R::ONE; count];
                    let w_slice = &self.weight[first..end];
                    (0..nk)
                        .map(|k| {
                            self.bloch.project_k(&real, k, &mut buf);
                            let mut f = Cx::cross(&buf.value, &buf.value, &v_eff[first..end]);
                            if let Some(u) = &field {
                                let grad = Cx::combine_slices(
                                    &buf.gradient,
                                    [&u[0][first..end], &u[1][first..end], &u[2][first..end]],
                                );
                                let cross = Cx::cross(&buf.value, &grad, &ones);
                                f += &cross + cross.adjoint();
                            }
                            if !tau_w.is_empty() {
                                let w = &tau_w[first..end];
                                for ax in 0..3 {
                                    f += Cx::cross(&buf.gradient[ax], &buf.gradient[ax], w);
                                }
                            }
                            let p_raw: [Matrix<R>; 3] = std::array::from_fn(|ax| {
                                Cx::cross(&buf.value, &buf.gradient[ax], w_slice)
                            });
                            (f, p_raw)
                        })
                        .collect()
                })
                .collect();
            for part in partials {
                for (k, (df, dp)) in part.into_iter().enumerate() {
                    focks[k] += df;
                    for ax in 0..3 {
                        grad_raw[k][ax] += &dp[ax];
                    }
                }
            }
        }

        let minus_i_half = num_complex::Complex::new(R::ZERO, R::constant(-0.5));
        let mut out = Vec::with_capacity(nk);
        for k in 0..nk {
            let f_h = hermitian(&focks[k]);
            let s_h = self.overlap_matrix(k).clone();
            let p_mats: [Matrix<R>; 3] = std::array::from_fn(|ax| {
                let a = &grad_raw[k][ax];
                hermitian(&(a - a.adjoint()).map(|z| z * minus_i_half))
            });
            out.push((f_h, s_h, p_mats));
        }
        Ok(out)
    }
}
