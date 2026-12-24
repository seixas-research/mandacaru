//! The `+U` part of the crystal response kernel at `q = 0`. The shell energy is quadratic in the
//! shell occupations `n^s = sum_k w_k Re[g g^+]`, `g = Q^T S_k^(1/2) C`, so its kernel is the
//! constant linear map `L` of an occupation change to a potential change
//! (`MolecularHubbard::shell_linear`). A transition `(k, i -> a)` changes the real occupation
//! matrix of a shell by `X Sigma + X* conj(Sigma)` with the complex symmetric
//! `Sigma = sym(g_a g_i^+)`, so, in the convention of the other kernels of the response,
//! `A[e, f] = (1/N) sum_shell <conj(Sigma_e)| L Sigma_f>` and
//! `B[e, f] = (1/N) sum_shell <conj(Sigma_e)| L conj(Sigma_f)>`. `L` is real linear: it acts on the
//! real and imaginary parts of `Sigma_f` separately. The merged time-reversed partner of a
//! point (`flip`) has `g -> conj(g)`.
use super::{Matrix, Solid, State};
use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;

/// One transition of the response space: `(block, i, a, flip, channel)`.
pub(crate) type Transition = (usize, usize, usize, bool, usize);

type Shell<R> = DMatrix<Complex<R>>;

impl<R: MolecularReal> Solid<R> {
    /// The `+U` additions to `A` and `B` of the transitions (`None` without a `hubbard_u`
    /// request). `triplet` is the spin-adapted triplet of a restricted state, `scale` is `1/N`
    /// of the mesh; `B` is left zero when `tda` is set.
    pub(crate) fn hubbard_pair_kernel(
        &self,
        state: &State<R>,
        transitions: &[Transition],
        triplet: bool,
        tda: bool,
        scale: R,
    ) -> Result<Option<(Matrix<R>, Matrix<R>)>> {
        let Some(h) = self.hubbard.as_ref() else {
            return Ok(None);
        };
        let (nk, m) = (self.kpoints.len(), self.m());
        let nu = transitions.len();
        let restricted = state.channels == 1;
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let zero = Complex::new(R::ZERO, R::ZERO);
        let unit = Complex::new(R::ZERO, R::ONE);
        // The shell projections of the bands of each block: `[block][shell] = rows * C`.
        let projected: Vec<Vec<Matrix<R>>> = (0..state.channels * nk)
            .map(|b| {
                let k = b % nk;
                h.indices
                    .iter()
                    .map(|index| {
                        let rows =
                            DMatrix::from_fn(index.len(), m, |i, j| h.root[k][(index[i], j)]);
                        rows * &state.coefficients[b]
                    })
                    .collect()
            })
            .collect();
        let sigma: Vec<Vec<Shell<R>>> = transitions
            .iter()
            .map(|&(block, i, a, flip, _)| {
                projected[block]
                    .iter()
                    .map(|g| {
                        let p = g.nrows();
                        let pick = |band: usize, r: usize| {
                            if flip {
                                g[(r, band)].conj()
                            } else {
                                g[(r, band)]
                            }
                        };
                        DMatrix::from_fn(p, p, |x, y| {
                            (pick(a, x) * pick(i, y).conj() + pick(a, y) * pick(i, x).conj()) * half
                        })
                    })
                    .collect()
            })
            .collect();
        let mut a_add = Matrix::<R>::zeros(nu, nu);
        let mut b_add = Matrix::<R>::zeros(nu, nu);
        let part = |x: &Shell<R>, imaginary: bool| -> Shell<R> {
            x.map(|z| Complex::new(if imaginary { z.im } else { z.re }, R::ZERO))
        };
        let real_of = |x: &Shell<R>| -> Shell<R> { x.map(|z| Complex::new(z.re, R::ZERO)) };
        for (f, &(.., channel)) in transitions.iter().enumerate() {
            // The potential change of each channel and shell along `Sigma_f` and its conjugate.
            let mut direct: Vec<Vec<Shell<R>>> = vec![vec![]; state.channels];
            let mut crossed: Vec<Vec<Shell<R>>> = vec![vec![]; state.channels];
            for (s, shell) in h.model.shells.iter().enumerate() {
                let apply = |x: &Shell<R>| -> Result<Vec<Shell<R>>> {
                    let none: Shell<R> = DMatrix::from_element(x.nrows(), x.ncols(), zero);
                    let changes: Vec<Shell<R>> = if restricted {
                        if triplet {
                            vec![x.clone(), -x]
                        } else {
                            vec![x.clone()]
                        }
                    } else {
                        (0..2)
                            .map(|c| {
                                if c == channel {
                                    x.clone()
                                } else {
                                    none.clone()
                                }
                            })
                            .collect()
                    };
                    h.model.shell_linear(&self.ctx, shell, &changes)
                };
                let vr = apply(&part(&sigma[f][s], false))?;
                let vi = apply(&part(&sigma[f][s], true))?;
                for c in 0..state.channels {
                    let (re, im) = (real_of(&vr[c]), real_of(&vi[c]));
                    direct[c].push(&re + &im * unit);
                    if !tda {
                        crossed[c].push(&re - &im * unit);
                    }
                }
            }
            for (e, &(.., row_channel)) in transitions.iter().enumerate() {
                let (mut a_sum, mut b_sum) = (zero, zero);
                for s in 0..sigma[e].len() {
                    for (t, v) in sigma[e][s].iter().zip(direct[row_channel][s].iter()) {
                        a_sum += t.conj() * *v;
                    }
                    if !tda {
                        for (t, v) in sigma[e][s].iter().zip(crossed[row_channel][s].iter()) {
                            b_sum += t.conj() * *v;
                        }
                    }
                }
                a_add[(e, f)] = a_sum * Complex::new(scale, R::ZERO);
                b_add[(e, f)] = b_sum * Complex::new(scale, R::ZERO);
            }
        }
        Ok(Some((a_add, b_add)))
    }
}
