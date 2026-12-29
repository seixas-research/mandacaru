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
use super::{spinor::SpinorOccupations, Matrix, Solid, State};
use crate::atom_centered::double_group::spinor_lift;
use crate::atom_centered::periodic::solid::blocks::rotation;
use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;

/// One transition of the response space: `(block, i, a, flip, channel)`.
pub(crate) type Transition = (usize, usize, usize, bool, usize);

type Shell<R> = DMatrix<Complex<R>>;

impl<R: MolecularReal> Solid<R> {
    /// The `+U` additions to `A` and `B` of a spinor crystal's transitions, `terms` the full
    /// transition space `(block, operation, time reversal, i, a)` and `rows` its elements formed
    /// as rows. The occupation change of a transition is the outer product `T = g_a g_i^+` of the
    /// two-component shell projections, so `A[e, f] = (1/N) <T_e| L T_f>` and
    /// `B[e, f] = (1/N) <T_e| L T_f^+>`, with `L` (real linear on Hermitian matrices) taken on
    /// the two Hermitian parts of `T_f`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hubbard_spinor_pair_kernel(
        &self,
        coefficients: &[Matrix<R>],
        terms: &[(usize, usize, bool, usize, usize)],
        rows: &[usize],
        tda: bool,
        scale: R,
        (a_matrix, b_matrix): (&mut Matrix<R>, &mut Matrix<R>),
    ) -> Result<()> {
        let Some(h) = self.hubbard.as_ref() else {
            return Ok(());
        };
        let m = self.m();
        let zero = Complex::new(R::ZERO, R::ZERO);
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let unit = Complex::new(R::ZERO, R::ONE);
        // `S^(1/2) C` of every image `(block, operation, time reversal)`.
        let mut images: std::collections::BTreeMap<(usize, usize, bool), Matrix<R>> =
            Default::default();
        for &(block, op, reverse, ..) in terms {
            if images.contains_key(&(block, op, reverse)) {
                continue;
            }
            let c = &coefficients[block];
            let mut y = Matrix::<R>::zeros(2 * m, c.ncols());
            for half in 0..2 {
                y.rows_mut(half * m, m)
                    .copy_from(&(&h.root[block] * c.rows(half * m, m)));
            }
            if op > 0 {
                let shells = self
                    .lift_shells
                    .as_ref()
                    .ok_or_else(|| crate::invalid("the +U shells cannot be turned by the group"))?;
                let spatial = self.orbital_lift(shells, block, op);
                y = spinor_lift(&rotation(&self.operations[op].rotation), &spatial, false) * y;
            }
            if reverse {
                y = Matrix::<R>::from_fn(2 * m, y.ncols(), |r, c| {
                    if r < m {
                        y[(r + m, c)].conj()
                    } else {
                        -y[(r - m, c)].conj()
                    }
                });
            }
            images.insert((block, op, reverse), y);
        }
        // `T` of every full element, per shell, spin-major.
        let changes: Vec<Vec<Shell<R>>> = terms
            .iter()
            .map(|&(block, op, reverse, i, a)| {
                let y = &images[&(block, op, reverse)];
                h.indices
                    .iter()
                    .map(|index| {
                        let p = index.len();
                        let at = |x: usize| (x / p) * m + index[x % p];
                        DMatrix::from_fn(2 * p, 2 * p, |x, z| y[(at(x), a)] * y[(at(z), i)].conj())
                    })
                    .collect()
            })
            .collect();
        // The potential change of a Hermitian occupation change of the shells.
        let none: SpinorOccupations<R> = h
            .indices
            .iter()
            .map(|i| std::array::from_fn(|_| DMatrix::from_element(i.len(), i.len(), zero)))
            .collect();
        let (_, origin) = self.hubbard_spinor_potentials(&none, &[])?;
        let potential = |x: &[Shell<R>]| -> Result<Vec<Shell<R>>> {
            let blocks: SpinorOccupations<R> = x
                .iter()
                .map(|t| {
                    let p = t.nrows() / 2;
                    std::array::from_fn(|k| t.view(((k / 2) * p, (k % 2) * p), (p, p)).into_owned())
                })
                .collect();
            let (_, v) = self.hubbard_spinor_potentials(&blocks, &[])?;
            Ok(v.iter()
                .zip(&origin)
                .map(|(v, o)| {
                    let p = v[0].nrows();
                    DMatrix::from_fn(2 * p, 2 * p, |x, z| {
                        let k = 2 * (x / p) + z / p;
                        v[k][(x % p, z % p)] - o[k][(x % p, z % p)]
                    })
                })
                .collect())
        };
        let factor = Complex::new(scale, R::ZERO);
        for (f, change) in changes.iter().enumerate() {
            let even: Vec<Shell<R>> = change.iter().map(|t| (t + t.adjoint()) * half).collect();
            let odd: Vec<Shell<R>> = change
                .iter()
                .map(|t| (t - t.adjoint()) * (-unit * half))
                .collect();
            let (v_even, v_odd) = (potential(&even)?, potential(&odd)?);
            for (r, &e) in rows.iter().enumerate() {
                let (mut a_sum, mut b_sum) = (zero, zero);
                for (s, t) in changes[e].iter().enumerate() {
                    for ((t, u), v) in t.iter().zip(v_even[s].iter()).zip(v_odd[s].iter()) {
                        a_sum += t.conj() * (*u + unit * *v);
                        b_sum += t.conj() * (*u - unit * *v);
                    }
                }
                a_matrix[(r, f)] += a_sum * factor;
                if !tda {
                    b_matrix[(r, f)] += b_sum * factor;
                }
            }
        }
        Ok(())
    }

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
        self.hubbard_pair_kernel_images(state, None, transitions, triplet, tda, scale)
    }

    /// [`Self::hubbard_pair_kernel`] on the images of the solved blocks: block `b` of the
    /// transitions is then the state block `images[b].0` turned by the operator `images[b].1`
    /// (the images of the Loewdin projections are the projections of the images).
    pub(crate) fn hubbard_pair_kernel_images(
        &self,
        state: &State<R>,
        images: Option<&[(usize, Matrix<R>)]>,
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
        let blocks = images.map_or(state.channels * nk, |i| i.len());
        let projected: Vec<Vec<Matrix<R>>> = (0..blocks)
            .map(|b| {
                let source = images.map_or(b, |i| i[b].0);
                let k = source % nk;
                // The image of `S^(1/2) C`; the unrotated projection keeps its own product.
                let turned = images.map(|i| &i[b].1 * (&h.root[k] * &state.coefficients[source]));
                h.indices
                    .iter()
                    .map(|index| match &turned {
                        Some(all) => {
                            DMatrix::from_fn(index.len(), all.ncols(), |i, j| all[(index[i], j)])
                        }
                        None => {
                            let rows =
                                DMatrix::from_fn(index.len(), m, |i, j| h.root[k][(index[i], j)]);
                            rows * &state.coefficients[source]
                        }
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
