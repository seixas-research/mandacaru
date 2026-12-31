//! The first factorization of a spinor model's two-electron tensor by the eigendecomposition of
//! its real pair matrix, and its derivative: the double factorization of an embedded spin-orbit
//! model, which holds its tensor `<pq|rs> = (pr|qs)` over complex spinors.
//!
//! The pair densities `rho_pr = psi_p^+ psi_r` are rotated to real functions (`rho_pp`, `sqrt 2
//! Re rho_pr`, `sqrt 2 Im rho_pr`), whose Coulomb matrix `W` is real symmetric and positive
//! semidefinite. A factor is `sqrt(e) v` of an eigenpair `(e, v)` of `W`: the factors rotate with
//! the orbitals and move continuously with a geometry or a spin-orbit coupling, which a pivoted
//! factorization of a spinor tensor does not. Where `W` has degenerate eigenvalues (a molecule of
//! cubic or three-fold symmetry) the truncated leaves depend on the eigensolver's choice within
//! the eigenspace.

use super::double_factorized::dropped_prefix;
use super::integrals::DEFAULT_CHOLESKY_TOLERANCE_HA;
use super::invalid;
use super::real::MolecularReal;
use super::spinor_factorized::{SpinorFactorized, SpinorLeafSplit};
use mandacaru_math::linalg::real_eigen;
use mandacaru_math::{product, Context, Reservation, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// The factors `w_l` of the real pair matrix, `W = sum_l w_l w_l^T`: its eigenpairs above the
/// cut, in the reduced basis of time reversal.
pub(crate) struct PairSpectrum<R: MolecularReal = f64> {
    /// Spinors.
    n: usize,
    /// `n^2 x rank`, the largest eigenvalue first.
    factors: DMatrix<R>,
    /// The real pair matrix that was factored.
    pairs: DMatrix<R>,
    /// The reduced basis, the kept eigenvalues (descending) and their eigenvectors in it.
    basis: Vec<Column<R>>,
    values: Vec<R>,
    vectors: DMatrix<R>,
    _memory: Reservation,
}

/// Residual diagonal at which the rank-revealing factorization stops (Hartree): far below the
/// eigenvalue cut, so the eigenpairs above the cut are those of the whole matrix.
const RANK_TOLERANCE: f64 = 1e-12;

/// The real functions of the pair densities: `(p, r, imaginary)` with `p <= r`, one per `(p, r)`
/// and one more for `p < r`; `n^2` of them.
fn functions(n: usize) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::with_capacity(n * n);
    for p in 0..n {
        for r in p..n {
            out.push((p, r, false));
            if p < r {
                out.push((p, r, true));
            }
        }
    }
    out
}

/// The expansion of a real function over the pair densities, `f = sum T_pr rho_pr`: its (one or
/// two) nonzero `((p, r), T_pr)`.
fn expansion<R: MolecularReal>(
    f: (usize, usize, bool),
) -> [Option<((usize, usize), Complex<R>)>; 2] {
    let (p, r, imaginary) = f;
    let one = Complex::new(R::ONE, R::ZERO);
    if p == r {
        return [Some(((p, p), one)), None];
    }
    let half = R::constant(std::f64::consts::FRAC_1_SQRT_2);
    if imaginary {
        [
            Some(((p, r), Complex::new(R::ZERO, -half))),
            Some(((r, p), Complex::new(R::ZERO, half))),
        ]
    } else {
        [
            Some(((p, r), Complex::new(half, R::ZERO))),
            Some(((r, p), Complex::new(half, R::ZERO))),
        ]
    }
}

/// A column of the reduced basis: one real function, or two with equal weight.
type Column<R> = [Option<(usize, R)>; 2];

/// An orthonormal basis of the real pair functions that time reversal does not annihilate. With
/// the Kramers partners `J + n / 2 = T J`, `J = -T (J + n / 2)`, the pair densities obey
/// `rho_pr = s_p s_r rho_{r' p'}` (`p'` the partner of `p`, `s` its sign), so the real functions
/// pair into combinations that are equal and combinations that vanish: `2 M^2 - M` of the `4 M^2`
/// functions of `M = n / 2` pairs are independent.
fn reduced_basis<R: MolecularReal>(n: usize) -> Vec<Column<R>> {
    let list = functions(n);
    let mut index = std::collections::HashMap::new();
    for (a, &f) in list.iter().enumerate() {
        index.insert(f, a);
    }
    let h = n / 2;
    let partner = |p: usize| (p + h) % n;
    let sign = |p: usize| if p < h { R::ONE } else { -R::ONE };
    let root = R::constant(std::f64::consts::FRAC_1_SQRT_2);
    let mut out = Vec::new();
    for (a, &(p, r, imaginary)) in list.iter().enumerate() {
        let (x, y) = (partner(r), partner(p));
        let mut s = sign(p) * sign(r);
        if imaginary && x > y {
            s = -s;
        }
        let b = index[&(x.min(y), x.max(y), imaginary)];
        if a == b {
            if s > R::ZERO {
                out.push([Some((a, R::ONE)), None]);
            }
        } else if a < b {
            out.push([Some((a, root)), Some((b, s * root))]);
        }
    }
    out
}

impl<R: MolecularReal> PairSpectrum<R> {
    /// Factor the tensor `value(p, r, q, s) = (pr|qs)` of `n` spinors, whose Kramers partner of
    /// spinor `J < n / 2` is `J + n / 2`.
    pub(crate) fn new(
        ctx: &Context,
        n: usize,
        value: impl Fn(usize, usize, usize, usize) -> Complex<R>,
    ) -> Result<Self> {
        let n2 = product(&[n, n])?;
        let word = std::mem::size_of::<R>();
        let memory = ctx.reserve(product(&[n2, n2, 6, word])?)?;
        let list = functions(n);
        let terms: Vec<_> = list.iter().map(|&f| expansion::<R>(f)).collect();
        let mut pairs = DMatrix::<R>::zeros(n2, n2);
        for a in 0..n2 {
            ctx.check_cancelled()?;
            for b in 0..=a {
                let mut sum = Complex::<R>::default();
                for &((p, r), x) in terms[a].iter().flatten() {
                    for &((q, s), y) in terms[b].iter().flatten() {
                        sum += x * y * value(p, r, q, s);
                    }
                }
                pairs[(a, b)] = sum.re;
                pairs[(b, a)] = sum.re;
            }
        }
        let basis = reduced_basis::<R>(n);
        let d = basis.len();
        let mut residual = DMatrix::from_fn(d, d, |i, j| {
            let mut sum = R::ZERO;
            for &(a, x) in basis[i].iter().flatten() {
                for &(b, y) in basis[j].iter().flatten() {
                    sum += x * y * pairs[(a, b)];
                }
            }
            sum
        });
        let largest = (0..d).map(|i| residual[(i, i)]).fold(R::ZERO, R::larger);
        let slack = -R::PSD_SLACK_ABSOLUTE.larger(R::PSD_SLACK_RELATIVE * largest);
        // The rank of the matrix by pivoted Cholesky, then the eigenpairs of the small `L^T L`,
        // which are those of `L L^T`.
        let stop = R::constant(RANK_TOLERANCE);
        let mut lower = DMatrix::<R>::zeros(d, d);
        let mut rank = 0;
        while rank < d {
            ctx.check_cancelled()?;
            let diagonal = |i: usize| residual[(i, i)];
            let Some(pivot) = (0..d).max_by(|&x, &y| diagonal(x).total_order(diagonal(y))) else {
                break;
            };
            if residual[(pivot, pivot)] <= stop {
                break;
            }
            let column = residual.column(pivot) / residual[(pivot, pivot)].root();
            residual.ger(-R::ONE, &column, &column, R::ONE);
            lower.set_column(rank, &column);
            rank += 1;
        }
        if (0..d).any(|i| residual[(i, i)] < slack) {
            return Err(invalid(
                "Coulomb pair matrix is not positive semidefinite at the requested accuracy",
            ));
        }
        let lower = lower.columns(0, rank).into_owned();
        let (spectrum, small) = real_eigen(lower.transpose() * &lower)?;
        let tolerance = R::constant(DEFAULT_CHOLESKY_TOLERANCE_HA / 10.).larger(R::CHOLESKY_FLOOR);
        let kept: Vec<usize> = (0..rank)
            .rev()
            .filter(|&l| spectrum[l] > tolerance)
            .collect();
        let values: Vec<R> = kept.iter().map(|&l| spectrum[l]).collect();
        // `v = L u / sqrt(e)` and the factor `sqrt(e) v = L u`.
        let rotation = DMatrix::from_fn(rank, kept.len(), |i, l| small[(i, kept[l])]);
        let scaled = &lower * rotation;
        let vectors = DMatrix::from_fn(d, kept.len(), |i, l| scaled[(i, l)] / values[l].root());
        let mut factors = DMatrix::<R>::zeros(n2, kept.len());
        for (i, column) in basis.iter().enumerate() {
            for &(a, x) in column.iter().flatten() {
                for l in 0..kept.len() {
                    factors[(a, l)] += x * scaled[(i, l)];
                }
            }
        }
        Ok(Self {
            n,
            factors,
            pairs,
            basis,
            values,
            vectors,
            _memory: memory,
        })
    }

    /// The Hermitian leaves `L_pr`, `(pr|qs) = sum_l L^l_pr L^l_qs`.
    fn leaves(&self) -> Vec<DMatrix<Complex<R>>> {
        let n = self.n;
        let list = functions(n);
        self.factors
            .column_iter()
            .map(|w| {
                let mut leaf = DMatrix::<Complex<R>>::zeros(n, n);
                for (a, &f) in list.iter().enumerate() {
                    for &((p, r), t) in expansion::<R>(f).iter().flatten() {
                        leaf[(p, r)] += t.conj() * w[a];
                    }
                }
                leaf
            })
            .collect()
    }

    /// The double factorization of the leaves, truncated at `truncation` Hartree.
    pub(crate) fn factorized(&self, ctx: &Context, truncation: f64) -> Result<SpinorFactorized<R>> {
        SpinorFactorized::from_leaves(ctx, self.n, self.leaves(), truncation)
    }

    /// The derivative of the energy of the double-factorized model `factorized` of this tensor at
    /// the two-particle density `two` (`n^4`, `Gamma_{pqrs}` of `<pq|rs>`), as a density: `(Gamma',
    /// shift)` with `dE = 1/2 sum Gamma' d<pq|rs>` and `E = 1/2 sum Gamma' <pq|rs> + shift`, `E`
    /// the model's two-body energy at `Gamma`. The kept sets are fixed.
    pub(crate) fn density(
        &self,
        ctx: &Context,
        factorized: &SpinorFactorized<R>,
        two: &[Complex<R>],
    ) -> Result<(Vec<Complex<R>>, R)> {
        let n = self.n;
        let n2 = n * n;
        let rank = self.factors.ncols();
        if factorized.n != n || two.len() != n2 * n2 || factorized.kept_counts.len() != rank {
            return Err(invalid(
                "the densities and the factorization of the spinor model disagree",
            ));
        }
        let word = std::mem::size_of::<R>();
        let _memory = ctx.reserve(product(&[n2, n2, 8, word])?)?;
        let list = functions(n);
        let half = Complex::new(R::constant(0.5), R::ZERO);
        // `dE_corr = sum_l Re tr(d_l dL_l)`, `d_l` the change from the whole to the cut leaf.
        let gradient = |leaf: &DMatrix<Complex<R>>| {
            let mut g = DMatrix::<Complex<R>>::zeros(n, n);
            for p in 0..n {
                for r in 0..n {
                    let mut sum = Complex::<R>::default();
                    for q in 0..n {
                        for s in 0..n {
                            sum += (two[((p * n + q) * n + r) * n + s]
                                + two[((q * n + p) * n + s) * n + r])
                                * leaf[(q, s)];
                        }
                    }
                    g[(p, r)] = sum * half;
                }
            }
            g
        };
        let energy = |leaf: &DMatrix<Complex<R>>, g: &DMatrix<Complex<R>>| {
            let sum: R = g.iter().zip(leaf.iter()).map(|(a, b)| (a * b).re).sum();
            sum * R::constant(0.5)
        };
        let hermitian = |g: &DMatrix<Complex<R>>| (g.map(|z| z.conj()) + g.transpose()) * half;
        let mut seed = DMatrix::<R>::zeros(n2, rank);
        let mut correction = R::ZERO;
        let mut gap = R::constant(f64::INFINITY);
        for (l, leaf) in self.leaves().into_iter().enumerate() {
            ctx.check_cancelled()?;
            let leaf = (&leaf + leaf.adjoint()) * half;
            let (values, vectors) = mandacaru_math::linalg::eigen(leaf)?;
            let dropped = dropped_prefix(&values, factorized.kept_counts[l]);
            let split = SpinorLeafSplit {
                sign: R::ONE,
                augmentation: false,
                values,
                vectors,
                kept: dropped.iter().map(|d| !d).collect(),
            };
            let (full, cut) = (split.full(), split.truncated());
            let (g_full, g_cut) = (gradient(&full), gradient(&cut));
            correction += energy(&cut, &g_cut) - energy(&full, &g_full);
            let d = super::cholesky_force::spinor_frechet(&split, &hermitian(&g_cut), &mut gap)?
                - hermitian(&g_full);
            for (a, &f) in list.iter().enumerate() {
                seed[(a, l)] = expansion::<R>(f)
                    .iter()
                    .flatten()
                    .map(|&((p, r), t)| (d[(p, r)] * t).conj().re)
                    .sum();
            }
        }
        let adjoint = self.reverse(ctx, seed)?;
        let shift = correction
            - adjoint
                .iter()
                .zip(self.pairs.iter())
                .map(|(&a, &w)| a * w)
                .sum::<R>();
        // `Gamma'_{pqrs} = Gamma_{pqrs} + 2 D_{pr,qs}`, `D = T^T W^ T`.
        let terms: Vec<_> = list.iter().map(|&f| expansion::<R>(f)).collect();
        let mut half_way = DMatrix::<Complex<R>>::zeros(n2, n2);
        for b in 0..n2 {
            for a in 0..n2 {
                for &((p, r), t) in terms[a].iter().flatten() {
                    half_way[(p * n + r, b)] += t * adjoint[(a, b)];
                }
            }
        }
        let mut out = two.to_vec();
        let twice = Complex::new(R::constant(2.), R::ZERO);
        for b in 0..n2 {
            for &((q, s), t) in terms[b].iter().flatten() {
                for p in 0..n {
                    for r in 0..n {
                        out[((p * n + q) * n + r) * n + s] += twice * t * half_way[(p * n + r, b)];
                    }
                }
            }
        }
        Ok((out, shift))
    }

    /// Reverse the factorization: from the derivative `seed` with respect to the factors to the
    /// symmetric derivative with respect to the real pair matrix. The discarded eigenvalues are
    /// zero, so their eigenvectors enter only through the projector outside the kept ones.
    fn reverse(&self, ctx: &Context, seed: DMatrix<R>) -> Result<DMatrix<R>> {
        let n2 = self.pairs.nrows();
        let (d, rank) = self.vectors.shape();
        let mut reduced = DMatrix::<R>::zeros(d, rank);
        for (i, column) in self.basis.iter().enumerate() {
            for &(a, x) in column.iter().flatten() {
                for l in 0..rank {
                    reduced[(i, l)] += x * seed[(a, l)];
                }
            }
        }
        // `overlap[(j, l)] = v_j . dE/dw_l`.
        let overlap = self.vectors.transpose() * &reduced;
        let half = R::constant(0.5);
        let mut inner = DMatrix::<R>::zeros(rank, rank);
        for l in 0..rank {
            ctx.check_cancelled()?;
            let value = self.values[l];
            let root = value.root();
            inner[(l, l)] = half * overlap[(l, l)] / root;
            for x in 0..l {
                let other = self.values[x];
                let other_root = other.root();
                // Regular at a degeneracy, where the energy does not depend on the rotation of
                // the two directions.
                let (a, b) = (overlap[(x, l)], overlap[(l, x)]);
                let mut s = half * (a + b) / (root + other_root);
                if (value - other).mag() > R::DEGENERATE_GROUP * value.larger(other) {
                    s += half * (a - b) / (root - other_root);
                }
                inner[(x, l)] = half * s;
                inner[(l, x)] = half * s;
            }
        }
        // The rotation of a kept eigenvector out of the kept space: `v_x . dW v_l / e_l`.
        let mut outside = &reduced - &self.vectors * &overlap;
        for (mut column, &value) in outside.column_iter_mut().zip(&self.values) {
            let scale = half / value.root();
            column.iter_mut().for_each(|v| *v *= scale);
        }
        let outward = outside * self.vectors.transpose();
        let symmetric =
            &self.vectors * inner * self.vectors.transpose() + &outward + outward.transpose();
        let mut out = DMatrix::<R>::zeros(n2, n2);
        for (i, column) in self.basis.iter().enumerate() {
            for (j, other) in self.basis.iter().enumerate() {
                for &(a, x) in column.iter().flatten() {
                    for &(b, y) in other.iter().flatten() {
                        out[(a, b)] += x * y * symmetric[(i, j)];
                    }
                }
            }
        }
        Ok(out)
    }
}
