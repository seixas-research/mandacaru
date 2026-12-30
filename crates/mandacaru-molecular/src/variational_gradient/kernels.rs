//! The Coulomb kernels of the variational gradient, contracted through the factors of the pair
//! matrix: `(pq|rs) = sum_P w_P B^P_pq B^P_rs` (the Cholesky vectors of the energy calculation
//! with weight 1, then the signed separable corrections). One `m x m` Cholesky column lives at a
//! time and every quantity the gradient needs is accumulated from it; the corrections' one-center
//! leaves are applied in their factored form (an atom's `m x r` frame and a small core), so
//! nothing larger than the `m x m` matrices of one column and the result itself exists: the dense
//! `m^4` tensor of the canonical frame is never formed.
//!
//! The kernels are generic in the scalar `R` of the calculation: a float32 column is held as the
//! exact float64 widening the pair-factor operations take, and every contraction runs at `R`
//! (the leaves and weights of a correction, tables built once at float64, are rounded once).
use crate::integrals::Eri;
use crate::real::MolecularReal;
use mandacaru_math::{Error, Result};
use mandacaru_paw::{pair_leaves::PairCorrection, pair_leaves::PairFactor};
use nalgebra::DMatrix;

/// The signed factors of a Coulomb pair matrix, read one at a time.
pub struct Factors<'a, R: MolecularReal = f64> {
    base: &'a Eri<R>,
    correction: Option<&'a PairCorrection>,
    /// The negative part of a signed factorization, factors of weight -1.
    negative: &'a [DMatrix<R>],
    m: usize,
    count: usize,
}

impl<'a, R: MolecularReal> Factors<'a, R> {
    /// The factors of `eri`: a Cholesky or translated base, with its separable corrections when
    /// it is augmented. A packed table has no factors and raises.
    pub fn new(eri: &'a Eri<R>) -> Result<Self> {
        let (base, correction, negative) = match eri {
            Eri::Augmented {
                base, correction, ..
            } => (&**base, Some(&**correction), &[][..]),
            Eri::Signed {
                positive, negative, ..
            } => (&**positive, None, negative.as_slice()),
            other => (other, None, &[][..]),
        };
        let count = base.factor_count().ok_or_else(|| {
            Error::Unsupported(
                "the analytic variational force contracts the Coulomb integrals through their \
                 Cholesky factors; a packed table has none"
                    .into(),
            )
        })?;
        Ok(Self {
            base,
            correction,
            negative,
            m: eri.m(),
            count,
        })
    }

    pub fn m(&self) -> usize {
        self.m
    }

    /// Calls `visit(w, B)` for every factor: a Cholesky column as one transient `m x m` matrix, a
    /// stored leaf as it is held.
    pub fn for_each(&self, mut visit: impl FnMut(R, PairFactor<'_>)) {
        for column in 0..self.count {
            let factor = self.base.factor(column).map(|v| v.widen());
            visit(R::ONE, PairFactor::Dense(&factor));
        }
        for factor in self.negative {
            let factor = factor.map(|v| v.widen());
            visit(-R::ONE, PairFactor::Dense(&factor));
        }
        if let Some(correction) = self.correction {
            for (weight, factor) in correction.iter() {
                visit(R::constant(weight), factor);
            }
        }
    }

    /// Calls `visit(w, blocks)` for every factor with `blocks[s] = L_s^T B R_s` for the orbital
    /// sets `pairs[s] = (L_s, R_s)` (columns): the factor in the basis of the requested pair
    /// blocks only, `(n_L x n_R)` each.
    pub fn blocks(
        &self,
        pairs: &[(&DMatrix<R>, &DMatrix<R>)],
        mut visit: impl FnMut(R, &[DMatrix<R>]),
    ) {
        let mut blocks: Vec<DMatrix<R>> = pairs
            .iter()
            .map(|(l, r)| DMatrix::zeros(l.ncols(), r.ncols()))
            .collect();
        self.for_each(|weight, factor| {
            for (block, (left, right)) in blocks.iter_mut().zip(pairs) {
                *block = factor.block(left, right);
            }
            visit(weight, &blocks);
        });
    }

    /// `J(d)_pq = sum_rs d_rs (pq|rs)` of a symmetric `d` (orthonormal basis).
    pub fn coulomb(&self, d: &DMatrix<R>) -> DMatrix<R> {
        let mut j = DMatrix::zeros(self.m, self.m);
        self.for_each(|weight, factor| {
            let charge = factor.trace_with(d);
            factor.add_scaled(&mut j, weight * charge);
        });
        j
    }

    /// `(r c | b d)` of the canonical orbitals `c` (all `m`, rows `r`) against the model
    /// orbitals `ct` (`m x t`, columns `c`, `b`, `d`): the `m t^3` block, row-major
    /// `[r][c][b][d]`, the only integrals the model block of the two-body density meets.
    pub fn model_block(&self, c: &DMatrix<R>, ct: &DMatrix<R>) -> Vec<R> {
        let (m, t) = (c.ncols(), ct.ncols());
        let mut tensor = vec![R::ZERO; m * t * t * t];
        self.blocks(&[(c, ct), (ct, ct)], |weight, blocks| {
            let (left, right) = (&blocks[0], &blocks[1]);
            for r in 0..m {
                for k in 0..t {
                    let head = weight * left[(r, k)];
                    if head == R::ZERO {
                        continue;
                    }
                    let base = (r * t + k) * t * t;
                    for b in 0..t {
                        for d in 0..t {
                            tensor[base + b * t + d] += head * right[(b, d)];
                        }
                    }
                }
            }
        });
        tensor
    }

    /// The occupied-virtual integrals `(ia|jb)` of the sets `(co, cv)`, row-major
    /// `[(i, a)][(j, b)]`.
    pub fn ov_matrix(&self, co: &DMatrix<R>, cv: &DMatrix<R>) -> DMatrix<R> {
        self.cross_matrix((co, cv), (co, cv))
    }

    /// `(i a | j b)` of two sets of orbital pairs `(L, R)`: `[(i, a)][(j, b)]`.
    pub fn cross_matrix(
        &self,
        first: (&DMatrix<R>, &DMatrix<R>),
        second: (&DMatrix<R>, &DMatrix<R>),
    ) -> DMatrix<R> {
        let (n1, n2) = (
            first.0.ncols() * first.1.ncols(),
            second.0.ncols() * second.1.ncols(),
        );
        let mut out = DMatrix::zeros(n1, n2);
        self.blocks(&[first, second], |weight, blocks| {
            // Row-major vec of an (n_L x n_R) block.
            let a = blocks[0].transpose();
            let b = blocks[1].transpose();
            let (a, b) = (a.as_slice(), b.as_slice());
            for (j, &y) in b.iter().enumerate() {
                let y = weight * y;
                if y == R::ZERO {
                    continue;
                }
                let mut column = out.column_mut(j);
                for (c, &x) in column.iter_mut().zip(a) {
                    *c += x * y;
                }
            }
        });
        out
    }
}

/// `(J, K)` of `x` in the orbital basis `c`: `J_pq = sum_rs x_rs (pq|rs)`, `K_pq = sum_rs x_rs
/// (pr|sq)` for `x` over the orbitals (columns of `c`, orthonormal-basis coefficients).
pub fn coulomb_exchange<R: MolecularReal>(
    eri: &Eri<R>,
    c: &DMatrix<R>,
    x: &DMatrix<R>,
) -> (DMatrix<R>, DMatrix<R>) {
    let ortho = c * x * c.transpose();
    let (j, k) = crate::scf::real_jk(eri, eri.m(), &ortho);
    (c.tr_mul(&j) * c, c.tr_mul(&k) * c)
}

/// `(J - K/2)(x)` in the orbital basis `c`.
pub fn fock_response<R: MolecularReal>(eri: &Eri<R>, c: &DMatrix<R>, x: &DMatrix<R>) -> DMatrix<R> {
    let (j, k) = coulomb_exchange(eri, c, x);
    j - k * R::constant(0.5)
}
