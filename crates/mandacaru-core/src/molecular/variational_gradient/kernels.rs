//! The Coulomb kernels of the variational gradient, contracted through the factors of the pair
//! matrix: `(pq|rs) = sum_P w_P B^P_pq B^P_rs` (the Cholesky vectors of the energy calculation
//! with weight 1, then the signed separable corrections). One `m x m` Cholesky column lives at a
//! time and every quantity the gradient needs is accumulated from it; the corrections' one-center
//! leaves are applied in their factored form (an atom's `m x r` frame and a small core), so
//! nothing larger than the `m x m` matrices of one column and the result itself exists: the dense
//! `m^4` tensor of the canonical frame is never formed.
use crate::molecular::integrals::Eri;
use crate::molecular::pair_leaves::{PairCorrection, PairFactor};
use crate::{Error, Result};
use nalgebra::DMatrix;

/// The signed factors of a Coulomb pair matrix, read one at a time.
pub struct Factors<'a> {
    base: &'a Eri,
    correction: Option<&'a PairCorrection>,
    m: usize,
    count: usize,
}

impl<'a> Factors<'a> {
    /// The factors of `eri`: a Cholesky or translated base, with its separable corrections when
    /// it is augmented. A packed table has no factors and raises.
    pub fn new(eri: &'a Eri) -> Result<Self> {
        let (base, correction) = match eri {
            Eri::Augmented {
                base, correction, ..
            } => (&**base, Some(&**correction)),
            other => (other, None),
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
            m: eri.m(),
            count,
        })
    }

    pub fn m(&self) -> usize {
        self.m
    }

    /// Calls `visit(w, B)` for every factor: a Cholesky column as one transient `m x m` matrix, a
    /// stored leaf as it is held.
    pub fn for_each(&self, mut visit: impl FnMut(f64, PairFactor<'_>)) {
        for column in 0..self.count {
            let factor = self.base.factor(column);
            visit(1., PairFactor::Dense(&factor));
        }
        if let Some(correction) = self.correction {
            for (weight, factor) in correction.iter() {
                visit(weight, factor);
            }
        }
    }

    /// Calls `visit(w, blocks)` for every factor with `blocks[s] = L_s^T B R_s` for the orbital
    /// sets `pairs[s] = (L_s, R_s)` (columns): the factor in the basis of the requested pair
    /// blocks only, `(n_L x n_R)` each.
    pub fn blocks(
        &self,
        pairs: &[(&DMatrix<f64>, &DMatrix<f64>)],
        mut visit: impl FnMut(f64, &[DMatrix<f64>]),
    ) {
        let mut blocks: Vec<DMatrix<f64>> = pairs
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
    pub fn coulomb(&self, d: &DMatrix<f64>) -> DMatrix<f64> {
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
    pub fn model_block(&self, c: &DMatrix<f64>, ct: &DMatrix<f64>) -> Vec<f64> {
        let (m, t) = (c.ncols(), ct.ncols());
        let mut tensor = vec![0.; m * t * t * t];
        self.blocks(&[(c, ct), (ct, ct)], |weight, blocks| {
            let (left, right) = (&blocks[0], &blocks[1]);
            for r in 0..m {
                for k in 0..t {
                    let head = weight * left[(r, k)];
                    if head == 0. {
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
    pub fn ov_matrix(&self, co: &DMatrix<f64>, cv: &DMatrix<f64>) -> DMatrix<f64> {
        self.cross_matrix((co, cv), (co, cv))
    }

    /// `(i a | j b)` of two sets of orbital pairs `(L, R)`: `[(i, a)][(j, b)]`.
    pub fn cross_matrix(
        &self,
        first: (&DMatrix<f64>, &DMatrix<f64>),
        second: (&DMatrix<f64>, &DMatrix<f64>),
    ) -> DMatrix<f64> {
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
                if y == 0. {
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
pub fn coulomb_exchange(
    eri: &Eri,
    c: &DMatrix<f64>,
    x: &DMatrix<f64>,
) -> (DMatrix<f64>, DMatrix<f64>) {
    let ortho = c * x * c.transpose();
    let (j, k) = crate::molecular::scf::real_jk(eri, eri.m(), &ortho);
    (c.tr_mul(&j) * c, c.tr_mul(&k) * c)
}

/// `(J - K/2)(x)` in the orbital basis `c`.
pub fn fock_response(eri: &Eri, c: &DMatrix<f64>, x: &DMatrix<f64>) -> DMatrix<f64> {
    let (j, k) = coulomb_exchange(eri, c, x);
    j - k * 0.5
}
