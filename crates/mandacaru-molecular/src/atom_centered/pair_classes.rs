//! The two-electron pair matrix on the wedge of the point group (the exact exchange of a
//! symmetric molecule).
//!
//! The pair matrix `M[rs, pq] = int rho_rs V[rho_pq]` of the orthonormal orbitals `chi = c^T phi`
//! is invariant under the group: with `chi(g x) = V_g chi(x)` (`V_g = c^T D(g) c^{-T}`, orthogonal)
//! the pair densities, and the potentials of the equivariant Hartree map, turn with the pair
//! representation `P_g[(rs), (r's')] = V_g[r][r'] V_g[s][s']` (the two orderings of a packed pair
//! added). Summed over the whole grid, `M = sum_g P_g M_w P_g^T` where `M_w` is the same sum over
//! the wedge alone, with the weights divided by each point's stabilizer. The potentials are then
//! needed at the points of the wedge only, and the contraction runs over them: both stages of the
//! build shrink by the order of the group. The classes of the pairs are the orbits of the pair
//! index under `P_g`; no orbital has to carry an irrep label.
use super::engine::Engine;
use super::hartree;
use super::screened::Screened;
use mandacaru_math::{gemm::real_product, Buffer, Context, Result};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use std::sync::atomic::Ordering;

/// The orthogonality defect of `V_g` (largest entry of `V V^T - 1`) above which the operation is
/// not a symmetry of the orbitals and the build runs on the whole grid.
const ORTHOGONALITY: f64 = 1e-8;

impl<R: GridReal> Engine<R> {
    /// The packed pair matrix of [`Engine::pair_matrix_with`] built on the wedge, or `None` when
    /// the group is off, trivial, or an operation is not an orthogonal map of the orbitals `c`.
    pub(super) fn pair_matrix_wedge(
        &self,
        ctx: &Context,
        c: &DMatrix<R>,
        screened: Option<&Screened<R>>,
    ) -> Result<Option<Buffer<R>>> {
        if !self.group_on.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let Some(Some(wedge)) = self.group.get() else {
            return Ok(None);
        };
        if wedge.ops.len() < 2 || c.nrows() != self.m() || c.nrows() != c.ncols() {
            return Ok(None);
        }
        let m = c.ncols();
        let Some(inverse_t) = c.transpose().try_inverse() else {
            return Ok(None);
        };
        let ct = c.transpose();
        let tolerance = {
            let base = R::constant(ORTHOGONALITY);
            let floor = R::constant(1e3) * R::EPS;
            if base > floor {
                base
            } else {
                floor
            }
        };
        let mut maps = Vec::with_capacity(wedge.ops.len());
        for op in &wedge.ops {
            let v = &ct * op * &inverse_t;
            let defect = (&v * v.transpose() - DMatrix::<R>::identity(m, m)).amax();
            if defect > tolerance {
                return Ok(None);
            }
            maps.push(v);
        }
        let n = self.grid.len();
        let nw = wedge.rep.len();
        let orbitals = real_product(&ct, self.phi());
        let orbitals_w = real_product(&ct, &wedge.dense_basis(self).0);
        let pairs: Vec<(usize, usize)> =
            (0..m).flat_map(|p| (0..=p).map(move |q| (p, q))).collect();
        let npair = pairs.len();
        let block = 16usize.min(npair);
        let _work = ctx.reserve(
            (4 * block * n + 3 * npair * npair + 2 * block * nw) * std::mem::size_of::<R>(),
        )?;
        let density_full = |first: usize, count: usize| -> Vec<R> {
            let mut rho = vec![R::ZERO; count * n];
            for (k, &(p, q)) in pairs[first..first + count].iter().enumerate() {
                for g in 0..n {
                    rho[k * n + g] = orbitals[(p, g)] * orbitals[(q, g)];
                }
            }
            rho
        };
        let density_wedge = |first: usize, count: usize| -> DMatrix<R> {
            DMatrix::from_fn(nw, count, |x, k| {
                let (p, q) = pairs[first + k];
                orbitals_w[(p, x)] * orbitals_w[(q, x)]
            })
        };
        let mut partial = DMatrix::<R>::zeros(npair, npair);
        for first in (0..npair).step_by(block) {
            let count = block.min(npair - first);
            let rho = density_full(first, count);
            let potential = hartree::potentials_subset_with(
                &self.grid, self.lmax, &rho, count, &wedge.rep, screened,
            )?;
            let weighted =
                DMatrix::<R>::from_fn(nw, count, |x, k| potential[k * nw + x] * wedge.share[x]);
            for second in (0..npair).step_by(block) {
                let other = block.min(npair - second);
                let rho2 = density_wedge(second, other);
                let part = real_product(&rho2.transpose(), &weighted);
                for i in 0..other {
                    for j in 0..count {
                        partial[(second + i, first + j)] = part[(i, j)];
                    }
                }
            }
        }
        // The pair index of `(p, q)`, either order.
        let mut slot = vec![0usize; m * m];
        for (index, &(p, q)) in pairs.iter().enumerate() {
            slot[p * m + q] = index;
            slot[q * m + p] = index;
        }
        let mut full = partial.clone();
        for v in maps.iter().skip(1) {
            let mut rep = DMatrix::<R>::zeros(npair, npair);
            for (row, &(r, s)) in pairs.iter().enumerate() {
                for pp in 0..m {
                    let a = v[(r, pp)];
                    for qq in 0..m {
                        rep[(row, slot[pp * m + qq])] += a * v[(s, qq)];
                    }
                }
            }
            full += real_product(&real_product(&rep, &partial), &rep.transpose());
        }
        let half = R::constant(0.5);
        let mut values = ctx.allocate::<R>(npair * (npair + 1) / 2)?;
        for a in 0..npair {
            for b in 0..=a {
                values.as_mut_slice()[a * (a + 1) / 2 + b] = half * (full[(a, b)] + full[(b, a)]);
            }
        }
        Ok(Some(values))
    }
}
