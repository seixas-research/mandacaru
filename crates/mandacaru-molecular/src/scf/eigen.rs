//! Shared orthonormal-basis Hermitian eigensolver (`direct`, `davidson`, `rmm-diis`, `mixed`)
//! and level-shifting driver with BLAS-accelerated unshifted Rayleigh-quotient band energies.
use crate::real::MolecularReal;
use crate::scf::linalg::{cx_mul, hermitize, CxMat};
use mandacaru_math::{block_eigen, linalg::eigen, Context, Result};
use mandacaru_models::scf_policy::EigensolverKind;
use num_complex::Complex;

/// Orthonormal-basis dense Hermitian operator `(H, I)` for warm-started block Davidson and
/// RMM-DIIS: `apply_s` is a zero-GEMM copy and the diagonal preconditioner uses `1 / (H_ii - e)`
/// clamped away from zero.
pub(crate) struct OrthonormalPair<'a, R: MolecularReal> {
    h: &'a CxMat<R>,
    diag: Vec<R>,
}

impl<'a, R: MolecularReal> OrthonormalPair<'a, R> {
    pub fn new(h: &'a CxMat<R>) -> Self {
        let diag = (0..h.nrows()).map(|i| h[(i, i)].re).collect();
        Self { h, diag }
    }
}

impl<R: MolecularReal> block_eigen::HermitianPair<R> for OrthonormalPair<'_, R> {
    fn dimension(&self) -> usize {
        self.h.nrows()
    }

    fn apply_h(&mut self, vectors: &CxMat<R>, out: &mut CxMat<R>) -> Result<()> {
        *out = cx_mul(self.h, vectors);
        Ok(())
    }

    fn apply_s(&mut self, vectors: &CxMat<R>, out: &mut CxMat<R>) -> Result<()> {
        *out = vectors.clone();
        Ok(())
    }

    fn precondition(&self, residual: &[Complex<R>], value: R, out: &mut [Complex<R>]) {
        let floor = R::constant(1e-2);
        for i in 0..residual.len() {
            let d = self.diag[i] - value;
            let safe = if d.mag() < floor {
                if d >= R::ZERO {
                    floor
                } else {
                    -floor
                }
            } else {
                d
            };
            let inv = R::ONE / safe;
            out[i] = Complex::new(residual[i].re * inv, residual[i].im * inv);
        }
    }
}

/// Solves the orthonormal-basis Hermitian eigenproblem `F_orth V = V diag(E)` using the selected
/// [`EigensolverKind`] (`direct`, `davidson`, `rmm-diis`, `mixed`) and optional virtual-space
/// level shift `sigma * (I - D_orth)` (restoring exact unshifted Rayleigh-quotient band energies
/// via BLAS `cx_mul` so smeared occupations and entropy remain unbiased).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn solve_orthonormal_block<R: MolecularReal>(
    ctx: &Context,
    f_orth: &CxMat<R>,
    solver: EigensolverKind,
    level_shift: Option<f64>,
    d_prev: Option<&CxMat<R>>,
    prev_sub: Option<&CxMat<R>>,
    iter_nbands: usize,
    n_occ_max: usize,
    iter_tol: f64,
    iteration: usize,
    prev_res_norm: Option<f64>,
) -> Result<(Vec<R>, CxMat<R>, Option<CxMat<R>>)> {
    let m = f_orth.nrows();
    if let (Some(shift), Some(d_p)) = (level_shift, d_prev) {
        let id = CxMat::<R>::identity(m, m);
        let shifted =
            hermitize(&(f_orth + (&id - d_p) * Complex::new(R::constant(shift), R::ZERO)));
        let (_, vecs) = eigen(shifted)?;
        let f0v = cx_mul(f_orth, &vecs);
        let vals: Vec<R> = (0..m)
            .map(|i| {
                let mut e_i = R::ZERO;
                for j in 0..m {
                    let v = vecs[(j, i)];
                    let fv = f0v[(j, i)];
                    e_i += v.re * fv.re + v.im * fv.im;
                }
                e_i
            })
            .collect();
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| {
            vals[a]
                .report()
                .partial_cmp(&vals[b].report())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let sorted_vecs = CxMat::<R>::from_fn(m, m, |r, c| vecs[(r, order[c])]);
        let sorted_vals = order.into_iter().map(|idx| vals[idx]).collect();
        return Ok((sorted_vals, sorted_vecs, None));
    }

    if solver.is_iterative() && iter_nbands < m {
        if let Some(start_v) = prev_sub {
            let mut pair = OrthonormalPair::new(f_orth);
            let buf = iter_nbands.saturating_sub(n_occ_max) / 2;
            let be_opts = block_eigen::Options {
                tolerance: R::constant(iter_tol),
                max_iterations: 60,
                basis_blocks: 6,
                buffer_bands: buf,
                buffer_tolerance: R::constant((iter_tol * 100.0).min(1e-2)),
            };
            let use_rmm_now = solver == EigensolverKind::RmmDiis
                || (solver == EigensolverKind::Mixed
                    && iteration > 2
                    && prev_res_norm.is_some_and(|r| r < 1e-2));
            let sol = if use_rmm_now {
                let rmm_sol = block_eigen::rmm_diis(ctx, &mut pair, start_v, &be_opts)?;
                let bad_rmm = matches!(
                    rmm_sol.stop,
                    block_eigen::Stop::Stagnated | block_eigen::Stop::Iterations
                ) && rmm_sol
                    .residuals
                    .iter()
                    .take(n_occ_max.min(iter_nbands))
                    .any(|r| r.report() > iter_tol * 10.0);
                if bad_rmm {
                    block_eigen::lowest(ctx, &mut pair, &rmm_sol.vectors, &be_opts)?
                } else {
                    rmm_sol
                }
            } else {
                block_eigen::lowest(ctx, &mut pair, start_v, &be_opts)?
            };
            let mut full_vals = vec![R::constant(1e6); m];
            for (i, &ev) in sol.values.iter().enumerate() {
                full_vals[i] = ev;
            }
            let mut full_vecs = CxMat::<R>::zeros(m, m);
            for j in 0..iter_nbands {
                for i in 0..m {
                    full_vecs[(i, j)] = sol.vectors[(i, j)];
                }
            }
            return Ok((full_vals, full_vecs, Some(sol.vectors)));
        }
        let (vals, vecs) = eigen(f_orth.clone())?;
        let sub = CxMat::<R>::from_fn(m, iter_nbands, |i, j| vecs[(i, j)]);
        return Ok((vals, vecs, Some(sub)));
    }

    let (vals, vecs) = eigen(f_orth.clone())?;
    Ok((vals, vecs, None))
}
