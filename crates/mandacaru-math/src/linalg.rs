//! Hermitian eigensolvers with deterministic ordering and phase conventions, generic over the
//! real scalar ([`Real`]): the float32 instance runs every product, reflector, rotation and sum
//! in float32. The checks that gate an eigendecomposition use per-type constants ([`Real`]); at
//! float32 a decomposition that does not reach them is returned as it is, never refused.
use super::invalid;
use crate::gemm::complex_product;
use crate::storage::Precision;
use crate::{hermitian, Real, Result};
use nalgebra::{DMatrix, DVector, RealField, SymmetricEigen};
use num_complex::Complex;
/// The largest matrix a failed check is redone for by Jacobi rotations.
const JACOBI_LIMIT: usize = 256;

fn modulus<T: Real>(z: Complex<T>) -> T {
    z.re.hyp(z.im)
}

/// Whether a failed check is an error: at float64 it is, as it always was; at float32 the
/// decomposition is returned as the iteration left it (the tolerance is the per-type constants).
fn strict<T: Real>() -> bool {
    T::PRECISION == Precision::Float64
}

/// Every eigenpair of the Hermitian `matrix` (its lower triangle), eigenvalues ascending, the
/// phase of each eigenvector fixed by [`standardize_phases`]. Called inside a context's
/// calculation it uses the calling thread's workers, and its bits are the same on any number of
/// them (`hermitian::decompose`).
pub fn eigen<T: Real>(matrix: DMatrix<Complex<T>>) -> Result<(Vec<T>, DMatrix<Complex<T>>)> {
    if matrix
        .iter()
        .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
    {
        return Err(invalid("nonfinite Hermitian matrix"));
    }
    let (eigenvalues, eigenvectors) = verified_hermitian(matrix)?;
    let n = eigenvalues.len();
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&a, &b| eigenvalues[a].total_order(eigenvalues[b]));
    let energies = order.iter().map(|&j| eigenvalues[j]).collect();
    let c = DMatrix::from_fn(n, n, |i, j| eigenvectors[(i, order[j])]);
    Ok((energies, standardize_phases(c)))
}
pub fn standardize_phases<T: Real>(mut c: DMatrix<Complex<T>>) -> DMatrix<Complex<T>> {
    let n = c.nrows();
    let k = c.ncols();
    for j in 0..k {
        let pivot = (0..n)
            .max_by(|&a, &b| modulus(c[(a, j)]).total_order(modulus(c[(b, j)])))
            .unwrap_or(0);
        let norm = modulus(c[(pivot, j)]);
        if norm > T::constant(1e-15) {
            let phase = c[(pivot, j)].conj() / norm;
            for i in 0..n {
                c[(i, j)] *= phase;
            }
        }
    }
    c
}
/// The columns of `basis` orthonormalized by two passes of modified Gram-Schmidt ("twice is
/// enough"), in order: a column keeps its direction and loses what the earlier ones span. A column
/// that has no length left after the first pass is kept as it was.
fn orthonormalized<T: Real>(basis: &DMatrix<Complex<T>>) -> DMatrix<Complex<T>> {
    let (n, k) = basis.shape();
    let mut out = basis.clone();
    for j in 0..k {
        let before = out.column(j).norm();
        for _ in 0..2 {
            for i in 0..j {
                let proj = (0..n)
                    .map(|r| out[(r, i)].conj() * out[(r, j)])
                    .sum::<Complex<T>>();
                for r in 0..n {
                    let removed = out[(r, i)] * proj;
                    out[(r, j)] -= removed;
                }
            }
        }
        let norm = out.column(j).norm();
        if norm > T::constant(1e-6) * before && norm > T::constant(1e-8) {
            let scale = Complex::new(T::ONE / norm, T::ZERO);
            for r in 0..n {
                out[(r, j)] *= scale;
            }
        }
    }
    out
}

/// Block Davidson iterative eigensolver for Hermitian matrices.
/// Computes eigenvalues and orthonormal eigenvectors starting from trial vectors `initial`.
pub fn davidson<T: Real>(
    matrix: &DMatrix<Complex<T>>,
    initial: Option<&DMatrix<Complex<T>>>,
    tol: T,
    max_subspace_iter: usize,
) -> Result<(Vec<T>, DMatrix<Complex<T>>)> {
    let n = matrix.nrows();
    let half = Complex::new(T::constant(0.5), T::ZERO);
    let Some(init) = initial.filter(|_| n > 2) else {
        return eigen(matrix.clone());
    };
    if init.nrows() != n || init.ncols() != n {
        return eigen(matrix.clone());
    }

    let diag: Vec<T> = (0..n).map(|i| matrix[(i, i)].re).collect();
    // The subspace problems below take their basis orthonormal. Float64 keeps the basis it is
    // given; a basis at float32 loses its orthonormality by a few epsilons in every call (the
    // eigenvectors it returns warm-start the next call, which would carry the loss along until
    // the iteration diverges), so it is orthonormalized again, twice, before it is used.
    let v = if strict::<T>() {
        init.clone()
    } else {
        orthonormalized(init)
    };
    let w = matrix * &v;
    let mut h_sub = v.adjoint() * &w;
    h_sub = (&h_sub + h_sub.adjoint()) * half;
    let (mut energies, c_sub) = eigen(h_sub)?;
    let mut u = &v * &c_sub;
    let mut wu = &w * &c_sub;

    for _iter in 0..max_subspace_iter {
        let mut max_res = T::ZERO;
        let mut unconverged = Vec::new();
        for i in 0..n {
            let mut r_norm_sq = T::ZERO;
            for j in 0..n {
                let r_ji = wu[(j, i)] - Complex::new(energies[i], T::ZERO) * u[(j, i)];
                r_norm_sq += r_ji.norm_sqr();
            }
            let res = r_norm_sq.root();
            if res > max_res {
                max_res = res;
            }
            if res > tol {
                unconverged.push((i, res));
            }
        }

        if max_res <= tol || unconverged.is_empty() {
            break;
        }

        unconverged.sort_by(|a, b| b.1.total_order(a.1));

        let floor = T::constant(1e-4);
        let mut corrections: Vec<DVector<Complex<T>>> = Vec::new();
        for &(band, _) in unconverged.iter().take(4) {
            let theta = energies[band];
            let mut q = DVector::<Complex<T>>::zeros(n);
            for j in 0..n {
                let r_j = wu[(j, band)] - Complex::new(theta, T::ZERO) * u[(j, band)];
                let denom = theta - diag[j];
                let safe_denom = if denom.mag() < floor {
                    if denom >= T::ZERO {
                        floor
                    } else {
                        -floor
                    }
                } else {
                    denom
                };
                q[j] = r_j / safe_denom;
            }
            // One pass at float64 (the bits that were always); a second one below it, where the
            // first leaves a few epsilons of the span it removed.
            let passes = if strict::<T>() { 1 } else { 2 };
            for _ in 0..passes {
                for col in 0..n {
                    let u_col = u.column(col);
                    let proj = (0..n).map(|k| u_col[k].conj() * q[k]).sum::<Complex<T>>();
                    q -= u_col * proj;
                }
                for prev in &corrections {
                    let proj = (0..n).map(|k| prev[k].conj() * q[k]).sum::<Complex<T>>();
                    q -= prev * proj;
                }
            }
            let norm = q.norm();
            if norm > T::constant(1e-8) {
                corrections.push(q / Complex::new(norm, T::ZERO));
            }
        }

        if corrections.is_empty() {
            break;
        }

        let num_corr = corrections.len();
        let mut v_exp = DMatrix::<Complex<T>>::zeros(n, n + num_corr);
        v_exp.view_mut((0, 0), (n, n)).copy_from(&u);
        for (idx, corr) in corrections.iter().enumerate() {
            v_exp.column_mut(n + idx).copy_from(corr);
        }

        let w_exp = matrix * &v_exp;
        let mut h_exp = v_exp.adjoint() * &w_exp;
        h_exp = (&h_exp + h_exp.adjoint()) * half;
        let (e_exp, c_exp) = eigen(h_exp)?;

        let c_top = c_exp.view((0, 0), (n + num_corr, n));
        u = &v_exp * c_top;
        wu = &w_exp * c_top;
        energies = e_exp[..n].to_vec();
    }

    Ok((energies, standardize_phases(u)))
}

/// RMM-DIIS (Residual Minimization Method with DIIS) eigensolver for Hermitian matrices.
pub fn rmm_diis<T: Real>(
    matrix: &DMatrix<Complex<T>>,
    initial: &DMatrix<Complex<T>>,
    tol: T,
    max_micro_iter: usize,
) -> Result<(Vec<T>, DMatrix<Complex<T>>)> {
    let n = matrix.nrows();
    if n <= 2 {
        return eigen(matrix.clone());
    }
    let half = Complex::new(T::constant(0.5), T::ZERO);
    let normalized_floor = T::constant(1e-14);
    let floor = T::constant(1e-4);
    let diag: Vec<T> = (0..n).map(|i| matrix[(i, i)].re).collect();
    let mut psi = initial.clone();

    for band in 0..n {
        let mut p_curr: DVector<Complex<T>> = psi.column(band).into_owned();
        let p_norm = p_curr.norm();
        if p_norm > normalized_floor {
            p_curr /= Complex::new(p_norm, T::ZERO);
        }

        let mut vectors: Vec<DVector<Complex<T>>> = Vec::with_capacity(max_micro_iter + 1);
        let mut residuals: Vec<DVector<Complex<T>>> = Vec::with_capacity(max_micro_iter + 1);

        for _micro in 0..max_micro_iter {
            let ap = matrix * &p_curr;
            let eps = (0..n)
                .map(|k| p_curr[k].conj() * ap[k])
                .sum::<Complex<T>>()
                .re;
            let r = &ap - &p_curr * Complex::new(eps, T::ZERO);
            let r_norm = r.norm();

            vectors.push(p_curr.clone());
            residuals.push(r.clone());

            if r_norm <= tol {
                break;
            }

            let mut step = DVector::<Complex<T>>::zeros(n);
            for j in 0..n {
                let denom = eps - diag[j];
                let safe_denom = if denom.mag() < floor {
                    if denom >= T::ZERO {
                        floor
                    } else {
                        -floor
                    }
                } else {
                    denom
                };
                step[j] = r[j] / safe_denom;
            }

            if vectors.len() == 1 {
                p_curr = &p_curr + step * half;
                let norm = p_curr.norm();
                if norm > normalized_floor {
                    p_curr /= Complex::new(norm, T::ZERO);
                }
            } else {
                let m_diis = vectors.len();
                let mut b = DMatrix::<T>::zeros(m_diis + 1, m_diis + 1);
                for i in 0..m_diis {
                    for j in 0..m_diis {
                        b[(i, j)] = (0..n)
                            .map(|k| residuals[i][k].conj() * residuals[j][k])
                            .sum::<Complex<T>>()
                            .re;
                    }
                    b[(i, m_diis)] = -T::ONE;
                    b[(m_diis, i)] = -T::ONE;
                }
                let mut rhs = DVector::<T>::zeros(m_diis + 1);
                rhs[m_diis] = -T::ONE;

                if let Some(alpha) = b.lu().solve(&rhs) {
                    if alpha
                        .iter()
                        .all(|v| v.is_finite_value() && v.mag() < T::constant(100.))
                    {
                        let mut p_new = DVector::<Complex<T>>::zeros(n);
                        for i in 0..m_diis {
                            p_new += &vectors[i] * Complex::new(alpha[i], T::ZERO);
                        }
                        let norm = p_new.norm();
                        if norm > normalized_floor {
                            p_curr = p_new / Complex::new(norm, T::ZERO);
                            continue;
                        }
                    }
                }
                p_curr = &p_curr + step * half;
                let norm = p_curr.norm();
                if norm > normalized_floor {
                    p_curr /= Complex::new(norm, T::ZERO);
                }
            }
        }
        psi.column_mut(band).copy_from(&p_curr);
    }

    let s = psi.adjoint() * &psi;
    let s_sym = (&s + s.adjoint()) * half;
    let (s_evals, s_evecs) = eigen(s_sym)?;
    let mut inv_sqrt_s = DMatrix::<Complex<T>>::zeros(n, n);
    for i in 0..n {
        let val = if s_evals[i] > T::constant(1e-10) {
            T::ONE / s_evals[i].root()
        } else {
            T::ONE
        };
        inv_sqrt_s[(i, i)] = Complex::new(val, T::ZERO);
    }
    let lowdin = &s_evecs * inv_sqrt_s * s_evecs.adjoint();
    let psi_ortho = &psi * lowdin;

    let w_ortho = matrix * &psi_ortho;
    let mut h_sub = psi_ortho.adjoint() * &w_ortho;
    h_sub = (&h_sub + h_sub.adjoint()) * half;
    let (energies, c_sub) = eigen(h_sub)?;
    let final_u = standardize_phases(&psi_ortho * c_sub);

    Ok((energies, final_u))
}
/// Largest residual of an eigendecomposition relative to the matrix scale.
fn decomposition_error<T: Real>(
    matrix: &DMatrix<T>,
    values: &DVector<T>,
    vectors: &DMatrix<T>,
) -> T {
    let residual = matrix * vectors - vectors * DMatrix::from_diagonal(values);
    let orthogonality =
        vectors.transpose() * vectors - DMatrix::identity(values.len(), values.len());
    // The residual scales with the matrix; orthogonality is dimensionless.
    RealField::max(
        residual.norm() / RealField::max(matrix.norm(), T::TINY),
        orthogonality.norm(),
    )
}
/// Largest relative error a decomposition may have and still be accepted. It
/// grows slowly with the dimension (rounding does); an inaccurate QR result is
/// orders of magnitude above it. At float32 the same multiple of the machine epsilon.
fn acceptance<T: Real>(n: usize) -> T {
    T::ACCEPT_PER_ROW * T::constant(n.max(10) as f64)
}
fn hermitian_error<T: Real>(
    matrix: &DMatrix<Complex<T>>,
    values: &DVector<T>,
    vectors: &DMatrix<Complex<T>>,
) -> Result<T> {
    let n = values.len();
    // `A V - V diag(values)`: the column of each eigenvalue is scaled, not multiplied by a dense
    // diagonal matrix, and the products are the threaded ones.
    let mut residual = complex_product(matrix.as_view(), false, vectors.as_view())?;
    for (j, value) in values.iter().enumerate() {
        for i in 0..n {
            residual[(i, j)] -= vectors[(i, j)] * *value;
        }
    }
    let mut orthogonality = complex_product(vectors.as_view(), true, vectors.as_view())?;
    for i in 0..n {
        orthogonality[(i, i)] -= Complex::new(T::ONE, T::ZERO);
    }
    // The residual scales with the matrix; orthogonality is dimensionless.
    Ok(RealField::max(
        residual.norm() / RealField::max(matrix.norm(), T::TINY),
        orthogonality.norm(),
    ))
}
/// Cyclic Jacobi rotations for a Hermitian matrix. The 2x2 unitary carries the
/// phase of `a_pq`, so a real symmetric input takes the real rotations. The flag is whether the
/// off-diagonal part fell below the stopping tolerance within the sweeps.
fn hermitian_jacobi<T: Real>(
    mut a: DMatrix<Complex<T>>,
) -> (DVector<T>, DMatrix<Complex<T>>, bool) {
    let n = a.nrows();
    let mut v = DMatrix::<Complex<T>>::identity(n, n);
    let scale = RealField::max(a.norm(), T::TINY);
    let two = T::constant(2.);
    for _ in 0..100 {
        let off = (0..n)
            .flat_map(|p| (p + 1..n).map(move |q| (p, q)))
            .map(|(p, q)| a[(p, q)].norm_sqr())
            .fold(-T::ZERO, |sum, x| sum + x)
            .root();
        if off <= T::JACOBI_STOP * scale {
            return (
                DVector::from_iterator(n, (0..n).map(|i| a[(i, i)].re)),
                v,
                true,
            );
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[(p, q)];
                let r = modulus(apq);
                if r <= T::JACOBI_SKIP * scale {
                    continue;
                }
                let phase = apq / r;
                let theta = (a[(q, q)].re - a[(p, p)].re) / (two * r);
                let t = theta.sgn() / (theta.mag() + (theta * theta + T::ONE).root());
                let c = T::ONE / (t * t + T::ONE).root();
                let s = t * c;
                let (sp, sm) = (phase * s, phase.conj() * s);
                for k in 0..n {
                    let (akp, akq) = (a[(k, p)], a[(k, q)]);
                    a[(k, p)] = akp * c - akq * sm;
                    a[(k, q)] = akp * sp + akq * c;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[(p, k)], a[(q, k)]);
                    a[(p, k)] = apk * c - aqk * sp;
                    a[(q, k)] = apk * sm + aqk * c;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[(k, p)], v[(k, q)]);
                    v[(k, p)] = vkp * c - vkq * sm;
                    v[(k, q)] = vkp * sp + vkq * c;
                }
            }
        }
    }
    (
        DVector::from_iterator(n, (0..n).map(|i| a[(i, i)].re)),
        v,
        false,
    )
}
/// The Hermitian decomposition ([`hermitian::decompose`]: a blocked reduction to a tridiagonal
/// matrix, the QL iteration, the back-transformation, on the threads of the calling context),
/// accepted only after its residual and orthogonality are checked, and redone by Jacobi
/// rotations when it fails the check or does not converge. It diagonalizes every Fock matrix of
/// an SCF, whose orbital gradient `[F, D]` is no more accurate than the eigenvectors, so the
/// result is accepted at a tenth of [`acceptance`] (the Jacobi fallback keeps the full bound).
/// Measured 2026-11-23: an accurate result sits near `2.5e-16 n` relative error, so a tenth is
/// still 40 times rounding, while a 12 x 12 Fock matrix came back from the old QR iteration at
/// 1.075e-12 (accepted under the full 1.2e-12; the SCF's `[F, D]` stayed at 1.3e-12, above its
/// tolerance of 1e-12) and from Jacobi at 5.6e-15. Jacobi rotations cost `O(n^3)` per sweep with
/// no threads, so at float64 a matrix of more than [`JACOBI_LIMIT`] rows that fails the check is
/// refused instead of being redone; at float32 the decomposition that failed the check is
/// returned (and a matrix the QR iteration could not decompose is redone by Jacobi whatever its
/// size).
fn verified_hermitian<T: Real>(
    matrix: DMatrix<Complex<T>>,
) -> Result<(DVector<T>, DMatrix<Complex<T>>)> {
    let n = matrix.nrows();
    let accept = acceptance::<T>(n);
    let tenth = T::constant(0.1);
    let mut unchecked = None;
    if let Some((values, vectors)) = hermitian::decompose(&matrix)? {
        if hermitian_error(&matrix, &values, &vectors)? <= tenth * accept {
            return Ok((values, vectors));
        }
        unchecked = Some((values, vectors));
    }
    if n > JACOBI_LIMIT {
        if strict::<T>() {
            // Too large for Jacobi rotations: the decomposition within the accepted error,
            // from the iteration deflated against the norm when the first one did not converge.
            let candidate = match unchecked {
                Some(found) => Some(found),
                None => hermitian::decompose_by_norm(&matrix)?,
            };
            if let Some((values, vectors)) = candidate {
                if hermitian_error(&matrix, &values, &vectors)? <= accept {
                    return Ok((values, vectors));
                }
            }
            return Err(crate::Error::Kernel(format!(
                "the Hermitian eigensolver of a {n} x {n} matrix did not converge or did not \
                 reach the requested accuracy"
            )));
        }
        if let Some(decomposition) = unchecked {
            return Ok(decomposition);
        }
    }
    let (values, vectors, converged) = hermitian_jacobi(matrix.clone());
    if strict::<T>() {
        if !converged {
            return Err(crate::Error::Kernel(
                "Hermitian eigensolver failed to converge".into(),
            ));
        }
        if hermitian_error(&matrix, &values, &vectors)? > accept {
            return Err(crate::Error::Kernel(
                "Hermitian eigensolver did not reach the requested accuracy".into(),
            ));
        }
    }
    Ok((values, vectors))
}
/// Cyclic Jacobi rotations: slower than the tridiagonal QR iteration but
/// unconditionally accurate for clustered and degenerate spectra. The flag is whether the
/// off-diagonal part fell below the stopping tolerance within the sweeps.
fn jacobi<T: Real>(mut a: DMatrix<T>) -> (DVector<T>, DMatrix<T>, bool) {
    let n = a.nrows();
    let mut v = DMatrix::<T>::identity(n, n);
    let scale = RealField::max(a.norm(), T::TINY);
    let two = T::constant(2.);
    for _ in 0..100 {
        let off = (0..n)
            .flat_map(|p| (p + 1..n).map(move |q| (p, q)))
            .map(|(p, q)| a[(p, q)] * a[(p, q)])
            .fold(-T::ZERO, |sum, x| sum + x)
            .root();
        if off <= T::JACOBI_STOP * scale {
            return (a.diagonal(), v, true);
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[(p, q)].mag() <= T::JACOBI_SKIP * scale {
                    continue;
                }
                let theta = (a[(q, q)] - a[(p, p)]) / (two * a[(p, q)]);
                let t = theta.sgn() / (theta.mag() + (theta * theta + T::ONE).root());
                let c = T::ONE / (t * t + T::ONE).root();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[(k, p)], a[(k, q)]);
                    a[(k, p)] = c * akp - s * akq;
                    a[(k, q)] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[(p, k)], a[(q, k)]);
                    a[(p, k)] = c * apk - s * aqk;
                    a[(q, k)] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let (vkp, vkq) = (v[(k, p)], v[(k, q)]);
                    v[(k, p)] = c * vkp - s * vkq;
                    v[(k, q)] = s * vkp + c * vkq;
                }
            }
        }
    }
    (a.diagonal(), v, false)
}
/// The tridiagonal QR iteration can stop at an inaccurate decomposition of a
/// matrix with a degenerate or clustered spectrum (a symmetric molecular PAW
/// compensation block did, and its energy was wrong by two hartree), so its
/// result is accepted only after the residual and orthogonality are checked.
///
/// The QR result is accepted at a tenth of [`acceptance`] and the Jacobi fallback keeps the
/// full bound, exactly as in [`verified_hermitian`], so the real and the complex path resolve a
/// matrix alike. Callers feed this path to tolerance-gated loops (Davidson subspaces, response
/// canonicalization, Fock blocks of the local-correlation domains), whose stationarity is no
/// better than the eigenvectors. Measured 2026-11-23: accurate QR results sit near
/// `2.5e-16 n` relative error, so a tenth is still 40 times rounding. Of the 1363 real calls of
/// the H3 excited-state gradient fixture, 66 fell back at the full bound and 46 more (3.4 %) lay
/// in the 0.1 to 1 band that now falls back. The Jacobi result of the 13 real `n = 12` matrices of
/// `tests/linalg.rs` that the QR iteration left in that band lies at or below 8.0e-3 of the bound,
/// so moving the band costs a fallback and no accuracy.
fn verified_symmetric<T: Real>(matrix: DMatrix<T>) -> Result<(DVector<T>, DMatrix<T>)> {
    let accept = acceptance::<T>(matrix.nrows());
    let tenth = T::constant(0.1);
    let mut unchecked = None;
    if let Some(spectrum) = SymmetricEigen::try_new(matrix.clone(), T::QR_TOLERANCE, 10000) {
        if decomposition_error(&matrix, &spectrum.eigenvalues, &spectrum.eigenvectors)
            <= tenth * accept
        {
            return Ok((spectrum.eigenvalues, spectrum.eigenvectors));
        }
        unchecked = Some((spectrum.eigenvalues, spectrum.eigenvectors));
    }
    let (values, vectors, converged) = jacobi(matrix.clone());
    if strict::<T>() {
        if !converged {
            return Err(crate::Error::Kernel(
                "symmetric eigensolver failed to converge".into(),
            ));
        }
        if decomposition_error(&matrix, &values, &vectors) > accept {
            return Err(crate::Error::Kernel(
                "symmetric eigensolver did not reach the requested accuracy".into(),
            ));
        }
    } else if !converged {
        // A float32 matrix whose Jacobi sweeps stopped short keeps the better of the two results.
        if let Some(decomposition) = unchecked {
            return Ok(decomposition);
        }
    }
    Ok((values, vectors))
}
/// The eigen decomposition of a real symmetric matrix in the QR iteration's own order and
/// signs (unsorted, as `SymmetricEigen::new` returns it), accepted only after its residual and
/// orthogonality are checked; a decomposition that fails the check is redone by Jacobi
/// rotations. A matrix the QR iteration decomposes accurately gets its result unchanged.
pub fn checked_symmetric<T: Real>(matrix: DMatrix<T>) -> Result<(DVector<T>, DMatrix<T>)> {
    if matrix.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid("nonfinite symmetric matrix"));
    }
    let accept = acceptance::<T>(matrix.nrows());
    let spectrum = SymmetricEigen::new(matrix.clone());
    if decomposition_error(&matrix, &spectrum.eigenvalues, &spectrum.eigenvectors) <= accept {
        return Ok((spectrum.eigenvalues, spectrum.eigenvectors));
    }
    jacobi_checked(matrix)
}
/// The Jacobi decomposition of the symmetric `matrix`: at float64 an error when it does not
/// converge to the accepted accuracy.
fn jacobi_checked<T: Real>(matrix: DMatrix<T>) -> Result<(DVector<T>, DMatrix<T>)> {
    let accept = acceptance::<T>(matrix.nrows());
    let (values, vectors, converged) = jacobi(matrix.clone());
    if strict::<T>() {
        if !converged {
            return Err(crate::Error::Kernel(
                "symmetric eigensolver failed to converge".into(),
            ));
        }
        if decomposition_error(&matrix, &values, &vectors) > accept {
            return Err(crate::Error::Kernel(
                "symmetric eigensolver did not reach the requested accuracy".into(),
            ));
        }
    }
    Ok((values, vectors))
}
/// The eigen decomposition of the symmetric matrix held in the **lower triangle** of `matrix`,
/// which is the only part `SymmetricEigen::new` reads (a matrix that is symmetric to rounding, or
/// stored that way, is that matrix): the QR iteration's result unchanged, to the last bit, when
/// its residual and orthogonality against that matrix pass, the Jacobi decomposition of it when
/// they do not.
pub fn checked_lower_symmetric<T: Real>(matrix: DMatrix<T>) -> Result<(DVector<T>, DMatrix<T>)> {
    if matrix.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid("nonfinite symmetric matrix"));
    }
    let spectrum = SymmetricEigen::new(matrix.clone());
    verify_symmetric(matrix, spectrum.eigenvalues, spectrum.eigenvectors)
}
/// The check of [`checked_lower_symmetric`] on a decomposition the caller formed (its own
/// stopping rule, or a fixed-size matrix).
pub fn verify_symmetric<T: Real>(
    mut matrix: DMatrix<T>,
    values: DVector<T>,
    vectors: DMatrix<T>,
) -> Result<(DVector<T>, DMatrix<T>)> {
    matrix.fill_upper_triangle_with_lower_triangle();
    if decomposition_error(&matrix, &values, &vectors) <= acceptance::<T>(matrix.nrows()) {
        return Ok((values, vectors));
    }
    jacobi_checked(matrix)
}
/// The Hermitian counterpart of [`checked_lower_symmetric`], redone by the verified Hermitian
/// route when the QR iteration's result fails its check.
pub fn checked_hermitian<T: Real>(
    mut matrix: DMatrix<Complex<T>>,
) -> Result<(DVector<T>, DMatrix<Complex<T>>)> {
    if matrix
        .iter()
        .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
    {
        return Err(invalid("nonfinite Hermitian matrix"));
    }
    let spectrum = SymmetricEigen::new(matrix.clone());
    for j in 0..matrix.ncols() {
        matrix[(j, j)].im = T::ZERO;
        for i in j + 1..matrix.nrows() {
            matrix[(j, i)] = matrix[(i, j)].conj();
        }
    }
    let error = hermitian_error(&matrix, &spectrum.eigenvalues, &spectrum.eigenvectors)?;
    if error <= acceptance::<T>(matrix.nrows()) {
        return Ok((spectrum.eigenvalues, spectrum.eigenvectors));
    }
    verified_hermitian(matrix)
}
pub fn real_eigen<T: Real>(matrix: DMatrix<T>) -> Result<(Vec<T>, DMatrix<T>)> {
    if matrix.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid("nonfinite symmetric matrix"));
    }
    let (eigenvalues, eigenvectors) = verified_symmetric(matrix)?;
    let mut order: Vec<_> = (0..eigenvalues.len()).collect();
    order.sort_by(|&a, &b| eigenvalues[a].total_order(eigenvalues[b]));
    let values = order.iter().map(|&i| eigenvalues[i]).collect();
    let mut vectors =
        DMatrix::from_fn(order.len(), order.len(), |i, j| eigenvectors[(i, order[j])]);
    for j in 0..vectors.ncols() {
        let Some(pivot) = (0..vectors.nrows())
            .max_by(|&a, &b| vectors[(a, j)].mag().total_order(vectors[(b, j)].mag()))
        else {
            continue;
        };
        if vectors[(pivot, j)] < T::ZERO {
            for i in 0..vectors.nrows() {
                vectors[(i, j)] *= -T::ONE;
            }
        }
    }
    Ok((values, vectors))
}
