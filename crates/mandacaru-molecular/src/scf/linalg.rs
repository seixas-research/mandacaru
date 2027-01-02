//! Shared BLAS-backed dense Hermitian / complex matrix algebra for both molecular and periodic
//! SCF loops.
//!
//! Replaces single-threaded pure-Rust `nalgebra` `DMatrix * DMatrix` multiplies (`O(m^3)` scalar
//! loops that take ~25 s per multiply on `m = 1,755`) with:
//! - a fast real `dgemm` path (`mandacaru_math::gemm::real_product_into`) whenever both operands
//!   have identically zero imaginary part (all Gamma-point supercells and real molecular bases,
//!   4x fewer FLOPs than complex `zgemm`), and
//! - multi-threaded BLAS `complex_matmul` for general complex k-points and spinor matrices.
use crate::real::MolecularReal;
use mandacaru_math::gemm::{complex_matmul, real_product_into};
use nalgebra::DMatrix;
use num_complex::Complex;

pub(crate) type CxMat<R> = DMatrix<Complex<R>>;

#[inline]
fn is_purely_real<R: MolecularReal>(a: &CxMat<R>) -> bool {
    a.as_slice().iter().all(|z| z.im == R::ZERO)
}

#[inline]
fn real_part<R: MolecularReal>(a: &CxMat<R>) -> DMatrix<R> {
    DMatrix::from_iterator(a.nrows(), a.ncols(), a.as_slice().iter().map(|z| z.re))
}

#[inline]
fn real_part_transpose<R: MolecularReal>(a: &CxMat<R>) -> DMatrix<R> {
    DMatrix::from_fn(a.ncols(), a.nrows(), |i, j| a[(j, i)].re)
}

#[inline]
fn to_complex_real<R: MolecularReal>(a: &DMatrix<R>) -> CxMat<R> {
    CxMat::from_iterator(
        a.nrows(),
        a.ncols(),
        a.as_slice().iter().map(|&v| Complex::new(v, R::ZERO)),
    )
}

/// Symmetrizes a Hermitian matrix `(A + A^+) / 2`.
#[inline]
pub(crate) fn hermitize<R: MolecularReal>(a: &CxMat<R>) -> CxMat<R> {
    let half = R::constant(0.5);
    CxMat::from_fn(a.nrows(), a.ncols(), |i, j| {
        let u = a[(i, j)];
        let v = a[(j, i)].conj();
        Complex::new((u.re + v.re) * half, (u.im + v.im) * half)
    })
}

/// BLAS-backed `A * B` for complex matrices, automatically taking the real `dgemm` fast path when
/// both operands are purely real.
pub(crate) fn cx_mul<R: MolecularReal>(a: &CxMat<R>, b: &CxMat<R>) -> CxMat<R> {
    if a.nrows() == 0 || a.ncols() == 0 || b.ncols() == 0 {
        return CxMat::zeros(a.nrows(), b.ncols());
    }
    if is_purely_real(a) && is_purely_real(b) {
        let ar = real_part(a);
        let br = real_part(b);
        let mut out = DMatrix::<R>::zeros(a.nrows(), b.ncols());
        real_product_into(&ar, &br, &mut out);
        return to_complex_real(&out);
    }
    complex_matmul(false, a, 0..a.ncols(), b, 0..b.ncols()).expect("cx_mul dimensions must agree")
}

/// BLAS-backed `A^+ * B` for complex matrices, automatically taking the real `dgemm` fast path
/// when both operands are purely real.
pub(crate) fn cx_adj_mul<R: MolecularReal>(a: &CxMat<R>, b: &CxMat<R>) -> CxMat<R> {
    if a.nrows() == 0 || a.ncols() == 0 || b.ncols() == 0 {
        return CxMat::zeros(a.ncols(), b.ncols());
    }
    if is_purely_real(a) && is_purely_real(b) {
        let at = real_part_transpose(a);
        let br = real_part(b);
        let mut out = DMatrix::<R>::zeros(a.ncols(), b.ncols());
        real_product_into(&at, &br, &mut out);
        return to_complex_real(&out);
    }
    complex_matmul(true, a, 0..a.ncols(), b, 0..b.ncols())
        .expect("cx_adj_mul dimensions must agree")
}

/// BLAS-backed `A * B^+` for complex matrices, automatically taking the real `dgemm` fast path
/// when both operands are purely real.
pub(crate) fn cx_mul_adj<R: MolecularReal>(a: &CxMat<R>, b: &CxMat<R>) -> CxMat<R> {
    if a.nrows() == 0 || a.ncols() == 0 || b.nrows() == 0 {
        return CxMat::zeros(a.nrows(), b.nrows());
    }
    if is_purely_real(a) && is_purely_real(b) {
        let ar = real_part(a);
        let bt = real_part_transpose(b);
        let mut out = DMatrix::<R>::zeros(a.nrows(), b.nrows());
        real_product_into(&ar, &bt, &mut out);
        return to_complex_real(&out);
    }
    let b_adj = b.adjoint();
    complex_matmul(false, a, 0..a.ncols(), &b_adj, 0..b_adj.ncols())
        .expect("cx_mul_adj dimensions must agree")
}

/// BLAS-backed Hermitian congruence `hermitize(X^+ * A * X)`.
pub(crate) fn cx_congruence_hermitian<R: MolecularReal>(x: &CxMat<R>, a: &CxMat<R>) -> CxMat<R> {
    if x.nrows() == 0 || x.ncols() == 0 {
        return CxMat::zeros(x.ncols(), x.ncols());
    }
    if is_purely_real(x) && is_purely_real(a) {
        let xr = real_part(x);
        let xt = real_part_transpose(x);
        let ar = real_part(a);
        let mut ax = DMatrix::<R>::zeros(a.nrows(), x.ncols());
        real_product_into(&ar, &xr, &mut ax);
        let mut out = DMatrix::<R>::zeros(x.ncols(), x.ncols());
        real_product_into(&xt, &ax, &mut out);
        let half = R::constant(0.5);
        let m = out.nrows();
        return CxMat::from_fn(m, m, |i, j| {
            Complex::new((out[(i, j)] + out[(j, i)]) * half, R::ZERO)
        });
    }
    let ax = cx_mul(a, x);
    hermitize(&cx_adj_mul(x, &ax))
}

/// BLAS-backed Hermitian density matrix `D = C * diag(occ) * C^+` skipping zero-occupation bands.
pub(crate) fn cx_density_matrix<R: MolecularReal>(c: &CxMat<R>, occ: &[R]) -> CxMat<R> {
    let m = c.nrows();
    let used: Vec<usize> = occ
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| (f.mag() > R::constant(1e-14)).then_some(i))
        .collect();
    if m == 0 || used.is_empty() {
        return CxMat::zeros(m, m);
    }
    let nu = used.len();
    if is_purely_real(c) {
        let mut c_u = DMatrix::<R>::zeros(m, nu);
        let mut cw_t = DMatrix::<R>::zeros(nu, m);
        for (u, &i) in used.iter().enumerate() {
            let f = occ[i];
            for r in 0..m {
                let v = c[(r, i)].re;
                c_u[(r, u)] = v;
                cw_t[(u, r)] = f * v;
            }
        }
        let mut out = DMatrix::<R>::zeros(m, m);
        real_product_into(&c_u, &cw_t, &mut out);
        return to_complex_real(&out);
    }
    let mut c_u = CxMat::<R>::zeros(m, nu);
    let mut cw_adj = CxMat::<R>::zeros(nu, m);
    for (u, &i) in used.iter().enumerate() {
        let f = occ[i];
        for r in 0..m {
            let z = c[(r, i)];
            c_u[(r, u)] = z;
            cw_adj[(u, r)] = Complex::new(z.re * f, -z.im * f);
        }
    }
    cx_mul(&c_u, &cw_adj)
}

/// BLAS-backed orthonormal Pulay commutator `X^+ * (F * D * S - S * D * F) * X`.
///
/// Exploits anti-Hermiticity: since `S * D * F = (F * D * S)^+`, computes `T = F * (D * S)` in
/// only TWO BLAS products and forms `comm = T - T^+` before transforming by `X^+ * comm * X`.
pub(crate) fn cx_orthonormal_commutator<R: MolecularReal>(
    x: &CxMat<R>,
    f: &CxMat<R>,
    d: &CxMat<R>,
    s: &CxMat<R>,
) -> CxMat<R> {
    let m = f.nrows();
    if m == 0 {
        return CxMat::zeros(0, 0);
    }
    if is_purely_real(x) && is_purely_real(f) && is_purely_real(d) && is_purely_real(s) {
        let xr = real_part(x);
        let xt = real_part_transpose(x);
        let fr = real_part(f);
        let dr = real_part(d);
        let sr = real_part(s);
        let mut ds = DMatrix::<R>::zeros(m, m);
        real_product_into(&dr, &sr, &mut ds);
        let mut fds = DMatrix::<R>::zeros(m, m);
        real_product_into(&fr, &ds, &mut fds);
        // `comm = F D S - (F D S)^T`
        let comm = DMatrix::<R>::from_fn(m, m, |i, j| fds[(i, j)] - fds[(j, i)]);
        let mut cx = DMatrix::<R>::zeros(m, m);
        real_product_into(&comm, &xr, &mut cx);
        let mut out = DMatrix::<R>::zeros(m, m);
        real_product_into(&xt, &cx, &mut out);
        return to_complex_real(&out);
    }
    let ds = cx_mul(d, s);
    let fds = cx_mul(f, &ds);
    let comm = CxMat::<R>::from_fn(m, m, |i, j| fds[(i, j)] - fds[(j, i)].conj());
    let cx = cx_mul(&comm, x);
    cx_adj_mul(x, &cx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blas_helpers_match_nalgebra_for_real_and_complex_matrices() {
        let m = 7;
        let x = CxMat::<f64>::from_fn(m, m, |i, j| {
            Complex::new(((i + 2 * j + 1) as f64).sin(), 0.0)
        });
        let a = CxMat::<f64>::from_fn(m, m, |i, j| {
            let v = ((i * j + i + j + 1) as f64).cos();
            Complex::new(v, 0.0)
        });
        let got = cx_congruence_hermitian(&x, &a);
        let ref_m = hermitize(&(x.adjoint() * &a * &x));
        for i in 0..m {
            for j in 0..m {
                assert!((got[(i, j)] - ref_m[(i, j)]).norm() < 1e-12);
            }
        }
        let xc = CxMat::<f64>::from_fn(m, m, |i, j| {
            Complex::new(((i + j + 1) as f64).sin(), ((2 * i + j) as f64).cos() * 0.3)
        });
        let ac = CxMat::<f64>::from_fn(m, m, |i, j| {
            if i == j {
                Complex::new((i as f64) + 1.0, 0.0)
            } else if i < j {
                Complex::new(0.2 * (i + j) as f64, 0.1 * (j - i) as f64)
            } else {
                Complex::new(0.2 * (i + j) as f64, -0.1 * (i - j) as f64)
            }
        });
        let got_c = cx_congruence_hermitian(&xc, &ac);
        let ref_c = hermitize(&(xc.adjoint() * &ac * &xc));
        for i in 0..m {
            for j in 0..m {
                assert!((got_c[(i, j)] - ref_c[(i, j)]).norm() < 1e-12);
            }
        }
        let comm = cx_orthonormal_commutator(&xc, &ac, &ac, &ac);
        let ref_comm = xc.adjoint() * (&ac * &ac * &ac - &ac * &ac * &ac) * &xc;
        for i in 0..m {
            for j in 0..m {
                assert!((comm[(i, j)] - ref_comm[(i, j)]).norm() < 1e-12);
            }
        }
    }
}
