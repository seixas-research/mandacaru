//! The float32 eigensolvers run in float32 from the matrix to the vectors and land within float32
//! accuracy of the float64 ones, including above the size the Jacobi fallback is limited to.
use mandacaru_math::linalg::{eigen, real_eigen};
use nalgebra::DMatrix;
use num_complex::{Complex32, Complex64};

fn entry(i: usize, j: usize, salt: f64) -> f64 {
    ((i * 31 + j * 17) as f64 * 0.1 + salt).sin()
}

fn hermitian(n: usize) -> DMatrix<Complex64> {
    DMatrix::from_fn(n, n, |i, j| {
        if i == j {
            Complex64::new(2. * entry(i, i, 0.), 0.)
        } else if i < j {
            Complex64::new(entry(i, j, 0.3), entry(i, j, 1.1))
        } else {
            Complex64::new(entry(j, i, 0.3), -entry(j, i, 1.1))
        }
    })
}

fn symmetric(n: usize) -> DMatrix<f64> {
    DMatrix::from_fn(n, n, |i, j| entry(i.min(j), i.max(j), 0.7))
}

#[test]
fn the_float32_hermitian_eigensolver_agrees_with_float64_to_float32_accuracy() {
    // 300 rows is above the size a failed check is redone for by Jacobi rotations at float64.
    for n in [12, 40, 300] {
        let wide = hermitian(n);
        let narrow = wide.map(|v| Complex32::new(v.re as f32, v.im as f32));
        let (values64, _) = eigen(wide.clone()).unwrap();
        let (values32, vectors32) = eigen(narrow.clone()).unwrap();
        let worst = values32
            .iter()
            .zip(&values64)
            .map(|(a, b)| (f64::from(*a) - b).abs())
            .fold(0., f64::max);
        let scale = values64.iter().fold(0f64, |m, v| m.max(v.abs()));
        assert!(
            worst < 1e-3 * scale,
            "n = {n}: eigenvalues differ by {worst:e}"
        );
        // The vectors diagonalize the float32 matrix to float32 accuracy.
        let diagonal =
            nalgebra::DVector::from_iterator(n, values32.iter().map(|&v| Complex32::new(v, 0.)));
        let residual = f64::from(
            (&narrow * &vectors32 - &vectors32 * DMatrix::from_diagonal(&diagonal)).norm(),
        );
        assert!(
            residual < 1e-2 * scale * (n as f64).sqrt(),
            "n = {n}: residual {residual:e}"
        );
    }
}

#[test]
fn the_float32_symmetric_eigensolver_agrees_with_float64_to_float32_accuracy() {
    for n in [8, 40] {
        let wide = symmetric(n);
        let narrow = wide.map(|v| v as f32);
        let (values64, _) = real_eigen(wide).unwrap();
        let (values32, vectors32) = real_eigen(narrow.clone()).unwrap();
        let worst = values32
            .iter()
            .zip(&values64)
            .map(|(a, b)| (f64::from(*a) - b).abs())
            .fold(0., f64::max);
        assert!(worst < 1e-3, "n = {n}: eigenvalues differ by {worst:e}");
        let orthogonality = (vectors32.transpose() * &vectors32 - DMatrix::identity(n, n)).norm();
        assert!(
            orthogonality < 1e-3,
            "n = {n}: orthogonality {orthogonality:e}"
        );
    }
}
