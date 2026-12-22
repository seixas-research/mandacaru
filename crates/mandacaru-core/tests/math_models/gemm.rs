use mandacaru_math::{gemm::complex_gram, gemm::multiply, gemm::MatrixMut, gemm::MatrixRef};
use num_complex::Complex64;

#[test]
fn complex_gram_matches_direct_hermitian_products() {
    let (rows, columns) = (31, 5);
    let values: Vec<_> = (0..rows * columns)
        .map(|i| Complex64::new((i as f64 * 0.17).sin(), (i as f64 * 0.23).cos()))
        .collect();
    for scale in [0.37, -0.5] {
        let result = complex_gram(&values, rows, columns, scale).unwrap();
        for i in 0..columns {
            for j in 0..columns {
                let expected: Complex64 = (0..rows)
                    .map(|p| values[p + i * rows].conj() * values[p + j * rows])
                    .sum();
                assert!((result[(i, j)] - expected * scale).norm() < 1e-12);
            }
        }
    }
    assert!(complex_gram(&values[..values.len() - 1], rows, columns, 1.).is_err());
    assert!(complex_gram(&values, rows, columns, f64::NAN).is_err());
}

#[test]
fn padded_rectangular_product_preserves_output_padding() {
    let (m, k, n) = (7, 13, 5);
    let (lda, ldb, ldc) = (m + 3, k + 2, m + 1);
    let mut a = vec![f64::NAN; lda * k];
    let mut b = vec![f64::NAN; ldb * n];
    let mut c = vec![77.; ldc * n];
    for j in 0..k {
        for i in 0..m {
            a[i + j * lda] = ((i + 3 * j) as f64).sin();
        }
    }
    for j in 0..n {
        for i in 0..k {
            b[i + j * ldb] = ((2 * i + j) as f64).cos();
        }
    }
    multiply(
        MatrixRef {
            values: &a,
            rows: m,
            columns: k,
            leading: lda,
        },
        MatrixRef {
            values: &b,
            rows: k,
            columns: n,
            leading: ldb,
        },
        MatrixMut {
            values: &mut c,
            rows: m,
            columns: n,
            leading: ldc,
        },
        -0.7,
        0.3,
    )
    .unwrap();
    for j in 0..n {
        for i in 0..m {
            let expected =
                -0.7 * (0..k).map(|p| a[i + p * lda] * b[p + j * ldb]).sum::<f64>() + 0.3 * 77.;
            assert!((c[i + j * ldc] - expected).abs() < 1e-12);
        }
        assert_eq!(c[m + j * ldc], 77.);
    }
}

#[test]
fn empty_inner_dimension_obeys_beta_and_invalid_storage_is_rejected() {
    for beta in [0., 2.] {
        let mut output = [if beta == 0. { f64::NAN } else { 3. }; 4];
        multiply(
            MatrixRef {
                values: &[],
                rows: 2,
                columns: 0,
                leading: 2,
            },
            MatrixRef {
                values: &[],
                rows: 0,
                columns: 2,
                leading: 0,
            },
            MatrixMut {
                values: &mut output,
                rows: 2,
                columns: 2,
                leading: 2,
            },
            1.,
            beta,
        )
        .unwrap();
        assert_eq!(output, [if beta == 0. { 0. } else { 6. }; 4]);
    }
    let mut output = [0.; 4];
    assert!(multiply(
        MatrixRef {
            values: &[1.; 3],
            rows: 2,
            columns: 2,
            leading: 2
        },
        MatrixRef {
            values: &[1.; 4],
            rows: 2,
            columns: 2,
            leading: 2
        },
        MatrixMut {
            values: &mut output,
            rows: 2,
            columns: 2,
            leading: 2
        },
        1.,
        0.,
    )
    .is_err());
}

fn complex_matmul_against_the_definition<T: mandacaru_math::Real>(tolerance: f64) {
    use mandacaru_math::gemm::{complex_matmul, complex_product};
    use nalgebra::DMatrix;
    use num_complex::Complex;
    let sample = |rows: usize, columns: usize, seed: f64| {
        DMatrix::from_fn(rows, columns, |i, j| {
            let t = (i + 7 * j) as f64 * 0.31 + seed;
            Complex::new(T::constant(t.sin()), T::constant((1.7 * t).cos()))
        })
    };
    // Tall and thin as the eigensolver's blocks are, read through column ranges.
    let (n, m) = (211, 9);
    let (a, b) = (sample(n, m, 0.1), sample(n, m, 0.9));
    for (range_a, range_b) in [(0..m, 0..m), (2..7, 1..5)] {
        for adjoint in [false, true] {
            let (left, right) = if adjoint {
                (a.clone(), b.clone())
            } else {
                // `A c` with the second factor a small matrix.
                (a.clone(), sample(m, 6, 0.4))
            };
            let columns_b = if adjoint {
                range_b.clone()
            } else {
                0..right.ncols()
            };
            let columns_a = if adjoint { range_a.clone() } else { 0..m };
            let got = complex_matmul(adjoint, &left, columns_a.clone(), &right, columns_b.clone())
                .unwrap();
            let slice_a = left.columns(columns_a.start, columns_a.len()).into_owned();
            let slice_b = right.columns(columns_b.start, columns_b.len()).into_owned();
            let want = complex_product(slice_a.as_view(), adjoint, slice_b.as_view()).unwrap();
            assert_eq!(got.shape(), want.shape());
            let worst = got
                .iter()
                .zip(want.iter())
                .map(|(x, y)| (x.re - y.re).report().hypot((x.im - y.im).report()))
                .fold(0., f64::max);
            println!(
                "{} adjoint {adjoint}: platform product against the planes {worst:.2e}",
                T::PRECISION.name()
            );
            assert!(worst < tolerance, "{worst:e}");
        }
    }
    assert!(complex_matmul(true, &a, 0..m, &sample(n + 1, 2, 0.), 0..2).is_err());
}

#[test]
fn the_complex_product_on_interleaved_storage_is_the_planes_product() {
    complex_matmul_against_the_definition::<f64>(1e-12);
    complex_matmul_against_the_definition::<f32>(2e-4);
}

/// The platform's complex product gives the same bits whatever the address of its output: the
/// `bands x bands` matrices of an eigensolver sit wherever the allocator puts them, and a result
/// that depended on it would differ from one process to the next.
fn complex_product_ignores_the_output_address<T: mandacaru_math::Real>() {
    use mandacaru_math::gemm::{complex_multiply, ComplexMut, ComplexRef};
    use num_complex::Complex;
    let element = std::mem::size_of::<Complex<T>>();
    let sample = |len: usize, seed: f64| -> Vec<Complex<T>> {
        (0..len)
            .map(|i| {
                let t = i as f64 * 0.37 + seed;
                Complex::new(T::constant(t.sin()), T::constant((1.3 * t).cos()))
            })
            .collect()
    };
    // An odd row count, the shape of a plane-wave block with a few hundred waves.
    let (n, m, k) = (689, 8, 8);
    let (a, b) = (sample(n * m, 0.1), sample(n * k, 0.7));
    let mut results: Vec<Vec<Complex<T>>> = Vec::new();
    for shift in 0..(64 / element) {
        let mut buffer = vec![Complex::new(T::ZERO, T::ZERO); m * k + 64];
        let start = (64 - (buffer.as_ptr() as usize) % 64) % 64 / element + shift;
        complex_multiply(
            true,
            ComplexRef {
                values: &a,
                rows: n,
                columns: m,
                leading: n,
            },
            ComplexRef {
                values: &b,
                rows: n,
                columns: k,
                leading: n,
            },
            ComplexMut {
                values: &mut buffer[start..start + m * k],
                rows: m,
                columns: k,
                leading: m,
            },
            Complex::new(T::ONE, T::ZERO),
            Complex::new(T::ZERO, T::ZERO),
        )
        .unwrap();
        results.push(buffer[start..start + m * k].to_vec());
    }
    for (shift, r) in results.iter().enumerate() {
        assert!(
            r.iter().zip(&results[0]).all(|(x, y)| x == y),
            "{} output shifted by {shift} elements differs from the aligned one",
            T::PRECISION.name()
        );
    }
}

#[test]
fn the_platform_complex_product_gives_the_same_bits_at_every_output_address() {
    complex_product_ignores_the_output_address::<f64>();
    complex_product_ignores_the_output_address::<f32>();
}
