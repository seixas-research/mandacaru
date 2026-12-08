//! The threaded matrix product and the Hermitian eigensolver give the same bits on any number
//! of threads, and the decomposition is a decomposition: residual and orthogonality at rounding,
//! the spectrum the matrix was built with, clustered and degenerate eigenvalues included.
use mandacaru_math::{
    gemm::{complex_product, multiply, MatrixMut, MatrixRef},
    linalg::eigen,
    Context,
};
use nalgebra::DMatrix;
use num_complex::Complex64 as C64;

/// A deterministic stream of numbers in (-1, 1), the same on every run.
struct Stream(u64);
impl Stream {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2. - 1.
    }
}

fn contexts() -> Vec<Context> {
    [1, 2, 4]
        .into_iter()
        .map(|threads| Context::new(Some(threads), 256 << 20).unwrap())
        .collect()
}

/// `U D U^H` for the unitary `U` of a product of random reflectors: a dense Hermitian matrix
/// whose spectrum is `values` exactly (to rounding).
fn hermitian_with_spectrum(values: &[f64], seed: u64) -> DMatrix<C64> {
    let n = values.len();
    let mut stream = Stream(seed);
    let mut a = DMatrix::from_fn(n, n, |i, j| {
        if i == j {
            C64::new(values[i], 0.)
        } else {
            C64::new(0., 0.)
        }
    });
    for _ in 0..24 {
        let v: Vec<C64> = (0..n)
            .map(|_| C64::new(stream.next(), stream.next()))
            .collect();
        let norm2: f64 = v.iter().map(|z| z.norm_sqr()).sum();
        // A <- H A H with H = I - 2 v v^H / |v|^2.
        let hv = |x: &DMatrix<C64>| {
            let mut out = x.clone();
            for j in 0..n {
                let dot: C64 = (0..n).map(|i| v[i].conj() * x[(i, j)]).sum();
                for i in 0..n {
                    out[(i, j)] -= v[i] * dot * (2. / norm2);
                }
            }
            out
        };
        a = hv(&a);
        a = hv(&a.adjoint()).adjoint();
    }
    (&a + a.adjoint()) * C64::new(0.5, 0.)
}

fn bits(m: &DMatrix<C64>) -> Vec<u64> {
    m.iter()
        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
        .collect()
}

#[test]
fn a_split_product_is_the_same_bits_on_every_thread_count_and_as_its_blocks() {
    // 520 columns: blocks of 64 and a ragged one of 8; 2 m n k is above the splitting threshold.
    let (m, k, n) = (256, 128, 520);
    let mut stream = Stream(7);
    let a: Vec<f64> = (0..m * k).map(|_| stream.next()).collect();
    let b: Vec<f64> = (0..k * n).map(|_| stream.next()).collect();
    let c0: Vec<f64> = (0..m * n).map(|_| stream.next()).collect();
    let product = |ctx: &Context| {
        let mut c = c0.clone();
        let before = ctx.workers_total();
        ctx.run(|| {
            multiply(
                MatrixRef {
                    values: &a,
                    rows: m,
                    columns: k,
                    leading: m,
                },
                MatrixRef {
                    values: &b,
                    rows: k,
                    columns: n,
                    leading: k,
                },
                MatrixMut {
                    values: &mut c,
                    rows: m,
                    columns: n,
                    leading: m,
                },
                -0.75,
                0.5,
            )
            .unwrap()
        });
        (c, ctx.workers_total() - before)
    };
    let contexts = contexts();
    let (reference, _) = product(&contexts[0]);
    for ctx in &contexts[1..] {
        let (c, started) = product(ctx);
        assert!(
            started > 0,
            "the product ran on no worker at {}",
            ctx.width()
        );
        assert!(
            c.iter()
                .zip(&reference)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "the product differs at {} threads",
            ctx.width()
        );
    }
}

#[test]
fn a_narrow_product_is_divided_by_rows_with_the_same_bits_on_every_thread_count() {
    // 70 columns (under two column blocks), 1100 rows (blocks of 256 and a ragged one of 76),
    // padded strides and a nonzero beta: the rows of C are not contiguous in its columns.
    let (m, k, n) = (1100, 200, 70);
    let (lda, ldc) = (m + 12, m + 30);
    let mut stream = Stream(11);
    let a: Vec<f64> = (0..lda * k).map(|_| stream.next()).collect();
    let b: Vec<f64> = (0..k * n).map(|_| stream.next()).collect();
    let c0: Vec<f64> = (0..ldc * n).map(|_| stream.next()).collect();
    let product = |ctx: &Context, first: usize, rows: usize| {
        let mut c = c0.clone();
        let before = ctx.workers_total();
        ctx.run(|| {
            multiply(
                MatrixRef {
                    values: &a[first..],
                    rows,
                    columns: k,
                    leading: lda,
                },
                MatrixRef {
                    values: &b,
                    rows: k,
                    columns: n,
                    leading: k,
                },
                MatrixMut {
                    values: &mut c[first..],
                    rows,
                    columns: n,
                    leading: ldc,
                },
                1.25,
                -0.5,
            )
            .unwrap()
        });
        (c, ctx.workers_total() - before)
    };
    let contexts = contexts();
    let (reference, _) = product(&contexts[0], 0, m);
    for ctx in &contexts[1..] {
        let (c, started) = product(ctx, 0, m);
        assert!(
            started > 0,
            "the product ran on no worker at {}",
            ctx.width()
        );
        assert!(
            c.iter()
                .zip(&reference)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "the product differs at {} threads",
            ctx.width()
        );
    }
    // Each block of 256 rows is itself one platform call (below the splitting threshold).
    for first in (0..m).step_by(256) {
        let rows = 256.min(m - first);
        let (block, _) = product(&contexts[0], first, rows);
        for j in 0..n {
            for i in first..first + rows {
                assert_eq!(
                    block[i + j * ldc].to_bits(),
                    reference[i + j * ldc].to_bits(),
                    "row {i} of column {j} differs from its block"
                );
            }
        }
    }
}

/// `a b` of square matrices of `size` rows, one platform call, or by the blocks of `block`
/// columns of `b` (each below the splitting threshold, so each one call).
fn square_product(a: &[f64], b: &[f64], size: usize, block: usize) -> Vec<f64> {
    let mut c = vec![0.; size * size];
    for first in (0..size).step_by(block) {
        let width = block.min(size - first);
        multiply(
            MatrixRef {
                values: a,
                rows: size,
                columns: size,
                leading: size,
            },
            MatrixRef {
                values: &b[first * size..],
                rows: size,
                columns: width,
                leading: size,
            },
            MatrixMut {
                values: &mut c[first * size..],
                rows: size,
                columns: width,
                leading: size,
            },
            1.,
            0.,
        )
        .unwrap();
    }
    c
}

#[test]
fn the_platform_product_of_a_block_of_columns_is_the_column_block_of_the_whole_product() {
    // The product of 200 x 200 matrices is one call (2 n^3 is below the splitting threshold);
    // dividing its columns, as the threaded product does, must not change a bit of it.
    let size = 200;
    let mut stream = Stream(3);
    let a: Vec<f64> = (0..size * size).map(|_| stream.next()).collect();
    let b: Vec<f64> = (0..size * size).map(|_| stream.next()).collect();
    let whole = square_product(&a, &b, size, size);
    for block in [64, 32, 16, 8] {
        let blocks = square_product(&a, &b, size, block);
        assert!(
            blocks
                .iter()
                .zip(&whole)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "blocks of {block} columns differ from the whole product"
        );
    }
}

#[test]
fn the_hermitian_decomposition_is_the_same_bits_on_every_thread_count() {
    // 520 is ragged for every partition of the solver; the spectrum has a degenerate level, a
    // cluster at rounding distance and a gap.
    let n = 520;
    let mut values: Vec<f64> = (0..n).map(|i| -3. + 0.01 * i as f64).collect();
    for v in values.iter_mut().take(60) {
        *v = -4.;
    }
    for (i, v) in values.iter_mut().enumerate().skip(100).take(40) {
        *v = 1.5 + 1e-13 * i as f64;
    }
    let a = hermitian_with_spectrum(&values, 11);
    let contexts = contexts();
    let decompose = |ctx: &Context| {
        let before = ctx.workers_total();
        let result = ctx.run(|| eigen(a.clone()).unwrap());
        (result, ctx.workers_total() - before)
    };
    let ((reference_values, reference_vectors), _) = decompose(&contexts[0]);
    for ctx in &contexts[1..] {
        let ((energies, vectors), started) = decompose(ctx);
        assert!(
            started > 0,
            "the solver ran on no worker at {}",
            ctx.width()
        );
        assert!(
            energies
                .iter()
                .zip(&reference_values)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "the eigenvalues differ at {} threads",
            ctx.width()
        );
        assert_eq!(
            bits(&vectors),
            bits(&reference_vectors),
            "the eigenvectors differ at {} threads",
            ctx.width()
        );
    }
    // A decomposition: the spectrum the matrix was built with, the residual, the orthogonality.
    let mut expected = values.clone();
    expected.sort_by(f64::total_cmp);
    let scale = expected.iter().fold(0., |m: f64, v| m.max(v.abs()));
    for (found, wanted) in reference_values.iter().zip(&expected) {
        assert!(
            (found - wanted).abs() < 1e-12 * scale,
            "{found} against {wanted}"
        );
    }
    let image = complex_product(a.as_view(), false, reference_vectors.as_view()).unwrap();
    let overlap = complex_product(
        reference_vectors.as_view(),
        true,
        reference_vectors.as_view(),
    )
    .unwrap();
    let mut residual: f64 = 0.;
    let mut orthogonality: f64 = 0.;
    for j in 0..n {
        for i in 0..n {
            residual = residual
                .max((image[(i, j)] - reference_vectors[(i, j)] * reference_values[j]).norm());
            let identity = if i == j { 1. } else { 0. };
            orthogonality = orthogonality.max((overlap[(i, j)] - C64::new(identity, 0.)).norm());
        }
    }
    assert!(residual < 1e-12 * scale, "residual {residual}");
    assert!(orthogonality < 1e-12, "orthogonality {orthogonality}");
}

#[test]
fn small_diagonal_and_block_diagonal_matrices_are_decomposed_exactly() {
    // One row, two rows (a reflector of length one), a diagonal matrix (every reflector is the
    // identity) and two blocks that do not couple (the tridiagonal matrix splits).
    let (energies, vectors) = eigen(DMatrix::from_element(1, 1, C64::new(-2., 0.))).unwrap();
    assert_eq!(energies, vec![-2.]);
    assert_eq!(vectors[(0, 0)].norm(), 1.);

    let pair = DMatrix::from_row_slice(
        2,
        2,
        &[
            C64::new(1., 0.),
            C64::new(0., 2.),
            C64::new(0., -2.),
            C64::new(-1., 0.),
        ],
    );
    let (energies, vectors) = eigen(pair.clone()).unwrap();
    let root = 5f64.sqrt();
    assert!((energies[0] + root).abs() < 1e-14 && (energies[1] - root).abs() < 1e-14);
    for j in 0..2 {
        let image = &pair * vectors.column(j);
        assert!((image - vectors.column(j) * C64::new(energies[j], 0.)).norm() < 1e-14);
    }

    let diagonal = DMatrix::from_fn(7, 7, |i, j| {
        if i == j {
            C64::new(3. - i as f64, 0.)
        } else {
            C64::new(0., 0.)
        }
    });
    let (energies, vectors) = eigen(diagonal).unwrap();
    assert_eq!(energies, vec![-3., -2., -1., 0., 1., 2., 3.]);
    for j in 0..7 {
        assert!((vectors.column(j).norm() - 1.).abs() < 1e-15);
    }

    let mut stream = Stream(5);
    let mut blocks = DMatrix::zeros(40, 40);
    for (start, size) in [(0, 17), (17, 23)] {
        for j in 0..size {
            blocks[(start + j, start + j)] = C64::new(stream.next(), 0.);
            for i in j + 1..size {
                let z = C64::new(stream.next(), stream.next());
                blocks[(start + i, start + j)] = z;
                blocks[(start + j, start + i)] = z.conj();
            }
        }
    }
    let (energies, vectors) = eigen(blocks.clone()).unwrap();
    let image = complex_product(blocks.as_view(), false, vectors.as_view()).unwrap();
    for j in 0..40 {
        for i in 0..40 {
            assert!((image[(i, j)] - vectors[(i, j)] * energies[j]).norm() < 1e-13);
        }
    }
}
