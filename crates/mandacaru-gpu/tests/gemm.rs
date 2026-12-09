//! The device's float32 matrix product against a float64 reference, for both operand layouts, a
//! leading dimension above the rows, and a result that accumulates; and its reproducibility.
mod support;
use mandacaru_gpu::{GemmJob, GemmOperand, GemmResult, Shared, Source, Target};
use support::{device, Draw};

/// `C = alpha op(A) B + beta C` in float64, column-major.
fn reference(
    (a, lda): (&[f32], usize),
    transpose: bool,
    (b, ldb): (&[f32], usize),
    (c, ldc): (&[f32], usize),
    (m, k, n): (usize, usize, usize),
    (alpha, beta): (f32, f32),
) -> Vec<f64> {
    let mut out = vec![0.; ldc * n];
    for j in 0..n {
        for i in 0..m {
            let mut sum = 0.;
            for l in 0..k {
                let a = if transpose {
                    a[l + lda * i]
                } else {
                    a[i + lda * l]
                };
                sum += f64::from(a) * f64::from(b[l + ldb * j]);
            }
            out[i + ldc * j] = f64::from(alpha) * sum + f64::from(beta) * f64::from(c[i + ldc * j]);
        }
    }
    out
}

fn run(device: &mandacaru_gpu::Device, transpose: bool, beta: f32) -> (Vec<f32>, Vec<f64>) {
    let (m, k, n) = (97, 131, 53);
    let (alpha, lda, ldb, ldc) = (0.75f32, 140, 136, 100);
    let (a_rows, a_cols) = if transpose { (k, m) } else { (m, k) };
    let lda = lda.max(a_rows);
    let mut draw = Draw::new(7);
    let a = draw.vector(lda * a_cols);
    let b = draw.vector(ldb * n);
    let c0 = draw.vector(ldc * n);
    let expected = reference(
        (&a, lda),
        transpose,
        (&b, ldb),
        (&c0, ldc),
        (m, k, n),
        (alpha, beta),
    );
    let mut c = c0.clone();
    let mut jobs = [GemmJob {
        a: GemmOperand {
            source: Source::Host(&a),
            rows: a_rows,
            columns: a_cols,
            leading: lda,
        },
        transpose_a: transpose,
        b: GemmOperand {
            source: Source::Host(&b),
            rows: k,
            columns: n,
            leading: ldb,
        },
        c: GemmResult {
            target: Target::Host(&mut c),
            rows: m,
            columns: n,
            leading: ldc,
        },
        alpha,
        beta,
    }];
    device.gemm_f32(&mut jobs).expect("the product runs");
    (c, expected)
}

fn worst(c: &[f32], expected: &[f64], rows: usize, ld: usize, columns: usize) -> f64 {
    let scale = expected.iter().fold(0f64, |s, v| s.max(v.abs()));
    let mut worst = 0f64;
    for j in 0..columns {
        for i in 0..rows {
            worst = worst.max((f64::from(c[i + ld * j]) - expected[i + ld * j]).abs() / scale);
        }
    }
    worst
}

#[test]
fn product_matches_the_reference_in_every_layout() {
    let Some(device) = device() else { return };
    for (transpose, beta) in [(false, 0.), (true, 0.), (false, 0.5), (true, -1.25)] {
        let (c, expected) = run(device, transpose, beta);
        let error = worst(&c, &expected, 97, 100, 53);
        println!("transpose {transpose} beta {beta}: worst relative error {error:e}");
        assert!(error < 1e-5, "transpose {transpose} beta {beta}: {error:e}");
    }
}

#[test]
fn product_is_reproducible_and_does_not_depend_on_the_storage() {
    let Some(device) = device() else { return };
    let (first, _) = run(device, false, 0.5);
    let (second, _) = run(device, false, 0.5);
    assert_eq!(first, second, "a repeat must be bit-identical");
    // The same product with every array in shared (no-copy) storage.
    let (m, k, n) = (97, 131, 53);
    let mut draw = Draw::new(7);
    let a = draw.vector(140 * k);
    let b = draw.vector(136 * n);
    let c0 = draw.vector(100 * n);
    let mut shared_a = Shared::<f32>::zeros_or_abort(a.len());
    shared_a.as_mut_slice().copy_from_slice(&a);
    let mut shared_b = Shared::<f32>::zeros_or_abort(b.len());
    shared_b.as_mut_slice().copy_from_slice(&b);
    let mut shared_c = Shared::<f32>::zeros_or_abort(c0.len());
    shared_c.as_mut_slice().copy_from_slice(&c0);
    let mut jobs = [GemmJob {
        a: GemmOperand {
            source: Source::Shared(&shared_a),
            rows: m,
            columns: k,
            leading: 140,
        },
        transpose_a: false,
        b: GemmOperand {
            source: Source::Shared(&shared_b),
            rows: k,
            columns: n,
            leading: 136,
        },
        c: GemmResult {
            target: Target::Shared(&mut shared_c),
            rows: m,
            columns: n,
            leading: 100,
        },
        alpha: 0.75,
        beta: 0.5,
    }];
    device.gemm_f32(&mut jobs).expect("the shared product runs");
    for j in 0..n {
        for i in 0..m {
            assert_eq!(shared_c.as_slice()[i + 100 * j], first[i + 100 * j]);
        }
    }
}

#[test]
fn a_layout_the_shaders_do_not_take_is_reported_and_refused() {
    let Some(device) = device() else { return };
    let a = vec![1f32; 9 * 5];
    let b = vec![1f32; 5 * 4];
    let mut c = vec![0f32; 9 * 4];
    let mut jobs = [GemmJob {
        a: GemmOperand {
            source: Source::Host(&a),
            rows: 9,
            columns: 5,
            leading: 9,
        },
        transpose_a: false,
        b: GemmOperand {
            source: Source::Host(&b),
            rows: 5,
            columns: 4,
            leading: 5,
        },
        c: GemmResult {
            target: Target::Host(&mut c),
            rows: 9,
            columns: 4,
            leading: 9,
        },
        alpha: 1.,
        beta: 0.,
    }];
    assert!(!device.supports_gemm(&jobs[0]));
    assert!(device.gemm_f32(&mut jobs).is_err());
}

#[test]
fn a_batch_equals_its_products_one_by_one() {
    let Some(device) = device() else { return };
    let mut draw = Draw::new(11);
    let sizes = [(8usize, 12usize, 8usize), (64, 4, 8), (32, 40, 24)];
    let data: Vec<_> = sizes
        .iter()
        .map(|&(m, k, n)| (draw.vector(m * k), draw.vector(k * n)))
        .collect();
    let mut batched: Vec<Vec<f32>> = sizes.iter().map(|&(m, _, n)| vec![0.; m * n]).collect();
    {
        let mut jobs: Vec<GemmJob<'_>> = sizes
            .iter()
            .zip(&data)
            .zip(batched.iter_mut())
            .map(|((&(m, k, n), (a, b)), c)| GemmJob {
                a: GemmOperand {
                    source: Source::Host(a),
                    rows: m,
                    columns: k,
                    leading: m,
                },
                transpose_a: false,
                b: GemmOperand {
                    source: Source::Host(b),
                    rows: k,
                    columns: n,
                    leading: k,
                },
                c: GemmResult {
                    target: Target::Host(c),
                    rows: m,
                    columns: n,
                    leading: m,
                },
                alpha: 1.,
                beta: 0.,
            })
            .collect();
        device.gemm_f32(&mut jobs).expect("the batch runs");
    }
    for (index, &(m, k, n)) in sizes.iter().enumerate() {
        let (a, b) = &data[index];
        let mut single = vec![0f32; m * n];
        let mut jobs = [GemmJob {
            a: GemmOperand {
                source: Source::Host(a),
                rows: m,
                columns: k,
                leading: m,
            },
            transpose_a: false,
            b: GemmOperand {
                source: Source::Host(b),
                rows: k,
                columns: n,
                leading: k,
            },
            c: GemmResult {
                target: Target::Host(&mut single),
                rows: m,
                columns: n,
                leading: m,
            },
            alpha: 1.,
            beta: 0.,
        }];
        device.gemm_f32(&mut jobs).expect("the single product runs");
        assert_eq!(batched[index], single, "product {index} of the batch");
    }
}

#[test]
fn a_staging_buffer_never_leaks_into_a_product_or_its_surroundings() {
    let Some(device) = device() else { return };
    let (m, k, n, ldc) = (97, 64, 53, 100);
    let mut draw = Draw::new(21);
    let (a, b) = (draw.vector(m * k), draw.vector(k * n));
    let product = |a: &[f32], b: &[f32], c: &mut [f32]| {
        let mut jobs = [GemmJob {
            a: GemmOperand {
                source: Source::Host(a),
                rows: m,
                columns: k,
                leading: m.next_multiple_of(4),
            },
            transpose_a: false,
            b: GemmOperand {
                source: Source::Host(b),
                rows: k,
                columns: n,
                leading: k,
            },
            c: GemmResult {
                target: Target::Host(c),
                rows: m,
                columns: n,
                leading: ldc,
            },
            alpha: 1.,
            beta: 0.,
        }];
        device.gemm_f32(&mut jobs).expect("the product runs");
    };
    let lda = m.next_multiple_of(4);
    let (mut padded_a, mut padded_b) = (vec![0f32; lda * k], vec![0f32; k * n]);
    for l in 0..k {
        padded_a[l * lda..l * lda + m].copy_from_slice(&a[l * m..(l + 1) * m]);
    }
    padded_b.copy_from_slice(&b);
    // A product of NaN first (the device keeps no buffer for the next call to read), then a
    // finite product after it.
    let mut scratch = vec![0f32; ldc * n];
    product(
        &vec![f32::NAN; lda * k],
        &vec![f32::NAN; k * n],
        &mut scratch,
    );
    let mut c = vec![-7f32; ldc * n];
    product(&padded_a, &padded_b, &mut c);
    for j in 0..n {
        for i in 0..ldc {
            let value = c[i + ldc * j];
            if i < m {
                assert!(value.is_finite(), "entry ({i}, {j}) is {value}");
            } else {
                assert_eq!(value, -7., "the padding of column {j} is the caller's");
            }
        }
    }
}
