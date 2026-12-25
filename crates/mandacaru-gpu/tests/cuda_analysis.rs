//! CUDA-specific verification and quantitative CPU vs GPU analysis tests:
//! - Float64 cuBLAS DGEMM accuracy & consumer FP64 throughput comparison
//! - Multi-gate ansatz `rotate_chain` scaling (depth L = 1, 10, 40)
//! - Backend metadata (`backend()`, `supports_f64()`)

mod support;
use mandacaru_gpu::{Rotation, RotationF64, Target};
use num_complex::{Complex32, Complex64};
use std::time::Instant;
use support::{device, Draw};

#[test]
fn device_reports_backend_and_f64_capability() {
    let Some(dev) = device() else { return };
    #[cfg(target_os = "linux")]
    {
        assert_eq!(dev.backend(), "CUDA");
        assert!(dev.supports_f64());
    }
    #[cfg(target_os = "macos")]
    {
        assert_eq!(dev.backend(), "Metal");
        assert!(!dev.supports_f64());
    }
    println!(
        "GPU: {} ({}), supports_f64={}",
        dev.name(),
        dev.backend(),
        dev.supports_f64()
    );
}

#[test]
fn gemm_f64_matches_reference_when_supported() {
    let Some(dev) = device() else { return };
    if !dev.supports_f64() {
        return;
    }
    let (m, k, n) = (67, 83, 51);
    let (lda, ldb, ldc) = (72, 88, 72);
    let mut draw = Draw::new(101);
    let a: Vec<f64> = draw.vector(lda * k).into_iter().map(f64::from).collect();
    let b: Vec<f64> = draw.vector(ldb * n).into_iter().map(f64::from).collect();
    let c0: Vec<f64> = draw.vector(ldc * n).into_iter().map(f64::from).collect();
    let (alpha, beta) = (0.75f64, -0.5f64);

    let mut c = c0.clone();
    dev.gemm_f64(false, m, n, k, alpha, &a, lda, &b, ldb, beta, &mut c, ldc)
        .expect("gemm_f64 succeeds");

    let mut worst = 0.0f64;
    for j in 0..n {
        for i in 0..m {
            let mut sum = 0.0f64;
            for l in 0..k {
                sum += a[i + lda * l] * b[l + ldb * j];
            }
            let expected = alpha * sum + beta * c0[i + ldc * j];
            worst = worst.max((c[i + ldc * j] - expected).abs());
        }
        // Padding rows untouched.
        for i in m..ldc {
            assert_eq!(c[i + ldc * j], c0[i + ldc * j]);
        }
    }
    println!("gemm_f64 worst absolute error: {worst:e}");
    assert!(worst < 1e-12, "gemm_f64 error {worst:e}");
}

#[test]
fn f64_vs_f32_and_multigate_chain_timings() {
    let Some(dev) = device() else { return };
    if !dev.supports_f64() {
        return;
    }
    // Compare FP64 cuBLAS vs FP32 cuBLAS at N = 512, 1024, 2048.
    for n in [512usize, 1024, 2048] {
        let mut draw = Draw::new(17);
        let a32 = draw.vector(n * n);
        let b32 = draw.vector(n * n);
        let mut c32 = vec![0f32; n * n];
        let a64: Vec<f64> = a32.iter().copied().map(f64::from).collect();
        let b64: Vec<f64> = b32.iter().copied().map(f64::from).collect();
        let mut c64 = vec![0f64; n * n];

        // Warmup
        dev.gemm_f64(false, n, n, n, 1.0, &a64, n, &b64, n, 0.0, &mut c64, n)
            .unwrap();
        let t64 = (0..3)
            .map(|_| {
                let s = Instant::now();
                dev.gemm_f64(false, n, n, n, 1.0, &a64, n, &b64, n, 0.0, &mut c64, n)
                    .unwrap();
                s.elapsed().as_secs_f64()
            })
            .fold(f64::MAX, f64::min);

        let run32 = |c: &mut [f32]| {
            let mut jobs = [mandacaru_gpu::GemmJob {
                a: mandacaru_gpu::GemmOperand {
                    source: mandacaru_gpu::Source::Host(&a32),
                    rows: n,
                    columns: n,
                    leading: n,
                },
                transpose_a: false,
                b: mandacaru_gpu::GemmOperand {
                    source: mandacaru_gpu::Source::Host(&b32),
                    rows: n,
                    columns: n,
                    leading: n,
                },
                c: mandacaru_gpu::GemmResult {
                    target: mandacaru_gpu::Target::Host(c),
                    rows: n,
                    columns: n,
                    leading: n,
                },
                alpha: 1.0,
                beta: 0.0,
            }];
            dev.gemm_f32(&mut jobs).unwrap();
        };
        run32(&mut c32);
        let t32 = (0..3)
            .map(|_| {
                let s = Instant::now();
                run32(&mut c32);
                s.elapsed().as_secs_f64()
            })
            .fold(f64::MAX, f64::min);
        let flops = 2.0 * (n as f64).powi(3);
        println!(
            "CUDA GEMM {n}x{n}: FP32 {t32:.5} s ({:.1} GFLOPS), FP64 {t64:.5} s ({:.1} GFLOPS), FP32/FP64 ratio {:.1}x",
            flops / t32 / 1e9,
            flops / t64 / 1e9,
            t64 / t32
        );
    }

    // Measure multi-gate rotate_chain (depth 1, 10, 40) at 2^18 and 2^20 rows.
    let strings = vec![
        (0b0011u64, [0.25f32, 0.0]),
        (0b0101u64, [0.0, -0.125]),
        (0b1000u64, [-0.0625, 0.03125]),
        (0b1100u64, [0.125, -0.0625]),
    ];
    for q in [18usize, 20] {
        let rows = 1usize << q;
        let mut draw = Draw::new(29);
        let start: Vec<Complex32> = (0..rows)
            .map(|_| Complex32::new(draw.next(), draw.next()))
            .collect();
        for depth in [1usize, 10, 40] {
            let chain: Vec<Rotation<'_>> = (0..depth)
                .map(|g| Rotation {
                    flip: ((g as u64 % 15) + 1) | (1u64 << ((g % (q - 4)) + 4)),
                    strings: &strings,
                    linear: 0.05,
                    quadratic: -0.01,
                })
                .collect();
            let mut state = start.clone();
            dev.rotate_chain(Target::Host(&mut state), &chain).unwrap();
            let t = (0..3)
                .map(|_| {
                    state.copy_from_slice(&start);
                    let s = Instant::now();
                    dev.rotate_chain(Target::Host(&mut state), &chain).unwrap();
                    s.elapsed().as_secs_f64()
                })
                .fold(f64::MAX, f64::min);
            println!(
                "CUDA rotate_chain Q={q} (2^{q}={rows}) depth={depth:2}: {t:.5} s ({:.3} ms/gate)",
                t * 1e3 / depth as f64
            );
        }
    }
}

#[test]
fn f64_fft_poisson_rotate_and_overlap_match_reference() {
    let Some(dev) = device() else { return };
    if !dev.supports_f64() {
        return;
    }
    // 1. 3D FFT f64 round-trip + Poisson f64
    let shape = [8usize, 6, 10];
    let n: usize = shape.iter().product();
    let plan = dev.fft3_plan_f64(shape).unwrap().unwrap();
    let mut draw = Draw::new(55);
    let input: Vec<Complex64> = (0..n)
        .map(|_| Complex64::new(f64::from(draw.next()), f64::from(draw.next())))
        .collect();
    let mut rt = input.clone();
    dev.fft3_f64(&plan, &mut rt, false).unwrap();
    dev.fft3_f64(&plan, &mut rt, true).unwrap();
    let fft_err = rt
        .iter()
        .zip(&input)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    println!("fft3_f64 round-trip error: {fft_err:e}");
    assert!(fft_err < 1e-13, "fft3_f64 error {fft_err:e}");

    let kernel: Vec<Complex64> = (0..n)
        .map(|_| Complex64::new(f64::from(draw.next().abs()), 0.0))
        .collect();
    let mut solved = input.clone();
    dev.poisson_f64(&plan, &mut solved, &kernel).unwrap();
    let mut manual = input.clone();
    dev.fft3_f64(&plan, &mut manual, false).unwrap();
    for (v, k) in manual.iter_mut().zip(&kernel) {
        *v *= *k;
    }
    dev.fft3_f64(&plan, &mut manual, true).unwrap();
    let p_err = solved
        .iter()
        .zip(&manual)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    println!("poisson_f64 error: {p_err:e}");
    assert!(p_err < 1e-13, "poisson_f64 error {p_err:e}");

    // 2. rotate_chain_f64 & overlap_f64
    let rows = 1usize << 10;
    let flip = 0b0110u64;
    let strings = vec![
        (0b0011u64, [0.25f64, 0.0]),
        (0b0101u64, [0.0, -0.125]),
        (0b1000u64, [-0.0625, 0.03125]),
    ];
    let start: Vec<Complex64> = (0..rows)
        .map(|_| Complex64::new(f64::from(draw.next()), f64::from(draw.next())))
        .collect();
    let bra: Vec<Complex64> = (0..rows)
        .map(|_| Complex64::new(f64::from(draw.next()), f64::from(draw.next())))
        .collect();
    let (linear, quadratic) = (0.7f64, -0.35f64);
    let mut state = start.clone();
    dev.rotate_chain_f64(
        &mut state,
        &[RotationF64 {
            flip,
            strings: &strings,
            linear,
            quadratic,
        }],
    )
    .unwrap();
    let amp = |ket: usize| -> Complex64 {
        strings.iter().fold(Complex64::new(0.0, 0.0), |s, &(z, c)| {
            let sign = if (ket as u64 & z).count_ones() % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            s + Complex64::new(c[0], c[1]) * sign
        })
    };
    let mut rot_err = 0.0f64;
    for r in 0..rows {
        let q = r ^ flip as usize;
        let to_r = amp(q);
        let to_c = amp(r);
        let expected = start[r] + linear * (to_r * start[q]) + quadratic * (to_r * to_c * start[r]);
        rot_err = rot_err.max((state[r] - expected).norm());
    }
    println!("rotate_chain_f64 error: {rot_err:e}");
    assert!(rot_err < 1e-13, "rotate_chain_f64 error {rot_err:e}");

    let got = dev.overlap_f64(&bra, &start, flip, &strings).unwrap();
    let mut exp_ov = Complex64::new(0.0, 0.0);
    for r in 0..rows {
        let q = r ^ flip as usize;
        exp_ov += bra[r].conj() * amp(q) * start[q];
    }
    let ov_err = (Complex64::new(got[0], got[1]) - exp_ov).norm();
    println!("overlap_f64 error: {ov_err:e}");
    assert!(ov_err < 1e-12, "overlap_f64 error {ov_err:e}");
}
