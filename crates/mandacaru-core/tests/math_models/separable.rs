use mandacaru_math::{
    linalg::real_eigen,
    separable::{eigenpair, eigenpair_in, Pencil},
    Context, Real,
};
use nalgebra::{ComplexField, DMatrix};

#[test]
fn separable_states_match_an_independent_dense_generalized_solve() {
    let ctx = Context::new(Some(1), 4 << 20).unwrap();
    for n in [3, 8, 29] {
        for rank in [1, 2, 3] {
            let diagonal: Vec<_> = (0..n).map(|i| 2. + i as f64 * 0.07).collect();
            let off = vec![-0.9; n - 1];
            let u = DMatrix::from_fn(n, rank, |i, j| {
                ((i + 1) as f64 * (j + 2) as f64).sin() * 0.12
            });
            let d = DMatrix::from_fn(rank, rank, |i, j| {
                if i == j {
                    (i as f64 - 1.) * 1.3
                } else {
                    0.07
                }
            });
            let q = DMatrix::from_fn(rank, rank, |i, j| {
                if i == j {
                    (i as f64 - 1.) * 0.3
                } else {
                    -0.03
                }
            });
            let t = DMatrix::from_fn(n, n, |i, j| {
                if i == j {
                    diagonal[i]
                } else if i.abs_diff(j) == 1 {
                    off[i.min(j)]
                } else {
                    0.
                }
            });
            let h = t + &u * &d * u.transpose();
            let s = DMatrix::identity(n, n) + &u * &q * u.transpose();
            let inverse_l = s.clone().cholesky().unwrap().l().try_inverse().unwrap();
            let (expected, _) = real_eigen(&inverse_l * &h * inverse_l.transpose()).unwrap();
            let projectors: Vec<_> = (0..n)
                .flat_map(|i| {
                    (0..rank).map({
                        let u = &u;
                        move |j| u[(i, j)]
                    })
                })
                .collect();
            let coupling: Vec<_> = (0..rank)
                .flat_map(|i| {
                    (0..rank).map({
                        let d = &d;
                        move |j| d[(i, j)]
                    })
                })
                .collect();
            let metric: Vec<_> = (0..rank)
                .flat_map(|i| {
                    (0..rank).map({
                        let q = &q;
                        move |j| q[(i, j)]
                    })
                })
                .collect();
            for (state, &level) in expected.iter().enumerate() {
                let solved = eigenpair(
                    &ctx,
                    Pencil {
                        diagonal: &diagonal,
                        off_diagonal: &off,
                        projectors: &projectors,
                        coupling: &coupling,
                        metric: &metric,
                        rank,
                    },
                    state,
                    true,
                )
                .unwrap();
                assert!(
                    (solved.energy - level).abs() < 2e-10,
                    "n={n}, rank={rank}, state={state}, got {} expected {level}",
                    solved.energy
                );
                let v = nalgebra::DVector::from_column_slice(
                    solved.vector.as_ref().unwrap().as_slice(),
                );
                assert!((v.dot(&(&s * &v)) - 1.).abs() < 1e-12);
                assert!((&h * &v - &s * &v * solved.energy).norm() < 3e-8);
                let values_only = eigenpair(
                    &ctx,
                    Pencil {
                        diagonal: &diagonal,
                        off_diagonal: &off,
                        projectors: &projectors,
                        coupling: &coupling,
                        metric: &metric,
                        rank,
                    },
                    state,
                    false,
                )
                .unwrap();
                assert_eq!(values_only.energy, solved.energy);
                assert!(values_only.vector.is_none());
            }
            assert_eq!(ctx.memory_used(), 0);
        }
    }
}

#[test]
fn radial_size_storage_is_linear_and_invalid_overlap_releases_the_budget() {
    let ctx = Context::new(Some(1), 3 << 20).unwrap();
    let n = 3000;
    let diagonal = vec![2.; n];
    let off = vec![-1.; n - 1];
    let u: Vec<_> = (0..n)
        .map(|i| ((i + 1) as f64 * 0.003).sin() / (n as f64).sqrt())
        .collect();
    let solve = |metric: &[f64]| {
        eigenpair(
            &ctx,
            Pencil {
                diagonal: &diagonal,
                off_diagonal: &off,
                projectors: &u,
                coupling: &[0.03],
                metric,
                rank: 1,
            },
            0,
            true,
        )
    };
    assert!(solve(&[0.2]).unwrap().energy > 0.);
    assert_eq!(ctx.memory_used(), 0);
    assert!(solve(&[-100.]).is_err());
    assert_eq!(ctx.memory_used(), 0);
    let tiny = Context::new(Some(1), 1024).unwrap();
    assert!(eigenpair(
        &tiny,
        Pencil {
            diagonal: &diagonal,
            off_diagonal: &off,
            projectors: &u,
            coupling: &[0.03],
            metric: &[0.2],
            rank: 1
        },
        0,
        false
    )
    .is_err());
    assert_eq!(tiny.memory_used(), 0);
}

#[test]
fn zero_rank_and_zero_coupling_include_exact_tridiagonal_poles() {
    let ctx = Context::new(Some(1), 1 << 20).unwrap();
    let diagonal = [2., 2., 2.];
    let off = [-1., -1.];
    for rank in [0, 1] {
        let u = vec![1.; 3 * rank];
        let zero = vec![0.; rank * rank];
        for (state, expected) in [2. - 2f64.sqrt(), 2., 2. + 2f64.sqrt()]
            .into_iter()
            .enumerate()
        {
            let result = eigenpair(
                &ctx,
                Pencil {
                    diagonal: &diagonal,
                    off_diagonal: &off,
                    projectors: &u,
                    coupling: &zero,
                    metric: &zero,
                    rank,
                },
                state,
                true,
            )
            .unwrap();
            assert!((result.energy - expected).abs() < 1e-11);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_separable_correction_can_cross_an_exact_tridiagonal_pole() {
    let ctx = Context::new(Some(1), 1 << 20).unwrap();
    for state in 0..3 {
        let result = eigenpair(
            &ctx,
            Pencil {
                diagonal: &[2., 2., 2.],
                off_diagonal: &[-1., -1.],
                projectors: &[0., 1., 0.],
                coupling: &[1.],
                metric: &[0.],
                rank: 1,
            },
            state,
            true,
        )
        .unwrap();
        assert!((result.energy - [1., 2., 4.][state]).abs() < 1e-10);
    }
}

/// The `state`-th pair of a radial operator on `n` nodes of spacing `h` with one projector.
fn radial<R: Real>(l: f64, h: f64, n: usize, coupling: f64, state: usize) -> (f64, Vec<f64>) {
    let ctx = Context::new(Some(1), 1 << 26).unwrap();
    let step = R::constant(h);
    let (mut diagonal, mut projector) = (Vec::new(), Vec::new());
    for i in 1..=n {
        let x = R::constant(i as f64) * step;
        diagonal.push(
            R::ONE / (step * step) - R::constant(3.) / (R::ONE + x)
                + R::constant(l * (l + 1.) / 2.) / (x * x),
        );
        projector.push(ComplexField::sqrt(step) * x * ComplexField::exp(-(x * x)));
    }
    let off = vec![R::constant(-0.5) / (step * step); n - 1];
    let pencil = Pencil {
        diagonal: diagonal.as_slice(),
        off_diagonal: off.as_slice(),
        projectors: projector.as_slice(),
        coupling: &[R::constant(coupling)],
        metric: &[R::constant(0.3)],
        rank: 1,
    };
    let out = eigenpair_in::<R>(&ctx, pencil, state, true).unwrap();
    let vector = out.vector.unwrap();
    (
        out.energy.report(),
        vector.as_slice().iter().map(|v| v.report()).collect(),
    )
}

/// On a fine radial grid the largest element is 2e4 to 2e5 Ha, so a float32 Sturm count alone
/// resolves an eigenvalue to 1e-3 Ha: the float32 pair is the Rayleigh quotient of its vector.
#[test]
fn float32_radial_pairs_follow_the_float64_ones() {
    for (l, h, n, coupling, state) in [
        (0., 0.01, 1200, 2., 0),
        (0., 0.005, 2400, -4., 0),
        (2., 0.005, 2400, 5., 0),
        (0., 0.01, 1200, 30., 1),
        (1., 0.01, 2000, 0.5, 2),
        (0., 0.0025, 4000, 3., 0),
    ] {
        let (wide, a) = radial::<f64>(l, h, n, coupling, state);
        let (narrow, b) = radial::<f32>(l, h, n, coupling, state);
        assert!((wide - narrow).abs() < 2e-4, "l={l} h={h}: {wide} {narrow}");
        let peak = a.iter().fold(0f64, |m, v| m.max(v.abs()));
        let gap = a
            .iter()
            .zip(&b)
            .fold(0f64, |m, (x, y)| m.max((x - y).abs()));
        assert!(gap < 2e-2 * peak, "l={l} h={h}: {}", gap / peak);
    }
}

/// Every level of the discrete Laplacian against its closed form `2 - 2 cos((k+1) pi/(n+1))`,
/// which the bisection has to bracket one index at a time.
fn laplacian_levels<R: Real>(tolerance: f64) {
    let ctx = Context::new(Some(1), 1 << 24).unwrap();
    let n = 60;
    let diagonal = vec![R::constant(2.); n];
    let off = vec![R::constant(-1.); n - 1];
    for state in 0..n {
        // Without projectors a float64 pencil goes to the tridiagonal kernel.
        let pencil = Pencil {
            diagonal: diagonal.as_slice(),
            off_diagonal: off.as_slice(),
            projectors: &[],
            coupling: &[],
            metric: &[],
            rank: 0,
        };
        let value = eigenpair_in::<R>(&ctx, pencil, state, false)
            .unwrap()
            .energy
            .report();
        let angle = std::f64::consts::PI * (state + 1) as f64 / (n + 1) as f64;
        let exact = 2. - 2. * angle.cos();
        assert!(
            (value - exact).abs() < tolerance,
            "state={state}: {value} {exact}"
        );
    }
}

#[test]
fn tridiagonal_levels_follow_the_discrete_laplacian() {
    laplacian_levels::<f64>(1e-10);
}

#[test]
fn float32_tridiagonal_levels_follow_the_discrete_laplacian() {
    laplacian_levels::<f32>(1e-5);
}

#[test]
fn disconnected_and_degenerate_tridiagonal_nodes_keep_their_inertia() {
    let ctx = Context::new(Some(1), 1 << 20).unwrap();
    for state in 0..4 {
        let result = eigenpair(
            &ctx,
            Pencil {
                diagonal: &[2.; 4],
                off_diagonal: &[0.; 3],
                projectors: &[1.; 4],
                coupling: &[1.],
                metric: &[0.],
                rank: 1,
            },
            state,
            true,
        )
        .unwrap();
        assert!(
            (result.energy - if state == 3 { 6. } else { 2. }).abs() < 1e-10,
            "state={state} energy={}",
            result.energy
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
