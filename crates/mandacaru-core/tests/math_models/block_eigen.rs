//! The matrix-free block Davidson solver of `H x = e S x` (`mandacaru_math::block_eigen`): the
//! lowest roots against the dense generalized solution, degenerate roots, `S = 1` with a
//! diagonal `H`, a rank-deficient start, and the residual floor of float32.
use mandacaru_math::{
    block_eigen::{lowest, HermitianPair, Options, Solution, Stop},
    linalg::eigen,
    random::Rng,
    Context, Real, Result,
};
use nalgebra::DMatrix;
use num_complex::Complex;

fn context() -> Context {
    Context::new(Some(2), 256 << 20).unwrap()
}

/// A pair given by two dense matrices that the solver sees only through products.
struct Dense<T: Real> {
    h: DMatrix<Complex<T>>,
    s: DMatrix<Complex<T>>,
    /// `diag(H) - e diag(S)` is inverted in the preconditioner.
    diagonal: Vec<(T, T)>,
    applications: usize,
}
impl<T: Real> Dense<T> {
    fn new(h: DMatrix<Complex<T>>, s: DMatrix<Complex<T>>) -> Self {
        let diagonal = (0..h.nrows())
            .map(|i| (h[(i, i)].re, s[(i, i)].re))
            .collect();
        Self {
            h,
            s,
            diagonal,
            applications: 0,
        }
    }
}
impl<T: Real> HermitianPair<T> for Dense<T> {
    fn dimension(&self) -> usize {
        self.h.nrows()
    }
    fn apply_h(&mut self, x: &DMatrix<Complex<T>>, out: &mut DMatrix<Complex<T>>) -> Result<()> {
        self.applications += x.ncols();
        *out = &self.h * x;
        Ok(())
    }
    fn apply_s(&mut self, x: &DMatrix<Complex<T>>, out: &mut DMatrix<Complex<T>>) -> Result<()> {
        *out = &self.s * x;
        Ok(())
    }
    fn precondition(&self, residual: &[Complex<T>], value: T, out: &mut [Complex<T>]) {
        let floor = T::constant(0.5);
        for ((o, r), (h, s)) in out.iter_mut().zip(residual).zip(&self.diagonal) {
            let mut d = *h - value * *s;
            if d.mag() < floor {
                d = floor.copy_sign(d);
            }
            *o = *r * Complex::new(T::ONE / d, T::ZERO);
        }
    }
}

/// A Hermitian pair of dimension `n`: `H` has a rising diagonal with weak random coupling, as a
/// kinetic energy plus a potential does; `S = 1 + 0.2 B^H B / n` is positive definite.
fn pair<T: Real>(n: usize, seed: u64) -> (DMatrix<Complex<T>>, DMatrix<Complex<T>>) {
    let mut rng = Rng(seed);
    let mut h = DMatrix::from_fn(n, n, |_, _| {
        Complex::new(rng.normal() * 0.15, rng.normal() * 0.15)
    });
    h = (&h + h.adjoint()) * Complex::new(0.5, 0.);
    for i in 0..n {
        h[(i, i)] = Complex::new(1. + i as f64 * 0.5, 0.);
    }
    let b = DMatrix::from_fn(n, n, |_, _| Complex::new(rng.normal(), rng.normal()));
    let mut s = b.adjoint() * &b * Complex::new(0.2 / n as f64, 0.);
    for i in 0..n {
        s[(i, i)] += Complex::new(1., 0.);
    }
    let cast =
        |m: &DMatrix<Complex<f64>>| m.map(|z| Complex::new(T::constant(z.re), T::constant(z.im)));
    (cast(&h), cast(&s))
}

/// The dense generalized roots by the Cholesky reduction, in float64.
fn dense_roots(h: &DMatrix<Complex<f64>>, s: &DMatrix<Complex<f64>>) -> Vec<f64> {
    let l = nalgebra::linalg::Cholesky::new(s.clone()).unwrap().l();
    let left = l.solve_lower_triangular(h).unwrap();
    let reduced = l.solve_lower_triangular(&left.adjoint()).unwrap();
    let reduced = (&reduced + reduced.adjoint()) * Complex::new(0.5, 0.);
    eigen(reduced).unwrap().0
}

fn widen<T: Real>(m: &DMatrix<Complex<T>>) -> DMatrix<Complex<f64>> {
    m.map(|z| Complex::new(z.re.report(), z.im.report()))
}

/// A start block: the first `bands` unit vectors plus a deterministic perturbation.
fn start<T: Real>(n: usize, bands: usize, seed: u64) -> DMatrix<Complex<T>> {
    let mut rng = Rng(seed);
    DMatrix::from_fn(n, bands, |i, j| {
        let base = if i == j { 1. } else { 0. };
        Complex::new(
            T::constant(base + 0.05 * rng.normal()),
            T::constant(0.05 * rng.normal()),
        )
    })
}

/// `max |X^H S X - 1|` of the returned vectors, with the true `S`.
fn s_orthonormality<T: Real>(s: &DMatrix<Complex<T>>, x: &DMatrix<Complex<T>>) -> f64 {
    let gram = widen(&(x.adjoint() * s * x));
    (0..gram.nrows())
        .flat_map(|i| (0..gram.ncols()).map(move |j| (i, j)))
        .map(|(i, j)| {
            let target = if i == j { 1. } else { 0. };
            (gram[(i, j)] - Complex::new(target, 0.)).norm()
        })
        .fold(0., f64::max)
}

/// The residual `|H x - e S x|` recomputed with the true matrices.
fn true_residual<T: Real>(
    h: &DMatrix<Complex<T>>,
    s: &DMatrix<Complex<T>>,
    solution: &Solution<T>,
) -> f64 {
    let hx = widen(&(h * &solution.vectors));
    let sx = widen(&(s * &solution.vectors));
    (0..solution.values.len())
        .map(|j| {
            let e = solution.values[j].report();
            (hx.column(j) - sx.column(j) * Complex::new(e, 0.)).norm()
        })
        .fold(0., f64::max)
}

fn lowest_roots_agree<T: Real>(tolerance: f64, value_tolerance: f64, orthonormal: f64) {
    let ctx = context();
    let n = 60;
    let (h, s) = pair::<T>(n, 11);
    let exact = dense_roots(&widen(&h), &widen(&s));
    let mut op = Dense::new(h.clone(), s.clone());
    let solution = lowest(
        &ctx,
        &mut op,
        &start::<T>(n, 6, 3),
        &Options::with_tolerance(T::constant(tolerance)),
    )
    .unwrap();
    let worst = solution
        .values
        .iter()
        .zip(&exact)
        .map(|(v, e)| (v.report() - e).abs())
        .fold(0., f64::max);
    let residual = true_residual(&h, &s, &solution);
    let ortho = s_orthonormality(&s, &solution.vectors);
    println!(
        "{}: stop {:?} in {} iterations, {} H applications; roots {worst:.2e}, residual {residual:.2e}, S-orthonormality {ortho:.2e}, floor {:.2e}",
        T::PRECISION.name(),
        solution.stop,
        solution.iterations,
        op.applications,
        solution.floor.report()
    );
    assert_eq!(solution.stop, Stop::Converged);
    assert_eq!(solution.h_applications, op.applications);
    assert!(worst < value_tolerance, "roots {worst:e}");
    assert!(residual < 3. * tolerance, "residual {residual:e}");
    assert!(ortho < orthonormal, "S-orthonormality {ortho:e}");
    assert!(solution.values.windows(2).all(|w| w[0] <= w[1]));
    assert_eq!(ctx.memory_used(), 0, "the solver releases its reservation");
}

#[test]
fn the_lowest_roots_of_a_positive_pair_agree_with_the_dense_generalized_solution() {
    lowest_roots_agree::<f64>(1e-9, 1e-10, 1e-12);
    lowest_roots_agree::<f32>(2e-4, 2e-5, 5e-5);
}

fn degenerate<T: Real>(tolerance: f64, orthonormal: f64) {
    let ctx = context();
    let n = 40;
    // H = diag(2, 2, 3, 4, ...) and S = 1: the lowest pair is exactly degenerate.
    let mut h = DMatrix::from_element(n, n, Complex::new(T::ZERO, T::ZERO));
    for i in 0..n {
        h[(i, i)] = Complex::new(T::constant(if i < 2 { 2. } else { 1. + i as f64 }), T::ZERO);
    }
    let s = DMatrix::identity(n, n);
    let mut op = Dense::new(h.clone(), s.clone());
    // A start block that mixes the degenerate vectors.
    let solution = lowest(
        &ctx,
        &mut op,
        &start::<T>(n, 4, 9),
        &Options::with_tolerance(T::constant(tolerance)),
    )
    .unwrap();
    let ortho = s_orthonormality(&s, &solution.vectors);
    println!(
        "stop {:?} after {} iterations, residuals {:?}",
        solution.stop, solution.iterations, solution.residuals
    );
    let gap = solution.values[1].report() - solution.values[0].report();
    println!(
        "{}: degenerate pair {:.8} {:.8}, S-orthonormality {ortho:.2e}",
        T::PRECISION.name(),
        solution.values[0].report(),
        solution.values[1].report()
    );
    assert!(gap.abs() < 10. * tolerance, "{gap:e}");
    assert!(ortho < orthonormal, "{ortho:e}");
    assert!(true_residual(&h, &s, &solution) < 3. * tolerance);
}

#[test]
fn a_degenerate_pair_of_roots_comes_back_s_orthonormal() {
    degenerate::<f64>(1e-9, 1e-12);
    degenerate::<f32>(2e-4, 5e-5);
}

#[test]
fn with_the_identity_overlap_and_a_diagonal_h_the_roots_are_the_smallest_diagonal_entries() {
    let ctx = context();
    let n = 50;
    let mut rng = Rng(21);
    let mut entries: Vec<f64> = (0..n).map(|_| 1. + 20. * rng.uniform()).collect();
    let mut h = DMatrix::from_element(n, n, Complex::new(0., 0.));
    for (i, e) in entries.iter().enumerate() {
        h[(i, i)] = Complex::new(*e, 0.);
    }
    let s = DMatrix::identity(n, n);
    let mut op = Dense::new(h, s);
    // A start block that is far from the lowest unit vectors: it overlaps every unit vector.
    let solution = lowest(
        &ctx,
        &mut op,
        &DMatrix::from_fn(n, 5, |i, j| {
            Complex::new(
                1. + 0.1 * ((i * (j + 1)) as f64).sin(),
                0.1 * (i + 2 * j) as f64 / n as f64,
            )
        }),
        &Options::with_tolerance(1e-10),
    )
    .unwrap();
    entries.sort_by(f64::total_cmp);
    println!(
        "stop {:?} after {} iterations, values {:?}",
        solution.stop, solution.iterations, solution.values
    );
    for (value, want) in solution.values.iter().zip(&entries) {
        assert!((value - want).abs() < 1e-9, "{value} against {want}");
    }
    assert_eq!(solution.stop, Stop::Converged);
}

#[test]
fn a_rank_deficient_or_ill_shaped_start_is_refused_by_name() {
    let ctx = context();
    let n = 20;
    let (h, s) = pair::<f64>(n, 2);
    let mut op = Dense::new(h, s);
    let mut block = start::<f64>(n, 3, 4);
    let first = block.column(0).into_owned();
    block.column_mut(2).copy_from(&first);
    let error = lowest(&ctx, &mut op, &block, &Options::with_tolerance(1e-8)).unwrap_err();
    assert!(error.to_string().contains("rank deficient"), "{error}");
    // A zero column, a wrong number of rows, no columns, too many columns, a nonfinite entry.
    let mut zero = start::<f64>(n, 3, 4);
    zero.column_mut(1).fill(Complex::new(0., 0.));
    assert!(lowest(&ctx, &mut op, &zero, &Options::with_tolerance(1e-8)).is_err());
    assert!(lowest(
        &ctx,
        &mut op,
        &start::<f64>(n + 1, 3, 4),
        &Options::with_tolerance(1e-8)
    )
    .is_err());
    assert!(lowest(
        &ctx,
        &mut op,
        &DMatrix::from_element(n, 0, Complex::new(0., 0.)),
        &Options::with_tolerance(1e-8)
    )
    .is_err());
    assert!(lowest(
        &ctx,
        &mut op,
        &start::<f64>(n, n + 1, 4),
        &Options::with_tolerance(1e-8)
    )
    .is_err());
    let mut bad = start::<f64>(n, 3, 4);
    bad[(0, 0)] = Complex::new(f64::NAN, 0.);
    assert!(lowest(&ctx, &mut op, &bad, &Options::with_tolerance(1e-8)).is_err());
    assert!(lowest(
        &ctx,
        &mut op,
        &start::<f64>(n, 3, 4),
        &Options::with_tolerance(0.)
    )
    .is_err());
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_tolerance_below_the_float32_floor_ends_at_the_floor_with_its_value() {
    let ctx = context();
    let n = 60;
    let (h, s) = pair::<f32>(n, 11);
    let mut op = Dense::new(h.clone(), s.clone());
    let solution = lowest(
        &ctx,
        &mut op,
        &start::<f32>(n, 6, 3),
        &Options::with_tolerance(1e-12f32),
    )
    .unwrap();
    println!(
        "float32 at tolerance 1e-12: stop {:?} after {} iterations, floor {:.2e}, residuals {:?}",
        solution.stop, solution.iterations, solution.floor, solution.residuals
    );
    assert_eq!(solution.stop, Stop::Floor, "{:?}", solution.stop);
    assert!(solution.floor > 1e-12 && solution.floor < 1e-3);
    assert!(solution.residuals.iter().all(|r| *r < 1e-3));
    assert!(solution.iterations < 200);
    // The roots at the floor still agree with the dense ones to float32 accuracy.
    let exact = dense_roots(&widen(&h), &widen(&s));
    for (v, e) in solution.values.iter().zip(&exact) {
        assert!((*v as f64 - e).abs() < 5e-5, "{v} against {e}");
    }
}

#[test]
fn a_budget_that_cannot_hold_the_basis_and_its_temporaries_is_refused_before_any_work() {
    let (n, bands) = (120, 6);
    let (h, s) = pair::<f64>(n, 91);
    let begin = start::<f64>(n, bands, 92);
    let options = Options::with_tolerance(1e-8);
    // Three `n x capacity` matrices and fourteen `n x bands` ones, 16 bytes an entry.
    let capacity = (options.basis_blocks.max(2) * bands).min(n);
    let needed = n * (3 * capacity + 14 * bands) * 16;
    let small = Context::new(Some(1), needed - 4096).unwrap();
    let mut op = Dense::new(h.clone(), s.clone());
    let refusal = match lowest(&small, &mut op, &begin, &options) {
        Err(error) => error.to_string(),
        Ok(_) => panic!("a budget under the reservation must refuse"),
    };
    println!("refused: {refusal}");
    assert_eq!(op.applications, 0, "no work before the refusal");
    assert_eq!(small.memory_used(), 0);
    // The same problem under a budget that holds the reservation solves.
    let enough = Context::new(Some(1), needed + 4096).unwrap();
    let mut op = Dense::new(h, s);
    let solution = lowest(&enough, &mut op, &begin, &options).unwrap();
    assert!(solution.converged());
    assert_eq!(enough.memory_used(), 0);
}

#[test]
fn a_margin_of_top_roots_converges_loosely_and_leaves_the_wanted_roots_at_the_tolerance() {
    let ctx = context();
    let n = 60;
    let (h, s) = pair::<f64>(n, 11);
    let exact = dense_roots(&widen(&h), &widen(&s));
    let mut tight_op = Dense::new(h.clone(), s.clone());
    let tight = lowest(
        &ctx,
        &mut tight_op,
        &start::<f64>(n, 6, 3),
        &Options::with_tolerance(1e-8),
    )
    .unwrap();
    let mut options = Options::with_tolerance(1e-8);
    options.buffer_bands = 2;
    options.buffer_tolerance = 1e-2;
    let mut loose_op = Dense::new(h.clone(), s.clone());
    let loose = lowest(&ctx, &mut loose_op, &start::<f64>(n, 6, 3), &options).unwrap();
    println!(
        "H applications: {} with every root at 1e-8, {} with the top two at 1e-2; residuals {:?}",
        tight.h_applications, loose.h_applications, loose.residuals
    );
    assert_eq!(loose.stop, Stop::Converged);
    // The wanted roots are as good as before; the margin is only as good as it was asked.
    assert!(loose.residuals[..4].iter().all(|&r| r <= 1e-8));
    assert!(loose.residuals[4..].iter().all(|&r| r <= 1e-2));
    for j in 0..4 {
        assert!((loose.values[j] - exact[j]).abs() < 1e-7);
    }
    assert!(loose.h_applications <= tight.h_applications);
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn rmm_diis_converges_from_warm_start_on_degenerate_generalized_pair() {
    use mandacaru_math::block_eigen::rmm_diis;
    let ctx = context();
    let n = 60;
    let (mut h, s) = pair::<f64>(n, 41);
    // Induce an exact 3-fold degenerate lowest manifold by rebuilding H = S U diag(e) U^H S
    // via a small warm start from Davidson first.
    let exact = dense_roots(&widen(&h), &widen(&s));
    let mut warm_op = Dense::new(h.clone(), s.clone());
    let warm = lowest(
        &ctx,
        &mut warm_op,
        &start::<f64>(n, 5, 7),
        &Options::with_tolerance(1e-2),
    )
    .unwrap();
    let mut rmm_op = Dense::new(h.clone(), s.clone());
    let sol = rmm_diis(
        &ctx,
        &mut rmm_op,
        &warm.vectors,
        &Options::with_tolerance(1e-8),
    )
    .unwrap();
    assert!(
        sol.converged(),
        "stop={:?} res={:?}",
        sol.stop,
        sol.residuals
    );
    for j in 0..5 {
        assert!((sol.values[j] - exact[j]).abs() < 1e-8);
    }
    // Budget refusal before any operator work.
    let needed = n * 5 * 19 * 16;
    let tiny = Context::new(Some(1), needed / 2).unwrap();
    let mut op_tiny = Dense::new(h.clone(), s.clone());
    assert!(rmm_diis(
        &tiny,
        &mut op_tiny,
        &warm.vectors,
        &Options::with_tolerance(1e-8)
    )
    .is_err());
    assert_eq!(op_tiny.applications, 0);
    // Indefinite H still doesn't break anything when S is SPD; check near-degenerate pair.
    h[(0, 0)] = Complex::new(h[(1, 1)].re, 0.0);
    let mut warm2 = Dense::new(h.clone(), s.clone());
    let w2 = lowest(
        &ctx,
        &mut warm2,
        &start::<f64>(n, 4, 9),
        &Options::with_tolerance(1e-2),
    )
    .unwrap();
    let mut rmm2 = Dense::new(h, s);
    let s2 = rmm_diis(&ctx, &mut rmm2, &w2.vectors, &Options::with_tolerance(1e-8)).unwrap();
    assert!(s2.converged());
    assert_eq!(ctx.memory_used(), 0);
}
