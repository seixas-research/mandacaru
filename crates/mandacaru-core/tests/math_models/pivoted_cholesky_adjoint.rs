//! The derivative of a fixed-pivot pivoted Cholesky factorization (`math::pivoted_cholesky`),
//! gated on dense random positive semidefinite families against Romberg differences of the
//! factors themselves (any `M`), and the closed Nystrom form against the adjoint with
//! `M = Gamma L` and against a difference of an independently computed approximant.
use mandacaru_math::{
    pivoted_cholesky::nystrom_gradient, pivoted_cholesky::PivotGradient,
    pivoted_cholesky::PivotedCholesky,
};
use nalgebra::DMatrix;

/// Deterministic uniform numbers in `[-1, 1)` (splitmix64).
struct Random(u64);
impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        2. * ((z >> 11) as f64 / (1u64 << 53) as f64) - 1.
    }
    fn matrix(&mut self, rows: usize, cols: usize) -> DMatrix<f64> {
        DMatrix::from_fn(rows, cols, |_, _| self.next())
    }
    fn symmetric(&mut self, n: usize) -> DMatrix<f64> {
        let a = self.matrix(n, n);
        (&a + a.transpose()) * 0.5
    }
}

/// `W(x) = F(x) F(x)^T`, `F = F0 + x F1 + x^2 F2` (`n x q`): positive semidefinite for every
/// `x`, of rank `q`, smooth.
struct Family {
    f: [DMatrix<f64>; 3],
}
impl Family {
    fn new(random: &mut Random, n: usize, q: usize) -> Self {
        Self {
            f: [
                random.matrix(n, q),
                random.matrix(n, q) * 0.5,
                random.matrix(n, q) * 0.25,
            ],
        }
    }
    fn at(&self, x: f64) -> DMatrix<f64> {
        let f = &self.f[0] + &self.f[1] * x + &self.f[2] * (x * x);
        &f * f.transpose()
    }
    /// `dW/dx`, analytically.
    fn derivative(&self, x: f64) -> DMatrix<f64> {
        let f = &self.f[0] + &self.f[1] * x + &self.f[2] * (x * x);
        let d = &self.f[1] + &self.f[2] * (2. * x);
        &d * f.transpose() + &f * d.transpose()
    }
}

/// The pivots a fresh pivoted Cholesky of `w` picks (largest residual diagonal), `r` of them.
fn greedy_pivots(w: &DMatrix<f64>, r: usize) -> Vec<usize> {
    let n = w.nrows();
    let mut residual: Vec<f64> = (0..n).map(|i| w[(i, i)]).collect();
    let mut columns: Vec<Vec<f64>> = Vec::new();
    let mut pivots = Vec::new();
    for _ in 0..r {
        let pivot = (0..n)
            .filter(|i| !pivots.contains(i))
            .max_by(|&a, &b| residual[a].total_cmp(&residual[b]))
            .unwrap();
        let mut column: Vec<f64> = (0..n).map(|i| w[(i, pivot)]).collect();
        for previous in &columns {
            for i in 0..n {
                column[i] -= previous[i] * previous[pivot];
            }
        }
        let scale = residual[pivot].sqrt();
        for v in &mut column {
            *v /= scale;
        }
        for i in 0..n {
            residual[i] -= column[i] * column[i];
        }
        columns.push(column);
        pivots.push(pivot);
    }
    pivots
}

/// The derivative of `f` at `x` by Romberg extrapolation of central differences (steps `h`,
/// `h/2`, `h/4`, `h/8`: error of order `h^8`).
fn romberg(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    let mut table: Vec<Vec<f64>> = Vec::new();
    for k in 0..4 {
        let step = h / f64::from(1 << k);
        let mut row = vec![(f(x + step) - f(x - step)) / (2. * step)];
        for j in 1..=k {
            let factor = 4f64.powi(j as i32);
            row.push((factor * row[j - 1] - table[k - 1][j - 1]) / (factor - 1.));
        }
        table.push(row);
    }
    table[3][3]
}

fn dot(a: &DMatrix<f64>, b: &DMatrix<f64>) -> f64 {
    a.component_mul(b).sum()
}

/// `<columns, dW[:,S]> - <block, dW_SS>` for a symmetric `dW`.
fn contract(gradient: &PivotGradient, pivots: &[usize], d: &DMatrix<f64>) -> f64 {
    let columns = DMatrix::from_fn(d.nrows(), pivots.len(), |i, s| d[(i, pivots[s])]);
    let block = DMatrix::from_fn(pivots.len(), pivots.len(), |a, b| d[(pivots[a], pivots[b])]);
    dot(&gradient.columns, &columns) - dot(&gradient.block, &block)
}

/// The symmetric `G` with `<G, dW> = <columns, dW[:,S]> - <block, dW_SS>` for every symmetric
/// `dW`: the gauge-free form of the differential, comparable between pivot orders.
fn scatter(gradient: &PivotGradient, pivots: &[usize], n: usize) -> DMatrix<f64> {
    let mut g = DMatrix::<f64>::zeros(n, n);
    for (s, &p) in pivots.iter().enumerate() {
        for i in 0..n {
            g[(i, p)] += gradient.columns[(i, s)];
        }
    }
    for (a, &pa) in pivots.iter().enumerate() {
        for (b, &pb) in pivots.iter().enumerate() {
            g[(pa, pb)] -= gradient.block[(a, b)];
        }
    }
    (&g + g.transpose()) * 0.5
}

/// `(n, rank q of W, number of pivots r)`: `r < q` leaves a nonzero Schur residual, `r = q`
/// an exact factorization, `r = n` a full-rank one.
const CASES: [(usize, usize, usize); 6] = [
    (9, 7, 4),
    (12, 9, 7),
    (8, 16, 8),
    (15, 6, 6),
    (6, 4, 1),
    (11, 10, 9),
];
const X0: f64 = 0.3;

#[test]
fn the_adjoint_of_the_fixed_pivot_factors_matches_a_difference_for_any_m() {
    let mut random = Random(11);
    let mut worst = 0f64;
    for (n, q, r) in CASES {
        let family = Family::new(&mut random, n, q);
        let pivots = greedy_pivots(&family.at(X0), r);
        let m = random.matrix(n, r);
        let reference = PivotedCholesky::with_pivots(&family.at(X0), &pivots).unwrap();
        // The gauge: L[S,:] = T, and L L^T is the Nystrom approximant.
        for (a, &p) in pivots.iter().enumerate() {
            for b in 0..r {
                assert!((reference.factors()[(p, b)] - reference.triangle()[(a, b)]).abs() < 1e-12);
            }
        }
        let adjoint = reference.adjoint(&m).unwrap();
        assert_eq!(adjoint.columns.shape(), (n, r));
        assert_eq!(adjoint.block.shape(), (r, r));
        let analytic = contract(&adjoint, &pivots, &family.derivative(X0));
        let energy = |x: f64| {
            let factors = PivotedCholesky::with_pivots(&family.at(x), &pivots).unwrap();
            dot(&m, factors.factors())
        };
        let difference = romberg(energy, X0, 0.02);
        let error = (analytic - difference).abs() / difference.abs().max(1e-3);
        println!("[adjoint] n {n} q {q} r {r}: adjoint {analytic:.12e} difference {difference:.12e} relative error {error:.2e}");
        worst = worst.max(error);
        assert!(error < 1e-9, "n {n} q {q} r {r}: {error:.3e}");
    }
    println!("[adjoint] worst relative error {worst:.2e}");
}

/// `W[:,S] W_SS^-1 W[S,:]` by a general (LU) solve: no Cholesky factor.
fn nystrom(w: &DMatrix<f64>, pivots: &[usize]) -> DMatrix<f64> {
    let columns = DMatrix::from_fn(w.nrows(), pivots.len(), |i, s| w[(i, pivots[s])]);
    let block = DMatrix::from_fn(pivots.len(), pivots.len(), |a, b| w[(pivots[a], pivots[b])]);
    &columns * block.lu().solve(&columns.transpose()).unwrap()
}

#[test]
fn the_nystrom_closed_form_equals_the_adjoint_of_gamma_l_and_the_difference_of_the_approximant() {
    let mut random = Random(23);
    let mut worst_form = 0f64;
    let mut worst_difference = 0f64;
    for (n, q, r) in CASES {
        let family = Family::new(&mut random, n, q);
        let w = family.at(X0);
        let pivots = greedy_pivots(&w, r);
        // Indefinite: the signed forms of a two-body density.
        let gamma = random.symmetric(n);
        let factors = PivotedCholesky::with_pivots(&w, &pivots).unwrap();
        let reference =
            (factors.factors() * factors.factors().transpose() - nystrom(&w, &pivots)).amax();
        assert!(
            reference < 1e-11,
            "L L^T is the Nystrom approximant: {reference:.3e}"
        );
        let adjoint = factors.adjoint(&(&gamma * factors.factors())).unwrap();
        let closed = nystrom_gradient(&w, &pivots, &gamma).unwrap();
        let scale = adjoint.columns.amax().max(adjoint.block.amax()).max(1.);
        let columns = (&adjoint.columns - &closed.columns).amax() / scale;
        let block = (&adjoint.block - &closed.block).amax() / scale;
        println!("[closed form] n {n} q {q} r {r}: closed form against adjoint(Gamma L): columns {columns:.2e} block {block:.2e}");
        worst_form = worst_form.max(columns).max(block);
        assert!(
            columns < 1e-12 && block < 1e-12,
            "n {n} q {q} r {r}: {columns:.3e} {block:.3e}"
        );
        // The closed form against a difference of E2(x) = <Gamma, Nystrom(W(x))> / 2.
        let analytic = contract(&closed, &pivots, &family.derivative(X0));
        let difference = romberg(
            |x| 0.5 * dot(&gamma, &nystrom(&family.at(x), &pivots)),
            X0,
            0.02,
        );
        let error = (analytic - difference).abs() / difference.abs().max(1e-3);
        println!("[closed form] n {n} q {q} r {r}: closed form {analytic:.12e} difference {difference:.12e} relative error {error:.2e}");
        worst_difference = worst_difference.max(error);
        assert!(error < 1e-9, "n {n} q {q} r {r}: {error:.3e}");
    }
    println!("[closed form] worst closed-form against adjoint {worst_form:.2e}, against difference {worst_difference:.2e}");
}

#[test]
fn the_gradient_of_gamma_l_does_not_depend_on_the_order_of_the_pivots() {
    let mut random = Random(37);
    let (n, q, r) = (12, 9, 6);
    let family = Family::new(&mut random, n, q);
    let w = family.at(X0);
    let pivots = greedy_pivots(&w, r);
    let gamma = random.symmetric(n);
    let reference = PivotedCholesky::with_pivots(&w, &pivots).unwrap();
    let reference_adjoint = reference.adjoint(&(&gamma * reference.factors())).unwrap();
    let reference_gradient = scatter(&reference_adjoint, &pivots, n);
    let reference_closed = nystrom_gradient(&w, &pivots, &gamma).unwrap();
    let orders: [Vec<usize>; 3] = [
        pivots.iter().rev().copied().collect(),
        (0..r).map(|s| pivots[(s + 2) % r]).collect(),
        [1, 4, 0, 5, 3, 2].iter().map(|&s| pivots[s]).collect(),
    ];
    let mut worst = 0f64;
    for order in &orders {
        let permuted = PivotedCholesky::with_pivots(&w, order).unwrap();
        // The gauge changes, the approximant does not.
        let approximant = (permuted.factors() * permuted.factors().transpose()
            - reference.factors() * reference.factors().transpose())
        .amax();
        let adjoint = permuted.adjoint(&(&gamma * permuted.factors())).unwrap();
        let gradient = scatter(&adjoint, order, n);
        let scale = reference_gradient.amax().max(1.);
        let adjoint_gap = (&gradient - &reference_gradient).amax() / scale;
        // The closed form's column `s` of this order is the column of the same pivot in the
        // reference order.
        let closed = nystrom_gradient(&w, order, &gamma).unwrap();
        let mut closed_gap = 0f64;
        for (s, &p) in order.iter().enumerate() {
            let at = pivots.iter().position(|&x| x == p).unwrap();
            for i in 0..n {
                closed_gap = closed_gap
                    .max((closed.columns[(i, s)] - reference_closed.columns[(i, at)]).abs());
            }
        }
        let closed_scale = reference_closed.columns.amax().max(1.);
        closed_gap /= closed_scale;
        println!("[closed form] pivot order {order:?}: approximant {approximant:.2e}, adjoint gradient {adjoint_gap:.2e}, closed-form columns {closed_gap:.2e}");
        worst = worst.max(approximant).max(adjoint_gap).max(closed_gap);
        assert!(approximant < 1e-11 && adjoint_gap < 1e-12 && closed_gap < 1e-12);
    }
    println!("[closed form] worst permutation gap {worst:.2e}");
}

#[test]
fn a_lost_pivot_a_repeated_pivot_and_a_misshapen_input_are_refused_by_name() {
    let degenerate = DMatrix::from_row_slice(2, 2, &[1., 1., 1., 1.]);
    let lost = PivotedCholesky::with_pivots(&degenerate, &[0, 1]).unwrap_err();
    assert!(lost.to_string().contains("not positive definite"), "{lost}");
    let w = DMatrix::from_row_slice(3, 3, &[2., 0.5, 0.1, 0.5, 2., 0.2, 0.1, 0.2, 2.]);
    for pivots in [vec![0, 0], vec![0, 3], vec![]] {
        let error = PivotedCholesky::with_pivots(&w, &pivots).unwrap_err();
        assert!(error.to_string().contains("pivot"), "{pivots:?}: {error}");
    }
    let asymmetric = DMatrix::from_row_slice(2, 2, &[2., 1., 0., 2.]);
    assert!(PivotedCholesky::with_pivots(&asymmetric, &[0])
        .unwrap_err()
        .to_string()
        .contains("symmetric"));
    let factors = PivotedCholesky::with_pivots(&w, &[0, 2]).unwrap();
    assert!(factors
        .adjoint(&DMatrix::zeros(3, 3))
        .unwrap_err()
        .to_string()
        .contains("N x r"));
    assert!(nystrom_gradient(&w, &[0, 1], &DMatrix::zeros(2, 2))
        .unwrap_err()
        .to_string()
        .contains("one order"));
}
