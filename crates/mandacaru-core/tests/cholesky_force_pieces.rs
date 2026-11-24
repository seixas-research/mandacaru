//! The algebra of `molecular::cholesky_force` (FF-3a and FF-4c of
//! `dev_plan/FACTORIZED_FORCES_PLAN.md`) on small dense matrices, before any grid: the pivot-side
//! pieces `(Z, C)` against the adjoint of `math::pivoted_cholesky` (the triangle convention, the
//! pair multiplicity), the derivative of `S^-1/2` against a difference of two overlaps, and the
//! Frechet map of an eigenvalue truncation against a difference of the truncated matrix.
use mandacaru_core::math::linalg::real_eigen;
use mandacaru_core::math::pivoted_cholesky::PivotedCholesky;
use mandacaru_core::molecular::cholesky_force::{frechet, inverse_root_adjoint, pivot_adjoint};
use mandacaru_core::molecular::double_factorized::LeafSplit;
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

/// The packed index of the pair `(p, q)`, `p >= q`.
fn pair(p: usize, q: usize) -> usize {
    p * (p + 1) / 2 + q
}

/// The `m x m` symmetric matrix of a packed vector.
fn unpack(v: &[f64], m: usize) -> DMatrix<f64> {
    DMatrix::from_fn(m, m, |p, q| v[pair(p.max(q), p.min(q))])
}

/// The row-major vector of an `m x m` matrix.
fn flat(x: &DMatrix<f64>) -> Vec<f64> {
    let m = x.nrows();
    (0..m * m).map(|k| x[(k / m, k % m)]).collect()
}

/// `(Z, C)` of `pivot_adjoint` against `PivotedCholesky::adjoint` of `M[a, l] = w_a Y_l[a]` (`w`
/// the pair multiplicity, 1 on the diagonal and 2 off it), for general (nonsymmetric `P`) leaf
/// densities `Y_l` over `m` orbitals: the columns `A[a, s] = w_a Z_s[a]`, the block equal.
#[test]
fn the_pivot_pieces_equal_the_adjoint_of_the_pivoted_cholesky() {
    let mut random = Random(0x5eed);
    let (m, r) = (3usize, 4usize);
    let n = m * (m + 1) / 2;
    let f = random.matrix(n, n);
    let w = &f * f.transpose();
    let pivots = [4, 0, 5, 2];
    let chol = PivotedCholesky::with_pivots(&w, &pivots[..r]).unwrap();
    let leaves = chol.factors();
    // Y_l: any symmetric matrices (not the leaves, so P is not symmetric).
    let y: Vec<DMatrix<f64>> = (0..r).map(|_| random.symmetric(m)).collect();
    let weight = |a: usize| {
        // The pair of the packed index `a`.
        let p = (0..m).find(|&p| pair(p, p) >= a).unwrap();
        let q = a - pair(p, 0);
        if p == q {
            1.
        } else {
            2.
        }
    };
    let packed = |x: &DMatrix<f64>, a: usize| {
        let p = (0..m).find(|&p| pair(p, p) >= a).unwrap();
        x[(p, a - pair(p, 0))]
    };
    let mut big_m = DMatrix::<f64>::zeros(n, r);
    for l in 0..r {
        for a in 0..n {
            big_m[(a, l)] = weight(a) * packed(&y[l], a);
        }
    }
    let reference = chol.adjoint(&big_m).unwrap();
    let y_columns = DMatrix::from_fn(m * m, r, |k, l| flat(&y[l])[k]);
    let a_columns = DMatrix::from_fn(m * m, r, |k, l| {
        flat(&unpack(leaves.column(l).as_slice(), m))[k]
    });
    let (z, c) = pivot_adjoint(chol.triangle(), &y_columns, &a_columns).unwrap();
    let mut worst_columns = 0f64;
    for s in 0..r {
        let z_s = DMatrix::from_fn(m, m, |p, q| z[(p * m + q, s)]);
        for a in 0..n {
            let expected = reference.columns[(a, s)];
            let got = weight(a) * packed(&z_s, a);
            worst_columns = worst_columns.max((expected - got).abs());
        }
    }
    let worst_block = (&c - &reference.block).amax();
    let scale = reference.block.amax().max(1.);
    println!(
        "[G-F3a pieces] columns {worst_columns:.2e}, block {worst_block:.2e} (scale {scale:.2e})"
    );
    assert!(worst_columns < 1e-10 * scale, "{worst_columns:.2e}");
    assert!(worst_block < 1e-10 * scale, "{worst_block:.2e}");
    assert!((&reference.block - reference.block.transpose()).amax() < 1e-12 * scale);
}

/// `sum G d(S^-1/2) = sum M dS` for a random positive definite `S` and a symmetric direction.
#[test]
fn the_inverse_root_adjoint_equals_a_difference_of_two_overlaps() {
    let mut random = Random(0xbeef);
    let m = 5;
    let a = random.matrix(m, m);
    let s = &a * a.transpose() + DMatrix::identity(m, m) * 0.5;
    let g = random.matrix(m, m);
    let e = random.symmetric(m);
    let adjoint = inverse_root_adjoint(&s, &g).unwrap();
    let inverse_root = |x: DMatrix<f64>| {
        let (values, u) = real_eigen(x).unwrap();
        let d = DMatrix::from_fn(m, m, |i, j| if i == j { values[i].powf(-0.5) } else { 0. });
        &u * d * u.transpose()
    };
    let h = 1e-5;
    let derivative = (inverse_root(&s + &e * h) - inverse_root(&s - &e * h)) / (2. * h);
    let numeric: f64 = g.component_mul(&derivative).sum();
    let analytic: f64 = adjoint.component_mul(&e).sum();
    println!("[G-F3a pieces] d(S^-1/2): analytic {analytic:.10e}, difference {numeric:.10e}");
    assert!(
        (numeric - analytic).abs() < 1e-8 * numeric.abs().max(1.),
        "{numeric:.10e} vs {analytic:.10e}"
    );
}

/// The Frechet map of the truncation to the `keep` largest eigenvalues in magnitude against the
/// difference of the truncated matrix of `A +- h E`, at a fixed kept set.
#[test]
fn the_frechet_map_equals_a_difference_of_the_truncated_matrix() {
    let mut random = Random(0xf00d);
    let n = 6;
    let a = random.symmetric(n);
    let e = random.symmetric(n);
    let keep = 3;
    // The `keep` largest eigenvalues in magnitude of the displaced matrix: the same kept set as
    // the reference one while no kept and dropped eigenvalue cross.
    let truncated = |x: &DMatrix<f64>| {
        let (values, vectors) = real_eigen(x.clone()).unwrap();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&p, &q| values[q].abs().total_cmp(&values[p].abs()));
        let mut out = DMatrix::<f64>::zeros(n, n);
        for &t in order.iter().take(keep) {
            let v = vectors.column(t);
            out += values[t] * &v * v.transpose();
        }
        out
    };
    let (values, vectors) = real_eigen(a.clone()).unwrap();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&p, &q| values[q].abs().total_cmp(&values[p].abs()));
    let mut kept = vec![false; n];
    for &t in order.iter().take(keep) {
        kept[t] = true;
    }
    let split = LeafSplit {
        sign: 1.,
        augmentation: false,
        values,
        vectors,
        kept: kept.clone(),
    };
    let h = 1e-6;
    let numeric = (truncated(&(&a + &e * h)) - truncated(&(&a - &e * h))) / (2. * h);
    let mut gap = f64::INFINITY;
    let analytic = frechet(&split, &e, &mut gap).unwrap();
    let worst = (&numeric - &analytic).amax();
    println!(
        "[G-F4c pieces] Frechet map: worst |difference - analytic| {worst:.2e}, gap {gap:.2e}"
    );
    assert!(gap > 1e-3, "the random spectrum has a gap");
    assert!(worst < 1e-7, "{worst:.2e}");
    // A truncation that keeps everything is the identity map.
    let mut all = split;
    all.kept = vec![true; n];
    assert!((frechet(&all, &e, &mut gap).unwrap() - &e).amax() < 1e-13);
}
