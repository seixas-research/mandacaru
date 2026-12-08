use super::{CheckpointState, Checkpointing, QuantumProblem};
use mandacaru_algebra::Scalar;
use mandacaru_math::Result;

/// The `n x n` Hessian of `m` parameters (row-major) as the start for `n >= m`: the old block,
/// the identity for each appended parameter, no coupling between old and new.
pub(crate) fn extend_hessian<T: Scalar>(old: &[T], m: usize, n: usize) -> Vec<T> {
    let mut grown = vec![T::ZERO; n * n];
    for i in 0..n {
        if i < m {
            grown[i * n..i * n + m].copy_from_slice(&old[i * m..(i + 1) * m]);
        } else {
            grown[i * n + i] = T::ONE;
        }
    }
    grown
}
/// The INVERSE Hessian of `n` parameters without the one at `at`: the inverse of the reduced
/// Hessian, `H_ij - H_ia H_aj / H_aa` (a Schur complement, not the sub-block).
pub(crate) fn drop_parameter_of_inverse<T: Scalar>(old: &[T], n: usize, at: usize) -> Vec<T> {
    let keep: Vec<usize> = (0..n).filter(|&i| i != at).collect();
    let pivot = old[at * n + at];
    keep.iter()
        .flat_map(|&i| keep.iter().map(move |&j| (i, j)))
        .map(|(i, j)| {
            if pivot.mag() > T::TINY {
                old[i * n + j] - old[i * n + at] * old[at * n + j] / pivot
            } else {
                old[i * n + j]
            }
        })
        .collect()
}
/// The Hessian of `n` parameters without the one at `at`.
pub(crate) fn drop_parameter<T: Scalar>(old: &[T], n: usize, at: usize) -> Vec<T> {
    let keep: Vec<usize> = (0..n).filter(|&i| i != at).collect();
    keep.iter()
        .flat_map(|&i| keep.iter().map(move |&j| (i, j)))
        .map(|(i, j)| old[i * n + j])
        .collect()
}
/// Insert a new uncoupled parameter at index `at` into an `n x n` row-major curvature matrix,
/// yielding an `(n + 1) x (n + 1)` matrix with `1.0` on the new diagonal entry.
pub(crate) fn insert_hessian<T: Scalar>(old: &[T], n: usize, at: usize) -> Vec<T> {
    let m = n + 1;
    let mut grown = vec![T::ZERO; m * m];
    for i in 0..m {
        if i == at {
            grown[i * m + i] = T::ONE;
            continue;
        }
        let oi = if i > at { i - 1 } else { i };
        for j in 0..m {
            if j == at {
                continue;
            }
            let oj = if j > at { j - 1 } else { j };
            grown[i * m + j] = old[oi * n + oj];
        }
    }
    grown
}
/// Reset row and column `at` of an `n x n` row-major curvature matrix to the unit vector `e_at`,
/// keeping the remaining `(n - 1) x (n - 1)` block positive definite when replacing an operator.
pub(crate) fn reset_hessian_parameter<T: Scalar>(old: &[T], n: usize, at: usize) -> Vec<T> {
    let mut out = old.to_vec();
    for k in 0..n {
        out[at * n + k] = T::ZERO;
        out[k * n + at] = T::ZERO;
    }
    out[at * n + at] = T::ONE;
    out
}

/// One mid-run checkpoint: the ansatz and parameters so far, marked incomplete. `growth` says
/// whether `count` counts growth steps (ADAPT) or cost evaluations (a fixed ansatz).
pub(super) fn write_checkpoint<T: Scalar>(
    problem: &QuantumProblem<T>,
    plan: &Checkpointing<T>,
    indices: &[usize],
    parameters: &[T],
    product_form: bool,
    energy: T,
    growth: bool,
    count: usize,
    optimizer: &str,
    hessian: Option<&[T]>,
) -> Result<()> {
    (plan.write)(&CheckpointState {
        problem,
        indices,
        parameters,
        product_form,
        energy,
        growth,
        count,
        optimizer,
        hessian,
    })
}

#[cfg(test)]
mod hessian_tests {
    use super::{drop_parameter, drop_parameter_of_inverse, extend_hessian};
    #[test]
    fn dropping_a_parameter_from_an_inverse_gives_the_inverse_of_the_reduced_hessian() {
        // B = [[4, 1, 0.5], [1, 3, -0.4], [0.5, -0.4, 2]]; its inverse, then the inverse of B
        // without parameter 1, from the Schur complement.
        let b =
            nalgebra::DMatrix::from_row_slice(3, 3, &[4., 1., 0.5, 1., 3., -0.4, 0.5, -0.4, 2.]);
        let inverse = b.clone().try_inverse().unwrap();
        let row_major: Vec<f64> = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|ij| inverse[ij])
            .collect();
        let reduced = nalgebra::DMatrix::from_row_slice(2, 2, &[4., 0.5, 0.5, 2.])
            .try_inverse()
            .unwrap();
        let dropped = drop_parameter_of_inverse(&row_major, 3, 1);
        for (k, value) in dropped.iter().enumerate() {
            assert!((value - reduced[(k / 2, k % 2)]).abs() < 1e-12);
        }
    }
    #[test]
    fn a_grown_hessian_keeps_the_old_block_and_adds_the_identity() {
        let old = [2., 0.5, 0.5, 3.];
        assert_eq!(
            extend_hessian(&old, 2, 4),
            [2., 0.5, 0., 0., 0.5, 3., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.]
        );
        assert_eq!(extend_hessian(&old, 2, 2), old);
    }
    #[test]
    fn dropping_a_parameter_removes_its_row_and_column() {
        let h = [1., 2., 3., 2., 4., 5., 3., 5., 6.];
        assert_eq!(drop_parameter(&h, 3, 1), [1., 3., 3., 6.]);
        assert_eq!(drop_parameter(&h, 3, 0), [4., 5., 5., 6.]);
    }
}
