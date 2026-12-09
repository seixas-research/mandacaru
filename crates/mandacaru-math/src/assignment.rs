//! Minimum-cost square assignment by augmenting paths and dual potentials.
use crate::{product, Context, Error, Real, Result};
use nalgebra::DMatrix;
/// The assignment of rows to columns of least total cost, with the dual potentials formed in the
/// precision `T` of the cost.
pub fn minimum<T: Real>(context: &Context, cost: &DMatrix<T>) -> Result<Vec<usize>> {
    let n = cost.nrows();
    if n != cost.ncols() || cost.iter().any(|v| !v.is_finite_value()) {
        return Err(Error::Invalid(
            "assignment needs a finite square cost matrix".into(),
        ));
    }
    let _memory = context.reserve(product(&[n + 1, 64])?)?;
    let infinity = T::constant(f64::INFINITY);
    let mut u = vec![T::ZERO; n + 1];
    let mut v = vec![T::ZERO; n + 1];
    let mut matched = vec![0; n + 1];
    let mut previous = vec![0; n + 1];
    for row in 1..=n {
        matched[0] = row;
        let mut column = 0;
        let mut distance = vec![infinity; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[column] = true;
            let row = matched[column];
            let mut delta = infinity;
            let mut next = 0;
            for j in 1..=n {
                if !used[j] {
                    let reduced = cost[(row - 1, j - 1)] - u[row] - v[j];
                    if reduced < distance[j] {
                        distance[j] = reduced;
                        previous[j] = column;
                    }
                    if distance[j] < delta {
                        delta = distance[j];
                        next = j;
                    }
                }
            }
            if !delta.is_finite_value() {
                return Err(Error::Invalid("assignment cost arithmetic overflow".into()));
            }
            for j in 0..=n {
                if used[j] {
                    u[matched[j]] += delta;
                    v[j] -= delta;
                } else {
                    distance[j] -= delta;
                }
            }
            column = next;
            if matched[column] == 0 {
                break;
            }
        }
        loop {
            let next = previous[column];
            matched[column] = matched[next];
            column = next;
            if column == 0 {
                break;
            }
        }
    }
    let mut result = vec![0; n];
    for column in 1..=n {
        result[matched[column] - 1] = column - 1;
    }
    Ok(result)
}
