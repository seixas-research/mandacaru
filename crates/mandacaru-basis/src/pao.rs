//! Radial functions of the pseudo-atomic orbitals that need no dataset: the
//! quasi-Gaussian polarization shell and the polarization shape split off the
//! outermost orbital, with the radial quadrature they share. Each is formed in
//! the scalar of the tables it is given.
use super::invalid;
use mandacaru_math::{Real, Result};
use nalgebra::ComplexField;

/// Trapezoid `int y dx` on the increasing nodes `x`, in numpy's order.
pub fn trapezoid<R: Real>(x: &[R], y: &[R]) -> R {
    let two = R::constant(2.);
    x.windows(2)
        .zip(y.windows(2))
        .map(|(x, y)| (x[1] - x[0]) * (y[1] + y[0]) / two)
        .fold(-R::ZERO, |sum, term| sum + term)
}

/// `int R^2 r^2 dr` of a radial table.
pub fn radial_norm<R: Real>(r: &[R], values: &[R]) -> R {
    let density: Vec<R> = r.iter().zip(values).map(|(&r, &v)| v * v * r * r).collect();
    trapezoid(r, &density)
}

/// The quasi-Gaussian `exp(-alpha r^2) - (a - b r^2)` inside `r_cut`, zero
/// beyond, with `a = (1 + alpha r_c^2) exp(-alpha r_c^2)` and
/// `b = alpha exp(-alpha r_c^2)`: value and slope vanish at the cutoff.
pub fn quasi_gaussian<R: Real>(r: &[R], alpha: R, r_cut: R) -> Vec<R> {
    let decay = ComplexField::exp(-alpha * ComplexField::powi(r_cut, 2));
    let a = (R::ONE + alpha * ComplexField::powi(r_cut, 2)) * decay;
    let b = alpha * decay;
    r.iter()
        .map(|&x| {
            if x < r_cut {
                let r2 = x * x;
                ComplexField::exp(-alpha * r2) - (a - b * r2)
            } else {
                R::ZERO
            }
        })
        .collect()
}

fn unit_norm<R: Real>(table: &[R], values: Vec<R>) -> Result<Vec<R>> {
    let norm = ComplexField::sqrt(radial_norm(table, &values));
    if !(norm.is_finite_value() && norm > R::ZERO) {
        return Err(invalid(
            "a radial function with zero norm cannot be normalized",
        ));
    }
    Ok(values.into_iter().map(|v| v / norm).collect())
}

fn checked_table<R: Real>(table: &[R], what: &str) -> Result<()> {
    if table.len() < 4 || table.windows(2).any(|w| w[1] <= w[0]) || table[0] < R::ZERO {
        return Err(invalid(format!("{what} needs an increasing radial table")));
    }
    Ok(())
}

/// The polarization shell `R = r^l [exp(-r^2/r_char^2) - (a - b r^2)]` cut at
/// `r_cut`, normalized, on the dataset grid `table`.
pub fn polarization_radial<R: Real>(table: &[R], l: usize, r_cut: R, r_char: R) -> Result<Vec<R>> {
    checked_table(table, "a polarization shell")?;
    if !(r_cut.is_finite_value() && r_cut > R::ZERO && r_char.is_finite_value() && r_char > R::ZERO)
    {
        return Err(invalid("the polarization shell needs positive radii"));
    }
    let gaussian = quasi_gaussian(table, R::ONE / ComplexField::powi(r_char, 2), r_cut);
    unit_norm(
        table,
        table
            .iter()
            .zip(&gaussian)
            .map(|(&r, &g)| ComplexField::powi(r, l as i32) * g)
            .collect(),
    )
}

/// The polarization shape `r^power R_outer(r)`, normalized: it keeps the
/// channel's range and vanishes as `r^l` at the nucleus.
pub fn power_shape<R: Real>(table: &[R], outermost: &[R], power: usize) -> Result<Vec<R>> {
    checked_table(table, "a polarization shape")?;
    if outermost.len() != table.len() {
        return Err(invalid(
            "the outermost orbital must be tabulated on the grid",
        ));
    }
    unit_norm(
        table,
        table
            .iter()
            .zip(outermost)
            .map(|(&r, &v)| ComplexField::powi(r, power as i32) * v)
            .collect(),
    )
}
