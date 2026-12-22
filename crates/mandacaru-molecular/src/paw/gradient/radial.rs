//! Radial slopes of the functions the isolated PAW integrals evaluate: the
//! compensation potential, the long-range ionic potential, the local ionic
//! potential and the partial core densities. Each slope is the derivative of
//! the exact function the setup evaluates, branch by branch.
use mandacaru_math::smearing::Erfc;
use mandacaru_math::spline::Cubic;
use mandacaru_math::Real;
use mandacaru_paw::data::Species;
use mandacaru_paw::multipole::shape_potential_parts_in;
use std::f64::consts::PI;

/// `shape_potential_at(r, radius, l)` and its derivative with respect to `r`. The
/// potential is the sum of an interior part `in` (the charge inside `r`) and an
/// exterior part `out`; the shape function's own terms cancel in the slope,
/// which is `(-(l + 1) in + l out) / r`. Below `1e-12 radius` the slope of the
/// limit at that radius is returned (a p potential has a finite slope at the
/// center, every other one has none).
///
/// Generic in the scalar `R`: the arguments are in `R` and so is every step. For `R = f64` it is
/// the float64 routine, bit for bit.
pub fn potential_slope<R: Real>(r: R, radius: R, l: usize) -> (R, R) {
    let (inner, outer) = shape_potential_parts_in(r, radius, l);
    let up = R::constant((l + 1) as f64);
    if r >= radius {
        return (inner, -up * inner / r);
    }
    let floor = R::constant(1e-12) * radius;
    let r_eff = if r > floor { r } else { floor };
    let (inner_eff, outer_eff) = if r == r_eff {
        (inner, outer)
    } else {
        shape_potential_parts_in(r_eff, radius, l)
    };
    (
        inner + outer,
        (-up * inner_eff + R::constant(l as f64) * outer_eff) / r_eff,
    )
}

/// Gradient with respect to `delta` of `potential(|delta|) Y_lm(delta)`, the
/// potential of a compensation multipole at the origin.
pub fn multipole_gradient(radius: f64, l: usize, m: i32, delta: [f64; 3]) -> [f64; 3] {
    let r = delta.iter().map(|v| v * v).sum::<f64>().sqrt();
    let (value, slope) = potential_slope(r, radius, l);
    radial_gradient(value, slope, l, m, delta)
}
/// Gradient of `f(|delta|) Y_lm(delta)` for a radial function with the given
/// `value` and `slope` at `|delta|`.
///
/// Generic in the scalar `R`; for `R = f64` it is the float64 routine, bit for bit.
pub fn radial_gradient<R: Real>(value: R, slope: R, l: usize, m: i32, delta: [R; 3]) -> [R; 3] {
    let r = delta.iter().fold(R::ZERO, |sum, &v| sum + v * v).root();
    if r == R::ZERO && l == 1 {
        // On the center a p function `f(r) Y_1m` with `f ~ slope r` is the linear polynomial
        // `slope r Y_1m(r_hat)`: its gradient is `slope` times the harmonic of each axis, the same
        // limit from every side (the formula below has neither `r_hat` nor `grad Y` there).
        return std::array::from_fn(|axis| {
            let unit = std::array::from_fn(|i| if i == axis { R::ONE } else { R::ZERO });
            slope * mandacaru_math::angular::normalized(l, m, unit)
        });
    }
    let harmonic = mandacaru_math::angular::cartesian(l, m, delta);
    let angular = mandacaru_math::angular::cartesian_gradient(l, m, delta);
    let unit = if r > R::ZERO {
        delta.map(|v| v / r)
    } else {
        [R::ZERO; 3]
    };
    std::array::from_fn(|i| slope * unit[i] * harmonic + value * angular[i])
}

/// `long_range(charge, sigma, r)` of the setup and its derivative in `r`.
pub fn long_range_slope(charge: f64, sigma: f64, r: f64) -> f64 {
    long_range_slope_in::<f64>(charge, sigma, r)
}

/// [`long_range_slope`] in the scalar `R`. For `R = f64` it is `long_range_slope`, bit for bit.
pub fn long_range_slope_in<R: Erfc>(charge: R, sigma: R, r: R) -> R {
    if r < R::constant(1e-12) * sigma {
        return R::ZERO;
    }
    let x = r / (R::constant(2.).root() * sigma);
    let scale = R::constant(2.) / R::constant(PI).root();
    // x e^{-x^2} - sqrt(pi) / 2 erf(x), the difference of two nearly equal
    // series, summed directly for a small argument.
    let difference = if x < R::constant(0.02) {
        let x2 = x * x;
        x * x2
            * (R::constant(-2. / 3.)
                + x2 * (R::constant(2. / 5.)
                    + x2 * (R::constant(-1. / 7.) + x2 / R::constant(27.))))
    } else {
        x * (-x * x).exp() - R::constant(0.5) * R::constant(PI).root() * x.erf()
    };
    -charge * scale * difference / (r * r)
}

/// The slope of [`Species::local`] at `r`.
pub fn local_slope(species: &Species, r: f64) -> f64 {
    local_slope_in::<f64>(species, r)
}

/// [`local_slope`] in the scalar `R`: the table's entries and the charge are rounded once where
/// they are read. For `R = f64` it is `local_slope`, bit for bit.
pub fn local_slope_in<R: Real>(species: &Species, r: R) -> R {
    let knots = species.ionic.knots.as_slice();
    if r > R::constant(knots[knots.len() - 1]) {
        R::constant(species.charge) / (r * r)
    } else {
        species.ionic.value_slope_regular_in(r, 0).1
    }
}

/// The partial-core table as the grid sums it, and its slope: zero past the
/// last node, regular $a + b r^2$ continuation below the first and zero wherever
/// the value is clipped at 0.
pub fn core_slope(table: &Cubic, r: f64) -> (f64, f64) {
    core_slope_in::<f64>(table, r)
}

/// [`core_slope`] in the scalar `R`. For `R = f64` it is `core_slope`, bit for bit.
pub fn core_slope_in<R: Real>(table: &Cubic, r: R) -> (R, R) {
    let knots = table.knots.as_slice();
    if r > R::constant(knots[knots.len() - 1]) {
        return (R::ZERO, R::ZERO);
    }
    let (value, slope) = table.value_slope_regular_in(r, 0);
    if value <= R::ZERO {
        (R::ZERO, R::ZERO)
    } else {
        (value, slope)
    }
}
