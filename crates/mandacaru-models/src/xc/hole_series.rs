//! The screened exchange hole's quadrature as a Taylor tensor in its two nonlinear parameters.
//!
//! The integrand of the screened hole is `K0(y) + A K3(y) + B K5(y)` times `erfc(nu y)`, with
//! `A = 1 + f t` and `B = -0.0519557 + eg t` the (cheap) reduced-gradient functions and `K0`,
//! `K3`, `K5` depending on the point only through `nu` and `hs`: every derivative of the
//! integrand along `hs` is `(-y^2)^i` times the integrand and every derivative along `nu` is
//! `y^j` times a derivative of `erfc`, so the whole Taylor tensor of the integral in `(nu, hs)`
//! up to a total order costs one pass of plain-arithmetic quadrature, once per `(nu, hs)`
//! (memoized: the same grid point asks for it at every direction of the excited-state gradient).
//! The integral along any curve (or any nest of tangent slots) is then the polynomial of that
//! tensor in the arithmetic of the curve, in place of the quadrature carried through the tangent
//! arithmetic node by node. The quadrature is in `f32` or `f64` as the arithmetic of the curve.
use super::*;
use std::cell::RefCell;
use std::collections::HashMap;

const Q: f64 = 0.57786348;
const C: f64 = 9. / (4. * 1.0161144);
/// The highest total order of the tensor: the third derivative of the energy along a curve takes
/// order 3 (a slope and the `t^2` coefficient), the fourth (the Hessian's `t` and `t^2`) order 4.
pub(super) const TOP: usize = 4;
const ENTRIES: usize = 15;
/// The memo is dropped when it holds more tensors than this (a pure function of its key: the
/// result does not depend on what the memo holds).
const MEMO_LIMIT: usize = 1 << 18;

type Tensor<B> = [[B; ENTRIES]; 3];
type Key = (u64, u64, u8);

/// A plain arithmetic the quadrature runs in, with the memo of its own tensors.
pub(super) trait Plain: Scalar {
    fn memo<R>(f: impl FnOnce(&mut HashMap<Key, Tensor<Self>>) -> R) -> R;
}
macro_rules! plain {
    ($t:ty) => {
        impl Plain for $t {
            fn memo<R>(f: impl FnOnce(&mut HashMap<Key, Tensor<Self>>) -> R) -> R {
                thread_local! {
                    static MEMO: RefCell<HashMap<Key, Tensor<$t>>> = RefCell::new(HashMap::new());
                }
                MEMO.with(|m| f(&mut m.borrow_mut()))
            }
        }
    };
}
plain!(f64);
plain!(f32);

/// The position of the `(i, j)` derivative, `i + j <= TOP`.
const fn index(i: usize, j: usize) -> usize {
    5 * i - i * i.saturating_sub(1) / 2 + j
}

/// The tensors at one node `y`: for each family the `1 / (i! j!)` times the `i`-th derivative
/// along `hs` and `j`-th along `nu` of its integrand.
fn at<B: Plain>(nu0: f64, hs0: f64, order: usize, y: f64) -> Tensor<B> {
    let k = B::constant;
    let y = k(y);
    let y2 = y * y;
    let z = k(nu0) * y;
    let ex = (-(z * z)).exp();
    let hs = k(hs0);
    let p = k(Q) + hs;
    let eh = (-(hs * y2)).exp();
    let epy = (-(p * y2)).exp();
    // Beyond `y = 1` the bracket `-y^2 / (c + y^2) - expm1(-q y^2)` is a difference of two
    // numbers of order one that is of order `c / y^2`: its equal form `(c - (c + y^2) e^(-q y^2))
    // / (c + y^2)` does not lose the digits that the high derivatives (`y^8` times it) need.
    let bracket = if y2.re() > 1. {
        (k(C) - (k(C) + y2) * (-(k(Q) * y2)).exp()) / (k(C) + y2)
    } else {
        -y2 / (k(C) + y2) - (-(k(Q) * y2)).exp_m1()
    };
    let long = -k(1.0161144) / y * eh * bracket;
    let bases = [
        long + y * epy * k(-0.37170836),
        k(-0.077215461) * y * y2 * epy,
        y * y2 * y2 * epy,
    ];
    let two = k(2. / PI.sqrt());
    let derivative = [
        z.erfc(),
        -(two * ex),
        two * (k(2.) * z) * ex,
        -(two * (k(4.) * z * z - k(2.)) * ex),
        two * (k(8.) * z * z * z - k(12.) * z) * ex,
    ];
    let mut out = [[k(0.); ENTRIES]; 3];
    let factorial = [1., 1., 2., 6., 24.];
    let mut hole = k(1.);
    let mut y_power = [k(1.); TOP + 1];
    for j in 1..=TOP {
        y_power[j] = y_power[j - 1] * y;
    }
    for i in 0..=TOP {
        for j in 0..=(TOP - i) {
            if i + j > order {
                continue;
            }
            let w = hole * derivative[j] * y_power[j] / k(factorial[i] * factorial[j]);
            for (family, base) in bases.iter().enumerate() {
                out[family][index(i, j)] = w * *base;
            }
        }
        hole = hole * -y2;
    }
    out
}

fn add<B: Plain>(a: &Tensor<B>, b: &Tensor<B>) -> Tensor<B> {
    let mut out = *a;
    for (row, other) in out.iter_mut().zip(b) {
        for (x, y) in row.iter_mut().zip(other) {
            *x = *x + *y;
        }
    }
    out
}

fn panel<B: Plain>(
    nu0: f64,
    hs0: f64,
    order: usize,
    lo: f64,
    hi: f64,
    depth: usize,
    budget: &mut usize,
) -> Result<Tensor<B>> {
    static LOW: std::sync::OnceLock<[(f64, f64); 16]> = std::sync::OnceLock::new();
    static HIGH: std::sync::OnceLock<[(f64, f64); 32]> = std::sync::OnceLock::new();
    if *budget == 0 {
        return Err(invalid("screened exchange quadrature budget exhausted"));
    }
    *budget -= 1;
    let mid = 0.5 * (lo + hi);
    let half = 0.5 * (hi - lo);
    // The sums and the sums of the magnitudes of their terms: an entry that cancels cannot agree
    // closer than the rounding of the terms it adds.
    let eval = |nodes: &[(f64, f64)]| {
        nodes.iter().fold(
            (
                [[B::constant(0.); ENTRIES]; 3],
                [[B::constant(0.); ENTRIES]; 3],
            ),
            |(sum, magnitude), &(x, w)| {
                let node = at::<B>(nu0, hs0, order, mid + half * x);
                let weight = B::constant(w * half);
                let (mut next, mut mag) = (sum, magnitude);
                for ((row, size), add_row) in next.iter_mut().zip(mag.iter_mut()).zip(&node) {
                    for ((s, m), a) in row.iter_mut().zip(size.iter_mut()).zip(add_row) {
                        *s = *s + weight * *a;
                        let term = weight * *a;
                        *m = *m + if term.re() < 0. { -term } else { term };
                    }
                }
                (next, mag)
            },
        )
    };
    let (coarse, _) = eval(LOW.get_or_init(super::hybrid::gauss_nodes::<16>));
    let (fine, magnitude) = eval(HIGH.get_or_init(super::hybrid::gauss_nodes::<32>));
    let good = coarse
        .iter()
        .zip(fine.iter())
        .zip(magnitude.iter())
        .all(|((c, f), m)| {
            c.iter().zip(f).zip(m).all(|((a, b), size)| {
                (a.re() - b.re()).abs()
                    <= B::QUADRATURE_ABSOLUTE
                        + B::QUADRATURE_RELATIVE * b.re().abs()
                        + 64. * B::ROUNDING * size.re()
            })
        });
    if good {
        return Ok(fine);
    }
    if depth >= 16 {
        return Err(invalid("screened exchange quadrature did not converge"));
    }
    let left = panel::<B>(nu0, hs0, order, lo, mid, depth + 1, budget)?;
    let right = panel::<B>(nu0, hs0, order, mid, hi, depth + 1, budget)?;
    Ok(add(&left, &right))
}

fn tensor<B: Plain>(nu0: f64, hs0: f64, order: usize) -> Result<Tensor<B>> {
    let key = (nu0.to_bits(), hs0.to_bits(), order as u8);
    if let Some(found) = B::memo(|m| m.get(&key).copied()) {
        return Ok(found);
    }
    let maximum = 8.5 / nu0;
    if !maximum.is_finite() {
        return Err(invalid("screened exchange integration range overflows"));
    }
    let mut sum = [[B::constant(0.); ENTRIES]; 3];
    let (mut low, mut high) = (0., maximum.min(1.));
    let mut budget = 16384;
    while low < maximum {
        sum = add(
            &sum,
            &panel::<B>(nu0, hs0, order, low, high, 0, &mut budget)?,
        );
        low = high;
        high = (2. * high).min(maximum);
    }
    B::memo(|m| {
        if m.len() >= MEMO_LIMIT {
            m.clear();
        }
        m.insert(key, sum);
    });
    Ok(sum)
}

/// The integral over `y` of `(K0 + a K3 + b K5) erfc(nu y)` of the screened hole, as the Taylor
/// polynomial of its quadrature in `nu` and `hs` in the arithmetic of the arguments, to the
/// total `order` (at most [`TOP`]) the arithmetic can hold.
pub(super) fn screened_integral<S: Scalar, const N: usize>(
    nu: Jet<S, N>,
    hs: Jet<S, N>,
    a: Jet<S, N>,
    b: Jet<S, N>,
    order: usize,
) -> Result<Jet<S, N>> {
    let order = order.min(TOP);
    let (nu0, hs0) = (nu.re(), hs.re());
    // The arithmetic of the quadrature follows the curve's: single precision's tensor is
    // computed in `f32`, and only handed over as the constants of the polynomial.
    let table: [[f64; ENTRIES]; 3] = if S::ROUNDING > 1e-10 {
        tensor::<f32>(nu0, hs0, order)?.map(|row| row.map(|x| x.re()))
    } else {
        tensor::<f64>(nu0, hs0, order)?
    };
    let coefficient = |family: usize, entry: usize| table[family][entry];
    let dn = nu - Jet::c(nu0);
    let dh = hs - Jet::c(hs0);
    let mut dn_power = [Jet::c(1.); TOP + 1];
    let mut dh_power = [Jet::c(1.); TOP + 1];
    for k in 1..=TOP {
        dn_power[k] = dn_power[k - 1] * dn;
        dh_power[k] = dh_power[k - 1] * dh;
    }
    let mut family = [Jet::c(0.); 3];
    for i in 0..=order {
        for j in 0..=(order - i) {
            let monomial = dh_power[i] * dn_power[j];
            for (f, sum) in family.iter_mut().enumerate() {
                let c = S::constant(coefficient(f, index(i, j)));
                *sum = *sum
                    + Jet {
                        v: c * monomial.v,
                        d: monomial.d.map(|x| c * x),
                    };
            }
        }
    }
    Ok(family[0] + a * family[1] + b * family[2])
}

#[cfg(test)]
mod tests {
    use super::super::hybrid::{hybrid_eval, Quadrature};
    use super::super::Taylor2;
    use super::*;

    const POINTS: [[f64; 5]; 3] = [
        [0.31, 0.22, 0.05, 0.03, 0.04],
        [0.02, 0.015, 0.002, 0.001, 0.0015],
        [1.3, 1.1, 0.4, 0.2, 0.35],
    ];
    const SLOPES: [[f64; 5]; 2] = [[0.7, -0.4, 0.2, 0.05, -0.1], [-0.3, 0.5, 0.1, -0.2, 0.3]];

    fn relative(a: f64, b: f64) -> f64 {
        (a - b).abs() / (1e-12 + a.abs().max(b.abs()))
    }

    /// The tensor's polynomial along a curve is the quadrature carried through the tangent
    /// arithmetic: first on a series, then on a series nested in two tangent levels.
    #[test]
    fn the_series_of_the_screened_hole_is_its_directly_differentiated_quadrature() {
        let mut worst: f64 = 0.;
        for point in POINTS {
            let curve: [Taylor2; 5] = std::array::from_fn(|i| {
                Taylor2::new([
                    point[i],
                    SLOPES[0][i] * point[i] * 0.1,
                    SLOPES[1][i] * point[i] * 0.01,
                ])
            });
            let variables = std::array::from_fn(|i| Jet::<_, 7>::variable(curve[i], i));
            let direct = hybrid_eval(variables, false, 0.11, 0.25, Quadrature::Direct).unwrap();
            let series = hybrid_eval(variables, false, 0.11, 0.25, Quadrature::Series(3)).unwrap();
            for k in 0..3 {
                worst = worst.max(relative(direct.v.c[k], series.v.c[k]));
                for i in 0..5 {
                    worst = worst.max(relative(direct.d[i].c[k], series.d[i].c[k]));
                }
            }
            let nested = std::array::from_fn(|i| {
                Jet::<_, 7>::seeded(Jet::<_, 7>::seeded(curve[i], i, 1.), i, 1.)
            });
            let direct = hybrid_eval(nested, false, 0.11, 0.25, Quadrature::Direct).unwrap();
            let series = hybrid_eval(nested, false, 0.11, 0.25, Quadrature::Series(4)).unwrap();
            for k in 0..3 {
                for i in 0..5 {
                    worst = worst.max(relative(direct.d[i].v.c[k], series.d[i].v.c[k]));
                    for j in 0..5 {
                        worst = worst.max(relative(direct.d[i].d[j].c[k], series.d[i].d[j].c[k]));
                    }
                }
            }
        }
        assert!(worst < 1e-7, "{worst:e}");
    }

    /// The same in single precision: the tensor is formed in `f32` and follows the directly
    /// differentiated quadrature to the arithmetic's own agreement.
    #[test]
    fn the_series_of_the_screened_hole_follows_its_quadrature_in_single_precision() {
        let mut worst: f64 = 0.;
        for point in POINTS {
            let curve: [Taylor2<f32>; 5] = std::array::from_fn(|i| {
                Taylor2::new([
                    point[i] as f32,
                    (SLOPES[0][i] * point[i] * 0.1) as f32,
                    (SLOPES[1][i] * point[i] * 0.01) as f32,
                ])
            });
            let variables = std::array::from_fn(|i| Jet::<_, 7>::variable(curve[i], i));
            let direct = hybrid_eval(variables, false, 0.11, 0.25, Quadrature::Direct).unwrap();
            let series = hybrid_eval(variables, false, 0.11, 0.25, Quadrature::Series(3)).unwrap();
            for k in 0..3 {
                let scale = direct.v.c[k].abs().max(1e-3) as f64;
                worst = worst.max(((direct.v.c[k] - series.v.c[k]).abs() as f64) / scale);
                for i in 0..5 {
                    let scale = direct.d[i].c[k].abs().max(1e-3) as f64;
                    worst = worst.max(((direct.d[i].c[k] - series.d[i].c[k]).abs() as f64) / scale);
                }
            }
        }
        assert!(worst < 2e-3, "{worst:e}");
    }
}
