//! Normalized real spherical harmonics in polar and Cartesian coordinates, in the scalar of the
//! direction they are evaluated at (`f32` or `f64`: one implementation). The Gaunt coefficients
//! below are exact rational-root constants of the angular momenta, returned in the scalar asked
//! for (float64: the Racah sum of factorials, as it always was; float32: the same sum with no
//! factorial formed, see [`wigner`]).
use crate::Real;
use num_complex::Complex;
use std::f64::consts::PI;

/// Complex harmonics with the Condon--Shortley phase. The same Cartesian
/// recurrence supplies real and complex bases, including their axis limits.
pub fn complex<R: Real>(l: usize, m: i32, point: [R; 3]) -> Complex<R> {
    if m == 0 {
        return Complex::new(cartesian(l, 0, point), R::ZERO);
    }
    let order = m.unsigned_abs() as i32;
    let sign = if order % 2 == 0 { R::ONE } else { -R::ONE };
    let positive = Complex::new(cartesian(l, order, point), cartesian(l, -order, point))
        * (sign / R::constant(2.).root());
    if m > 0 {
        positive
    } else {
        positive.conj() * sign
    }
}

/// The length of a vector, summed in order.
fn length<R: Real>(u: [R; 3]) -> R {
    (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).root()
}

/// Gradient of `u -> Y_lm(u / |u|)` (the complex harmonics of [`complex`]) with respect to the
/// Cartesian components of `u`: tangential to the sphere and scaled by `1 / |u|`, so it is the
/// derivative of the harmonic of a wave vector with respect to that wave vector. The strain
/// derivative of a form factor `F_L(|G|) Y_LM(G^)` is `-G_a d_b(F Y)` of it. Zero at `u = 0`,
/// where the harmonic of `L > 0` has no limit (its form factor vanishes there).
pub fn complex_gradient<R: Real>(l: usize, m: i32, u: [R; 3]) -> [Complex<R>; 3] {
    let zero = Complex::new(R::ZERO, R::ZERO);
    let r = length(u);
    if r == R::ZERO {
        return [zero; 3];
    }
    let unit = u.map(|v| v / r);
    let real = |order: i32| tangential(l, order, unit).map(|g| g / r);
    if m == 0 {
        return real(0).map(|g| Complex::new(g, R::ZERO));
    }
    let order = m.abs();
    let sign = if order % 2 == 0 { R::ONE } else { -R::ONE };
    let (cos, sin) = (real(order), real(-order));
    std::array::from_fn(|a| {
        let positive = Complex::new(cos[a], sin[a]) * (sign / R::constant(2.).root());
        if m > 0 {
            positive
        } else {
            positive.conj() * sign
        }
    })
}

/// A complex number and its three Cartesian derivatives: forward-mode differentiation of the
/// recurrence that [`normalized`] evaluates.
#[derive(Clone, Copy)]
struct Jet<R: Real> {
    value: Complex<R>,
    slope: [Complex<R>; 3],
}
impl<R: Real> Jet<R> {
    fn constant(value: R) -> Self {
        Self {
            value: Complex::new(value, R::ZERO),
            slope: [Complex::new(R::ZERO, R::ZERO); 3],
        }
    }
    fn times(self, other: Self) -> Self {
        Self {
            value: self.value * other.value,
            slope: std::array::from_fn(|a| {
                self.slope[a] * other.value + self.value * other.slope[a]
            }),
        }
    }
    fn scaled(self, factor: R) -> Self {
        Self {
            value: self.value * factor,
            slope: self.slope.map(|s| s * factor),
        }
    }
    fn minus(self, other: Self) -> Self {
        Self {
            value: self.value - other.value,
            slope: std::array::from_fn(|a| self.slope[a] - other.slope[a]),
        }
    }
}

/// The scale `-sqrt((2k + 1) / 2k)` that the recurrence of the harmonic multiplies in for each
/// step of its order.
fn ring_scale<R: Real>(order: usize) -> R {
    let mut scale = R::ONE / (R::constant(4.) * R::constant(PI)).root();
    for k in 1..=order {
        scale *= -(R::constant((2 * k + 1) as f64) / R::constant((2 * k) as f64)).root();
    }
    scale
}

/// The two constants of the recurrence in the degree `degree` of the harmonic of order `order`.
fn degree_constants<R: Real>(degree: usize, order: usize) -> (R, R) {
    let (d, o) = (R::constant(degree as f64), R::constant(order as f64));
    let (one, four) = (R::ONE, R::constant(4.));
    let a = ((four * d * d - one) / (d * d - o * o)).root();
    let b = (((d - one).powi(2) - o * o) / (four * (d - one).powi(2) - one)).root();
    (a, b)
}

/// The real harmonic `(l, m)` on the unit sphere and its derivative along the sphere. The
/// recurrence of [`normalized`] is differentiated as a function of three independent
/// coordinates; the off-sphere extension is arbitrary, and projecting out the radial part
/// leaves the intrinsic gradient.
fn tangential<R: Real>(l: usize, m: i32, [x, y, z]: [R; 3]) -> [R; 3] {
    let order = m.unsigned_abs() as usize;
    if order > l {
        return [R::ZERO; 3];
    }
    let zero = Complex::new(R::ZERO, R::ZERO);
    let (one_c, i_c) = (Complex::new(R::ONE, R::ZERO), Complex::new(R::ZERO, R::ONE));
    let scale = ring_scale::<R>(order);
    let ring = Jet {
        value: Complex::new(x, y),
        slope: [one_c, i_c, zero],
    };
    let height = Jet {
        value: Complex::new(z, R::ZERO),
        slope: [zero, zero, one_c],
    };
    let mut value = (0..order)
        .fold(Jet::constant(R::ONE), |p, _| p.times(ring))
        .scaled(scale);
    if l > order {
        let mut previous = value;
        value = value
            .times(height)
            .scaled(R::constant((2 * order + 3) as f64).root());
        for degree in order + 2..=l {
            let (a, b) = degree_constants::<R>(degree, order);
            let next = height.times(value).minus(previous.scaled(b)).scaled(a);
            previous = value;
            value = next;
        }
    }
    let pick = |c: Complex<R>| if m < 0 { c.im } else { c.re };
    let factor = if m == 0 {
        R::ONE
    } else {
        R::constant(2.).root() * if order % 2 == 0 { R::ONE } else { -R::ONE }
    };
    let slope = value.slope.map(|s| factor * pick(s));
    let radial = slope[0] * x + slope[1] * y + slope[2] * z;
    [
        slope[0] - radial * x,
        slope[1] - radial * y,
        slope[2] - radial * z,
    ]
}

fn factorial(n: i32) -> f64 {
    (2..=n).map(|n| n as f64).product()
}
fn parity(n: i32) -> f64 {
    if n % 2 == 0 {
        1.
    } else {
        -1.
    }
}

/// The factors `2, 3, ..., n` of `n!`.
fn factors(n: i32) -> impl Iterator<Item = i32> {
    2..=n
}

/// `prod numerator / prod denominator` of integers, multiplied in an order that keeps the running
/// value near one: a factor of the numerator while the value is at most one, of the denominator
/// above it. No factorial is formed, so a ratio of order one never leaves the range of the
/// scalar (`32!` is `2.6e35`, and a product of six of them is far beyond `f32`).
fn balanced<R: Real>(numerator: &[i32], denominator: &[i32]) -> R {
    let (mut up, mut down) = (0, 0);
    let mut value = R::ONE;
    while up < numerator.len() || down < denominator.len() {
        if down >= denominator.len() || (up < numerator.len() && value <= R::ONE) {
            value *= R::constant(f64::from(numerator[up]));
            up += 1;
        } else {
            value /= R::constant(f64::from(denominator[down]));
            down += 1;
        }
    }
    value
}

/// The Wigner 3j symbol `(a b c; x y z)`. Float64 evaluates the Racah sum with its factorials
/// (`<= 33!`, exact in the range of `f64`). A product of six factorials of an argument up to 32
/// leaves the range of `f32`, so float32 writes each term as the square root of one ratio of
/// integers, `T M / D_k^2` (`T` the triangle factorials over `(a+b+c+1)!`, `M` the six factorials
/// of the projections, `D_k` the six of the term), multiplied as [`balanced`] factors.
pub fn wigner<R: Real>(j: [i32; 3], m: [i32; 3]) -> R {
    let [a, b, c] = j;
    let [x, y, z] = m;
    if x + y + z != 0
        || x.abs() > a
        || y.abs() > b
        || z.abs() > c
        || a + b < c
        || a + c < b
        || b + c < a
    {
        return R::ZERO;
    }
    let lo = 0.max(b - c - x).max(a - c + y);
    let hi = (a + b - c).min(a - x).min(b + y);
    if R::PRECISION == crate::storage::Precision::Float64 {
        let triangle = factorial(a + b - c) * factorial(a - b + c) * factorial(-a + b + c)
            / factorial(a + b + c + 1);
        let magnetic = factorial(a + x)
            * factorial(a - x)
            * factorial(b + y)
            * factorial(b - y)
            * factorial(c + z)
            * factorial(c - z);
        let sum = (lo..=hi)
            .map(|k| {
                parity(k)
                    / (factorial(k)
                        * factorial(a + b - c - k)
                        * factorial(a - x - k)
                        * factorial(b + y - k)
                        * factorial(c - b + x + k)
                        * factorial(c - a - y + k))
            })
            .sum::<f64>();
        return R::constant(parity(a - b - z) * (triangle * magnetic).sqrt() * sum);
    }
    let top: Vec<i32> = [
        a + b - c,
        a - b + c,
        -a + b + c,
        a + x,
        a - x,
        b + y,
        b - y,
        c + z,
        c - z,
    ]
    .into_iter()
    .flat_map(factors)
    .collect();
    let bottom: Vec<i32> = factors(a + b + c + 1).collect();
    let mut sum = -R::ZERO;
    for k in lo..=hi {
        let term: Vec<i32> = [
            k,
            a + b - c - k,
            a - x - k,
            b + y - k,
            c - b + x + k,
            c - a - y + k,
        ]
        .into_iter()
        .flat_map(factors)
        .collect();
        let mut below = bottom.clone();
        below.extend(&term);
        below.extend(&term);
        let magnitude = balanced::<R>(&top, &below).root();
        sum += if k % 2 == 0 { magnitude } else { -magnitude };
    }
    if (a - b - z) % 2 == 0 {
        sum
    } else {
        -sum
    }
}

/// Integral conj(Y_LM) conj(Y_l1m1) Y_l2m2. Selection rules are enforced
/// before the finite Racah sum. The supported PAW shells have l <= 8.
pub fn gaunt<R: Real>(level: [usize; 3], order: [i32; 3]) -> crate::Result<R> {
    let [l, a, b] = level;
    let [m, x, y] = order;
    if a > 8
        || b > 8
        || l > 16
        || order
            .iter()
            .zip(level)
            .any(|(m, l)| m.unsigned_abs() as usize > l)
    {
        return Err(crate::Error::Invalid(
            "invalid angular momenta in PAW Gaunt coefficient".into(),
        ));
    }
    if m + x != y || (l + a + b) % 2 != 0 || l > a + b || l < a.abs_diff(b) {
        return Ok(R::ZERO);
    }
    let j = [l as i32, a as i32, b as i32];
    if R::PRECISION == crate::storage::Precision::Float64 {
        let prefactor = (((2 * l + 1) * (2 * a + 1) * (2 * b + 1)) as f64 / (4. * PI)).sqrt();
        let value =
            parity(m + x) * prefactor * wigner::<f64>(j, [0, 0, 0]) * wigner::<f64>(j, [-m, -x, y]);
        return Ok(R::constant(value));
    }
    let prefactor = (R::constant(((2 * l + 1) * (2 * a + 1) * (2 * b + 1)) as f64)
        / R::constant(4. * PI))
    .root();
    let value = prefactor * wigner::<R>(j, [0, 0, 0]) * wigner::<R>(j, [-m, -x, y]);
    Ok(if (m + x) % 2 == 0 { value } else { -value })
}

/// Gradient of `u -> Y_lm(u / |u|)` for the real harmonic of [`cartesian`], with respect to the
/// Cartesian components of `u`: tangential to the sphere and scaled by `1 / |u|`. Zero at the
/// origin, where the harmonic has no limit.
pub fn cartesian_gradient<R: Real>(l: usize, m: i32, u: [R; 3]) -> [R; 3] {
    let r = length(u);
    if r == R::ZERO {
        return [R::ZERO; 3];
    }
    tangential(l, m, u.map(|v| v / r)).map(|g| g / r)
}

/// Cartesian evaluation avoids recovering angles only to take their sines and
/// cosines again. At the origin the polar-axis convention is used.
pub fn cartesian<R: Real>(l: usize, m: i32, point: [R; 3]) -> R {
    let r = length(point);
    normalized(
        l,
        m,
        if r == R::ZERO {
            [R::ZERO, R::ZERO, R::ONE]
        } else {
            point.map(|v| v / r)
        },
    )
}
/// A direction already normalized by a radial sampler. s, p and d shells
/// reduce to Cartesian polynomials; higher shells use the same normalized
/// associated-Legendre recurrence in complex Cartesian form.
pub fn normalized<R: Real>(l: usize, m: i32, [x, y, z]: [R; 3]) -> R {
    let order = m.unsigned_abs() as usize;
    if order > l {
        return R::ZERO;
    }
    let (one, three, four) = (R::ONE, R::constant(3.), R::constant(4.));
    let (five, fifteen, sixteen) = (R::constant(5.), R::constant(15.), R::constant(16.));
    let pi = R::constant(PI);
    match (l, m) {
        (0, 0) => one / (four * pi).root(),
        (1, -1) => (three / (four * pi)).root() * y,
        (1, 0) => (three / (four * pi)).root() * z,
        (1, 1) => (three / (four * pi)).root() * x,
        (2, -2) => (fifteen / (four * pi)).root() * x * y,
        (2, -1) => (fifteen / (four * pi)).root() * y * z,
        (2, 0) => (five / (sixteen * pi)).root() * (three * z * z - one),
        (2, 1) => (fifteen / (four * pi)).root() * x * z,
        (2, 2) => (fifteen / (sixteen * pi)).root() * (x * x - y * y),
        _ => {
            let scale = ring_scale::<R>(order);
            let mut value = Complex::new(x, y).powu(order as u32) * scale;
            if l > order {
                let mut previous = value;
                value *= R::constant((2 * order + 3) as f64).root() * z;
                for degree in order + 2..=l {
                    let (a, b) = degree_constants::<R>(degree, order);
                    let next = (value * z - previous * b) * a;
                    previous = value;
                    value = next;
                }
            }
            if m == 0 {
                value.re
            } else {
                R::constant(2.).root()
                    * if order % 2 == 0 { one } else { -one }
                    * if m > 0 { value.re } else { value.im }
            }
        }
    }
}

/// The real spherical harmonic `Y_lm(theta, phi)` (`m < 0` sine-like, `m > 0` cosine-like, no
/// Condon-Shortley phase beyond the Legendre one), in the scalar of the angles.
pub fn real<R: Real>(l: usize, m: i32, theta: R, phi: R) -> R {
    let order = m.unsigned_abs() as usize;
    let (one, two, four) = (R::ONE, R::constant(2.), R::constant(4.));
    let (sin_t, cos_t) = (theta.sin(), theta.cos());
    let mut legendre = one / (four * R::constant(PI)).root();
    for k in 1..=order {
        legendre *= -(R::constant((2 * k + 1) as f64) / R::constant((2 * k) as f64)).root() * sin_t;
    }
    if l > order {
        let mut previous = legendre;
        legendre *= R::constant((2 * order + 3) as f64).root() * cos_t;
        for degree in order + 2..=l {
            let d = R::constant(degree as f64);
            let o = R::constant(order as f64);
            let a = ((four * d * d - one) / (d * d - o * o)).root();
            let b = (((d - one).powi(2) - o * o) / (four * (d - one).powi(2) - one)).root();
            let next = a * (cos_t * legendre - b * previous);
            previous = legendre;
            legendre = next;
        }
    }
    if m == 0 {
        legendre
    } else {
        two.root()
            * if order % 2 == 0 { one } else { -one }
            * legendre
            * if m > 0 {
                (R::constant(order as f64) * phi).cos()
            } else {
                (R::constant(order as f64) * phi).sin()
            }
    }
}
