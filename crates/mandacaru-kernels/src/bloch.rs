use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const BLOCK: usize = 256;
/// Point blocks per fixed group of [`bloch_project`]: 16 blocks, 4096 points. A smaller projection
/// is one group, summed exactly as one thread always summed it.
pub const PROJECT_GROUP_BLOCKS: usize = 16;
/// The work of [`bloch_project`] (points x images x output rows) below which it runs on the
/// calling thread: about 60 microseconds of products, a few thread starts' worth. The split
/// changes no bit; it only sets the speed.
pub const PROJECT_INLINE_WORK: usize = 1 << 16;

/// The scalar a Bloch kernel runs in: `f64`, or `f32` for a float32 calculation. Every number the
/// kernel forms (the distances, the radial spline, the angular functions, the phase products and
/// the image sums) is formed in this scalar; only the numbers that come from outside the kernel
/// (the coordinates, the spline tables, the phases) are given in it, rounded once by the caller.
/// At `f64` every operation is the one the kernels have always done, in the same order.
pub trait Kernel:
    Copy
    + Send
    + Sync
    + Default
    + PartialEq
    + PartialOrd
    + std::fmt::Debug
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::Div<Output = Self>
    + std::ops::Neg<Output = Self>
{
    const NIL: Self;
    const UNIT: Self;
    /// A constant of the kernel (a small integer, `1e-12`, `sqrt(2)`), rounded once into this
    /// scalar.
    fn c(value: f64) -> Self;
    fn kroot(self) -> Self;
    fn ipow(self, n: i32) -> Self;
    /// The truncating `as usize` of a non-negative guess.
    fn as_index(self) -> usize;
    /// Neither infinite nor not-a-number.
    fn finite_k(self) -> bool;
    /// A float64 table as a table of this scalar when it already is one (no copy), else `None`:
    /// the caller then rounds it once.
    fn same_table(from: &[f64]) -> Option<&[Self]>;
}

macro_rules! kernel_scalar {
    ($t:ty, $same:ident) => {
        impl Kernel for $t {
            const NIL: Self = 0.0;
            const UNIT: Self = 1.0;
            #[inline(always)]
            fn c(value: f64) -> Self {
                value as $t
            }
            #[inline(always)]
            fn kroot(self) -> Self {
                <$t>::sqrt(self)
            }
            #[inline(always)]
            fn ipow(self, n: i32) -> Self {
                <$t>::powi(self, n)
            }
            #[inline(always)]
            fn as_index(self) -> usize {
                self as usize
            }
            #[inline(always)]
            fn finite_k(self) -> bool {
                <$t>::is_finite(self)
            }
            #[inline(always)]
            fn same_table(from: &[f64]) -> Option<&[Self]> {
                $same(from)
            }
        }
    };
}
fn same_f64(from: &[f64]) -> Option<&[f64]> {
    Some(from)
}
fn same_f32(_: &[f64]) -> Option<&[f32]> {
    None
}
kernel_scalar!(f64, same_f64);
kernel_scalar!(f32, same_f32);

/// The largest interval index `lo <= nb - 2` with `breaks[lo] <= r` (0 when none): what a binary
/// search over the increasing `breaks` returns. The first guess assumes evenly spaced knots, then
/// steps to the interval whose bounds bracket `r`; for any increasing knots the answer is the
/// same index, and for the even grids the radial functions sit on it takes one comparison on each
/// side instead of `log2(nb)` unpredictable branches.
#[inline(always)]
fn locate<S: Kernel>(breaks: &[S], nb: usize, r: S) -> usize {
    let last = nb - 2;
    let span = breaks[nb - 1] - breaks[0];
    let guess = ((r - breaks[0]) / span * S::c((nb - 1) as f64)).as_index();
    let mut lo = if guess > last { last } else { guess };
    while lo > 0 && breaks[lo] > r {
        lo -= 1;
    }
    while lo < last && breaks[lo + 1] <= r {
        lo += 1;
    }
    lo
}

#[inline(always)]
pub fn radial_value<S: Kernel>(r: S, breaks: &[S], coeffs: &[S], nb: usize, rc: S, l: i32) -> S {
    let x0 = breaks[0];
    let x_end = breaks[nb - 1];
    if r > x_end || r >= rc {
        return S::NIL;
    }
    if r < x0 && x0 > S::NIL {
        let t = (if r > S::NIL { r } else { S::NIL }) / x0;
        let y0 = coeffs[3];
        let y0p = coeffs[2];
        let lf = S::c(l as f64);
        let c0 = S::c(0.5) * ((lf + S::c(2.0)) * y0 - x0 * y0p);
        let c2 = y0 - c0;
        return if l == 0 {
            c0 + c2 * t * t
        } else {
            (c0 + c2 * t * t) * t.ipow(l)
        };
    }
    let lo = locate(breaks, nb, r);
    let c = &coeffs[4 * lo..4 * lo + 4];
    let t = r - breaks[lo];
    ((c[0] * t + c[1]) * t + c[2]) * t + c[3]
}

#[inline(always)]
pub fn radial_slope<S: Kernel>(r: S, breaks: &[S], coeffs: &[S], nb: usize, rc: S, l: i32) -> S {
    let x0 = breaks[0];
    let x_end = breaks[nb - 1];
    if r > x_end || r >= rc {
        return S::NIL;
    }
    if r < x0 && x0 > S::NIL {
        let t = (if r > S::NIL { r } else { S::NIL }) / x0;
        let y0 = coeffs[3];
        let y0p = coeffs[2];
        let lf = S::c(l as f64);
        let c0 = S::c(0.5) * ((lf + S::c(2.0)) * y0 - x0 * y0p);
        let c2 = y0 - c0;
        if l == 0 {
            return y0p * t;
        }
        let tl_1 = t.ipow(l - 1);
        return (lf * c0 * tl_1 + (lf + S::c(2.0)) * c2 * tl_1 * t * t) / x0;
    }
    let lo = locate(breaks, nb, r);
    let c = &coeffs[4 * lo..4 * lo + 4];
    let t = r - breaks[lo];
    (S::c(3.0) * c[0] * t + S::c(2.0) * c[1]) * t + c[2]
}

/// `1 / sqrt(4 pi)`, the constant of `Y_00`, rounded once into the scalar.
#[inline(always)]
fn y00<S: Kernel>() -> S {
    S::c(1.0 / (4.0 * PI).sqrt())
}

/// `sqrt((2 k + 1) / (2 k))`, the factor each order adds to the normalization of `P_lm`.
#[inline(always)]
fn order_factor<S: Kernel>(k: i32) -> S {
    let k = S::c(k as f64);
    ((S::c(2.0) * k + S::UNIT) / (S::c(2.0) * k)).kroot()
}

/// `sqrt(2 m + 3)`.
#[inline(always)]
fn first_step<S: Kernel>(m: i32) -> S {
    (S::c(2.0) * S::c(m as f64) + S::c(3.0)).kroot()
}

/// The recurrence coefficients `a_d, b_d` of degree `d` at order `m`.
#[inline(always)]
fn recurrence<S: Kernel>(d: i32, m: i32) -> (S, S) {
    let a = ((S::c(4.0) * S::c((d * d) as f64) - S::UNIT) / S::c((d * d - m * m) as f64)).kroot();
    let b = (S::c(((d - 1) * (d - 1) - m * m) as f64)
        / (S::c(4.0) * S::c(((d - 1) * (d - 1)) as f64) - S::UNIT))
        .kroot();
    (a, b)
}

#[inline(always)]
pub fn legendre<S: Kernel>(l: i32, m: i32, c: S, s: S) -> S {
    let mut p = y00::<S>();
    for k in 1..=m {
        p = p * (-order_factor::<S>(k) * s);
    }
    if l == m {
        return p;
    }
    let mut previous = p;
    p = p * (first_step::<S>(m) * c);
    for d in (m + 2)..=l {
        let (a, b) = recurrence::<S>(d, m);
        let next = a * (c * p - b * previous);
        previous = p;
        p = next;
    }
    p
}

#[inline(always)]
pub fn legendre_q<S: Kernel>(l: i32, m: i32, u: S, q: &mut S, dq: &mut S) {
    let mut q0 = y00::<S>();
    for k in 1..=m {
        q0 = q0 * -order_factor::<S>(k);
    }
    let d0 = S::NIL;
    if l == m {
        *q = q0;
        *dq = d0;
        return;
    }
    let mut q1 = first_step::<S>(m) * u * q0;
    let mut d1 = first_step::<S>(m) * q0;
    let mut prev_q0 = q0;
    let mut prev_d0 = d0;
    for d in (m + 2)..=l {
        let (a, b) = recurrence::<S>(d, m);
        let q2 = a * (u * q1 - b * prev_q0);
        let d2 = a * (q1 + u * d1 - b * prev_d0);
        prev_q0 = q1;
        prev_d0 = d1;
        q1 = q2;
        d1 = d2;
    }
    *q = q1;
    *dq = d1;
}

use crate::one_body::Complex32;

/// An element of the image-resolved shell samples ([`bloch_images`]): the value a sample slot
/// takes when the kernel's value for it is added.
pub trait ImageSample: Copy + Send + Sync {
    /// `self + value`, in this type.
    fn accumulate(self, value: Complex64) -> Self;
}
impl ImageSample for Complex64 {
    #[inline(always)]
    fn accumulate(self, value: Complex64) -> Self {
        self.add(value)
    }
}
impl ImageSample for Complex32 {
    #[inline(always)]
    fn accumulate(self, value: Complex64) -> Self {
        Self {
            re: self.re + value.re as f32,
            im: self.im + value.im as f32,
        }
    }
}

/// The kernels' own C-ABI complex type, in the scalar of the kernel: plain methods, no operator
/// traits. `Complex64` is the float64 one.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Cx<S> {
    pub re: S,
    pub im: S,
}

/// The float64 complex number of the kernels.
pub type Complex64 = Cx<f64>;

impl<S: Kernel> Cx<S> {
    #[inline(always)]
    pub fn new(re: S, im: S) -> Self {
        Self { re, im }
    }
    #[inline(always)]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    #[inline(always)]
    // The kernels' own C-ABI complex type: plain methods, no operator traits.
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
    #[inline(always)]
    pub fn mul_real(self, rhs: S) -> Self {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
    #[inline(always)]
    // The kernels' own C-ABI complex type: plain methods, no operator traits.
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
    #[inline(always)]
    // The kernels' own C-ABI complex type: plain methods, no operator traits.
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

#[inline(always)]
pub fn gradient_value<S: Kernel>(
    dx: S,
    dy: S,
    dz: S,
    r: S,
    axis: i32,
    l: i32,
    order: i32,
    r_val: S,
    dr: S,
    breaks: &[S],
    coeffs: &[S],
    nb: usize,
    rc: S,
) -> Cx<S> {
    if r < S::c(1e-12) {
        if l != 1 {
            return Cx::new(S::NIL, S::NIL);
        }
        let slope = radial_slope(S::NIL, breaks, coeffs, nb, rc, l);
        let c0 = y00::<S>();
        let g = if order == 0 {
            if axis == 2 {
                Cx::new(S::c(3.0).kroot() * c0, S::NIL)
            } else {
                Cx::new(S::NIL, S::NIL)
            }
        } else {
            let pref = -S::c(1.5).kroot() * c0;
            if axis == 0 {
                Cx::new(pref, S::NIL)
            } else if axis == 1 {
                Cx::new(S::NIL, pref)
            } else {
                Cx::new(S::NIL, S::NIL)
            }
        };
        Cx::new(g.re * slope, g.im * slope)
    } else {
        let frame = gradient_frame(dx, dy, dz, r, l, order);
        gradient_along(&frame, dx, dy, dz, r, axis, r_val, dr)
    }
}

/// What the gradient of a shell component at one point takes from the angular order and the
/// direction of the point alone, not from the axis: the same for the three axes, and for the
/// components `m` and `-m`. `r` must be at least `1e-12`.
#[derive(Copy, Clone)]
pub(crate) struct GradientFrame<S = f64> {
    u: S,
    w: Cx<S>,
    q: S,
    dq: S,
    wm: Cx<S>,
    wm1: Cx<S>,
    order: i32,
}

/// The [`GradientFrame`] of the component of angular order `order` of an `l` shell at the offset
/// `(dx, dy, dz)` from the center, `r` its length.
#[inline(always)]
pub(crate) fn gradient_frame<S: Kernel>(
    dx: S,
    dy: S,
    dz: S,
    r: S,
    l: i32,
    order: i32,
) -> GradientFrame<S> {
    let u = dz / r;
    let w = Cx::new(dx / r, dy / r);
    let mut q = S::NIL;
    let mut dq = S::NIL;
    legendre_q(l, order, u, &mut q, &mut dq);
    let mut wm = Cx::new(S::UNIT, S::NIL);
    let mut wm1 = Cx::new(S::UNIT, S::NIL);
    for _ in 0..order {
        wm1 = wm;
        wm = wm.mul(w);
    }
    GradientFrame {
        u,
        w,
        q,
        dq,
        wm,
        wm1,
        order,
    }
}

/// The derivative along `axis` of the component of `frame`, for the same offset and `r` that
/// formed it: the second half of [`gradient_value`] for `r >= 1e-12`, with the same operations in
/// the same order. `r_val` and `dr` are the radial value and slope at `r`.
#[inline(always)]
pub(crate) fn gradient_along<S: Kernel>(
    frame: &GradientFrame<S>,
    dx: S,
    dy: S,
    dz: S,
    r: S,
    axis: i32,
    r_val: S,
    dr: S,
) -> Cx<S> {
    let GradientFrame {
        u,
        w,
        q,
        dq,
        wm,
        wm1,
        order,
    } = *frame;
    let x = [dx, dy, dz];
    let du = ((if axis == 2 { S::UNIT } else { S::NIL }) - u * x[axis as usize] / r) / r;
    let e = if axis == 0 {
        Cx::new(S::UNIT, S::NIL)
    } else if axis == 1 {
        Cx::new(S::NIL, S::UNIT)
    } else {
        Cx::new(S::NIL, S::NIL)
    };
    let dw = Cx::new(
        (e.re - w.re * x[axis as usize] / r) / r,
        (e.im - w.im * x[axis as usize] / r) / r,
    );
    let y = Cx::new(q * wm.re, q * wm.im);
    let dy_ = if order > 0 {
        let order_s = S::c(order as f64);
        let term2 = Cx::new(
            q * order_s * (wm1.re * dw.re - wm1.im * dw.im),
            q * order_s * (wm1.re * dw.im + wm1.im * dw.re),
        );
        Cx::new(dq * du * wm.re + term2.re, dq * du * wm.im + term2.im)
    } else {
        Cx::new(dq * du * wm.re, dq * du * wm.im)
    };
    Cx::new(
        dr * (x[axis as usize] / r) * y.re + r_val * dy_.re,
        dr * (x[axis as usize] / r) * y.im + r_val * dy_.im,
    )
}

/// The values (`derivative < 0`) or the Cartesian derivative along `derivative` of the image of
/// the shell at `center + shift` at the points `j0..j0 + n`. With `weight` in `0..=2` (and a
/// derivative) every value is multiplied by the component `weight` of the full argument
/// `y = r_j - center - shift` of that image, `(d_a phi)(y) y_b`: the weight belongs inside the
/// image sum, so it cannot be formed from the summed derivatives.
#[inline(always)]
fn image_values<S: Kernel>(
    x: &[S],
    y: &[S],
    z: &[S],
    j0: usize,
    n: usize,
    center: &[S],
    shift: &[S],
    support2: S,
    derivative: i32,
    weight: i32,
    l: i32,
    ms: &[i32],
    breaks: &[S],
    coeffs: &[S],
    rc: S,
    values: &mut [Cx<S>],
    inside: &mut [usize],
) -> usize {
    let nm = ms.len();
    let nb = breaks.len();
    let tiny = S::c(1e-12);
    // Only the entries of the points that reach this image (`inside[..n_inside]`) are written; the
    // rest of `values` is left as it was and is never read.
    let mut n_inside = 0;
    // The phase power and the Legendre factor of each order of a point (angular momentum is
    // at most 10).
    let mut power = [Cx::new(S::UNIT, S::NIL); 11];
    let mut factor = [S::NIL; 11];
    for jj in 0..n {
        let j = j0 + jj;
        let dx = x[j] - center[0] - shift[0];
        let dy = y[j] - center[1] - shift[1];
        let dz = z[j] - center[2] - shift[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 >= support2 {
            continue;
        }
        inside[n_inside] = jj;
        n_inside += 1;
        let r = r2.kroot();
        if derivative >= 0 {
            let r_val = if r >= tiny {
                radial_value(r, breaks, coeffs, nb, rc, l)
            } else {
                S::NIL
            };
            let dr = if r >= tiny {
                radial_slope(r, breaks, coeffs, nb, rc, l)
            } else {
                S::NIL
            };
            for i in 0..nm {
                let m_val = ms[i];
                let order = m_val.abs();
                let mut g = gradient_value(
                    dx, dy, dz, r, derivative, l, order, r_val, dr, breaks, coeffs, nb, rc,
                );
                if m_val < 0 {
                    let sign = if (order & 1) != 0 {
                        S::c(-1.0)
                    } else {
                        S::UNIT
                    };
                    g = Cx::new(sign * g.re, -sign * g.im);
                }
                if weight >= 0 {
                    g = g.mul_real([dx, dy, dz][weight as usize]);
                }
                values[i * BLOCK + jj] = g;
            }
            continue;
        }
        let radial = radial_value(r, breaks, coeffs, nb, rc, l);
        if radial == S::NIL {
            for i in 0..nm {
                values[i * BLOCK + jj] = Cx::new(S::NIL, S::NIL);
            }
            continue;
        }
        let rho = (dx * dx + dy * dy).kroot();
        let cos_t = if r > S::NIL { dz / r } else { S::NIL };
        let sin_t = if r > S::NIL { rho / r } else { S::UNIT };
        let unit = if rho > S::NIL {
            Cx::new(dx / rho, dy / rho)
        } else {
            Cx::new(S::UNIT, S::NIL)
        };
        // The components `+m` and `-m` of a point share the phase power and the Legendre factor of
        // their order: each is formed once, by the same operations, at its first component.
        let mut formed = 0u16;
        for i in 0..nm {
            let m_val = ms[i];
            let order = m_val.abs();
            let slot = order as usize;
            if formed & (1 << slot) == 0 {
                let mut e = Cx::new(S::UNIT, S::NIL);
                for _ in 0..order {
                    e = e.mul(unit);
                }
                power[slot] = e;
                factor[slot] = legendre(l, order, cos_t, sin_t);
                formed |= 1 << slot;
            }
            let (e, p_lm) = (power[slot], factor[slot]);
            let mut y_lm = Cx::new(p_lm * e.re, p_lm * e.im);
            if m_val < 0 {
                let sign = if (order & 1) != 0 {
                    S::c(-1.0)
                } else {
                    S::UNIT
                };
                y_lm = Cx::new(sign * y_lm.re, -sign * y_lm.im);
            }
            values[i * BLOCK + jj] = Cx::new(radial * y_lm.re, radial * y_lm.im);
        }
    }
    n_inside
}

/// The value and the three Cartesian derivatives of the image of the shell at `center + shift`
/// at the points `j0..j0 + n`: `values[(s * nm + i) * BLOCK + jj]`, `s = 0` the value and
/// `s = 1 + axis` the derivative along `axis`. Every number is the one [`image_values`] forms for
/// `derivative = s - 1` and no weight, by the same operations in the same order; what differs is
/// that the radial function and its slope of a point are evaluated once, and so is the angular
/// frame of an order (`sources[i]` is the first component with the order of component `i`, so
/// `m` and `-m` share one), instead of once for each of the four samples.
#[inline(always)]
fn image_samples(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    j0: usize,
    n: usize,
    center: &[f64],
    shift: &[f64],
    support2: f64,
    l: i32,
    ms: &[i32],
    sources: &[usize],
    breaks: &[f64],
    coeffs: &[f64],
    rc: f64,
    values: &mut [Complex64],
    frames: &mut Vec<GradientFrame>,
) {
    let nm = ms.len();
    let nb = breaks.len();
    for jj in 0..n {
        let j = j0 + jj;
        for s in 0..4 {
            for i in 0..nm {
                values[(s * nm + i) * BLOCK + jj] = Complex64::new(0.0, 0.0);
            }
        }
        let dx = x[j] - center[0] - shift[0];
        let dy = y[j] - center[1] - shift[1];
        let dz = z[j] - center[2] - shift[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 >= support2 {
            continue;
        }
        let r = r2.sqrt();
        let radial = radial_value(r, breaks, coeffs, nb, rc, l);
        if radial != 0.0 {
            let rho = (dx * dx + dy * dy).sqrt();
            let cos_t = if r > 0.0 { dz / r } else { 0.0 };
            let sin_t = if r > 0.0 { rho / r } else { 1.0 };
            let unit = if rho > 0.0 {
                Complex64::new(dx / rho, dy / rho)
            } else {
                Complex64::new(1.0, 0.0)
            };
            for i in 0..nm {
                let m_val = ms[i];
                let order = m_val.abs();
                let mut e = Complex64::new(1.0, 0.0);
                for _ in 0..order {
                    e = e.mul(unit);
                }
                let p_lm = legendre(l, order, cos_t, sin_t);
                let mut y_lm = Complex64::new(p_lm * e.re, p_lm * e.im);
                if m_val < 0 {
                    let sign = if (order & 1) != 0 { -1.0 } else { 1.0 };
                    y_lm = Complex64::new(sign * y_lm.re, -sign * y_lm.im);
                }
                values[i * BLOCK + jj] = Complex64::new(radial * y_lm.re, radial * y_lm.im);
            }
        }
        let (r_val, dr) = if r >= 1e-12 {
            (radial, radial_slope(r, breaks, coeffs, nb, rc, l))
        } else {
            (0.0, 0.0)
        };
        frames.clear();
        for i in 0..nm {
            let m_val = ms[i];
            let order = m_val.abs();
            if r >= 1e-12 {
                let frame = if sources[i] == i {
                    gradient_frame(dx, dy, dz, r, l, order)
                } else {
                    frames[sources[i]]
                };
                frames.push(frame);
            }
            for axis in 0..3 {
                let mut g = if r >= 1e-12 {
                    gradient_along(&frames[i], dx, dy, dz, r, axis, r_val, dr)
                } else {
                    gradient_value(
                        dx, dy, dz, r, axis, l, order, r_val, dr, breaks, coeffs, nb, rc,
                    )
                };
                if m_val < 0 {
                    let sign = if (order & 1) != 0 { -1.0 } else { 1.0 };
                    g = Complex64::new(sign * g.re, -sign * g.im);
                }
                values[((1 + axis as usize) * nm + i) * BLOCK + jj] = g;
            }
        }
    }
}

#[inline(always)]
fn block_hits<S: Kernel>(
    x: &[S],
    y: &[S],
    z: &[S],
    j0: usize,
    n: usize,
    center: &[S],
    translations: &[S],
    n_images: usize,
    support2: S,
    hits: &mut [usize],
) -> usize {
    let mut lo = [x[j0], y[j0], z[j0]];
    let mut hi = [x[j0], y[j0], z[j0]];
    for j in (j0 + 1)..(j0 + n) {
        let p = [x[j], y[j], z[j]];
        for a in 0..3 {
            if p[a] < lo[a] {
                lo[a] = p[a];
            }
            if p[a] > hi[a] {
                hi[a] = p[a];
            }
        }
    }
    let mut n_hits = 0;
    for r in 0..n_images {
        let mut gap2 = S::NIL;
        for a in 0..3 {
            let c = center[a] + translations[3 * r + a];
            let g = if c < lo[a] {
                lo[a] - c
            } else if c > hi[a] {
                c - hi[a]
            } else {
                S::NIL
            };
            gap2 = gap2 + g * g;
        }
        if gap2 < support2 {
            hits[n_hits] = r;
            n_hits += 1;
        }
    }
    n_hits
}

///
/// # Safety
///
/// The caller upholds the pointer and length contract of this entry point in
/// `crates/mandacaru-kernels/SAFETY.md`.
pub unsafe fn real_shell(
    x: *const f64,
    y: *const f64,
    z: *const f64,
    npts: i64,
    center: *const f64,
    support: f64,
    breaks: *const f64,
    coeffs: *const f64,
    nb: i32,
    rc: f64,
    l: i32,
    derivative: i32,
    ms: *const i32,
    rows: *const i64,
    nm: i32,
    _m: i64,
    out: *mut f64,
) {
    let support2 = support * support;
    let sqrt2 = std::f64::consts::SQRT_2;
    let npts_usize = npts as usize;
    let nb_usize = nb as usize;
    let nm_usize = nm as usize;

    let x_slice = std::slice::from_raw_parts(x, npts_usize);
    let y_slice = std::slice::from_raw_parts(y, npts_usize);
    let z_slice = std::slice::from_raw_parts(z, npts_usize);
    let center_slice = std::slice::from_raw_parts(center, 3);
    let breaks_slice = std::slice::from_raw_parts(breaks, nb_usize);
    let coeffs_slice = std::slice::from_raw_parts(coeffs, (nb_usize - 1) * 4);
    let ms_slice = std::slice::from_raw_parts(ms, nm_usize);
    let rows_slice = if !rows.is_null() {
        Some(std::slice::from_raw_parts(rows, nm_usize))
    } else {
        None
    };

    let n_threads = crate::runtime::parallelism();
    let chunk_size = npts_usize.div_ceil(n_threads);
    let out_ptr = out as usize;

    crate::runtime::region(|s| {
        for t in 0..n_threads {
            let start = t * chunk_size;
            let end = std::cmp::min(start + chunk_size, npts_usize);
            if start >= end {
                continue;
            }

            s.spawn(move || {
                let out_raw = out_ptr as *mut f64;
                for j in start..end {
                    let dx = x_slice[j] - center_slice[0];
                    let dy = y_slice[j] - center_slice[1];
                    let dz = z_slice[j] - center_slice[2];
                    let r2 = dx * dx + dy * dy + dz * dz;

                    if r2 >= support2 {
                        for i in 0..nm_usize {
                            let row = match rows_slice {
                                Some(r) => r[i],
                                None => i as i64,
                            };
                            unsafe {
                                *out_raw.add(row as usize * npts_usize + j) = 0.0;
                            }
                        }
                        continue;
                    }

                    let r = r2.sqrt();
                    if derivative >= 0 {
                        let r_val = if r >= 1e-12 {
                            radial_value(r, breaks_slice, coeffs_slice, nb_usize, rc, l)
                        } else {
                            0.0
                        };
                        let dr = if r >= 1e-12 {
                            radial_slope(r, breaks_slice, coeffs_slice, nb_usize, rc, l)
                        } else {
                            0.0
                        };
                        for i in 0..nm_usize {
                            let m_val = ms_slice[i];
                            let order = m_val.abs();
                            let g = gradient_value(
                                dx,
                                dy,
                                dz,
                                r,
                                derivative,
                                l,
                                order,
                                r_val,
                                dr,
                                breaks_slice,
                                coeffs_slice,
                                nb_usize,
                                rc,
                            );
                            let val = if order == 0 {
                                g.re
                            } else {
                                let scale = if (order & 1) != 0 { -sqrt2 } else { sqrt2 };
                                scale * (if m_val > 0 { g.re } else { g.im })
                            };
                            let row = match rows_slice {
                                Some(r) => r[i],
                                None => i as i64,
                            };
                            unsafe {
                                *out_raw.add(row as usize * npts_usize + j) = val;
                            }
                        }
                    } else {
                        let radial = radial_value(r, breaks_slice, coeffs_slice, nb_usize, rc, l);
                        if radial == 0.0 {
                            for i in 0..nm_usize {
                                let row = match rows_slice {
                                    Some(r) => r[i],
                                    None => i as i64,
                                };
                                unsafe {
                                    *out_raw.add(row as usize * npts_usize + j) = 0.0;
                                }
                            }
                            continue;
                        }
                        let rho = (dx * dx + dy * dy).sqrt();
                        let cos_t = if r > 0.0 { dz / r } else { 0.0 };
                        let sin_t = if r > 0.0 { rho / r } else { 1.0 };
                        let unit = if rho > 0.0 {
                            Complex64::new(dx / rho, dy / rho)
                        } else {
                            Complex64::new(1.0, 0.0)
                        };

                        for i in 0..nm_usize {
                            let m_val = ms_slice[i];
                            let order = m_val.abs();
                            let mut e = Complex64::new(1.0, 0.0);
                            for _ in 0..order {
                                e = e.mul(unit);
                            }
                            let p_lm = legendre(l, order, cos_t, sin_t);
                            let val = if order == 0 {
                                radial * p_lm
                            } else {
                                let scale = if (order & 1) != 0 { -sqrt2 } else { sqrt2 };
                                radial * (scale * p_lm * (if m_val > 0 { e.re } else { e.im }))
                            };
                            let row = match rows_slice {
                                Some(r) => r[i],
                                None => i as i64,
                            };
                            unsafe {
                                *out_raw.add(row as usize * npts_usize + j) = val;
                            }
                        }
                    }
                }
            });
        }
    });
}

///
/// # Safety
///
/// The caller upholds the pointer and length contract of this entry point in
/// `crates/mandacaru-kernels/SAFETY.md`.
pub unsafe fn bloch_shell<S: Kernel>(
    x: *const S,
    y: *const S,
    z: *const S,
    npts: i64,
    center: *const S,
    translations: *const S,
    n_images: i32,
    phases: *const Cx<S>,
    nk: i32,
    support: S,
    breaks: *const S,
    coeffs: *const S,
    nb: i32,
    rc: S,
    l: i32,
    derivative: i32,
    ms: *const i32,
    rows: *const i64,
    nm: i32,
    m_dim: i64,
    out: *mut Cx<S>,
) {
    bloch_shell_weighted(
        x,
        y,
        z,
        npts,
        center,
        translations,
        n_images,
        phases,
        nk,
        support,
        breaks,
        coeffs,
        nb,
        rc,
        l,
        derivative,
        -1,
        ms,
        rows,
        nm,
        m_dim,
        out,
    );
}

/// [`bloch_shell`] with one more by-value argument, `weight`: `-1` is the plain Bloch sum, `0..=2`
/// (valid only with `derivative` in `0..=2`) multiplies the derivative of every image by the
/// component `weight` of that image's own argument `r - center - R`, so the output is the strain
/// tangent `sum_R e^{i k.R} (d_derivative phi)(y) y_weight`. The pointer contract is that of
/// [`bloch_shell`]; `weight` is not read through a pointer.
///
/// # Safety
///
/// The caller upholds the pointer and length contract of this entry point in
/// `crates/mandacaru-kernels/SAFETY.md`.
pub unsafe fn bloch_shell_weighted<S: Kernel>(
    x: *const S,
    y: *const S,
    z: *const S,
    npts: i64,
    center: *const S,
    translations: *const S,
    n_images: i32,
    phases: *const Cx<S>,
    nk: i32,
    support: S,
    breaks: *const S,
    coeffs: *const S,
    nb: i32,
    rc: S,
    l: i32,
    derivative: i32,
    weight: i32,
    ms: *const i32,
    rows: *const i64,
    nm: i32,
    m_dim: i64,
    out: *mut Cx<S>,
) {
    let support2 = support * support;
    let npts_usize = npts as usize;
    let nb_usize = nb as usize;
    let nm_usize = nm as usize;
    let n_images_usize = n_images as usize;
    let nk_usize = nk as usize;
    let m_dim_usize = m_dim as usize;

    let x_slice = std::slice::from_raw_parts(x, npts_usize);
    let y_slice = std::slice::from_raw_parts(y, npts_usize);
    let z_slice = std::slice::from_raw_parts(z, npts_usize);
    let center_slice = std::slice::from_raw_parts(center, 3);
    let trans_slice = std::slice::from_raw_parts(translations, 3 * n_images_usize);
    let phases_slice = std::slice::from_raw_parts(phases, nk_usize * n_images_usize);
    let breaks_slice = std::slice::from_raw_parts(breaks, nb_usize);
    let coeffs_slice = std::slice::from_raw_parts(coeffs, (nb_usize - 1) * 4);
    let ms_slice = std::slice::from_raw_parts(ms, nm_usize);
    let rows_slice = std::slice::from_raw_parts(rows, nm_usize);

    let n_blocks = npts_usize.div_ceil(BLOCK);
    let n_threads = crate::runtime::parallelism();
    let blocks_per_thread = n_blocks.div_ceil(n_threads);

    let out_ptr = out as usize;

    // The blocks `b_start..b_end`; each point's image sum is formed in the same order whichever
    // worker forms it, so the output does not depend on the thread count.
    let work = move |b_start: usize, b_end: usize| {
        let out_raw = out_ptr as *mut Cx<S>;
        let mut hits = vec![0usize; n_images_usize.max(1)];
        // The points each hit image reaches (inside its support), and how many of them.
        let mut inside = vec![0usize; n_images_usize.max(1) * BLOCK];
        let mut reached = vec![0usize; n_images_usize.max(1)];
        let mut buffer = vec![Cx::<S>::default(); n_images_usize.max(1) * nm_usize * BLOCK];

        for b in b_start..b_end {
            let j0 = b * BLOCK;
            let n = std::cmp::min(j0 + BLOCK, npts_usize) - j0;
            let n_hits = block_hits(
                x_slice,
                y_slice,
                z_slice,
                j0,
                n,
                center_slice,
                trans_slice,
                n_images_usize,
                support2,
                &mut hits,
            );
            if n_hits == 0 {
                continue;
            }

            for h in 0..n_hits {
                let shift = &trans_slice[3 * hits[h]..3 * hits[h] + 3];
                let buf_offset = h * nm_usize * BLOCK;
                reached[h] = image_values(
                    x_slice,
                    y_slice,
                    z_slice,
                    j0,
                    n,
                    center_slice,
                    shift,
                    support2,
                    derivative,
                    weight,
                    l,
                    ms_slice,
                    breaks_slice,
                    coeffs_slice,
                    rc,
                    &mut buffer[buf_offset..buf_offset + nm_usize * BLOCK],
                    &mut inside[h * BLOCK..(h + 1) * BLOCK],
                );
            }

            // A point outside an image's support holds zero in that image's values: adding its
            // product with the phase would add a zero to a sum that never holds a negative zero
            // (the caller zeroes `out`), so only the points an image reaches are added, in the
            // same image order.
            for k in 0..nk_usize {
                for i in 0..nm_usize {
                    let target_offset =
                        (k * m_dim_usize + rows_slice[i] as usize) * npts_usize + j0;
                    let target = unsafe { out_raw.add(target_offset) };
                    for h in 0..n_hits {
                        let phase = phases_slice[k * n_images_usize + hits[h]];
                        let val_offset = (h * nm_usize + i) * BLOCK;
                        for &jj in &inside[h * BLOCK..h * BLOCK + reached[h]] {
                            let v = buffer[val_offset + jj];
                            let prod = phase.mul(v);
                            unsafe {
                                let curr = *target.add(jj);
                                *target.add(jj) = curr.add(prod);
                            }
                        }
                    }
                }
            }
        }
    };
    // One worker runs on the calling thread: a lane of an outer parallel region that asks for a
    // single kernel thread starts no thread of its own.
    if n_threads <= 1 {
        work(0, n_blocks);
        return;
    }
    crate::runtime::region(|s| {
        for t in 0..n_threads {
            let b_start = t * blocks_per_thread;
            let b_end = std::cmp::min(b_start + blocks_per_thread, n_blocks);
            if b_start >= b_end {
                continue;
            }
            s.spawn(move || work(b_start, b_end));
        }
    });
}

/// The image-resolved shell: adds `phi_m(r_j - center - R_r)` and its three Cartesian
/// derivatives to `out[s][(r * nm + i) * npts + j]` for every image `r` and component `i`, with
/// no phase and no sum over images (`s = 0` the value, `s = 1 + axis` the derivative along
/// `axis`). It is [`bloch_shell`] of one image at a time with the phase one, once for each of
/// the four samples, for all the images in a single call: the same arithmetic per image, point
/// and sample, so `out[s]` holds the very bits the separate calls would have added (every `out[s]`
/// starts at zero). One call forms one thread region and hands the point blocks out as the
/// workers finish one, which a loop of calls over single images (each its own region, over the
/// few blocks of a chunk of points) cannot do, and the radial function and the angular frame of
/// a point are formed once for the four samples. An image that reaches no point of a block leaves
/// it as it was.
///
/// # Safety
///
/// The caller upholds the pointer and length contract of this entry point in
/// `crates/mandacaru-kernels/SAFETY.md`.
pub unsafe fn bloch_images<S: ImageSample>(
    x: *const f64,
    y: *const f64,
    z: *const f64,
    npts: i64,
    center: *const f64,
    translations: *const f64,
    n_images: i32,
    support: f64,
    breaks: *const f64,
    coeffs: *const f64,
    nb: i32,
    rc: f64,
    l: i32,
    ms: *const i32,
    nm: i32,
    out: [*mut S; 4],
) {
    let support2 = support * support;
    let npts_usize = npts as usize;
    let nb_usize = nb as usize;
    let nm_usize = nm as usize;
    let n_images_usize = n_images as usize;

    let x_slice = std::slice::from_raw_parts(x, npts_usize);
    let y_slice = std::slice::from_raw_parts(y, npts_usize);
    let z_slice = std::slice::from_raw_parts(z, npts_usize);
    let center_slice = std::slice::from_raw_parts(center, 3);
    let trans_slice = std::slice::from_raw_parts(translations, 3 * n_images_usize);
    let breaks_slice = std::slice::from_raw_parts(breaks, nb_usize);
    let coeffs_slice = std::slice::from_raw_parts(coeffs, (nb_usize - 1) * 4);
    let ms_slice = std::slice::from_raw_parts(ms, nm_usize);

    let n_blocks = npts_usize.div_ceil(BLOCK);
    let n_threads = crate::runtime::parallelism().min(n_blocks.max(1));
    let next_block = AtomicUsize::new(0);
    let out_ptr = out.map(|p| p as usize);
    // The first component of each angular order: `m` and `-m` share one frame.
    let sources: Vec<usize> = (0..nm_usize)
        .map(|i| {
            (0..i)
                .find(|&k| ms_slice[k].abs() == ms_slice[i].abs())
                .unwrap_or(i)
        })
        .collect();

    // Each block is formed whole by one worker and writes only its own points of every image's
    // rows, so the output does not depend on which worker takes which block.
    let work = || {
        let out_raw = out_ptr.map(|p| p as *mut S);
        let mut hits = vec![0usize; n_images_usize.max(1)];
        let mut frames = Vec::with_capacity(nm_usize);
        let mut values = vec![Complex64::default(); 4 * nm_usize * BLOCK];
        loop {
            let b = next_block.fetch_add(1, Ordering::Relaxed);
            if b >= n_blocks {
                break;
            }
            let j0 = b * BLOCK;
            let n = std::cmp::min(j0 + BLOCK, npts_usize) - j0;
            let n_hits = block_hits(
                x_slice,
                y_slice,
                z_slice,
                j0,
                n,
                center_slice,
                trans_slice,
                n_images_usize,
                support2,
                &mut hits,
            );
            for &image in &hits[..n_hits] {
                let shift = &trans_slice[3 * image..3 * image + 3];
                image_samples(
                    x_slice,
                    y_slice,
                    z_slice,
                    j0,
                    n,
                    center_slice,
                    shift,
                    support2,
                    l,
                    ms_slice,
                    &sources,
                    breaks_slice,
                    coeffs_slice,
                    rc,
                    &mut values,
                    &mut frames,
                );
                for (sample, out_sample) in out_raw.iter().enumerate() {
                    for i in 0..nm_usize {
                        let target =
                            unsafe { out_sample.add((image * nm_usize + i) * npts_usize + j0) };
                        for jj in 0..n {
                            unsafe {
                                let curr = *target.add(jj);
                                *target.add(jj) =
                                    curr.accumulate(values[(sample * nm_usize + i) * BLOCK + jj]);
                            }
                        }
                    }
                }
            }
        }
    };
    if n_threads <= 1 {
        work();
        return;
    }
    crate::runtime::region(|s| {
        for _ in 0..n_threads {
            s.spawn(work);
        }
    });
}

///
/// # Safety
///
/// The caller upholds the pointer and length contract of this entry point in
/// `crates/mandacaru-kernels/SAFETY.md`.
pub unsafe fn bloch_project<S: Kernel>(
    x: *const S,
    y: *const S,
    z: *const S,
    npts: i64,
    center: *const S,
    translations: *const S,
    n_images: i32,
    support: S,
    breaks: *const S,
    coeffs: *const S,
    nb: i32,
    rc: S,
    l: i32,
    derivative: i32,
    ms: *const i32,
    nm: i32,
    cols: *const Cx<S>,
    p: i32,
    out: *mut Cx<S>,
) {
    let support2 = support * support;
    let npts_usize = npts as usize;
    let nb_usize = nb as usize;
    let nm_usize = nm as usize;
    let n_images_usize = n_images as usize;
    let p_usize = p as usize;

    let x_slice = std::slice::from_raw_parts(x, npts_usize);
    let y_slice = std::slice::from_raw_parts(y, npts_usize);
    let z_slice = std::slice::from_raw_parts(z, npts_usize);
    let center_slice = std::slice::from_raw_parts(center, 3);
    let trans_slice = std::slice::from_raw_parts(translations, 3 * n_images_usize);
    let breaks_slice = std::slice::from_raw_parts(breaks, nb_usize);
    let coeffs_slice = std::slice::from_raw_parts(coeffs, (nb_usize - 1) * 4);
    let ms_slice = std::slice::from_raw_parts(ms, nm_usize);
    let cols_slice = std::slice::from_raw_parts(cols, p_usize * npts_usize);

    let total_size = n_images_usize * nm_usize * p_usize;
    let out_slice = std::slice::from_raw_parts_mut(out, total_size.max(1));
    for item in out_slice.iter_mut() {
        *item = Cx::<S>::default();
    }

    let n_blocks = npts_usize.div_ceil(BLOCK);
    let n_groups = n_blocks.div_ceil(PROJECT_GROUP_BLOCKS);
    let rows = nm_usize * p_usize;

    // The point blocks form fixed groups of `PROJECT_GROUP_BLOCKS`, whatever the thread count:
    // each group sums from zero into a partial and the partials are added to `out` in group order.
    // The work is split by image, not by group: worker `w` owns the images `r` with
    // `r % workers == w`, runs every group in order for its images alone and adds their rows to
    // `out` itself. Every entry of `out` then receives the same additions, in the same order, as
    // the serial sum of the groups, so the result depends neither on the number of workers nor
    // on the run; and a call of one group (a sphere chunk of 2048 points) still spreads over the
    // workers. The rows of an image no block of a group reached hold zeros in its partial and are
    // not added (`out` is never a negative zero, so adding `+0` leaves it as it is).
    let work = npts_usize
        .saturating_mul(n_images_usize)
        .saturating_mul(rows);
    let workers = if work < PROJECT_INLINE_WORK {
        1
    } else {
        crate::runtime::parallelism().min(n_images_usize).max(1)
    };
    let out_addr = out_slice.as_mut_ptr() as usize;
    let task = move |w: usize| {
        let out_raw = out_addr as *mut Cx<S>;
        let mut hits = vec![0usize; n_images_usize.max(1)];
        let mut inside = [0usize; BLOCK];
        let mut buffer = vec![Cx::<S>::default(); nm_usize * BLOCK];
        let mut partial = vec![Cx::<S>::default(); total_size.max(1)];
        let mut touched = vec![false; n_images_usize];
        for group in 0..n_groups {
            let b_start = group * PROJECT_GROUP_BLOCKS;
            let b_end = std::cmp::min(b_start + PROJECT_GROUP_BLOCKS, n_blocks);
            for b in b_start..b_end {
                let j0 = b * BLOCK;
                let n = std::cmp::min(j0 + BLOCK, npts_usize) - j0;
                let n_hits = block_hits(
                    x_slice,
                    y_slice,
                    z_slice,
                    j0,
                    n,
                    center_slice,
                    trans_slice,
                    n_images_usize,
                    support2,
                    &mut hits,
                );
                for h in 0..n_hits {
                    let r_idx = hits[h];
                    if r_idx % workers != w {
                        continue;
                    }
                    touched[r_idx] = true;
                    let shift = &trans_slice[3 * r_idx..3 * r_idx + 3];
                    let n_inside = image_values(
                        x_slice,
                        y_slice,
                        z_slice,
                        j0,
                        n,
                        center_slice,
                        shift,
                        support2,
                        derivative,
                        -1,
                        l,
                        ms_slice,
                        breaks_slice,
                        coeffs_slice,
                        rc,
                        &mut buffer,
                        &mut inside,
                    );

                    let target_base = r_idx * rows;
                    for i in 0..nm_usize {
                        for col_idx in 0..p_usize {
                            let col_offset = col_idx * npts_usize + j0;
                            let mut sum = Cx::new(S::NIL, S::NIL);
                            for t_idx in 0..n_inside {
                                let jj = inside[t_idx];
                                let phi_conj = buffer[i * BLOCK + jj].conj();
                                let col_val = cols_slice[col_offset + jj];
                                sum = sum.add(phi_conj.mul(col_val));
                            }
                            let idx = target_base + i * p_usize + col_idx;
                            partial[idx] = partial[idx].add(sum);
                        }
                    }
                }
            }
            // This group's rows of this worker's images, added in group order and cleared.
            for r_idx in (w..n_images_usize).step_by(workers) {
                if !touched[r_idx] {
                    continue;
                }
                touched[r_idx] = false;
                for idx in r_idx * rows..(r_idx + 1) * rows {
                    // SAFETY: the rows of image `r_idx` belong to this worker alone (`r_idx %
                    // workers == w`), inside the `total_size` entries of `out`.
                    unsafe {
                        let target = out_raw.add(idx);
                        *target = (*target).add(partial[idx]);
                    }
                    partial[idx] = Cx::<S>::default();
                }
            }
        }
    };
    if workers == 1 {
        task(0);
    } else {
        crate::runtime::run_tasks((0..workers).map(|w| move || task(w)));
    }
}
