//! The second derivatives of a numerical-orbital basis function: the gradient and the Hessian of
//! `R(r) S(x, y, z)` (a radial table times a real solid-harmonic polynomial), the quantities the
//! nuclear gradient of an atom-centered all-electron calculation differentiates the basis with.
use super::{at_least, center_limit, Orbital, Radial};
use mandacaru_math::Real;
use num_complex::Complex;
use std::f64::consts::PI;

impl Orbital {
    /// The gradient and the Hessian `d_i d_j phi` of the orbital at `point`, in the scalar `R`,
    /// for a numerical or tabulated radial table (`NAO` and `PAW-NAO` bases); `None` for
    /// Gaussian orbitals. On the center the radial derivatives are dropped, as
    /// [`Self::gradient_with_in`] drops them.
    pub fn derivatives_in<R: Real>(&self, point: [R; 3]) -> Option<([R; 3], [[R; 3]; 3])> {
        let is_supported = matches!(self.radial, Radial::Numerical(_) | Radial::Tabulated(_));
        if !is_supported {
            return None;
        }
        type C<R> = Complex<R>;
        let c64 = |re: R, im: R| Complex::new(re, im);
        let zero: C<R> = c64(R::ZERO, R::ZERO);
        let [x, y, z] = std::array::from_fn(|i| point[i] - R::constant(self.center[i]));
        let xs = [x, y, z];
        let r2 = x * x + y * y + z * z;
        let r = r2.root();
        let order = self.m.unsigned_abs() as usize;
        let xy = c64(x, y);
        let mut norm = R::ONE / R::constant(4. * PI).root();
        for k in 1..=order {
            norm *= -(R::constant((2 * k + 1) as f64) / R::constant((2 * k) as f64)).root();
        }
        let mut value = xy.powu(order as u32) * norm;
        let factor = if order > 0 {
            xy.powu(order.saturating_sub(1) as u32) * (norm * R::constant(order as f64))
        } else {
            zero
        };
        let mut grad = [factor, factor * C::<R>::i(), zero];
        let second = if order > 1 {
            xy.powu(order.saturating_sub(2) as u32)
                * (norm * R::constant((order * (order - 1)) as f64))
        } else {
            zero
        };
        let mut hess = [[zero; 3]; 3];
        hess[0][0] = second;
        hess[0][1] = second * C::<R>::i();
        hess[1][0] = hess[0][1];
        hess[1][1] = -second;
        if self.l > order {
            let previous = value;
            let gp = grad;
            let hp = hess;
            let scale = R::constant((2 * order + 3) as f64).root();
            value = previous * (scale * z);
            grad =
                std::array::from_fn(|i| (gp[i] * z + if i == 2 { previous } else { zero }) * scale);
            hess = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    (hp[i][j] * z
                        + if j == 2 { gp[i] } else { zero }
                        + if i == 2 { gp[j] } else { zero })
                        * scale
                })
            });
            let (mut previous, mut gp, mut hp) = (previous, gp, hp);
            for degree in order + 2..=self.l {
                let d = R::constant(degree as f64);
                let o = R::constant(order as f64);
                let four = R::constant(4.);
                let a = ((four * d * d - R::ONE) / (d * d - o * o)).root();
                let b = (((d - R::ONE).powi(2) - o * o) / (four * (d - R::ONE).powi(2) - R::ONE))
                    .root();
                let next = (value * z - previous * (b * r2)) * a;
                let next_grad: [C<R>; 3] = std::array::from_fn(|i| {
                    ((if i == 2 { value } else { zero }) + grad[i] * z
                        - (previous * (R::constant(2.) * xs[i]) + gp[i] * r2) * b)
                        * a
                });
                let next_hess: [[C<R>; 3]; 3] = std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        let product = hess[i][j] * z
                            + if j == 2 { grad[i] } else { zero }
                            + if i == 2 { grad[j] } else { zero };
                        let lower = hp[i][j] * r2
                            + gp[i] * (R::constant(2.) * xs[j])
                            + gp[j] * (R::constant(2.) * xs[i])
                            + if i == j {
                                previous * R::constant(2.)
                            } else {
                                zero
                            };
                        (product - lower * b) * a
                    })
                });
                previous = value;
                gp = grad;
                hp = hess;
                value = next;
                grad = next_grad;
                hess = next_hess;
            }
        }
        let angular = |v: C<R>| {
            if self.m == 0 {
                v.re
            } else {
                R::constant(2.).root()
                    * if order % 2 == 0 { R::ONE } else { -R::ONE }
                    * if self.m > 0 { v.re } else { v.im }
            }
        };
        let a0 = angular(value);
        let a1: [R; 3] = std::array::from_fn(|i| angular(grad[i]));
        let a2: [[R; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| angular(hess[i][j])));
        let on_axis = r > center_limit(point);
        let (f0, f1, f2) = match &self.radial {
            Radial::Numerical(table) => {
                let safe = at_least(r, R::constant(1e-15));
                let (v, d) = table.value_slope_in(safe);
                let c = table.curvature_in(safe);
                let l = R::constant(self.l as f64);
                let power = safe.powi(self.l as i32);
                (
                    v / power,
                    (d - l * v / safe) / power,
                    (c - R::constant(2.) * l * d / safe + l * (l + R::ONE) * v / (safe * safe))
                        / power,
                )
            }
            Radial::Tabulated(table) => {
                let knots = table.knots.as_slice();
                let (first, last) = (R::constant(knots[0]), R::constant(knots[knots.len() - 1]));
                if r > last {
                    (R::ZERO, R::ZERO, R::ZERO)
                } else if r < first && first > R::ZERO {
                    let (y0, y0p) = table.value_slope_in(first);
                    let lf = R::constant(self.l as f64);
                    let (half, two) = (R::constant(0.5), R::constant(2.));
                    let c0 = half * ((lf + two) * y0 - first * y0p);
                    let c2 = y0 - c0;
                    let rl = first.powi(self.l as i32);
                    let t = r / first;
                    let f0 = (c0 + c2 * t * t) / rl;
                    let f2 = two * c2 / (rl * first * first);
                    let f1 = f2 * r;
                    (f0, f1, f2)
                } else if !on_axis {
                    let (v, d) = table.value_slope_in(r);
                    let f0 = if self.l == 0 {
                        v
                    } else if self.l == 1 {
                        d
                    } else {
                        R::ZERO
                    };
                    (f0, R::ZERO, R::ZERO)
                } else {
                    let (v, d) = table.value_slope_in(r);
                    let i = mandacaru_math::spline::interval_in(knots, r);
                    let (xi, xj) = (R::constant(knots[i]), R::constant(knots[i + 1]));
                    let curv = table.curvature();
                    let (si, sj) = (R::constant(curv[i]), R::constant(curv[i + 1]));
                    let b = (r - xi) / (xj - xi);
                    let c = (R::ONE - b) * si + b * sj;
                    let l = R::constant(self.l as f64);
                    let power = r.powi(self.l as i32);
                    (
                        v / power,
                        (d - l * v / r) / power,
                        (c - R::constant(2.) * l * d / r + l * (l + R::ONE) * v / (r * r)) / power,
                    )
                }
            }
            Radial::Gaussian { .. } => return None,
        };
        let gradient = std::array::from_fn(|i| {
            f0 * a1[i]
                + if on_axis {
                    f1 * xs[i] / r * a0
                } else {
                    R::ZERO
                }
        });
        let hessian = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let mut h = f0 * a2[i][j];
                if on_axis {
                    let (ni, nj) = (xs[i] / r, xs[j] / r);
                    let kron = if i == j { R::ONE } else { R::ZERO };
                    h = h
                        + f2 * ni * nj * a0
                        + f1 * (kron - ni * nj) / r * a0
                        + f1 * (ni * a1[j] + nj * a1[i]);
                }
                h
            })
        });
        Some((gradient, hessian))
    }
}
