//! The atomic ZORA operator of a scalar-relativistic all-electron basis: the kinetic operator
//! `p (c^2 / (2 c^2 - V)) p` with `V` the superposition of the free atoms' potentials (so no gauge
//! problem of the full potential and no dependence on the density). Each atom carries its
//! effective potential `V_A(r)` as `W = r V` on a uniform grid with a cubic Hermite interpolant
//! (C1, `W(0) = -Z`), faded to zero at the wall radius of its orbitals; the kernel of the kinetic
//! matrix at a point `x` is `k(x) = 1 / (1 - V(x) / (2 c^2))`, `T_ab = 1/2 int k grad phi_a . grad phi_b`.
use mandacaru_models::relativity::SPEED_OF_LIGHT;

/// `2 c^2` in Hartree atomic units.
pub const TWO_C2: f64 = 2. * SPEED_OF_LIGHT * SPEED_OF_LIGHT;

/// The kernel `k = 1 / (1 - V / (2 c^2))` for a potential `V` (Hartree).
pub fn kernel(v: f64) -> f64 {
    1. / (1. - v / TWO_C2)
}

/// `dk/dV = k^2 / (2 c^2)`.
pub fn kernel_slope(k: f64) -> f64 {
    k * k / TWO_C2
}

/// The free-atom effective potential of one element.
#[derive(Clone, Debug)]
pub struct AtomPotential {
    h: f64,
    radius: f64,
    /// `W = r V` at `r = i h`, `i = 0..=n`.
    w: Vec<f64>,
    /// Its slope at the nodes.
    d: Vec<f64>,
}

impl AtomPotential {
    /// The potential from `W_i = r_i V(r_i)` at `r_i = (i + 1) h` (`values`), the nuclear charge
    /// `z` (`W(0) = -z`) and the radius at which it has been faded to zero.
    pub fn new(h: f64, z: f64, values: &[f64], radius: f64) -> Self {
        let mut w = Vec::with_capacity(values.len() + 1);
        w.push(-z);
        w.extend_from_slice(values);
        let n = w.len();
        let mut d = vec![0.; n];
        for i in 1..n - 1 {
            d[i] = (w[i + 1] - w[i - 1]) / (2. * h);
        }
        if n >= 3 {
            d[0] = (-3. * w[0] + 4. * w[1] - w[2]) / (2. * h);
            d[n - 1] = (3. * w[n - 1] - 4. * w[n - 2] + w[n - 3]) / (2. * h);
        }
        Self { h, radius, w, d }
    }
    /// The distance beyond which the potential is zero (Bohr).
    pub fn radius(&self) -> f64 {
        self.radius
    }
    /// `(V, dV/dr)` at distance `r` from the nucleus (zero beyond the radius).
    pub fn at(&self, r: f64) -> (f64, f64) {
        if r >= self.radius {
            return (0., 0.);
        }
        let r = r.max(1e-12);
        let x = r / self.h;
        let i = (x.floor() as usize).min(self.w.len() - 2);
        let t = x - i as f64;
        let (t2, t3) = (t * t, t * t * t);
        let (h00, h10, h01, h11) = (
            2. * t3 - 3. * t2 + 1.,
            t3 - 2. * t2 + t,
            -2. * t3 + 3. * t2,
            t3 - t2,
        );
        let w = h00 * self.w[i]
            + h10 * self.h * self.d[i]
            + h01 * self.w[i + 1]
            + h11 * self.h * self.d[i + 1];
        let (g00, g10, g01, g11) = (
            6. * t2 - 6. * t,
            3. * t2 - 4. * t + 1.,
            -6. * t2 + 6. * t,
            3. * t2 - 2. * t,
        );
        let dw = (g00 * self.w[i] + g01 * self.w[i + 1]) / self.h
            + g10 * self.d[i]
            + g11 * self.d[i + 1];
        (w / r, dw / r - w / (r * r))
    }
}

/// The potential `V_A(|p - c|)` of one atom at `c` at the point `p` and its gradient with respect
/// to `p` (zero beyond the atom's radius).
pub fn source(potential: &AtomPotential, p: [f64; 3], c: [f64; 3]) -> (f64, [f64; 3]) {
    let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if r >= potential.radius() {
        return (0., [0.; 3]);
    }
    let (v, dv) = potential.at(r);
    let s = dv / r.max(1e-12);
    (v, [s * d[0], s * d[1], s * d[2]])
}

impl AtomPotential {
    /// `(V, dV/dr, d2V/dr2)` at distance `r` from the nucleus (zero beyond the radius): the
    /// second derivative of the cubic Hermite interpolant (piecewise linear), the exact
    /// derivative of the slope [`Self::at`] returns.
    pub fn at_second(&self, r: f64) -> (f64, f64, f64) {
        if r >= self.radius {
            return (0., 0., 0.);
        }
        let (v, dv) = self.at(r);
        let r = r.max(1e-12);
        let x = r / self.h;
        let i = (x.floor() as usize).min(self.w.len() - 2);
        let t = x - i as f64;
        let d2w = ((12. * t - 6.) * self.w[i] + (-12. * t + 6.) * self.w[i + 1])
            / (self.h * self.h)
            + ((6. * t - 4.) * self.d[i] + (6. * t - 2.) * self.d[i + 1]) / self.h;
        // V = W / r: V' = W' / r - W / r^2, V'' = W'' / r - 2 W' / r^2 + 2 W / r^3.
        let w = v * r;
        let dw = (dv + v / r) * r;
        (v, dv, d2w / r - 2. * dw / (r * r) + 2. * w / (r * r * r))
    }
}

/// The Hessian with respect to `p` of the potential `V_A(|p - c|)` of one atom at `c` (zero
/// beyond the atom's radius): the derivative of the gradient [`source`] returns.
pub fn source_hessian(potential: &AtomPotential, p: [f64; 3], c: [f64; 3]) -> [[f64; 3]; 3] {
    let d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if r >= potential.radius() {
        return [[0.; 3]; 3];
    }
    let (_, dv, d2v) = potential.at_second(r);
    let r = r.max(1e-12);
    let n = [d[0] / r, d[1] / r, d[2] / r];
    let mut h = [[0.; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let delta = if i == j { 1. } else { 0. };
            h[i][j] = d2v * n[i] * n[j] + dv / r * (delta - n[i] * n[j]);
        }
    }
    h
}
