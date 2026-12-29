//! Coulomb truncation in the directions of a cell that are not periodic (a chain, a layer). The
//! lattice sums run over the periodic translations only, and the reciprocal sums live on an
//! auxiliary box whose non-periodic vectors are orthogonal to the periodic ones and twice the
//! truncation radius `R` long. There the Coulomb kernel `4 pi / G^2` is replaced by the Fourier
//! transform of `1/r` restricted to `|z| < R` (a layer; `z` the normal) or to the cylinder of
//! radius `R` (a chain), so that images across the vacuum do not interact and no dipole couples
//! through it. `R` exceeds every separation between a point of nonzero basis functions and a source
//! of the Gaussian model, so the truncated sum is exact. Every `G = 0` term is dropped for every
//! charge (electrons and nuclei alike): a constant shift of the potential per unit charge that
//! cancels in a neutral cell, so no background term and no cell-mean subtraction appear.
//!
//! The kernel is written `v(G) = 4 pi m(G) / G^2`, the factor `m` replacing the screening factor of
//! the periodic formulas. The short-range kernel `erfc(omega r) / r` of a screened exchange is
//! truncated the same way, by quadrature.
use super::lattice::Cell;
use mandacaru_math::{smearing::Erfc, Result};
use mandacaru_periodic::finite_size::geometry::{
    periodic_projector, rows, truncation_box, truncation_radius, Lattice, Rows,
};
use mandacaru_periodic::finite_size::lit;
use nalgebra::ComplexField;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};

/// The distance (Bohr) a Gaussian model or nuclear charge of exponent `ALPHA = 0.6` reaches, with a
/// margin for the powers `r^l` of the multipoles.
const SOURCE_REACH: f64 = 9.;

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The cell of the periodic Coulomb operator as the finite-size corrections read it, in the scalar
/// of the run: the cell vectors (and, for a chain or a layer, the positions and the basis reach)
/// are converted once from the crystal's float64 geometry, and everything else is formed from them.
pub struct FiniteCell<R: Erfc> {
    /// The lattice of the operator: the auxiliary box of a chain or a layer.
    pub lattice: Lattice<R>,
    /// The cell as given.
    pub given: Lattice<R>,
    /// The projector onto the periodic directions.
    pub projector: Rows<R>,
    /// The truncation radius (zero for a bulk crystal).
    pub range: R,
}

impl<R: Erfc> FiniteCell<R> {
    pub(super) fn new(cell: &Cell, positions: &[[f64; 3]], reach: f64) -> Result<Self> {
        let isolated = cell.isolated;
        let given = Lattice::new(rows(cell.given_vectors()), isolated)?;
        let projector = periodic_projector(&given.a, isolated);
        let range = if cell.is_isolated() {
            let positions: Vec<[R; 3]> = positions.iter().map(|p| p.map(lit)).collect();
            truncation_radius(&projector, &positions, lit(reach), lit(SOURCE_REACH))
        } else {
            R::ZERO
        };
        let lattice = Lattice::new(truncation_box(&given.a, isolated, range), isolated)?;
        Ok(Self {
            lattice,
            given,
            projector,
            range,
        })
    }

    /// Whether axis `i` is periodic.
    pub fn is_periodic_axis(&self, i: usize) -> bool {
        !self.lattice.isolated[i]
    }

    /// Whether some direction is not periodic.
    pub fn is_isolated(&self) -> bool {
        self.lattice.isolated.iter().any(|&i| i)
    }

    /// The factor `m` of the bare kernel `v(G) = 4 pi m(G) / G^2` (`g2 = |G|^2`): one for a bulk
    /// crystal, else the truncated kernel.
    pub(super) fn kernel_factor(&self, g: [R; 3], g2: R) -> R {
        if !self.is_isolated() {
            return R::ONE;
        }
        let dot = |a: [R; 3], b: [R; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let along: [R; 3] = std::array::from_fn(|i| dot(self.projector[i], g));
        let across: [R; 3] = std::array::from_fn(|k| g[k] - along[k]);
        let gp = ComplexField::sqrt(dot(along, along));
        let gt = ComplexField::sqrt(dot(across, across));
        let value = if self.lattice.isolated.iter().filter(|&&b| b).count() == 1 {
            slab(gp, gt, self.range)
        } else {
            cylinder(gp, gt, self.range)
        };
        value * g2 / lit(4. * PI)
    }
}

/// Gauss-Legendre nodes and weights on `[0, 1]`.
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut derivative = 0.;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1., x);
            for k in 2..=n {
                let k = k as f64;
                (p0, p1) = (p1, ((2. * k - 1.) * x * p1 - (k - 1.) * p0) / k);
            }
            derivative = n as f64 * (x * p1 - p0) / (x * x - 1.);
            let step = p1 / derivative;
            x -= step;
            if step.abs() < 1e-15 {
                break;
            }
        }
        let weight = 2. / ((1. - x * x) * derivative * derivative);
        out.push((0.5 * (x + 1.), 0.5 * weight));
    }
    out
}

type Nodes = Arc<Vec<(f64, f64)>>;

/// [`gauss_legendre`] of `n` rounded up to a multiple of 32, formed once.
fn nodes_for(n: usize) -> Nodes {
    static NODES: LazyLock<Mutex<HashMap<usize, Nodes>>> = LazyLock::new(Default::default);
    let n = n.div_ceil(32) * 32;
    let mut held = NODES.lock().unwrap_or_else(PoisonError::into_inner);
    held.entry(n)
        .or_insert_with(|| Arc::new(gauss_legendre(n)))
        .clone()
}

/// The screened kernel of a `(periodic, transverse)` wave vector: many vectors of a reciprocal
/// box share both lengths, and one quadrature serves them all.
fn screened(layer: bool, a: f64, b: f64, r: f64, omega: f64, n: usize) -> f64 {
    const LIMIT: usize = 1 << 20;
    static VALUES: LazyLock<Mutex<HashMap<[u64; 6], f64>>> = LazyLock::new(Default::default);
    // Lengths equal up to the rounding of their vectors are one entry.
    let quantum = |x: f64| (x * 1e11).round() as u64;
    let key = [
        u64::from(layer),
        quantum(a),
        quantum(b.abs()),
        r.to_bits(),
        omega.to_bits(),
        n as u64,
    ];
    if let Some(&v) = VALUES
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
    {
        return v;
    }
    let v = if layer {
        slab_screened(a, b.abs(), r, omega, n)
    } else {
        cylinder_screened(a, b, r, omega, n)
    };
    let mut held = VALUES.lock().unwrap_or_else(PoisonError::into_inner);
    if held.len() >= LIMIT {
        held.clear();
    }
    held.insert(key, v);
    v
}

/// The modified Bessel functions `(K0, K1)` of `x > 0`, from `K_n(x) = int_0^inf e^{-x cosh t}
/// cosh(n t) dt` by the trapezoidal rule (double-exponential decay).
fn bessel_k01<R: Erfc>(x: R) -> (R, R) {
    let step = R::constant(0.5) / ComplexField::sqrt(x);
    let h = if step < R::constant(0.1) {
        step
    } else {
        R::constant(0.1)
    };
    let first = R::constant(0.5) * ComplexField::exp(-x);
    let (mut k0, mut k1) = (first, first);
    let mut t = h;
    loop {
        let c = ComplexField::cosh(t);
        let e = ComplexField::exp(-x * c);
        k0 += e;
        k1 += e * c;
        if x * (c - R::ONE) > R::constant(45.) {
            break;
        }
        t += h;
    }
    (k0 * h, k1 * h)
}

/// The exponential integral `E1(x)`, `x > 0`.
fn expint1(x: f64) -> f64 {
    if x < 1. {
        let (mut sum, mut term) = (0., 1.);
        for k in 1..60 {
            term *= -x / k as f64;
            sum -= term / k as f64;
            if term.abs() < 1e-18 {
                break;
            }
        }
        -0.577_215_664_901_532_9 - x.ln() + sum
    } else {
        // Continued fraction (modified Lentz).
        let mut b = x + 1.;
        let mut c = 1e300;
        let mut d = 1. / b;
        let mut h = d;
        for i in 1..200 {
            let a = -((i * i) as f64);
            b += 2.;
            d = 1. / (a * d + b);
            c = b + a / c;
            let factor = c * d;
            h *= factor;
            if (factor - 1.).abs() < 1e-16 {
                break;
            }
        }
        h * (-x).exp()
    }
}

/// `v(G)` of the Coulomb kernel truncated to the slab `|z| < r` (`gp`: the in-plane length of
/// `G`, `gz`: its component along the normal). `G = 0` is excluded.
fn slab<R: Erfc>(gp: R, gz: R, r: R) -> R {
    let g2 = gp * gp + gz * gz;
    let phase = gz * r;
    let m = if gp < R::constant(1e-12) {
        R::ONE - ComplexField::cos(phase) - phase * ComplexField::sin(phase)
    } else {
        R::ONE
            - ComplexField::exp(-gp * r)
                * (ComplexField::cos(phase) - gz / gp * ComplexField::sin(phase))
    };
    R::constant(4. * PI) * m / g2
}

/// The same for the cylinder of radius `r` about the periodic axis (`gx`: the component along
/// the axis, `gt`: the length of the transverse part). `G = 0` is excluded.
fn cylinder<R: Erfc>(gx: R, gt: R, r: R) -> R {
    if gx < R::constant(1e-12) {
        return R::constant(4. * PI) * (R::ONE - (gt * r).bessel_j0()) / (gt * gt);
    }
    let (k0, k1) = bessel_k01(gx * r);
    let m = R::ONE + gt * r * (gt * r).bessel_j1() * k0 - gx * r * (gt * r).bessel_j0() * k1;
    R::constant(4. * PI) * m / (gx * gx + gt * gt)
}

/// The truncated transform of `erfc(omega r) / r` for a slab, with `n` quadrature points. It
/// includes `G = 0`.
fn slab_screened(gp: f64, gz: f64, r: f64, omega: f64, n: usize) -> f64 {
    let nodes = nodes_for(n);
    let mut sum = 0.;
    for &(u, w) in nodes.iter() {
        let z = r * u;
        // The in-plane transform of the kernel at height z.
        let value = if gp < 1e-8 {
            2. * PI
                * ((-omega * omega * z * z).exp() / (omega * PI.sqrt()) - z * libm::erfc(omega * z))
        } else {
            let x = gp / (2. * omega);
            let decaying = (-gp * z).exp() * libm::erfc(x - omega * z);
            let growing = {
                let e = libm::erfc(x + omega * z);
                if e > 0. {
                    (gp * z + e.ln()).exp()
                } else {
                    0.
                }
            };
            // erfc(x - omega z) - 2 is -erfc(omega z - x): the form below is the screened one.
            PI / gp * ((-gp * z).exp() * 2. - decaying - growing)
        };
        sum += w * (gz * z).cos() * value;
    }
    2. * r * sum
}

/// The same for the cylinder.
fn cylinder_screened(gx: f64, gt: f64, r: f64, omega: f64, n: usize) -> f64 {
    let nodes = nodes_for(n);
    if gx < 1e-8 {
        // The line kernel is E1(omega^2 rho^2); `rho = r u^2` removes the logarithm.
        let mut sum = 0.;
        for &(u, w) in nodes.iter() {
            let rho = r * u * u;
            sum += w * 2. * r * u * rho * libm::j0(gt * rho) * expint1(omega * omega * rho * rho);
        }
        return 2. * PI * sum;
    }
    // The long-range part, `(2/sqrt(pi)) int_0^omega dt sqrt(pi)/t e^{-gx^2/4t^2} I(t)` with
    // `I(t) = 2 pi int_0^r rho J0(gt rho) e^{-t^2 rho^2} d rho`, subtracted from the bare kernel.
    let inner = nodes_for(64);
    let radial: Vec<(f64, f64)> = nodes
        .iter()
        .map(|&(u, w)| (r * u, w * r * r * u * libm::j0(gt * r * u)))
        .collect();
    let mut long = 0.;
    for &(s, ws) in inner.iter() {
        let t = omega * s;
        let damping = (-gx * gx / (4. * t * t)).exp();
        if damping == 0. {
            continue;
        }
        let i: f64 = radial
            .iter()
            .map(|&(rho, w)| w * (-t * t * rho * rho).exp())
            .sum();
        long += omega * ws / t * damping * i;
    }
    cylinder(gx, gt, r) - 2. * 2. * PI * long
}

impl Cell {
    /// The radius of the truncated region: beyond every separation between an evaluation point
    /// within `reach` of an atom and a source within [`SOURCE_REACH`] of another, along the
    /// non-periodic directions.
    pub(super) fn truncation_radius(&self, positions: &[[f64; 3]], reach: f64) -> f64 {
        let p = self.periodic_projector();
        let mut span = 0f64;
        for a in positions {
            for b in positions {
                let d: [f64; 3] = std::array::from_fn(|k| a[k] - b[k]);
                let along: [f64; 3] = std::array::from_fn(|i| dot(p[i], d));
                let across: [f64; 3] = std::array::from_fn(|k| d[k] - along[k]);
                span = span.max(dot(across, across).sqrt());
            }
        }
        // Rounded up to an even number of Bohr, so small displacements keep the same box.
        2. * ((span + reach + SOURCE_REACH) / 2.).ceil()
    }

    /// The periodic and transverse lengths of `g`.
    fn split(&self, g: [f64; 3]) -> (f64, f64) {
        let p = self.periodic_projector();
        let along: [f64; 3] = std::array::from_fn(|i| dot(p[i], g));
        let across: [f64; 3] = std::array::from_fn(|k| g[k] - along[k]);
        (dot(along, along).sqrt(), dot(across, across).sqrt())
    }

    /// `v(G)` of the truncated kernel (Coulomb, or `erfc(omega r) / r`); `n` is the number of
    /// quadrature points of the screened one.
    fn truncated(&self, g: [f64; 3], omega: Option<f64>, n: usize) -> f64 {
        let r = self.range;
        let layer = self.isolated.iter().filter(|&&b| b).count() == 1;
        match (layer, omega) {
            (true, None) => {
                // The kernels are even in the normal component.
                let (gp, gz) = self.split(g);
                slab(gp, gz, r)
            }
            (true, Some(w)) => {
                let (gp, gz) = self.split(g);
                screened(true, gp, gz, r, w, n)
            }
            (false, None) => {
                let (gx, gt) = self.split(g);
                cylinder(gx, gt, r)
            }
            (false, Some(w)) => {
                let (gx, gt) = self.split(g);
                screened(false, gx, gt, r, w, n)
            }
        }
    }

    fn points_for(&self, g2: f64) -> usize {
        96 + (g2.sqrt() * self.range).ceil() as usize
    }

    /// The factor `m` of `v(G) = 4 pi m(G) / G^2` (`g2 = |G|^2`): the screening factor
    /// `1 - exp(-G^2 / 4 omega^2)` of a periodic cell, or the truncated kernel.
    pub(super) fn kernel_factor(&self, g: [f64; 3], g2: f64, omega: Option<f64>) -> f64 {
        if !self.is_isolated() {
            return super::ewald::screening(omega, g2).0;
        }
        self.truncated(g, omega, self.points_for(g2)) * g2 / (4. * PI)
    }

    /// `v(0)` of the truncated short-range kernel.
    pub(super) fn screened_zero(&self, omega: f64) -> f64 {
        self.truncated([0.; 3], Some(omega), self.points_for(0.).max(160))
    }

    /// The strain derivative of `ln(v(G) e^{-G^2/4 alpha} / V)` of a truncated cell under a strain
    /// of the periodic directions, `[i][j] = d / d eps_ij` (zero in the non-periodic ones, and
    /// zero where the kernel vanishes).
    pub(super) fn truncated_slope(
        &self,
        g: [f64; 3],
        omega: Option<f64>,
        alpha: f64,
    ) -> [[f64; 3]; 3] {
        let p = self.periodic_projector();
        let g2 = dot(g, g);
        let n = self.points_for(g2);
        let value = self.truncated(g, omega, n);
        let m = value * g2 / (4. * PI);
        let gp: [f64; 3] = std::array::from_fn(|i| dot(p[i], g));
        // d m / d g along every periodic Cartesian direction.
        let mut dm = [0.; 3];
        if m.abs() > 1e-12 && dot(gp, gp) > 1e-20 {
            let h = 1e-5;
            let factor = |g: [f64; 3]| self.truncated(g, omega, n) * dot(g, g) / (4. * PI);
            for axis in 0..3 {
                let e: [f64; 3] = std::array::from_fn(|i| p[i][axis]);
                if dot(e, e) < 1e-12 {
                    continue;
                }
                let plus: [f64; 3] = std::array::from_fn(|k| g[k] + h * e[k]);
                let minus: [f64; 3] = std::array::from_fn(|k| g[k] - h * e[k]);
                dm[axis] = (factor(plus) - factor(minus)) / (2. * h);
            }
        }
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let kernel = if m.abs() > 1e-12 {
                    -gp[i] * dm[j] / m
                } else {
                    0.
                };
                -p[i][j] + 2. * gp[i] * gp[j] / g2 + gp[i] * gp[j] / (2. * alpha) + kernel
            })
        })
    }
}
