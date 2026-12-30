//! The angular quadrature (the stored Lebedev rules, whose weights sum to `4 pi`) and the real spherical harmonics.
use crate::invalid;
use mandacaru_math::{Real, Result};
use std::f64::consts::PI;

/// A rule on the unit sphere: directions and weights that sum to `4 pi`.
///
/// A rule may be made of radial blocks, each a whole rule of its own on a slice of `direction`
/// and `weight`: `blocks[i] = (radius, end)` is the slice that ends at `end` (and starts where the
/// block before ends) for the shells of radius below `radius` (Bohr). A plain rule is one block.
pub struct Sphere<R = f64> {
    pub direction: Vec<[R; 3]>,
    pub weight: Vec<R>,
    pub blocks: Vec<(f64, usize)>,
}

impl<R> Sphere<R> {
    /// One rule, serving every radius.
    pub fn single(direction: Vec<[R; 3]>, weight: Vec<R>) -> Self {
        let blocks = vec![(f64::INFINITY, weight.len())];
        Self {
            direction,
            weight,
            blocks,
        }
    }

    /// The indices of the directions of the shell of radius `r` (Bohr).
    pub fn shell(&self, r: f64) -> std::ops::Range<usize> {
        let mut start = 0;
        for &(radius, end) in &self.blocks {
            if r < radius {
                return start..end;
            }
            start = end;
        }
        0..0
    }
}

impl Sphere {
    /// The same rule with every number rounded once into `R`.
    pub fn cast<R: Real>(&self) -> Sphere<R> {
        Sphere {
            direction: self.direction.iter().map(|d| d.map(R::constant)).collect(),
            weight: self.weight.iter().map(|&w| R::constant(w)).collect(),
            blocks: self.blocks.clone(),
        }
    }
}

impl Sphere {
    /// `core` inside `radius` (Bohr), `outer` beyond.
    fn shelled(radius: f64, core: Self, outer: Self) -> Self {
        let mut direction = core.direction;
        let mut weight = core.weight;
        let inner = weight.len();
        direction.extend(outer.direction);
        weight.extend(outer.weight);
        let blocks = vec![(radius, inner), (f64::INFINITY, weight.len())];
        Self {
            direction,
            weight,
            blocks,
        }
    }

    /// The angular rule of a crystal for a level of Lebedev degree `degree`. Level 0 (degree 23)
    /// keeps the stored rule. A crystal needs more than a molecule at the other levels: the walls
    /// of the confined functions of many neighbors cross each atom's spheres, and Lebedev 29 and
    /// 47 leave frozen-phonon frequencies up to 56 and 11 % off. Within 1 Bohr of its own
    /// nucleus a shell keeps the level's degree (the integrand is nearly spherical there);
    /// beyond, level 1 takes Lebedev 59 and level 2 Lebedev 95. All are invariant under the
    /// cubic group.
    pub fn periodic(degree: usize) -> Result<Self> {
        let outer = match degree {
            29 => 59,
            47 => 95,
            _ => return Self::new(degree),
        };
        Ok(Self::shelled(1.0, Self::new(degree)?, Self::new(outer)?))
    }

    /// The hexagonal rule that goes with [`Self::periodic`] for the same level: product rules,
    /// of degree 29 inside 1 Bohr and beyond it 59 at level 1 and 71 at level 2.
    pub fn periodic_hexagonal(degree: usize, frame: [[f64; 3]; 3]) -> Self {
        let outer = match degree {
            29 => 59,
            47 => 71,
            _ => return Self::hexagonal(degree, frame),
        };
        Self::shelled(
            1.0,
            Self::hexagonal(29, frame),
            Self::hexagonal(outer, frame),
        )
    }

    /// The rule exact to at least `degree` (17, 23, 29 or 47 are kept), or the finer rule of
    /// degree 59 or 95.
    pub fn new(degree: usize) -> Result<Self> {
        let (direction, weight) = mandacaru_paw::lebedev::sphere_rule(degree)
            .ok_or_else(|| invalid("no angular rule of that degree"))?;
        Ok(Self::single(direction, weight))
    }

    /// A Gauss-Legendre in `cos(theta)` times uniform azimuthal `phi` product rule on the unit
    /// sphere, oriented in the orthonormal frame `[e1, e2, e3]` (`e3` the polar axis): exact for
    /// every spherical harmonic up to `degree` and invariant under the full hexagonal point group
    /// `D_6h` about `e3` (with mirrors/two-fold axes aligned at multiples of `pi / 6` from `e1`).
    pub fn hexagonal(degree: usize, frame: [[f64; 3]; 3]) -> Self {
        let n_theta = (degree + 1).div_ceil(2).max(2);
        let n_phi = (degree + 1).div_ceil(6).max(1) * 6;
        let (nodes, weights) = gauss_legendre(n_theta);
        let phi_weight = 2. * PI / n_phi as f64;
        let [e1, e2, e3] = frame;
        let mut direction = Vec::with_capacity(n_theta * n_phi);
        let mut weight = Vec::with_capacity(n_theta * n_phi);
        for (&t, &wt) in nodes.iter().zip(&weights) {
            let sin_t = (1. - t * t).max(0.).sqrt();
            let w = wt * phi_weight;
            for j in 0..n_phi {
                let phi = j as f64 * phi_weight;
                let (cp, sp) = (phi.cos(), phi.sin());
                let x = sin_t * cp;
                let y = sin_t * sp;
                direction.push([
                    x * e1[0] + y * e2[0] + t * e3[0],
                    x * e1[1] + y * e2[1] + t * e3[1],
                    x * e1[2] + y * e2[2] + t * e3[2],
                ]);
                weight.push(w);
            }
        }
        Self::single(direction, weight)
    }
}

/// The `n`-point Gauss-Legendre nodes in `(-1, 1)` and weights summing to `2`, symmetric about 0.
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.; n];
    let mut weights = vec![0.; n];
    let half = n.div_ceil(2);
    for i in 0..half {
        let mut x = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        for _ in 0..32 {
            let mut p0 = 1.;
            let mut p1 = x;
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let dp = n as f64 * (x * p1 - p0) / (x * x - 1.);
            let step = p1 / dp;
            x -= step;
            if step.abs() <= 1e-16 {
                break;
            }
        }
        if n % 2 == 1 && i == half - 1 {
            x = 0.;
        }
        let mut p0 = 1.;
        let mut p1 = x;
        for k in 2..=n {
            let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
            p0 = p1;
            p1 = p2;
        }
        let dp = n as f64 * (x * p1 - p0) / (x * x - 1.);
        let w = 2. / ((1. - x * x) * dp * dp);
        nodes[i] = x;
        nodes[n - 1 - i] = -x;
        weights[i] = w;
        weights[n - 1 - i] = w;
    }
    (nodes, weights)
}

/// The number of real harmonics up to `lmax`.
pub fn count(lmax: usize) -> usize {
    (lmax + 1) * (lmax + 1)
}

/// `(N_lm, sqrt(2) N_lm)` of the real harmonics, `[l][m]`: they depend on the degree and order
/// alone, and a Hartree map asks for the harmonics at every point of every atom.
static NORMS: std::sync::LazyLock<[[(f64, f64); 32]; 32]> = std::sync::LazyLock::new(|| {
    let mut table = [[(0., 0.); 32]; 32];
    for (l, row) in table.iter_mut().enumerate() {
        for (m, entry) in row.iter_mut().enumerate().take(l + 1) {
            let mut ratio = 1.0f64;
            for k in l - m + 1..=l + m {
                ratio /= k as f64;
            }
            let norm = ((2 * l + 1) as f64 / (4. * PI) * ratio).sqrt();
            *entry = (norm, norm * std::f64::consts::SQRT_2);
        }
    }
    table
});

/// The orthonormal real harmonics `Y_lm(u)` of a unit vector, `l = 0..=lmax`, in the order
/// `l^2 + l + m` (`m` from `-l` to `l`; `m < 0` the sine-like). `out` has `count(lmax)` entries.
pub fn harmonics<R: Real>(lmax: usize, u: [R; 3], out: &mut [R]) {
    let [x, y, z] = u;
    let norms = &*NORMS;
    // (x + i y)^m as (cos-like, sin-like) of the unit vector (the sin^m is inside).
    let (mut cm, mut sm) = (R::ONE, R::ZERO);
    let mut double_factorial = 1.0f64;
    let mut q = [R::ZERO; 32];
    for m in 0..=lmax {
        if m > 0 {
            let next = (cm * x - sm * y, sm * x + cm * y);
            (cm, sm) = next;
            double_factorial *= (2 * m - 1) as f64;
        }
        // Q_l^m: the associated Legendre function without sin^m (and without its sign).
        q[m] = R::constant(double_factorial);
        if m < lmax {
            q[m + 1] = R::constant((2 * m + 1) as f64) * z * q[m];
        }
        for l in m + 2..=lmax {
            q[l] = (R::constant((2 * l - 1) as f64) * z * q[l - 1]
                - R::constant((l + m - 1) as f64) * q[l - 2])
                / R::constant((l - m) as f64);
        }
        for l in m..=lmax {
            let (norm, doubled) = norms[l][m];
            let index = l * l + l;
            if m == 0 {
                out[index] = R::constant(norm) * q[l];
            } else {
                let scale = R::constant(doubled) * q[l];
                out[index + m] = scale * cm;
                out[index - m] = scale * sm;
            }
        }
    }
}

/// The real harmonics of a unit vector and their gradients on the sphere (the tangential
/// gradient with respect to the Cartesian position of the unit vector, `grad Y` of
/// `Y(x / |x|)` at `|x| = 1`): `value` has `count(lmax)` entries, `gradient[k]` the same.
pub fn harmonics_with_gradient<R: Real>(
    lmax: usize,
    u: [R; 3],
    value: &mut [R],
    gradient: &mut [Vec<R>; 3],
) {
    let [x, y, z] = u;
    let norms = &*NORMS;
    let n = count(lmax);
    // On the stack up to degree 15: a force pass calls this at every point of every atom.
    let mut small = [[R::ZERO; 3]; 256];
    let mut large = Vec::new();
    let raw: &mut [[R; 3]] = if n <= small.len() {
        &mut small[..n]
    } else {
        large.resize(n, [R::ZERO; 3]);
        &mut large
    };
    let (mut cm, mut sm) = (R::ONE, R::ZERO);
    let (mut cm1, mut sm1) = (R::ZERO, R::ZERO);
    let mut double_factorial = 1.0f64;
    let mut q = [R::ZERO; 32];
    let mut dq = [R::ZERO; 32];
    for m in 0..=lmax {
        if m > 0 {
            cm1 = cm;
            sm1 = sm;
            let next = (cm * x - sm * y, sm * x + cm * y);
            (cm, sm) = next;
            double_factorial *= (2 * m - 1) as f64;
        }
        let mf = R::constant(m as f64);
        // d cm / d(x, y) and d sm / d(x, y).
        let dc = [mf * cm1, -(mf * sm1)];
        let ds = [mf * sm1, mf * cm1];
        q[m] = R::constant(double_factorial);
        dq[m] = R::ZERO;
        if m < lmax {
            q[m + 1] = R::constant((2 * m + 1) as f64) * z * q[m];
            dq[m + 1] = R::constant((2 * m + 1) as f64) * q[m];
        }
        for l in m + 2..=lmax {
            let a = R::constant((2 * l - 1) as f64);
            let b = R::constant((l + m - 1) as f64);
            let c = R::constant((l - m) as f64);
            q[l] = (a * z * q[l - 1] - b * q[l - 2]) / c;
            dq[l] = (a * (q[l - 1] + z * dq[l - 1]) - b * dq[l - 2]) / c;
        }
        for l in m..=lmax {
            let (norm, doubled) = norms[l][m];
            let index = l * l + l;
            if m == 0 {
                value[index] = R::constant(norm) * q[l];
                raw[index] = [R::ZERO, R::ZERO, R::constant(norm) * dq[l]];
            } else {
                let scale = R::constant(doubled);
                value[index + m] = scale * q[l] * cm;
                value[index - m] = scale * q[l] * sm;
                raw[index + m] = [
                    scale * q[l] * dc[0],
                    scale * q[l] * dc[1],
                    scale * dq[l] * cm,
                ];
                raw[index - m] = [
                    scale * q[l] * ds[0],
                    scale * q[l] * ds[1],
                    scale * dq[l] * sm,
                ];
            }
        }
    }
    for (i, g) in raw.iter().enumerate() {
        let radial = g[0] * x + g[1] * y + g[2] * z;
        gradient[0][i] = g[0] - radial * x;
        gradient[1][i] = g[1] - radial * y;
        gradient[2][i] = g[2] - radial * z;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Beyond its inner radius the level-2 rule of a crystal keeps the harmonics up to the
    /// level's multipole cutoff (16) orthonormal, and every block maps onto itself under the
    /// three-fold turn about the cube diagonal, a four-fold turn and the inversion (the cubic
    /// group).
    #[test]
    fn the_periodic_rules_integrate_multipoles_and_keep_the_cubic_group() {
        let level1 = Sphere::periodic(29).unwrap();
        assert_eq!(level1.shell(0.9), 0..302);
        assert_eq!(level1.shell(1.1), 302..302 + 1202);
        let sphere = Sphere::periodic(47).unwrap();
        assert_eq!(sphere.shell(0.5), 0..770);
        assert_eq!(sphere.shell(1.5), 770..770 + 3074);
        let n = count(16);
        let mut gram = vec![0.; n * n];
        let mut y = vec![0.; n];
        for d in sphere.shell(1.5) {
            harmonics(16, sphere.direction[d], &mut y);
            for i in 0..n {
                for j in 0..n {
                    gram[i * n + j] += sphere.weight[d] * y[i] * y[j];
                }
            }
        }
        let worst = (0..n * n)
            .map(|k| (gram[k] - if k / n == k % n { 1. } else { 0. }).abs())
            .fold(0., f64::max);
        assert!(worst < 1e-9, "{worst}");
        let generators = [
            [[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]],
            [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]],
            [[-1., 0., 0.], [0., -1., 0.], [0., 0., -1.]],
        ];
        for s in generators {
            let map = crate::atom_centered::periodic::grid::direction_map(&sphere, &s).unwrap();
            for (i, &j) in map.iter().enumerate() {
                assert_eq!(sphere.shell(0.5).contains(&i), j < 770);
                assert!((sphere.weight[i] - sphere.weight[j as usize]).abs() < 1e-15);
            }
        }
    }
}
