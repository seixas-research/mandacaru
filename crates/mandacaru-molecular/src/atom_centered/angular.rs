//! The angular quadrature (the stored Lebedev rules, whose weights sum to `4 pi`) and the real spherical harmonics.
use crate::invalid;
use mandacaru_basis::{bragg_slater_bohr, AngularPruningKind, PartitionKind};
use mandacaru_math::{Real, Result};
use std::f64::consts::PI;

/// A rule on the unit sphere: directions and weights that sum to `4 pi`.
///
/// A rule may be made of radial blocks, each a whole rule of its own on a slice of `direction`
/// and `weight`: `blocks[i] = (radius, end)` is the slice that ends at `end` (and starts where the
/// block before ends). `block_degrees[i]` records the Lebedev/hexagonal degree of block `i` so
/// element-dependent multi-zone pruning can share one compact `Sphere` across all atoms.
pub struct Sphere<R = f64> {
    pub direction: Vec<[R; 3]>,
    pub weight: Vec<R>,
    pub blocks: Vec<(f64, usize)>,
    pub block_degrees: Vec<usize>,
}

impl<R> Sphere<R> {
    /// One rule, serving every radius.
    pub fn single(direction: Vec<[R; 3]>, weight: Vec<R>) -> Self {
        let len = weight.len();
        Self {
            direction,
            weight,
            blocks: vec![(f64::INFINITY, len)],
            block_degrees: vec![0],
        }
    }

    /// One rule of known `degree`, serving every radius.
    pub fn single_with_degree(direction: Vec<[R; 3]>, weight: Vec<R>, degree: usize) -> Self {
        let len = weight.len();
        Self {
            direction,
            weight,
            blocks: vec![(f64::INFINITY, len)],
            block_degrees: vec![degree],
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

    /// The Lebedev/hexagonal degree of direction index `d` (or `usize::MAX` for unlabelled rules).
    #[inline]
    pub fn degree_of_dir(&self, d: usize) -> usize {
        for (&(_, end), &deg) in self.blocks.iter().zip(&self.block_degrees) {
            if d < end {
                return if deg == 0 { usize::MAX } else { deg };
            }
        }
        usize::MAX
    }

    /// The indices of the directions belonging to the stored block of Lebedev/hexagonal `degree`
    /// (falling back to the last/finest block if an exact match is not present).
    pub fn block_for_degree(&self, degree: usize) -> std::ops::Range<usize> {
        let mut start = 0;
        for (&(_, end), &deg) in self.blocks.iter().zip(&self.block_degrees) {
            if deg == degree {
                return start..end;
            }
            start = end;
        }
        // Fallback: last block.
        let n = self.blocks.len();
        if n == 0 {
            0..0
        } else {
            let s = if n > 1 { self.blocks[n - 2].1 } else { 0 };
            s..self.blocks[n - 1].1
        }
    }
}

impl Sphere {
    /// The same rule with every number rounded once into `R`.
    pub fn cast<R: Real>(&self) -> Sphere<R> {
        Sphere {
            direction: self.direction.iter().map(|d| d.map(R::constant)).collect(),
            weight: self.weight.iter().map(|&w| R::constant(w)).collect(),
            blocks: self.blocks.clone(),
            block_degrees: self.block_degrees.clone(),
        }
    }
}

/// Canonical stored Lebedev degree serving a requested `degree` (`<= 95`).
pub fn canonical_lebedev_degree(degree: usize) -> usize {
    match degree {
        0..=3 => 3,
        4..=5 => 5,
        6..=7 => 7,
        8..=9 => 9,
        10..=11 => 11,
        12..=15 => 15,
        16..=17 => 17,
        18..=23 => 23,
        24..=29 => 29,
        30..=35 => 35,
        36..=41 => 41,
        42..=47 => 47,
        48..=59 => 59,
        _ => 95,
    }
}

/// Lebedev angular degree for a shell at radius `r` (Bohr) around an atom of atomic number `z`
/// under pruning policy `pruning`, base/maximum degree `level_degree` (`explicit_degree == true`
/// when user-overridden via `angular_degree`), periodicity `periodic`, and partition `partition`.
pub fn shell_degree(
    pruning: AngularPruningKind,
    level_degree: usize,
    explicit_degree: bool,
    r: f64,
    z: u8,
    periodic: bool,
    partition: PartitionKind,
) -> usize {
    let r_bs = bragg_slater_bohr(z);
    let x = r / r_bs;
    let raw = match pruning {
        AngularPruningKind::None => {
            if periodic && !explicit_degree && r >= 1.0 {
                match level_degree {
                    29 => 59,
                    47 => 95,
                    d => d,
                }
            } else {
                level_degree
            }
        }
        AngularPruningKind::Sg1 => {
            let (a1, a2, a3, a4) = if z <= 2 {
                (0.25, 0.50, 1.00, 4.50)
            } else if z <= 10 {
                (0.1667, 0.50, 0.90, 3.50)
            } else {
                (0.10, 0.40, 0.80, 2.50)
            };
            let max_d = if explicit_degree { level_degree } else { 23 };
            if x < a1 {
                3.min(max_d)
            } else if x < a2 {
                9.min(max_d)
            } else if x < a3 {
                15.min(max_d)
            } else if x < a4 || periodic {
                max_d
            } else {
                15.min(max_d)
            }
        }
        AngularPruningKind::TreutlerAhlrichs => {
            let outer = if periodic && !explicit_degree {
                match partition {
                    PartitionKind::Delley | PartitionKind::DelleyR2 => level_degree,
                    PartitionKind::Ssf | PartitionKind::SsfRadii => {
                        if level_degree <= 23 {
                            29
                        } else if level_degree <= 29 {
                            47
                        } else {
                            59
                        }
                    }
                }
            } else {
                level_degree
            };
            let (p_in, p_mid) = if level_degree <= 23 {
                (11, 15)
            } else if level_degree <= 29 {
                (11, 17)
            } else {
                (17, 23)
            };
            if r < r_bs / 3.0 {
                p_in.min(outer)
            } else if r < r_bs / 2.0 {
                p_mid.min(outer)
            } else {
                outer
            }
        }
        AngularPruningKind::MurrayHandyLaming => {
            let (a1, a2, a3, a4) = if z <= 2 {
                (0.25, 0.50, 1.00, 4.50)
            } else if z <= 10 {
                (0.1667, 0.50, 0.90, 3.50)
            } else {
                (0.10, 0.40, 0.80, 2.50)
            };
            let (z1, z2, z3, z4, z5) = if level_degree <= 23 {
                (11, 15, 17, level_degree, 11)
            } else if level_degree <= 29 {
                (11, 17, 23, level_degree, 17)
            } else {
                (17, 23, 29, level_degree, 23)
            };
            if x < a1 {
                z1.min(z4)
            } else if x < a2 {
                z2.min(z4)
            } else if x < a3 {
                z3.min(z4)
            } else if x < a4 {
                z4
            } else {
                z5.min(z4)
            }
        }
        AngularPruningKind::Auto => {
            let (b1, b2, b3, b4) = if z <= 10 {
                (0.25, 0.50, 0.90, 4.50)
            } else {
                (0.15, 0.35, 0.70, 4.00)
            };
            let (z1, z2, z3, z5) = if level_degree <= 23 {
                (11, 15, 17, 11)
            } else if level_degree <= 29 {
                (11, 17, 23, 17)
            } else {
                (17, 23, 29, 23)
            };
            let z4 = if periodic && !explicit_degree {
                match partition {
                    PartitionKind::Delley | PartitionKind::DelleyR2 => {
                        if level_degree <= 23 {
                            23
                        } else if level_degree <= 29 {
                            29
                        } else {
                            47
                        }
                    }
                    PartitionKind::Ssf | PartitionKind::SsfRadii => {
                        if level_degree <= 23 {
                            29
                        } else if level_degree <= 29 {
                            // Heavy periodic elements (Z > 10, e.g. Au) converge to <0.7 meV/at
                            // angular error and 0.80 meV/at egg-box at Lebedev-41 (590 pts); keep
                            // 47 (770 pts) for short-bond light covalent SSF crystals (Z <= 10).
                            if z > 10 {
                                41
                            } else {
                                47
                            }
                        } else {
                            59
                        }
                    }
                }
            } else {
                level_degree
            };
            if x < b1 {
                z1.min(z4)
            } else if x < b2 {
                z2.min(z4)
            } else if x < b3 {
                z3.min(z4)
            } else if x < b4 || periodic {
                z4
            } else {
                z5.min(z4)
            }
        }
    };
    canonical_lebedev_degree(raw)
}

impl Sphere {
    /// Concatenate multiple distinct Lebedev rules (sorted, deduplicated) into one multi-block
    /// `Sphere` where each block is an independent $O_h$-invariant rule indexed by its degree.
    pub fn from_degrees(degrees: &[usize]) -> Result<Self> {
        let mut uniq: Vec<usize> = degrees
            .iter()
            .map(|&d| canonical_lebedev_degree(d))
            .collect();
        uniq.sort_unstable();
        uniq.dedup();
        if uniq.is_empty() {
            return Err(invalid("a sphere needs at least one angular degree"));
        }
        if uniq.len() == 1 {
            return Self::new(uniq[0]);
        }
        let mut direction = Vec::new();
        let mut weight = Vec::new();
        let mut blocks = Vec::with_capacity(uniq.len());
        let mut block_degrees = Vec::with_capacity(uniq.len());
        for deg in uniq {
            let sub = Self::new(deg)?;
            direction.extend(sub.direction);
            weight.extend(sub.weight);
            blocks.push((f64::INFINITY, weight.len()));
            block_degrees.push(deg);
        }
        Ok(Self {
            direction,
            weight,
            blocks,
            block_degrees,
        })
    }

    /// Concatenate multiple distinct $D_{6h}$-invariant hexagonal rules into one multi-block `Sphere`.
    pub fn hexagonal_from_degrees(degrees: &[usize], frame: [[f64; 3]; 3]) -> Self {
        let mut uniq: Vec<usize> = degrees
            .iter()
            .map(|&d| canonical_lebedev_degree(d))
            .collect();
        uniq.sort_unstable();
        uniq.dedup();
        if uniq.len() == 1 {
            return Self::hexagonal(uniq[0], frame);
        }
        let mut direction = Vec::new();
        let mut weight = Vec::new();
        let mut blocks = Vec::with_capacity(uniq.len());
        let mut block_degrees = Vec::with_capacity(uniq.len());
        for deg in uniq {
            // Hexagonal L2 outer uses degree 71 when Lebedev would use 95.
            let hex_deg = if deg == 95 { 71 } else { deg };
            let sub = Self::hexagonal(hex_deg, frame);
            direction.extend(sub.direction);
            weight.extend(sub.weight);
            blocks.push((f64::INFINITY, weight.len()));
            block_degrees.push(deg);
        }
        Self {
            direction,
            weight,
            blocks,
            block_degrees,
        }
    }

    /// `core` inside `radius` (Bohr), `outer` beyond.
    fn shelled(radius: f64, core: Self, outer: Self) -> Self {
        let mut direction = core.direction;
        let mut weight = core.weight;
        let inner = weight.len();
        let core_deg = core.block_degrees.first().copied().unwrap_or(0);
        let outer_deg = outer.block_degrees.first().copied().unwrap_or(0);
        direction.extend(outer.direction);
        weight.extend(outer.weight);
        let blocks = vec![(radius, inner), (f64::INFINITY, weight.len())];
        let block_degrees = vec![core_deg, outer_deg];
        Self {
            direction,
            weight,
            blocks,
            block_degrees,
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
    /// degree 59 or 95. Directions are ordered by spatial octant patch so small chunks of
    /// consecutive points on a shell have tight bounding spheres for active-orbital screening.
    pub fn new(degree: usize) -> Result<Self> {
        let (direction, weight) = mandacaru_paw::lebedev::sphere_rule(degree)
            .ok_or_else(|| invalid("no angular rule of that degree"))?;
        let mut order: Vec<usize> = (0..direction.len()).collect();
        order.sort_by(|&a, &b| {
            let key = |u: [f64; 3]| {
                let oct =
                    ((u[0] >= 0.0) as u8) << 2 | ((u[1] >= 0.0) as u8) << 1 | ((u[2] >= 0.0) as u8);
                let polar = u[2].abs() >= 0.5;
                let phi = u[1].atan2(u[0]);
                (oct, polar, phi.to_bits(), u[2].to_bits())
            };
            key(direction[a]).cmp(&key(direction[b]))
        });
        let sorted_dir = order.iter().map(|&i| direction[i]).collect();
        let sorted_wt = order.iter().map(|&i| weight[i]).collect();
        Ok(Self::single_with_degree(
            sorted_dir,
            sorted_wt,
            canonical_lebedev_degree(degree),
        ))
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
        Self::single_with_degree(direction, weight, canonical_lebedev_degree(degree))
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
