//! The one-center Coulomb tensor `Delta W[a, b, c, d]` of a PAW sphere: the
//! all-electron pair-pair Coulomb energy minus the smooth one with the
//! compensation charges, assembled from the multipole expansion of `1/r12`
//! (a radial double integral per `L` times the angular couplings).
use super::{
    checks::interpolate_linear,
    invalid,
    multipole::{gaunt, gaunt_grid_in, multipole_range, shape_function},
    onecenter_radial::{long_range_radial_kernel, radial_coulomb_weighted},
};
use mandacaru_math::{product, spline::simpson_weights, Context, Error, Real, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::{collections::HashMap, f64::consts::PI, mem::size_of};

/// Radial points of the one-center quadrature (uniform, inside the sphere).
pub const ONE_CENTER_POINTS: usize = 600;

/// The projector basis the partial waves multiplying `<chi_k|` are taken in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    /// `sum_i (B^-1)_{ki} phi_i`, with `B` the Vanderbilt matrix.
    Raw,
    /// The dual partial waves themselves.
    Dual,
}

impl Basis {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "raw" => Ok(Self::Raw),
            "dual" => Ok(Self::Dual),
            other => Err(invalid(format!("unknown projector basis {other:?}"))),
        }
    }
}

/// One channel's partial waves on the dataset grid (`waves x grid`, row major).
#[derive(Clone, Copy)]
pub struct Channel<'a, R: Real = f64> {
    pub l: usize,
    pub waves: usize,
    pub ae: &'a [R],
    pub ps: &'a [R],
    /// `waves x waves`.
    pub vanderbilt: &'a [R],
    pub r_cut: R,
}

impl<R: Real> Channel<'_, R> {
    pub fn check(&self, grid: usize) -> Result<()> {
        if self.ae.len() != self.waves * grid
            || self.ps.len() != self.waves * grid
            || self.vanderbilt.len() != self.waves * self.waves
        {
            return Err(invalid("partial-wave arrays do not match the radial grid"));
        }
        Ok(())
    }
    pub fn ae_wave(&self, i: usize, grid: usize) -> &[R] {
        &self.ae[i * grid..(i + 1) * grid]
    }
    pub fn ps_wave(&self, i: usize, grid: usize) -> &[R] {
        &self.ps[i * grid..(i + 1) * grid]
    }
    /// The matrix taking the dual partial waves to `basis`'s, or `None` for the dual basis.
    pub fn transform(&self, basis: Basis) -> Result<Option<DMatrix<R>>> {
        match basis {
            Basis::Dual => Ok(None),
            Basis::Raw => DMatrix::from_row_slice(self.waves, self.waves, self.vanderbilt)
                .try_inverse()
                .map(Some)
                .ok_or_else(|| invalid("the Vanderbilt matrix is singular")),
        }
    }
}

/// A dataset's sphere: its radial grid, channels and compensation radius.
pub struct Sphere<'a, R: Real = f64> {
    pub r: &'a [R],
    pub channels: Vec<Channel<'a, R>>,
    pub compensation_radius: R,
}

/// One projector of a sphere: `chi_{index}(r) Y_{lm}`.
#[derive(Clone, Copy, Debug)]
pub struct Projector {
    pub l: usize,
    pub m: i32,
    pub index: usize,
    pub real: bool,
}

/// `n^4` entries in `[a][b][c][d]` order; real tensors carry zero imaginary parts.
pub struct Tensor<R: Real = f64> {
    pub n: usize,
    pub real: bool,
    pub data: Vec<Complex<R>>,
}

impl<R: Real> Tensor<R> {
    /// `(W + W.transpose(2, 3, 0, 1)) / 2`: the symmetry under exchanging the two electrons.
    pub fn exchange_symmetrized(&self) -> Self {
        let n = self.n;
        let mut data = self.data.clone();
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    for d in 0..n {
                        data[((a * n + b) * n + c) * n + d] = (self.data
                            [((a * n + b) * n + c) * n + d]
                            + self.data[((c * n + d) * n + a) * n + b])
                            * R::constant(0.5);
                    }
                }
            }
        }
        Self {
            n,
            real: self.real,
            data,
        }
    }
}

/// `np.linspace(0, stop, num)`.
fn linspace<R: Real>(stop: R, num: usize) -> Vec<R> {
    let step = stop / R::constant((num - 1) as f64);
    let mut out = (0..num)
        .map(|i| R::constant(i as f64) * step)
        .collect::<Vec<_>>();
    out[num - 1] = stop;
    out
}

/// The waves of `channels` interpolated onto the uniform sphere grid, in `basis`.
struct Tables<R: Real> {
    r: Vec<R>,
    channels: Vec<Waves<R>>,
}

/// `(l, ae waves, smooth waves)` of a channel at the nodes of a sphere quadrature.
pub type Waves<R = f64> = (usize, Vec<Vec<R>>, Vec<Vec<R>>);

/// The partial waves of `sphere` interpolated linearly onto `r` and carried to the
/// projector `basis`, in increasing `l`.
pub fn waves_on<R: Real>(sphere: &Sphere<'_, R>, basis: Basis, r: &[R]) -> Result<Vec<Waves<R>>> {
    let grid = sphere.r.len();
    let mut channels = sphere.channels.clone();
    channels.sort_by_key(|c| c.l);
    let mut out = Vec::new();
    for channel in &channels {
        channel.check(grid)?;
        let mut ae = Vec::new();
        let mut ps = Vec::new();
        for i in 0..channel.waves {
            ae.push(interpolate_linear(r, sphere.r, channel.ae_wave(i, grid))?);
            ps.push(interpolate_linear(r, sphere.r, channel.ps_wave(i, grid))?);
        }
        if let Some(t) = channel.transform(basis)? {
            let mix = |waves: &[Vec<R>]| -> Vec<Vec<R>> {
                (0..waves.len())
                    .map(|i| {
                        (0..r.len())
                            .map(|p| {
                                (0..waves.len()).fold(R::ZERO, |s, k| s + t[(i, k)] * waves[k][p])
                            })
                            .collect()
                    })
                    .collect()
            };
            let (a, s) = (mix(&ae), mix(&ps));
            ae = a;
            ps = s;
        }
        out.push((channel.l, ae, ps));
    }
    Ok(out)
}

fn radial_tables<R: Real>(sphere: &Sphere<'_, R>, basis: Basis) -> Result<Tables<R>> {
    let r_cut = sphere
        .channels
        .iter()
        .map(|c| c.r_cut)
        .fold(R::ZERO, |a, b| if b > a { b } else { a });
    let r = linspace(r_cut, ONE_CENTER_POINTS);
    let channels = waves_on(sphere, basis, &r)?;
    Ok(Tables { r, channels })
}

/// Gaunt coefficients cached per `(L, M, l1, m1, l2, m2)` on the default product rule.
pub struct Couplings<R: Real = f64> {
    grid: (Vec<[R; 3]>, Vec<R>),
    cache: HashMap<(bool, [i64; 6]), Complex<R>>,
}

impl<R: Real> Couplings<R> {
    pub fn new() -> Result<Self> {
        Ok(Self {
            grid: gaunt_grid_in::<R>()?,
            cache: HashMap::new(),
        })
    }
    fn gaunt(&mut self, l: usize, m: i32, p: &Projector, q: &Projector, real: bool) -> Complex<R> {
        let key = (
            real,
            [
                l as i64, m as i64, p.l as i64, p.m as i64, q.l as i64, q.m as i64,
            ],
        );
        let grid = &self.grid;
        *self
            .cache
            .entry(key)
            .or_insert_with(|| gaunt([l, p.l, q.l], [m, p.m, q.m], real, grid))
    }
    /// The angular factor multiplying the radial integral for the pair densities
    /// `a* b` and `c* d`, in the harmonics `a` carries.
    pub fn angular(
        &mut self,
        l: usize,
        a: &Projector,
        b: &Projector,
        c: &Projector,
        d: &Projector,
    ) -> Complex<R> {
        let real = a.real;
        let mut total = Complex::new(R::ZERO, R::ZERO);
        for m in -(l as i32)..=l as i32 {
            let left = self.gaunt(l, m, a, b, real);
            if left.re.hyp(left.im) == R::ZERO {
                continue;
            }
            if real {
                total += left * self.gaunt(l, m, c, d, true).re;
            } else {
                let right = self.gaunt(l, -m, c, d, false);
                total += left * right * if m % 2 == 0 { R::ONE } else { -R::ONE };
            }
        }
        total * (R::constant(4.) * R::constant(PI) / R::constant((2 * l + 1) as f64))
    }
}

type Pair = (usize, usize, usize, usize, usize);

/// `Delta W[a, b, c, d]` under `1/r12` (`omega = 0`) or `erfc(omega r12)/r12`.
/// Not symmetrized: the cumulative trapezoid inside the Slater integral breaks the
/// exchange of the two electrons at the 1e-5 level.
///
/// Formed in the scalar `R` of the sphere's tables. The long-range kernel (`omega > 0`) is a table
/// built in float64 (`onecenter_radial::long_range_radial_kernel`) and rounded once into `R`.
pub fn one_center_tensor<R: Real>(
    ctx: &Context,
    sphere: &Sphere<'_, R>,
    basis: Basis,
    projectors: &[Projector],
    omega: f64,
) -> Result<Tensor<R>> {
    if !omega.is_finite() || omega < 0. {
        return Err(invalid(format!("omega must be >= 0, got {omega:?}")));
    }
    let n = projectors.len();
    let _memory = ctx.reserve(product(&[n, n, n, n, 2 * size_of::<R>()])?)?;
    let tables = radial_tables(sphere, basis)?;
    let r = &tables.r;
    let points = r.len();
    let lookup = |l: usize| {
        tables
            .channels
            .iter()
            .find(|c| c.0 == l)
            .ok_or_else(|| invalid(format!("the dataset has no channel l = {l}")))
    };
    for p in projectors {
        if p.index >= lookup(p.l)?.1.len() {
            return Err(invalid("a projector index exceeds its channel's waves"));
        }
    }
    let mut levels = Vec::new();
    for a in projectors {
        for b in projectors {
            levels.extend(multipole_range(a.l, b.l));
        }
    }
    levels.sort_unstable();
    levels.dedup();
    let simpson_w = simpson_weights(r)?;
    let long_range = if omega > 0. {
        let wide: Vec<f64> = r.iter().map(|x| x.report()).collect();
        let kernels = long_range_radial_kernel(ctx, &wide, &wide, &levels, omega, None)?
            .into_iter()
            .map(|level| level.into_iter().map(R::constant).collect::<Vec<R>>())
            .collect::<Vec<_>>();
        let weights = r
            .iter()
            .zip(&simpson_w)
            .map(|(r, w)| *w * *r * *r)
            .collect::<Vec<_>>();
        Some((kernels, weights))
    } else {
        None
    };
    let r_g = sphere.compensation_radius;
    // The caches are keyed by `(l, index)` of the projectors, not by `m`: at most
    // `distinct^2` pair tables (two `points`-long vectors each) per level and
    // `distinct^4` radial values per level. Reserve that bound (a hash map entry
    // is counted at 160 bytes: key, value, control byte and load factor).
    let distinct = {
        let mut keys = projectors
            .iter()
            .map(|p| (p.l, p.index))
            .collect::<Vec<_>>();
        keys.sort_unstable();
        keys.dedup();
        keys.len()
    };
    let _caches = ctx.reserve(
        product(&[
            distinct,
            distinct,
            levels.len(),
            2 * points * size_of::<R>() + 160,
        ])?
        .checked_add(product(&[
            distinct,
            distinct,
            distinct,
            distinct,
            levels.len(),
            160,
        ])?)
        .ok_or(Error::Overflow)?,
    )?;
    let mut pair_cache: HashMap<Pair, (Vec<R>, Vec<R>)> = HashMap::new();
    let mut radial_cache: HashMap<(Pair, Pair, usize), R> = HashMap::new();
    let mut couplings = Couplings::<R>::new()?;
    let mut data = vec![Complex::new(R::ZERO, R::ZERO); n * n * n * n];
    let real = projectors.iter().all(|p| p.real);

    let pair_key =
        |a: &Projector, b: &Projector, l: usize| -> Pair { (a.l, a.index, b.l, b.index, l) };
    for ia in 0..n {
        for ib in 0..n {
            let (a, b) = (&projectors[ia], &projectors[ib]);
            let levels_ab = multipole_range(a.l, b.l);
            for ic in 0..n {
                for id in 0..n {
                    let (c, d) = (&projectors[ic], &projectors[id]);
                    let mut total = Complex::new(R::ZERO, R::ZERO);
                    for l in multipole_range(c.l, d.l) {
                        if !levels_ab.contains(&l) {
                            continue;
                        }
                        let factor = couplings.angular(l, a, b, c, d);
                        if factor.re.hyp(factor.im) == R::ZERO {
                            continue;
                        }
                        let key = (pair_key(a, b, l), pair_key(c, d, l), l);
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            radial_cache.entry(key)
                        {
                            for (p, q) in [(a, b), (c, d)] {
                                let k = pair_key(p, q, l);
                                if pair_cache.contains_key(&k) {
                                    continue;
                                }
                                let (_, ae_p, ps_p) = lookup(p.l)?;
                                let (_, ae_q, ps_q) = lookup(q.l)?;
                                let ae = (0..points)
                                    .map(|i| ae_p[p.index][i] * ae_q[q.index][i])
                                    .collect::<Vec<_>>();
                                let ps = (0..points)
                                    .map(|i| ps_p[p.index][i] * ps_q[q.index][i])
                                    .collect::<Vec<_>>();
                                let power = (l + 2) as i32;
                                // The sum starts from negative zero, as a float iterator's does.
                                let mut moment = -R::ZERO;
                                for i in 0..points {
                                    moment += simpson_w[i] * (ae[i] - ps[i]) * r[i].powi(power);
                                }
                                let shape = shape_function(r, r_g, l)?;
                                let compensated = (0..points)
                                    .map(|i| ps[i] + moment * shape[i])
                                    .collect::<Vec<_>>();
                                pair_cache.insert(k, (ae, compensated));
                            }
                            let (ae_ab, ps_ab) = &pair_cache[&pair_key(a, b, l)];
                            let (ae_cd, ps_cd) = &pair_cache[&pair_key(c, d, l)];
                            let mut value =
                                radial_coulomb_weighted(r, ae_ab, ae_cd, l, &simpson_w)?
                                    - radial_coulomb_weighted(r, ps_ab, ps_cd, l, &simpson_w)?;
                            if let Some((kernels, weights)) = &long_range {
                                let level = levels
                                    .binary_search(&l)
                                    .map_err(|_| invalid("missing long-range multipole level"))?;
                                let kernel = &kernels[level];
                                let form = |left: &[R], right: &[R]| -> R {
                                    let mut outer = -R::ZERO;
                                    for i in 0..points {
                                        let row = &kernel[i * points..(i + 1) * points];
                                        let mut inner = -R::ZERO;
                                        for j in 0..points {
                                            inner += row[j] * right[j] * weights[j];
                                        }
                                        outer += left[i] * weights[i] * inner;
                                    }
                                    outer
                                };
                                value -= form(ae_ab, ae_cd) - form(ps_ab, ps_cd);
                            }
                            e.insert(value);
                        }
                        total += factor * radial_cache[&key];
                    }
                    data[((ia * n + ib) * n + ic) * n + id] = total;
                }
            }
        }
    }
    Ok(Tensor { n, real, data })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::onecenter_radial::radial_coulomb;
    use mandacaru_math::{harmonics::real_transform, spline::simpson};
    use num_complex::Complex64;

    /// The cutoff of every synthetic channel and the compensation radius of its sphere.
    pub(crate) const R_CUT: f64 = 1.5;
    pub(crate) const R_G: f64 = 1.2;

    /// One channel of a synthetic sphere: all-electron waves `N r^l exp(-k r)`, one per decay
    /// `k`, normalized (`int R^2 r^2 dr = 1`), and smooth waves `N r^l (A + B r^2)` inside
    /// [`R_CUT`], matched to them in value and slope there and equal to them beyond;
    /// `vanderbilt` is `waves x waves`, row major. A decay of 3 or more makes the all-electron
    /// wave as compact as an atom's, well inside the compensation radius.
    pub(crate) struct SyntheticChannel {
        pub l: usize,
        pub waves: usize,
        pub ae: Vec<f64>,
        pub ps: Vec<f64>,
        pub vanderbilt: Vec<f64>,
    }

    /// A PAW sphere built from closed forms, on `r = 0.005 i` out to 15 Bohr.
    pub(crate) struct Synthetic {
        pub r: Vec<f64>,
        pub channels: Vec<SyntheticChannel>,
    }

    impl Synthetic {
        /// `spec` holds `(l, decays, vanderbilt)` per channel.
        pub(crate) fn new(spec: &[(usize, &[f64], &[f64])]) -> Self {
            let r = (1..=3000).map(|i| i as f64 * 0.005).collect::<Vec<_>>();
            let channels = spec
                .iter()
                .map(|(l, decays, vanderbilt)| {
                    let (mut ae, mut ps) = (Vec::new(), Vec::new());
                    for k in decays.iter() {
                        let b = -k * (-k * R_CUT).exp() / (2. * R_CUT);
                        let a = (-k * R_CUT).exp() - b * R_CUT * R_CUT;
                        let factorial = (1..=2 * l + 2).product::<usize>() as f64;
                        let norm = ((2. * k).powi(2 * *l as i32 + 3) / factorial).sqrt();
                        for x in &r {
                            let power = norm * x.powi(*l as i32);
                            ae.push(power * (-k * x).exp());
                            ps.push(if *x < R_CUT {
                                power * (a + b * x * x)
                            } else {
                                power * (-k * x).exp()
                            });
                        }
                    }
                    SyntheticChannel {
                        l: *l,
                        waves: decays.len(),
                        ae,
                        ps,
                        vanderbilt: vanderbilt.to_vec(),
                    }
                })
                .collect();
            Self { r, channels }
        }

        pub(crate) fn channel(&self, index: usize) -> Channel<'_> {
            let c = &self.channels[index];
            Channel {
                l: c.l,
                waves: c.waves,
                ae: &c.ae,
                ps: &c.ps,
                vanderbilt: &c.vanderbilt,
                r_cut: R_CUT,
            }
        }

        pub(crate) fn sphere(&self) -> Sphere<'_> {
            Sphere {
                r: &self.r,
                channels: (0..self.channels.len()).map(|i| self.channel(i)).collect(),
                compensation_radius: R_G,
            }
        }
    }

    /// Every real `(l, m)` projector of the channels `ls`, first wave only, `m` ascending.
    pub(crate) fn layout(ls: &[usize]) -> Vec<Projector> {
        ls.iter()
            .flat_map(|&l| {
                (-(l as i32)..=l as i32).map(move |m| Projector {
                    l,
                    m,
                    index: 0,
                    real: true,
                })
            })
            .collect()
    }

    pub(crate) fn at(t: &Tensor, a: usize, b: usize, c: usize, d: usize) -> Complex64 {
        let n = t.n;
        t.data[((a * n + b) * n + c) * n + d]
    }

    /// An `s` and a `p` channel, one wave each, `B = 1`.
    pub(crate) fn s_and_p() -> Synthetic {
        Synthetic::new(&[(0, &[3.], &[1.]), (1, &[3.5], &[1.])])
    }

    fn context() -> Context {
        Context::new(Some(1), 256 << 20).unwrap()
    }

    /// `-1/4 sum D_li D_jk W_ijkl`: the one-center exchange of the reference density
    /// `D = occupation / (2l + 1)` per orbital, 2 electrons in `s`, 4 in `p`.
    fn reference_exchange(t: &Tensor, projectors: &[Projector]) -> f64 {
        let n = t.n;
        let d = |i: usize| if projectors[i].l == 0 { 2. } else { 4. / 3. };
        let mut total = 0.;
        for i in 0..n {
            for j in 0..n {
                total += d(i) * d(j) * at(t, i, j, j, i).re;
            }
        }
        -0.25 * total
    }

    /// The angular couplings of real harmonics are the complex ones rotated shell by shell:
    /// `(ab|cd)` carries `conj` on `a` and `c`, so the complex couplings are summed with
    /// `conj(U)` on those two.
    #[test]
    fn the_real_coupling_is_the_complex_one_transformed() {
        let mut couplings = Couplings::<f64>::new().unwrap();
        let s = Projector {
            l: 0,
            m: 0,
            index: 0,
            real: true,
        };
        assert!((couplings.angular(0, &s, &s, &s, &s).re - 1.).abs() < 1e-12);
        assert_eq!(couplings.angular(2, &s, &s, &s, &s).norm(), 0.);
        let u = (0..3).map(real_transform).collect::<Vec<_>>();
        let rotation = |l: usize, row: i32, col: i32| {
            let dim = 2 * l + 1;
            u[l][(row + l as i32) as usize * dim + (col + l as i32) as usize]
        };
        let mut state = 4u64;
        let mut next = |bound: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % bound
        };
        for _ in 0..12 {
            let ls = [0; 4].map(|_| next(3) as usize);
            let ms = ls.map(|l| next(2 * l as u64 + 1) as i32 - l as i32);
            let real = |i: usize| Projector {
                l: ls[i],
                m: ms[i],
                index: 0,
                real: true,
            };
            let complex = |i: usize, m: i32| Projector {
                l: ls[i],
                m,
                index: 0,
                real: false,
            };
            let range = |i: usize| -(ls[i] as i32)..=ls[i] as i32;
            for big_l in 0..5 {
                let value = couplings.angular(big_l, &real(0), &real(1), &real(2), &real(3));
                let mut total = Complex64::new(0., 0.);
                for na in range(0) {
                    for nb in range(1) {
                        for nc in range(2) {
                            for nd in range(3) {
                                let weight = rotation(ls[0], ms[0], na).conj()
                                    * rotation(ls[1], ms[1], nb)
                                    * rotation(ls[2], ms[2], nc).conj()
                                    * rotation(ls[3], ms[3], nd);
                                if weight.norm() == 0. {
                                    continue;
                                }
                                total += weight
                                    * couplings.angular(
                                        big_l,
                                        &complex(0, na),
                                        &complex(1, nb),
                                        &complex(2, nc),
                                        &complex(3, nd),
                                    );
                            }
                        }
                    }
                }
                assert!(
                    (value - total).norm() < 1e-12,
                    "L = {big_l}, {ls:?} {ms:?}: {value} vs {total}"
                );
            }
        }
    }

    /// `(ab|cd) = (cd|ab)`, exchanging the two electrons, holds to the quadrature error of the
    /// cumulative trapezoid inside the radial integral; `exchange_symmetrized` is the half sum.
    #[test]
    fn the_tensor_of_a_sphere_is_finite_and_exchange_symmetric() {
        let ctx = context();
        let synthetic = s_and_p();
        let projectors = layout(&[0, 1]);
        let w = one_center_tensor(&ctx, &synthetic.sphere(), Basis::Raw, &projectors, 0.).unwrap();
        let n = projectors.len();
        assert!(w.real && w.data.iter().all(|v| v.re.is_finite() && v.im == 0.));
        let largest = w.data.iter().fold(0., |m: f64, v| m.max(v.norm()));
        assert!(largest > 1e-3, "a real correction: {largest}");
        let symmetric = w.exchange_symmetrized();
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    for d in 0..n {
                        assert!((at(&w, a, b, c, d) - at(&w, c, d, a, b)).norm() < 1e-5);
                        let half = 0.5 * (at(&w, a, b, c, d) + at(&w, c, d, a, b));
                        assert!((at(&symmetric, a, b, c, d) - half).norm() < 1e-12);
                    }
                }
            }
        }
    }

    /// Inside a sphere `omega r < 0.2`: the erfc kernel raises the reference atom's one-center
    /// exchange by a small fraction, and the symmetrized tensor keeps both of its symmetries.
    #[test]
    fn the_screening_is_a_small_symmetric_correction() {
        let ctx = context();
        let synthetic = s_and_p();
        let projectors = layout(&[0, 1]);
        let tensor = |omega: f64| {
            one_center_tensor(&ctx, &synthetic.sphere(), Basis::Raw, &projectors, omega)
                .unwrap()
                .exchange_symmetrized()
        };
        let (bare, screened) = (tensor(0.), tensor(0.11));
        let n = projectors.len();
        for a in 0..n {
            for b in 0..n {
                for c in 0..n {
                    for d in 0..n {
                        let w = at(&screened, a, b, c, d);
                        assert!((w - at(&screened, c, d, a, b)).norm() < 1e-12);
                        assert!((w.conj() - at(&screened, b, a, d, c)).norm() < 1e-10);
                    }
                }
            }
        }
        let (x_bare, x_screened) = (
            reference_exchange(&bare, &projectors),
            reference_exchange(&screened, &projectors),
        );
        assert!(x_bare < 0., "{x_bare}");
        let raised = x_screened - x_bare;
        assert!(
            0. < raised && raised < 1e-3 * x_bare.abs(),
            "{x_bare} -> {x_screened}"
        );
    }

    /// Hartree and exchange of one electron in one sphere cancel exactly: `1/2 D D W` against
    /// `-1/2 D D W` for a pure-state `D = c c^T`.
    #[test]
    fn the_sphere_cancels_a_lone_electron() {
        let ctx = context();
        let projectors = layout(&[0, 1]);
        let w = one_center_tensor(&ctx, &s_and_p().sphere(), Basis::Raw, &projectors, 0.)
            .unwrap()
            .exchange_symmetrized();
        let c = [0.7, -0.4, 0.25, 0.9];
        let n = projectors.len();
        let (mut hartree, mut exchange) = (0., 0.);
        for a in 0..n {
            for b in 0..n {
                for cc in 0..n {
                    for d in 0..n {
                        let value = at(&w, a, b, cc, d).re;
                        hartree += 0.5 * (c[a] * c[b]) * (c[cc] * c[d]) * value;
                        exchange -= 0.5 * (c[a] * c[d]) * (c[cc] * c[b]) * value;
                    }
                }
            }
        }
        assert!(hartree.abs() > 1e-3);
        assert!((hartree + exchange).abs() < 1e-12, "{hartree} + {exchange}");
    }

    /// `Delta W` of one d orbital, `(d_xy d_xy | d_xy d_xy)`, is the all-electron minus
    /// smooth-plus-compensation Slater combination `F0 + 4/49 F2 + 36/441 F4` of the same
    /// radial pair, from the radial integrals alone.
    #[test]
    fn the_d_shell_is_the_slater_combination_of_its_radial_integrals() {
        let ctx = context();
        let synthetic = Synthetic::new(&[(2, &[4.], &[1.])]);
        let projectors = layout(&[2]);
        let tensor =
            one_center_tensor(&ctx, &synthetic.sphere(), Basis::Dual, &projectors, 0.).unwrap();
        // Real d_xy is m = -2, the first projector.
        assert_eq!(projectors[0].m, -2);
        let r = linspace(R_CUT, ONE_CENTER_POINTS);
        let channel = &synthetic.channels[0];
        let ae = interpolate_linear(&r, &synthetic.r, &channel.ae).unwrap();
        let ps = interpolate_linear(&r, &synthetic.r, &channel.ps).unwrap();
        let density = ae.iter().map(|a| a * a).collect::<Vec<_>>();
        let smooth = ps.iter().map(|p| p * p).collect::<Vec<_>>();
        let mut expected = 0.;
        for (l, factor) in [(0, 1.), (2, 4. / 49.), (4, 36. / 441.)] {
            let integrand = (0..r.len())
                .map(|i| (density[i] - smooth[i]) * r[i].powi(l as i32 + 2))
                .collect::<Vec<_>>();
            let moment = simpson(&r, &integrand).unwrap();
            let shape = shape_function(&r, R_G, l).unwrap();
            let compensated = (0..r.len())
                .map(|i| smooth[i] + moment * shape[i])
                .collect::<Vec<_>>();
            expected += factor
                * (radial_coulomb(&r, &density, &density, l).unwrap()
                    - radial_coulomb(&r, &compensated, &compensated, l).unwrap());
        }
        let value = at(&tensor, 0, 0, 0, 0).re;
        assert!(expected.abs() > 1e-3, "{expected}");
        assert!(
            (value / expected - 1.).abs() < 1e-10,
            "{value} vs {expected}"
        );
    }
}
