//! Analytic HAO and Mandacaru Gaussian recipes. Unit Slater fits are immutable
//! generated data; scaling, shell selection and sampling are native operations.
// The largest angular momentum a basis function may have is `MAX_L`, owned by
// `mandacaru_models::atom` (the lowest crate that needs it) and imported from there by every
// user: `Basis::from_orbitals`, the Gaussian recipes, the polarization shells of the NAO recipe
// and `Basis::build` as a whole refuse more.
use mandacaru_models::atom::MAX_L;
pub mod confinement;
pub mod diffuse;
pub mod filter;
pub mod ladders;
pub mod nao_ae;
pub mod pao;
pub mod radial;
pub mod sampling;
pub mod table;
use mandacaru_math::spline::Cubic;
use mandacaru_math::SpatialGrid;
fn invalid(message: impl Into<String>) -> mandacaru_math::Error {
    mandacaru_math::Error::Invalid(message.into())
}
use mandacaru_math::{product, Context, Geometry, Reservation, Result};
use serde_json::Value;
use std::{collections::BTreeMap, f64::consts::PI};

use mandacaru_models::{elements::configuration, elements::AUFBAU};
fn effective_charge(z: u8, n: usize, l: usize) -> Result<f64> {
    let mut groups = BTreeMap::new();
    for (nn, ll, occupied) in configuration(z) {
        *groups.entry((nn, ll.saturating_sub(1))).or_insert(0usize) += occupied;
    }
    let target = (n, l.saturating_sub(1));
    if !groups.contains_key(&target) {
        return Err(invalid(
            "Slater scaling requires an occupied neutral-atom subshell",
        ));
    }
    let mut screening = 0.;
    for (group, occupied) in groups {
        if group == target {
            screening += (if n == 1 { 0.30 } else { 0.35 }) * (occupied - 1) as f64;
        } else if group < target {
            screening += occupied as f64
                * if target.1 == 0 && group.0 == n - 1 {
                    0.85
                } else {
                    1.
                };
        }
    }
    Ok(z as f64 - screening)
}
fn slater(z: u8, n: usize, l: usize) -> Result<f64> {
    let charge = effective_charge(z, n, l)?;
    let n_star = match n {
        1 => 1.,
        2 => 2.,
        3 => 3.,
        4 => 3.7,
        5 => 4.,
        6 => 4.2,
        _ => {
            return Err(invalid(
                "Gaussian Slater recipes support principal shells 1..6",
            ))
        }
    };
    Ok(charge / n_star)
}
#[derive(Clone, Debug)]
pub enum Radial {
    Tabulated(std::sync::Arc<mandacaru_math::spline::Cubic>),
    Numerical(std::sync::Arc<self::radial::Table>),
    Hydrogenic {
        n: usize,
        z: f64,
        norm: f64,
    },
    Gaussian {
        exponents: Vec<f64>,
        weighted: Vec<f64>,
    },
}
#[derive(Clone, Debug)]
pub struct Orbital {
    pub atom: usize,
    pub l: usize,
    pub m: i32,
    pub center: [f64; 3],
    pub radial: Radial,
}
pub struct Basis {
    pub orbitals: Vec<Orbital>,
    _memory: Vec<Reservation>,
}
fn integers(value: &Value) -> Result<Vec<usize>> {
    value
        .as_array()
        .ok_or_else(|| invalid("basis recipe needs integer lists"))?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| invalid("basis recipe needs nonnegative integers"))
        })
        .collect()
}
fn pairs(value: &Value) -> Result<Vec<(usize, usize)>> {
    value
        .as_array()
        .ok_or_else(|| invalid("basis recipe needs angular/count pairs"))?
        .iter()
        .map(|v| {
            let a = integers(v)?;
            if a.len() != 2 || a[0] > MAX_L || a[1] > 20 {
                return Err(invalid("invalid angular/count pair"));
            }
            Ok((a[0], a[1]))
        })
        .collect()
}
/// The polarization shells `(n, l, true)` of the NAO recipe: `count` shells from `l = max_l + 1`
/// (the highest `l` of the valence configuration) upward, refused by name when one would pass
/// [`MAX_L`].
fn polarization_shells(max_l: usize, count: usize) -> Result<Vec<(usize, usize, bool)>> {
    (0..count)
        .map(|offset| {
            let l = max_l + 1 + offset;
            if l > MAX_L {
                return Err(invalid(format!(
                    "polarization shell l = {l} is above MAX_L = {MAX_L}, the largest angular \
                     momentum a basis function may have"
                )));
            }
            Ok((l + 1, l, true))
        })
        .collect()
}
fn factorial(n: usize) -> f64 {
    (1..=n).fold(1., |a, n| a * n as f64)
}
fn gaussian(l: usize, exponents: Vec<f64>, coefficients: Vec<f64>) -> Result<Radial> {
    if l > MAX_L
        || exponents.len() != coefficients.len()
        || exponents.is_empty()
        || exponents.iter().any(|a| !a.is_finite() || *a <= 0.)
        || coefficients.iter().any(|c| !c.is_finite())
    {
        return Err(invalid("invalid Gaussian contraction"));
    }
    let power = l as f64 + 1.5;
    let gamma = libm::tgamma(power);
    let mut weighted: Vec<_> = exponents
        .iter()
        .zip(coefficients)
        .map(|(a, c)| c * (2. * (2. * a).powf(power) / gamma).sqrt())
        .collect();
    let mut overlap = 0.;
    for (a, wa) in exponents.iter().zip(&weighted) {
        for (b, wb) in exponents.iter().zip(&weighted) {
            overlap += wa * wb * gamma / (2. * (a + b).powf(power));
        }
    }
    if !overlap.is_finite() || overlap <= 0. {
        return Err(invalid("Gaussian contraction has zero or invalid norm"));
    }
    for w in &mut weighted {
        *w /= overlap.sqrt();
    }
    Ok(Radial::Gaussian {
        exponents,
        weighted,
    })
}
type Shell = (usize, Vec<f64>, Vec<f64>);
fn pattern(fits: &Value, z: u8, n: usize, l: usize, pattern: &[usize]) -> Result<Vec<Shell>> {
    let count: usize = pattern.iter().sum();
    if pattern.contains(&0) || count > 10 {
        return Err(invalid(
            "Gaussian contraction patterns must contain 1..10 total primitives",
        ));
    }
    let key = format!("{n},{l},{count}");
    let fit = &fits["fits"][&key];
    if fit.is_null() {
        return Err(invalid(format!(
            "unit Slater fit {key} is unavailable in the native basis data"
        )));
    }
    let zeta = slater(z, n, l)?;
    let exponents: Vec<_> = fit["exponents"]
        .as_array()
        .ok_or_else(|| invalid("invalid native fit data"))?
        .iter()
        .map(|v| {
            v.as_f64()
                .map(|x| x * zeta * zeta)
                .ok_or_else(|| invalid("invalid native fit data"))
        })
        .collect::<Result<_>>()?;
    let coefficients: Vec<_> = fit["coefficients"]
        .as_array()
        .ok_or_else(|| invalid("invalid native fit data"))?
        .iter()
        .map(|v| v.as_f64().ok_or_else(|| invalid("invalid native fit data")))
        .collect::<Result<_>>()?;
    let mut start = 0;
    let mut shells = Vec::new();
    for &width in pattern {
        let stop = start + width;
        shells.push((
            l,
            exponents[start..stop].to_vec(),
            if width == 1 {
                vec![1.]
            } else {
                coefficients[start..stop].to_vec()
            },
        ));
        start = stop;
    }
    Ok(shells)
}
fn gaussian_shells(fits: &Value, z: u8, recipe: &Value) -> Result<Vec<Shell>> {
    let config = configuration(z);
    let valence = config
        .iter()
        .map(|a| a.0)
        .max()
        .ok_or_else(|| invalid("empty electronic configuration"))?;
    let core = integers(&recipe["core"])?;
    let valence_pattern = integers(&recipe["valence"])?;
    let mut shells = Vec::new();
    let mut outer = Vec::new();
    for (n, l, _) in config {
        if n < valence {
            shells.extend(pattern(fits, z, n, l, &core)?);
        } else {
            outer.extend(pattern(fits, z, n, l, &valence_pattern)?);
        }
    }
    shells.extend(outer.iter().cloned());
    if z >= 3 {
        for (l, count) in pairs(&recipe["tight"])? {
            let tightest = outer
                .iter()
                .filter(|s| s.0 == l)
                .flat_map(|s| s.1.iter())
                .copied()
                .reduce(f64::max);
            if let Some(tightest) = tightest {
                for k in 0..count {
                    shells.push((l, vec![tightest * 3f64.powi(k as i32 + 1)], vec![1.]));
                }
            }
        }
    }
    let min_z = recipe["polarization_min_z"].as_u64().unwrap_or(3);
    let pol = if z as u64 >= min_z {
        pairs(&recipe["polarization"])?
    } else if z <= 2 {
        pairs(&recipe["polarization_h"])?
    } else {
        vec![]
    };
    for (l, count) in pol {
        let factor = if z <= 2 {
            match l {
                1 => 0.9,
                2 => 1.2,
                3 => 1.5,
                4 => 1.8,
                5 => 2.1,
                _ => 0.2 * l as f64,
            }
        } else {
            match l {
                2 => 0.4,
                3 => 0.6,
                4 => 0.8,
                5 => 1.,
                6 => 1.2,
                _ => 0.2 * l as f64,
            }
        };
        let base = factor * slater(z, valence, 0)?.powi(2);
        for k in 0..count {
            shells.push((
                l,
                vec![base * 3f64.powf((count - 1) as f64 / 2. - k as f64)],
                vec![1.],
            ));
        }
    }
    let mut diffuse = if recipe["diffuse_present"].as_bool().unwrap_or(false) {
        let max_l = recipe["diffuse_l_max"].as_u64().unwrap_or(99) as usize;
        shells
            .iter()
            .map(|s| s.0)
            .filter(|l| *l <= max_l)
            .collect::<Vec<_>>()
    } else {
        integers(&recipe[if z >= 3 { "diffuse" } else { "diffuse_h" }])?
    };
    diffuse.sort_unstable();
    diffuse.dedup();
    for l in diffuse {
        let minimum = |angular: usize| {
            shells
                .iter()
                .filter(|s| s.0 == angular)
                .flat_map(|s| s.1.iter())
                .copied()
                .reduce(f64::min)
        };
        let exponent = minimum(l)
            .or_else(|| minimum(0))
            .ok_or_else(|| invalid("diffuse function needs a parent shell"))?
            / 3.5;
        shells.push((l, vec![exponent], vec![1.]));
    }
    Ok(shells)
}
impl Basis {
    /// Every orbital at every point of `points` (`3 n` Cartesian coordinates, Bohr): `m x n`,
    /// row-major, one row per orbital.
    pub fn evaluate_points(
        &self,
        ctx: &Context,
        points: &[f64],
    ) -> Result<mandacaru_math::Buffer<f64>> {
        let n = points.len() / 3;
        let m = self.orbitals.len();
        let mut out = ctx.allocate(product(&[m, n])?)?;
        for (a, orbital) in self.orbitals.iter().enumerate() {
            for k in 0..n {
                out.as_mut_slice()[a * n + k] =
                    orbital.evaluate([points[k * 3], points[k * 3 + 1], points[k * 3 + 2]]);
            }
        }
        Ok(out)
    }
    pub fn from_orbitals(ctx: &Context, orbitals: Vec<Orbital>) -> Result<Self> {
        if orbitals.is_empty()
            || orbitals.iter().any(|o| {
                o.l > MAX_L
                    || o.m.unsigned_abs() as usize > o.l
                    || o.center.iter().any(|v| !v.is_finite())
            })
        {
            return Err(invalid("invalid tabulated basis orbitals"));
        }
        let guard = ctx.reserve(product(&[
            orbitals.len(),
            std::mem::size_of::<Orbital>() + 64,
        ])?)?;
        Ok(Self {
            orbitals,
            _memory: vec![guard],
        })
    }
    pub fn build(ctx: &Context, geometry: &Geometry, spec: &str) -> Result<Self> {
        if spec.len() > 1024 * 1024 {
            return Err(invalid("basis specification exceeds the 1 MiB input limit"));
        }
        let _input = ctx.reserve(product(&[spec.len(), 32])?)?;
        let _stage = ctx.stage("basis build");
        let spec: Value = serde_json::from_str(spec)
            .map_err(|e| invalid(format!("invalid basis specification: {e}")))?;
        let name = spec["name"]
            .as_str()
            .ok_or_else(|| invalid("basis needs a name"))?;
        let mut orbitals = Vec::new();
        let data = include_str!("../data/slater_fits.json");
        let _fit_memory = ctx.reserve(if matches!(name, "HAO" | "NAO" | "NAO-AE") {
            0
        } else {
            product(&[data.len(), 24])?
        })?;
        let fits: Value = if matches!(name, "HAO" | "NAO" | "NAO-AE") {
            Value::Null
        } else {
            serde_json::from_str(data).map_err(|e| invalid(e.to_string()))?
        };
        let mut guards = Vec::new();
        for (atom, (&z, &center)) in geometry
            .numbers()
            .iter()
            .zip(geometry.positions())
            .enumerate()
        {
            let atom_spec = if name == "per_element" {
                spec["elements"]
                    .get(z.to_string())
                    .or_else(|| spec["elements"].get("*"))
                    .ok_or_else(|| {
                        invalid(format!("basis has no specification for atomic number {z}"))
                    })?
            } else {
                &spec
            };
            let name = atom_spec["name"]
                .as_str()
                .ok_or_else(|| invalid("per-element basis needs a name"))?;
            let spec = atom_spec;
            if name == "HAO" {
                let count = match spec.get("virtual_orbitals") {
                    None => 0,
                    Some(v) => v
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| {
                            invalid("HAO virtual_orbitals must be a nonnegative integer")
                        })?,
                };
                let occupied = configuration(z);
                let mut shells: Vec<_> = occupied.iter().map(|s| (s.0, s.1)).collect();
                let empty: Vec<_> = AUFBAU
                    .iter()
                    .filter(|s| !shells.contains(s))
                    .copied()
                    .collect();
                if count > empty.len() {
                    return Err(invalid("HAO virtual shell count exceeds the filling table"));
                }
                shells.extend(&empty[..count]);
                for (n, l) in shells {
                    for m in -(l as i32)..=l as i32 {
                        guards.push(ctx.reserve(2048)?);
                        let norm = ((2. * z as f64 / n as f64).powi(3) * factorial(n - l - 1)
                            / (2. * n as f64 * factorial(n + l)))
                        .sqrt();
                        orbitals.push(Orbital {
                            atom,
                            l,
                            m,
                            center,
                            radial: Radial::Hydrogenic {
                                n,
                                z: z as f64,
                                norm,
                            },
                        });
                    }
                }
            } else if name == "NAO-AE" {
                for (l, table) in self::nao_ae::build(ctx, z, spec)? {
                    for m in -(l as i32)..=l as i32 {
                        guards.push(ctx.reserve(2048)?);
                        orbitals.push(Orbital {
                            atom,
                            l,
                            m,
                            center,
                            radial: Radial::Numerical(table.clone()),
                        });
                    }
                }
            } else if name == "NAO" {
                let points = spec["n_grid"]
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| invalid("NAO needs n_grid"))?;
                let radius = spec["r_c"]
                    .as_f64()
                    .ok_or_else(|| invalid("NAO needs a radius in Bohr"))?;
                let count = spec["n_zeta"]
                    .as_u64()
                    .filter(|v| *v >= 1 && *v <= 4)
                    .ok_or_else(|| invalid("NAO zetas must be in 1..4"))?
                    as usize;
                let polarization = spec["n_polarization"]
                    .as_u64()
                    .filter(|v| *v <= 4)
                    .ok_or_else(|| invalid("NAO polarization count must be in 0..4"))?
                    as usize;
                let tails = if spec["tail_norms"].is_null() {
                    None
                } else {
                    Some(
                        spec["tail_norms"]
                            .as_array()
                            .ok_or_else(|| invalid("NAO tail norms must be a list"))?
                            .iter()
                            .map(|v| {
                                v.as_f64()
                                    .ok_or_else(|| invalid("NAO tail norms must be real"))
                            })
                            .collect::<Result<Vec<_>>>()?,
                    )
                };
                let split_norm = spec["split_norm"].as_f64().unwrap_or(0.15);
                let config = configuration(z);
                let outer = config
                    .iter()
                    .map(|s| s.0)
                    .max()
                    .ok_or_else(|| invalid("empty electronic configuration"))?;
                let mut shells: Vec<_> = config
                    .iter()
                    .filter(|s| {
                        s.0 == outer
                            || (s.1 == 2 && s.0 + 1 == outer)
                            || (s.1 == 3 && s.0 + 2 == outer)
                    })
                    .map(|s| (s.0, s.1, false))
                    .collect();
                let fallback = shells
                    .last()
                    .ok_or_else(|| invalid("empty valence shell list"))?;
                let charge = effective_charge(z, fallback.0, fallback.1)?;
                let max_l = shells.iter().map(|s| s.1).max().unwrap_or(0);
                shells.extend(polarization_shells(max_l, polarization)?);
                for (n, l, polar) in shells {
                    let z_eff = if polar {
                        effective_charge(z, n, l).unwrap_or(charge)
                    } else {
                        effective_charge(z, n, l)?
                    };
                    let first = self::radial::confined(ctx, n, l, z_eff, radius, points)?;
                    let tables = self::radial::zetas(
                        ctx,
                        first,
                        l,
                        if polar { 1 } else { count },
                        split_norm,
                        tails.as_deref(),
                    )?;
                    for table in tables {
                        for m in -(l as i32)..=l as i32 {
                            guards.push(ctx.reserve(2048)?);
                            orbitals.push(Orbital {
                                atom,
                                l,
                                m,
                                center,
                                radial: Radial::Numerical(table.clone()),
                            });
                        }
                    }
                }
            } else if name == "gaussian" {
                for (l, exponents, coefficients) in gaussian_shells(&fits, z, &spec["recipe"])? {
                    let radial = gaussian(l, exponents, coefficients)?;
                    for m in -(l as i32)..=l as i32 {
                        guards.push(ctx.reserve(2048)?);
                        orbitals.push(Orbital {
                            atom,
                            l,
                            m,
                            center,
                            radial: radial.clone(),
                        });
                    }
                }
            } else {
                return Err(invalid(
                    "native molecular bases are HAO or a Gaussian recipe",
                ));
            }
        }
        if let Some(o) = orbitals.iter().find(|o| o.l > MAX_L) {
            return Err(invalid(format!(
                "a basis function has l = {} above MAX_L = {MAX_L}",
                o.l
            )));
        }
        Ok(Self {
            orbitals,
            _memory: guards,
        })
    }
    /// The orbitals on the grid, one row at a time: each row is evaluated in
    /// float64 and rounded once into a stack of the requested precision, so no
    /// whole-stack float64 copy ever exists.
    pub fn sample(
        &self,
        ctx: &Context,
        grid: &SpatialGrid,
        precision: mandacaru_math::storage::Precision,
    ) -> Result<mandacaru_math::storage::RealSamples> {
        let _stage = ctx.stage("basis samples");
        let g = grid.index.points();
        let mut out = mandacaru_math::storage::RealSamples::zeros(
            ctx,
            precision,
            product(&[self.orbitals.len(), g])?,
        )?;
        let mut row = ctx.allocate::<f64>(g)?;
        for (a, orbital) in self.orbitals.iter().enumerate() {
            for (k, value) in row.as_mut_slice().iter_mut().enumerate() {
                *value = orbital.evaluate(grid.point(k));
            }
            out.fill_row(a, g, row.as_slice())?;
        }
        Ok(out)
    }
    /// Orbitals `first..first + out.len()` at one point.
    pub fn evaluate_at(&self, first: usize, point: [f64; 3], out: &mut [f64]) {
        let mut memo = RadialMemo::default();
        for (value, orbital) in out.iter_mut().zip(&self.orbitals[first..]) {
            *value = orbital.evaluate_with(point, &mut memo);
        }
    }
}
/// The last spline sample an orbital took: the `2l + 1` functions of a shell share one table and
/// one center, so at a point they ask for the same sample, and the value and the gradient of one
/// orbital ask for it again. A caller that visits the orbitals of a point in turn passes one memo
/// to all of them (`evaluate_with`, `gradient_with`) and the spline is evaluated once for the run.
///
/// The memo returns what [`Cubic::value_slope`] returns for the same table and the same bits of
/// the radius, so nothing computed from it differs from the unshared evaluation; it holds a
/// borrow of the table, so it cannot outlive it. A memo belongs to one task: a task makes its own
/// and no two tasks share one.
#[derive(Default)]
pub struct RadialMemo<'a> {
    last: Option<(&'a Cubic, u64, (f64, f64))>,
}
impl<'a> RadialMemo<'a> {
    fn value_slope(&mut self, table: &'a Cubic, at: f64) -> (f64, f64) {
        let key = at.to_bits();
        if let Some((held, bits, sample)) = self.last {
            if std::ptr::eq(held, table) && bits == key {
                return sample;
            }
        }
        let sample = table.value_slope(at);
        self.last = Some((table, key, sample));
        sample
    }
}

impl Orbital {
    /// Cartesian solid harmonics avoid angular-coordinate singularities at poles.
    pub fn gradient(&self, point: [f64; 3]) -> [f64; 3] {
        self.gradient_with(point, &mut RadialMemo::default())
    }
    /// [`Self::gradient`] taking the spline sample from `memo` when it holds it.
    pub fn gradient_with<'a>(&'a self, point: [f64; 3], memo: &mut RadialMemo<'a>) -> [f64; 3] {
        use num_complex::Complex64 as C64;
        let [x, y, z] = std::array::from_fn(|i| point[i] - self.center[i]);
        let r2 = x * x + y * y + z * z;
        let r = r2.sqrt();
        let order = self.m.unsigned_abs() as usize;
        let xy = C64::new(x, y);
        let mut norm = 1. / (4. * PI).sqrt();
        for k in 1..=order {
            norm *= -((2 * k + 1) as f64 / (2 * k) as f64).sqrt();
        }
        let mut value = norm * xy.powu(order as u32);
        let factor = if order > 0 {
            norm * order as f64 * xy.powu(order.saturating_sub(1) as u32)
        } else {
            C64::default()
        };
        let mut grad = [factor, factor * C64::i(), C64::default()];
        if self.l > order {
            let mut previous = value;
            let mut gp = grad;
            let scale = ((2 * order + 3) as f64).sqrt();
            value *= scale * z;
            grad = std::array::from_fn(|i| {
                scale * (z * grad[i] + if i == 2 { previous } else { C64::default() })
            });
            for degree in order + 2..=self.l {
                let d = degree as f64;
                let o = order as f64;
                let a = ((4. * d * d - 1.) / (d * d - o * o)).sqrt();
                let b = (((d - 1.).powi(2) - o * o) / (4. * (d - 1.).powi(2) - 1.)).sqrt();
                let next = a * (z * value - b * r2 * previous);
                let next_grad = std::array::from_fn(|i| {
                    a * ((if i == 2 { value } else { C64::default() }) + z * grad[i]
                        - b * (2. * [x, y, z][i] * previous + r2 * gp[i]))
                });
                previous = value;
                gp = grad;
                value = next;
                grad = next_grad;
            }
        }
        let angular = |v: C64| {
            if self.m == 0 {
                v.re
            } else {
                2f64.sqrt()
                    * if order % 2 == 0 { 1. } else { -1. }
                    * if self.m > 0 { v.re } else { v.im }
            }
        };
        let (radial, dr) = match &self.radial {
            Radial::Tabulated(table) => {
                let table: &'a Cubic = table;
                let knots = table.knots.as_slice();
                if r > knots[knots.len() - 1] {
                    (0., 0.)
                } else if r < knots[0] && knots[0] > 0. {
                    let (y0, y0p) = memo.value_slope(table, knots[0]);
                    mandacaru_math::spline::Cubic::small_r_factor(y0, y0p, self.l, knots[0], r)
                } else {
                    let (v, d) = memo.value_slope(table, r);
                    let safe = r.max(1e-15);
                    if self.l == 1 && r <= CENTER {
                        (p_slope_at_center(table, memo), 0.)
                    } else {
                        let power = safe.powi(self.l as i32);
                        (v / power, (d - self.l as f64 * v / safe) / power)
                    }
                }
            }
            Radial::Numerical(table) => {
                let safe = r.max(1e-15);
                let (v, d) = table.value_slope(safe);
                let power = safe.powi(self.l as i32);
                (v / power, (d - self.l as f64 * v / safe) / power)
            }
            Radial::Gaussian {
                exponents,
                weighted,
            } => {
                let radial = exponents
                    .iter()
                    .zip(weighted)
                    .map(|(a, w)| w * (-a * r2).exp())
                    .sum::<f64>();
                let dr = exponents
                    .iter()
                    .zip(weighted)
                    .map(|(a, w)| -2. * a * r * w * (-a * r2).exp())
                    .sum::<f64>();
                (radial, dr)
            }
            Radial::Hydrogenic { n, z, norm } => {
                let alpha = 2. * z / (*n as f64);
                let rho = alpha * r;
                let degree = n - self.l - 1;
                let laguerre = |order: usize, a: f64| {
                    let mut prev = 1.;
                    let mut value = if order == 0 { 1. } else { 1. + a - rho };
                    for k in 2..=order {
                        let next = ((2. * k as f64 - 1. + a - rho) * value
                            - (k as f64 - 1. + a) * prev)
                            / k as f64;
                        prev = value;
                        value = next;
                    }
                    value
                };
                let l = laguerre(degree, 2. * self.l as f64 + 1.);
                let dl = if degree == 0 {
                    0.
                } else {
                    -laguerre(degree - 1, 2. * self.l as f64 + 2.)
                };
                let scale = norm * alpha.powi(self.l as i32) * (-rho / 2.).exp();
                (scale * l, scale * alpha * (dl - 0.5 * l))
            }
        };
        std::array::from_fn(|i| {
            radial * angular(grad[i])
                // The cusp of an s function has no gradient on the center: there the mean of its
                // two sides (zero) is the derivative a central difference of the energy gives, and
                // a grid node that is the center only up to rounding (its offset a few 1e-15, with
                // no direction of its own) is the center.
                + if r > CENTER {
                    dr * [x, y, z][i] / r * angular(value)
                } else {
                    0.
                }
        })
    }
    pub fn exact_kinetic(&self) -> f64 {
        match &self.radial {
            Radial::Tabulated(table) => {
                let knots = table.knots.as_slice();
                let mut kinetic = 0.;
                let quad = [
                    (-0.8611363115940526, 0.3478548451374538),
                    (-0.3399810435848563, 0.6521451548625461),
                    (0.3399810435848563, 0.6521451548625461),
                    (0.8611363115940526, 0.3478548451374538),
                ];
                let mut integrate_interval = |a: f64, b: f64| {
                    let half = 0.5 * (b - a);
                    if half <= 0. {
                        return;
                    }
                    for &(x, w) in &quad {
                        let r = a + half * (x + 1.);
                        let (v, d) = tabulated(table, self.l, r);
                        kinetic += 0.5
                            * half
                            * w
                            * ((v + r * d).powi(2) + (self.l * (self.l + 1)) as f64 * v * v);
                    }
                };
                integrate_interval(0., knots[0]);
                for nodes in knots.windows(2) {
                    integrate_interval(nodes[0], nodes[1]);
                }
                kinetic
            }
            Radial::Numerical(table) => table.kinetic,
            Radial::Hydrogenic { n, z, .. } => z * z / (2. * (*n as f64).powi(2)),
            Radial::Gaussian {
                exponents,
                weighted,
            } => {
                let l = self.l as f64;
                let mut total = 0.;
                for (a, da) in exponents.iter().zip(weighted) {
                    for (b, db) in exponents.iter().zip(weighted) {
                        let integral = |power: f64| {
                            libm::tgamma((power + 1.) / 2.) / (2. * (a + b).powf((power + 1.) / 2.))
                        };
                        total += 0.5
                            * da
                            * db
                            * (l * (2. * l + 1.) * integral(2. * l)
                                - 2. * l * (a + b) * integral(2. * l + 2.)
                                + 4. * a * b * integral(2. * l + 4.));
                    }
                }
                total
            }
        }
    }
    pub fn evaluate(&self, point: [f64; 3]) -> f64 {
        self.evaluate_with(point, &mut RadialMemo::default())
    }
    /// [`Self::evaluate`] taking the spline sample from `memo` when it holds it.
    pub fn evaluate_with<'a>(&'a self, point: [f64; 3], memo: &mut RadialMemo<'a>) -> f64 {
        let [x, y, z] = std::array::from_fn(|j| point[j] - self.center[j]);
        let r = (x * x + y * y + z * z).sqrt().max(1e-15);
        if !r.is_finite() || r > 1e100 {
            return 0.;
        }
        self.radial_value_with(r, memo)
            * mandacaru_math::angular::normalized(self.l, self.m, [x / r, y / r, z / r])
    }
    /// The radial factor `R(r)` of `R(r) Y_lm`: the orbital is `radial_value(|r - c|)` times the
    /// real spherical harmonic `math::angular::normalized` of the direction.
    pub fn radial_value(&self, r: f64) -> f64 {
        self.radial_value_with(r, &mut RadialMemo::default())
    }
    fn radial_value_with<'a>(&'a self, r: f64, memo: &mut RadialMemo<'a>) -> f64 {
        let r = r.max(1e-15);
        if !r.is_finite() || r > 1e100 {
            return 0.;
        }
        match &self.radial {
            Radial::Tabulated(table) => {
                let table: &'a Cubic = table;
                let knots = table.knots.as_slice();
                if r > knots[knots.len() - 1] {
                    0.
                } else {
                    table
                        .value_slope_regular_with(r, self.l, |at| memo.value_slope(table, at))
                        .0
                }
            }
            Radial::Numerical(table) => table.value_slope(r).0,
            Radial::Gaussian {
                exponents,
                weighted,
            } => {
                exponents
                    .iter()
                    .zip(weighted)
                    .map(|(a, d)| d * (-a * r * r).exp())
                    .sum::<f64>()
                    * r.powi(self.l as i32)
            }
            Radial::Hydrogenic { n, z, norm } => {
                let rho = 2. * z * r / (*n as f64);
                let order = n - self.l - 1;
                let alpha = 2. * self.l as f64 + 1.;
                let mut previous = 1.;
                let mut value = if order == 0 { 1. } else { 1. + alpha - rho };
                for k in 2..=order {
                    let next = ((2. * k as f64 - 1. + alpha - rho) * value
                        - (k as f64 - 1. + alpha) * previous)
                        / k as f64;
                    previous = value;
                    value = next;
                }
                norm * (-rho / 2.).exp() * rho.powi(self.l as i32) * value
            }
        }
    }
}
/// Within this distance (Bohr) of its center a point is the center of the orbital: a grid node
/// that is the center only up to rounding (an offset of a few 1e-15, with no direction of its
/// own) must take the same gradient as one exactly on it.
const CENTER: f64 = 1e-12;

/// `lim R(r) / r` of a p table at its center: the spline's slope on a first node at the
/// center, or the $r (a + b r^2)$ regular continuation coefficient `(3 y_0 - r_0 y'_0) / (2 r_0)`
/// below a first node off it.
fn p_slope_at_center<'a>(table: &'a Cubic, memo: &mut RadialMemo<'a>) -> f64 {
    let knots = table.knots.as_slice();
    if knots[0] > 0. {
        let (y0, y0p) = memo.value_slope(table, knots[0]);
        0.5 * (3. * y0 - knots[0] * y0p) / knots[0]
    } else {
        memo.value_slope(table, 0.).1
    }
}

fn tabulated(table: &Cubic, l: usize, r: f64) -> (f64, f64) {
    let knots = table.knots.as_slice();
    if r > knots[knots.len() - 1] {
        return (0., 0.);
    }
    table.value_slope_regular(r, l)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_polarization_shells_stop_at_the_largest_angular_momentum_a_basis_holds() {
        // Every element's valence configuration tops out at f (l = 3), so four polarization shells
        // reach l = 7.
        let shells = polarization_shells(3, 4).unwrap();
        assert_eq!(
            shells,
            vec![(5, 4, true), (6, 5, true), (7, 6, true), (8, 7, true)]
        );
        assert_eq!(
            polarization_shells(4, 4).unwrap().last(),
            Some(&(9, 8, true))
        );
        // l = 9 is refused, by the name of the bound, whichever shell reaches it.
        for (max_l, count) in [(8, 1), (5, 4), (3, 7)] {
            let message = polarization_shells(max_l, count).unwrap_err().to_string();
            assert!(
                message.contains("polarization shell l = 9 is above MAX_L = 8"),
                "{max_l} {count}: {message}"
            );
        }
    }
}
