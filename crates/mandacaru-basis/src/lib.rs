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
mod hessian;
pub mod radial;
pub mod sampling;
pub mod table;
mod zora;
pub use zora::{kernel as zora_kernel, kernel_slope as zora_kernel_slope, source as zora_source, source_hessian as zora_source_hessian, AtomPotential, TWO_C2};
use mandacaru_math::spline::Cubic;
use mandacaru_math::Real;
use mandacaru_math::SpatialGrid;
fn invalid(message: impl Into<String>) -> mandacaru_math::Error {
    mandacaru_math::Error::Invalid(message.into())
}
use mandacaru_math::{product, Context, Geometry, Reservation, Result};
use serde_json::Value;
use std::{collections::BTreeMap, f64::consts::PI, sync::Arc};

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
            ));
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
    /// The level (0, 1 or 2) of the atom-centered integration grid of an all-electron
    /// numerical-orbital basis (`NAO-AE`), which no uniform grid integrates: `None` for every
    /// other basis.
    pub atomic_grid: Option<u8>,
    /// The free-atom potential of each atom of a scalar-relativistic `NAO-AE` basis (its atomic
    /// ZORA kinetic operator); empty when no atom is relativistic.
    pub zora: Vec<Option<Arc<AtomPotential>>>,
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
            atomic_grid: None,
            zora: vec![],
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
        let mut atomic_grid: Option<u8> = None;
        let mut nao_ae_orbitals = 0;
        let mut zora: Vec<Option<Arc<AtomPotential>>> = vec![None; geometry.numbers().len()];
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
                let level = nao_ae::integration_level(spec)?;
                if *atomic_grid.get_or_insert(level) != level {
                    return Err(invalid("every NAO-AE atom needs the same integration_level"));
                }
                let (tables, potential) = self::nao_ae::build_species(ctx, z, spec)?;
                // `"zora": false` (a Rust-side diagnostic, not a Python option) keeps the scalar shells
                // and the plain kinetic operator, to separate the basis from the Hamiltonian.
                zora[atom] = if geometry.is_ghost(atom) || spec.get("zora") == Some(&Value::Bool(false)) {
                    None
                } else {
                    potential.map(Arc::new)
                };
                for (l, table) in tables {
                    for m in -(l as i32)..=l as i32 {
                        nao_ae_orbitals += 1;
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
        if atomic_grid.is_some() && orbitals.len() != nao_ae_orbitals {
            return Err(invalid(
                "NAO-AE is integrated on atom-centered grids and cannot be mixed with another basis",
            ));
        }
        if zora.iter().all(Option::is_none) {
            zora.clear();
        }
        Ok(Self {
            orbitals,
            atomic_grid,
            zora,
            _memory: guards,
        })
    }
    /// The orbitals on the grid, one row at a time: each row is evaluated in the
    /// requested precision (float32 rows in float32, from grid points rounded once), so no
    /// whole-stack copy of the other precision ever exists.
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
        if precision == mandacaru_math::storage::Precision::Float32 {
            // Float32 rows are evaluated in float32: each grid point (geometry, in float64) is
            // rounded once as it enters, and the orbital is formed in float32 from there.
            let mut row = ctx.allocate::<f32>(g)?;
            for (a, orbital) in self.orbitals.iter().enumerate() {
                let mut memo = RadialMemo::default();
                for (k, value) in row.as_mut_slice().iter_mut().enumerate() {
                    let point = grid.point(k).map(f32::constant);
                    *value = orbital.evaluate_with_in(point, &mut memo);
                }
                out.fill_row(a, g, row.as_slice())?;
            }
            return Ok(out);
        }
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
/// The memo returns what [`Cubic::value_slope_in`] returns for the same table and the same bits of
/// the radius, so nothing computed from it differs from the unshared evaluation; it holds a
/// borrow of the table, so it cannot outlive it. A memo belongs to one task: a task makes its own
/// and no two tasks share one. It holds samples of the scalar `R` the orbitals are evaluated in.
pub struct RadialMemo<'a, R: Real = f64> {
    last: Option<(&'a Cubic, u64, (R, R))>,
}
impl<R: Real> Default for RadialMemo<'_, R> {
    fn default() -> Self {
        Self { last: None }
    }
}
impl<'a, R: Real> RadialMemo<'a, R> {
    fn value_slope(&mut self, table: &'a Cubic, at: R) -> (R, R) {
        // The key is the bits of the radius, a label that is never computed with.
        let key = at.report().to_bits();
        if let Some((held, bits, sample)) = self.last {
            if std::ptr::eq(held, table) && bits == key {
                return sample;
            }
        }
        let sample = table.value_slope_in(at);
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
        self.gradient_with_in(point, memo)
    }
    /// [`Self::gradient_with`] in the scalar `R`: the point enters in `R` (the caller rounds its
    /// coordinates once), the center and every table entry are rounded once where they are read,
    /// and the arithmetic is `R`'s. For `R = f64` it is `gradient_with`, bit for bit.
    pub fn gradient_with_in<'a, R: Real>(
        &'a self,
        point: [R; 3],
        memo: &mut RadialMemo<'a, R>,
    ) -> [R; 3] {
        use num_complex::Complex;
        let c64 = |re: R, im: R| Complex::new(re, im);
        let zero = c64(R::ZERO, R::ZERO);
        let [x, y, z] = std::array::from_fn(|i| point[i] - R::constant(self.center[i]));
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
        let mut grad = [factor, factor * Complex::<R>::i(), zero];
        if self.l > order {
            let mut previous = value;
            let mut gp = grad;
            let scale = R::constant((2 * order + 3) as f64).root();
            value *= scale * z;
            grad = std::array::from_fn(|i| {
                (grad[i] * z + if i == 2 { previous } else { zero }) * scale
            });
            for degree in order + 2..=self.l {
                let d = R::constant(degree as f64);
                let o = R::constant(order as f64);
                let four = R::constant(4.);
                let a = ((four * d * d - R::ONE) / (d * d - o * o)).root();
                let b = (((d - R::ONE).powi(2) - o * o) / (four * (d - R::ONE).powi(2) - R::ONE))
                    .root();
                let next = (value * z - previous * (b * r2)) * a;
                let next_grad = std::array::from_fn(|i| {
                    ((if i == 2 { value } else { zero }) + grad[i] * z
                        - (previous * (R::constant(2.) * [x, y, z][i]) + gp[i] * r2) * b)
                        * a
                });
                previous = value;
                gp = grad;
                value = next;
                grad = next_grad;
            }
        }
        let angular = |v: Complex<R>| {
            if self.m == 0 {
                v.re
            } else {
                R::constant(2.).root()
                    * if order % 2 == 0 { R::ONE } else { -R::ONE }
                    * if self.m > 0 { v.re } else { v.im }
            }
        };
        let center = center_limit(point);
        let (radial, dr) = match &self.radial {
            Radial::Tabulated(table) => {
                let table: &'a Cubic = table;
                let knots = table.knots.as_slice();
                let (first, last) = (R::constant(knots[0]), R::constant(knots[knots.len() - 1]));
                if r > last {
                    (R::ZERO, R::ZERO)
                } else if r < first && first > R::ZERO {
                    let (y0, y0p) = memo.value_slope(table, first);
                    Cubic::<R>::small_r_factor(y0, y0p, self.l, first, r)
                } else {
                    let (v, d) = memo.value_slope(table, r);
                    let safe = at_least(r, R::constant(1e-15));
                    if self.l == 1 && r <= center {
                        (p_slope_at_center(table, memo), R::ZERO)
                    } else {
                        let power = safe.powi(self.l as i32);
                        (
                            v / power,
                            (d - R::constant(self.l as f64) * v / safe) / power,
                        )
                    }
                }
            }
            Radial::Numerical(table) => {
                let safe = at_least(r, R::constant(1e-15));
                let (v, d) = table.value_slope_in(safe);
                let power = safe.powi(self.l as i32);
                (
                    v / power,
                    (d - R::constant(self.l as f64) * v / safe) / power,
                )
            }
            Radial::Gaussian {
                exponents,
                weighted,
            } => {
                let radial = exponents
                    .iter()
                    .zip(weighted)
                    .fold(-R::ZERO, |sum, (a, w)| {
                        sum + R::constant(*w) * (-R::constant(*a) * r2).exp()
                    });
                let dr = exponents
                    .iter()
                    .zip(weighted)
                    .fold(-R::ZERO, |sum, (a, w)| {
                        sum + R::constant(-2.)
                            * R::constant(*a)
                            * r
                            * R::constant(*w)
                            * (-R::constant(*a) * r2).exp()
                    });
                (radial, dr)
            }
            Radial::Hydrogenic { n, z, norm } => {
                let alpha = R::constant(2.) * R::constant(*z) / R::constant(*n as f64);
                let rho = alpha * r;
                let degree = n - self.l - 1;
                let laguerre = |order: usize, a: R| {
                    let mut prev = R::ONE;
                    let mut value = if order == 0 { R::ONE } else { R::ONE + a - rho };
                    for k in 2..=order {
                        let kf = R::constant(k as f64);
                        let next = ((R::constant(2.) * kf - R::ONE + a - rho) * value
                            - (kf - R::ONE + a) * prev)
                            / kf;
                        prev = value;
                        value = next;
                    }
                    value
                };
                let two_l = R::constant(2. * self.l as f64);
                let l = laguerre(degree, two_l + R::ONE);
                let dl = if degree == 0 {
                    R::ZERO
                } else {
                    -laguerre(degree - 1, two_l + R::constant(2.))
                };
                let scale =
                    R::constant(*norm) * alpha.powi(self.l as i32) * (-rho / R::constant(2.)).exp();
                (scale * l, scale * alpha * (dl - R::constant(0.5) * l))
            }
        };
        std::array::from_fn(|i| {
            radial * angular(grad[i])
                // The cusp of an s function has no gradient on the center: there the mean of its
                // two sides (zero) is the derivative a central difference of the energy gives, and
                // a grid node that is the center only up to rounding (its offset a few 1e-15, with
                // no direction of its own) is the center.
                + if r > center {
                    dr * [x, y, z][i] / r * angular(value)
                } else {
                    R::ZERO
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
        self.evaluate_with_in(point, memo)
    }
    /// [`Self::evaluate_with`] in the scalar `R`: the point enters in `R` (the caller rounds its
    /// coordinates once), the center and every table entry are rounded once where they are read,
    /// and the arithmetic is `R`'s. For `R = f64` it is `evaluate_with`, bit for bit.
    pub fn evaluate_with_in<'a, R: Real>(
        &'a self,
        point: [R; 3],
        memo: &mut RadialMemo<'a, R>,
    ) -> R {
        let [x, y, z] = std::array::from_fn(|j| point[j] - R::constant(self.center[j]));
        let r = at_least((x * x + y * y + z * z).root(), R::constant(1e-15));
        if !r.is_finite_value() || r > R::constant(1e100) {
            return R::ZERO;
        }
        self.radial_value_with_in(r, memo)
            * mandacaru_math::angular::normalized(self.l, self.m, [x / r, y / r, z / r])
    }
    /// The radial factor `R(r)` of `R(r) Y_lm`: the orbital is `radial_value(|r - c|)` times the
    /// real spherical harmonic `math::angular::normalized` of the direction.
    pub fn radial_value(&self, r: f64) -> f64 {
        self.radial_value_with_in(r, &mut RadialMemo::default())
    }
    /// [`Self::radial_value`] in the scalar `R` (the tables and coefficients enter `R` rounded
    /// once; at `f64` the same operations).
    pub fn radial_value_in<R: Real>(&self, r: R) -> R {
        self.radial_value_with_in(r, &mut RadialMemo::default())
    }
    fn radial_value_with_in<'a, R: Real>(&'a self, r: R, memo: &mut RadialMemo<'a, R>) -> R {
        let r = at_least(r, R::constant(1e-15));
        if !r.is_finite_value() || r > R::constant(1e100) {
            return R::ZERO;
        }
        match &self.radial {
            Radial::Tabulated(table) => {
                let table: &'a Cubic = table;
                let knots = table.knots.as_slice();
                if r > R::constant(knots[knots.len() - 1]) {
                    R::ZERO
                } else {
                    table
                        .value_slope_regular_with_in(r, self.l, |at| memo.value_slope(table, at))
                        .0
                }
            }
            Radial::Numerical(table) => table.value_slope_in(r).0,
            Radial::Gaussian {
                exponents,
                weighted,
            } => {
                exponents
                    .iter()
                    .zip(weighted)
                    .fold(-R::ZERO, |sum, (a, d)| {
                        sum + R::constant(*d) * (-R::constant(*a) * r * r).exp()
                    })
                    * r.powi(self.l as i32)
            }
            Radial::Hydrogenic { n, z, norm } => {
                let rho = R::constant(2.) * R::constant(*z) * r / R::constant(*n as f64);
                let order = n - self.l - 1;
                let alpha = R::constant(2. * self.l as f64 + 1.);
                let mut previous = R::ONE;
                let mut value = if order == 0 {
                    R::ONE
                } else {
                    R::ONE + alpha - rho
                };
                for k in 2..=order {
                    let kf = R::constant(k as f64);
                    let next = ((R::constant(2.) * kf - R::ONE + alpha - rho) * value
                        - (kf - R::ONE + alpha) * previous)
                        / kf;
                    previous = value;
                    value = next;
                }
                R::constant(*norm)
                    * (-rho / R::constant(2.)).exp()
                    * rho.powi(self.l as i32)
                    * value
            }
        }
    }
}
/// The distance (Bohr) within which a point is the center of the orbital: a grid node that is the
/// center only up to rounding (an offset of a few 1e-15, with no direction of its own) must take
/// the same gradient as one exactly on it. A float32 point is the center only up to the rounding
/// of its coordinates, so there the distance is that rounding (`eps` times the larger of one
/// Bohr and the point's largest coordinate); float64 keeps `1e-12`.
fn center_limit<R: Real>(point: [R; 3]) -> R {
    if R::PRECISION == mandacaru_math::storage::Precision::Float64 {
        return R::constant(1e-12);
    }
    let reach = point
        .iter()
        .fold(R::ONE, |reach, p| at_least(reach, p.mag()));
    R::EPS * reach
}

/// `max(value, floor)` as `f64::max` takes it: a NaN `value` gives `floor`.
#[inline]
fn at_least<R: Real>(value: R, floor: R) -> R {
    if value > floor {
        value
    } else {
        floor
    }
}

/// `lim R(r) / r` of a p table at its center: the spline's slope on a first node at the
/// center, or the $r (a + b r^2)$ regular continuation coefficient `(3 y_0 - r_0 y'_0) / (2 r_0)`
/// below a first node off it.
fn p_slope_at_center<'a, R: Real>(table: &'a Cubic, memo: &mut RadialMemo<'a, R>) -> R {
    let first = R::constant(table.knots.as_slice()[0]);
    if first > R::ZERO {
        let (y0, y0p) = memo.value_slope(table, first);
        R::constant(0.5) * (R::constant(3.) * y0 - first * y0p) / first
    } else {
        memo.value_slope(table, R::ZERO).1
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
