//! The auxiliary basis of the density fit of an all-electron numerical-orbital basis, generated
//! from the element's own radial functions. For every angular momentum `L` the candidates are the
//! on-site products `R_a(r) R_b(r)` of the radial functions of the basis whose angular momenta
//! `l_a`, `l_b` couple to `L` (`|l_a - l_b| <= L <= l_a + l_b`, `l_a + l_b + L` even), each a
//! charge density `f(r) Y_LM`. The candidates are normalized in the Coulomb metric, their
//! overlap in that metric is diagonalized, and the eigenvectors above a threshold are kept: the
//! auxiliary functions are Coulomb-orthonormal combinations of the products, so the pruning
//! removes linear dependence and nothing else. Each function's Hartree potential is a one-center
//! radial Poisson solve,
//! `v(r) = 4 pi / (2L+1) [r^{-L-1} int_0^r f r'^{L+2} dr' + r^L int_r^inf f r'^{1-L} dr']`,
//! tabulated beside its density and carried by the same radial-times-harmonic form as an orbital,
//! so the values and gradients at the points of a grid are those of [`Orbital`].
//!
//! The generation (the radial Poisson solves, the Coulomb overlap of the products and its
//! eigensolver, `real_eigen` in `AuxiliaryBasis::new`) runs in float64 at every precision, like the
//! generation of the radial functions of the basis itself: the tables it returns are float64
//! basis tables (the species convention), and it is a setup step, never part of an iteration.
//!
//! The fit of a pair density `rho` by the auxiliary functions `P` in the Coulomb metric is
//! `rho ~ sum_PQ P (V^-1)_PQ (Q|rho)` with `V_PQ = (P|Q)`; see `mandacaru-molecular` for its use.
use super::{invalid, Basis, Orbital, Radial};
use mandacaru_math::{linalg::real_eigen, spline::Cubic, Context, Result};
use nalgebra::DMatrix;
use serde_json::Value;
use std::{collections::BTreeMap, f64::consts::PI, sync::Arc};

/// The knobs of the auxiliary basis.
#[derive(Clone, Debug, PartialEq)]
pub struct AuxiliaryOptions {
    /// The smallest eigenvalue of the unit-diagonal Coulomb overlap of the products of one `L`
    /// that is kept.
    pub threshold: f64,
    /// The highest angular momentum of an auxiliary function.
    pub l_max: usize,
    /// Extra functions `(L, zeta)`: the density `r^L exp(-zeta r)` (smoothly cut at the wall of
    /// the basis) joins the candidates of its `L`. `None` (the key absent) takes
    /// [`MINIMAL_EXTRA`] for an element whose radial set has no polarization shell (no function
    /// above the valence `l` of the element: a minimal basis, whose on-site products are too
    /// few), and no extra for any other;
    /// `Some(vec![])` is none for every element.
    pub extra: Option<Vec<(usize, f64)>>,
}

/// The extra functions a radial set without a polarization shell takes when `extra` is
/// absent: `L = 0..=4` at `zeta = 1, 2, 4`. The on-site products of such a set are few (30
/// functions for N2 SZ, 29 meV above the Cholesky route); these bring that to 1.5 meV.
pub const MINIMAL_EXTRA: [(usize, f64); 15] = [
    (0, 1.0),
    (0, 2.0),
    (0, 4.0),
    (1, 1.0),
    (1, 2.0),
    (1, 4.0),
    (2, 1.0),
    (2, 2.0),
    (2, 4.0),
    (3, 1.0),
    (3, 2.0),
    (3, 4.0),
    (4, 1.0),
    (4, 2.0),
    (4, 4.0),
];

impl AuxiliaryOptions {
    /// The extra functions of an element whose radial set has the highest angular momentum `top`
    /// and the valence angular momentum `valence` ([`valence_l`]).
    fn extras_for(&self, top: usize, valence: usize) -> Vec<(usize, f64)> {
        match &self.extra {
            Some(list) => list.clone(),
            None if top <= valence => MINIMAL_EXTRA.to_vec(),
            None => vec![],
        }
    }
}

/// The highest angular momentum of the valence shell of the element `z` (the shell a minimal
/// basis stops at): `s` for hydrogen and helium, `p` through argon, `d` through xenon, `f` after.
pub fn valence_l(z: u8) -> usize {
    match z {
        0..=2 => 0,
        3..=18 => 1,
        19..=54 => 2,
        _ => 3,
    }
}

/// The measured default of the threshold (see `docs/source/guide/nao.md`).
pub const DEFAULT_THRESHOLD: f64 = 1e-4;
/// The default threshold of the localized fit (RI-LVL). A pair sees only the functions of its two
/// atoms, so it needs the tight combinations that a threshold of 1e-4 drops: with that one N2 in SZ
/// is 298 meV above the Cholesky route (Hartree-Fock, level 1), with this one 14 meV below it.
pub const LOCAL_THRESHOLD: f64 = 1e-6;
/// The default highest angular momentum.
pub const DEFAULT_L_MAX: usize = 8;

impl Default for AuxiliaryOptions {
    fn default() -> Self {
        Self {
            threshold: DEFAULT_THRESHOLD,
            l_max: DEFAULT_L_MAX,
            extra: None,
        }
    }
}

impl AuxiliaryOptions {
    /// The options of a `"fit"` entry of a basis specification: `threshold`, `l_max`, `extra`
    /// (a list of `[L, zeta]`); absent keys take the defaults.
    pub fn from_spec(spec: &Value) -> Result<Self> {
        let mut out = Self::default();
        let Some(map) = spec.as_object() else {
            return Err(invalid("the auxiliary basis options must be a mapping"));
        };
        for (key, value) in map {
            match key.as_str() {
                "method" => {}
                "threshold" => {
                    out.threshold = value
                        .as_f64()
                        .filter(|v| v.is_finite() && *v > 0. && *v < 1.)
                        .ok_or_else(|| invalid("the auxiliary threshold must be in (0, 1)"))?;
                }
                "l_max" => {
                    out.l_max = value
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .filter(|v| *v <= 12)
                        .ok_or_else(|| {
                            invalid("the auxiliary l_max must be an integer up to 12")
                        })?;
                }
                "extra" => {
                    let list = value.as_array().ok_or_else(|| {
                        invalid("the auxiliary extra must be a list of [L, zeta]")
                    })?;
                    out.extra = Some(
                        list.iter()
                            .map(|pair| {
                                let pair = pair.as_array().filter(|p| p.len() == 2);
                                let l = pair.and_then(|p| p[0].as_u64()).filter(|l| *l <= 12);
                                let zeta = pair
                                    .and_then(|p| p[1].as_f64())
                                    .filter(|z| z.is_finite() && *z > 0.);
                                match (l, zeta) {
                                    (Some(l), Some(z)) => Ok((l as usize, z)),
                                    _ => Err(invalid(
                                        "each auxiliary extra is [L, zeta] with zeta positive",
                                    )),
                                }
                            })
                            .collect::<Result<_>>()?,
                    );
                }
                other => {
                    return Err(invalid(format!("unknown auxiliary basis option '{other}'")));
                }
            }
        }
        Ok(out)
    }
}

/// How the two-electron integrals are fitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitMethod {
    /// The fit of the whole pair density by every auxiliary function, in the Coulomb metric
    /// (RI-V).
    CoulombMetric,
    /// The fit of the pair density of the orbitals on atoms `A` and `B` by the auxiliary
    /// functions on `A` and `B` only, in the Coulomb metric of those functions (RI-LVL).
    Local,
}

/// The `"fit"` entry of a basis specification: the method and the auxiliary basis options.
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    pub method: FitMethod,
    pub options: AuxiliaryOptions,
}

impl Fit {
    /// The fit a basis specification asks for (`None` when it has no `"fit"` entry).
    pub fn from_spec(spec: &Value) -> Result<Option<Self>> {
        let Some(entry) = spec.get("fit").filter(|v| !v.is_null()) else {
            return Ok(None);
        };
        let method = match entry.get("method").and_then(Value::as_str) {
            Some("ri-v") => FitMethod::CoulombMetric,
            Some("ri-lvl") => FitMethod::Local,
            _ => return Err(invalid("the density fit method must be ri-v or ri-lvl")),
        };
        let mut options = AuxiliaryOptions::from_spec(entry)?;
        if method == FitMethod::Local && entry.get("threshold").is_none() {
            options.threshold = LOCAL_THRESHOLD;
        }
        Ok(Some(Self { method, options }))
    }
}

/// One auxiliary radial function: the density `f(r)` and its potential `v(r)` of the angular
/// momentum `l`, each times the real harmonic `Y_lm`.
#[derive(Clone, Debug)]
pub struct AuxiliaryFunction {
    pub l: usize,
    pub density: Arc<Cubic>,
    pub potential: Arc<Cubic>,
}

/// The auxiliary functions of one element's radial set.
#[derive(Debug)]
pub struct AuxiliarySpecies {
    pub functions: Vec<AuxiliaryFunction>,
}

/// The auxiliary basis of a molecule: one shared species per distinct radial set.
#[derive(Debug)]
pub struct AuxiliaryBasis {
    species: Vec<Arc<AuxiliarySpecies>>,
    atom_species: Vec<usize>,
    pub options: AuxiliaryOptions,
}

/// The radial grid of the one-center solves: geometric from `R_INNER`, step `LOG_STEP` in `ln r`.
const R_INNER: f64 = 1e-6;
const LOG_STEP: f64 = 0.004;
/// The potential is tabulated out to here (Bohr); beyond the density's wall it is the pure
/// multipole `q / r^{L+1}`.
const R_OUTER: f64 = 600.;

/// The integral of `y` from the first node to each node, on a uniform step `h`, by the
/// four-point interval formula (fourth order inside, third at the two ends).
fn cumulative(y: &[f64], h: f64) -> Vec<f64> {
    let n = y.len();
    let mut out = vec![0.; n];
    for i in 0..n - 1 {
        let seg = if i == 0 {
            9. * y[0] + 19. * y[1] - 5. * y[2] + y[3]
        } else if i == n - 2 {
            y[n - 4] - 5. * y[n - 3] + 19. * y[n - 2] + 9. * y[n - 1]
        } else {
            -y[i - 1] + 13. * y[i] + 13. * y[i + 1] - y[i + 2]
        };
        out[i + 1] = out[i] + seg * h / 24.;
    }
    out
}

/// The potential `v` of the density `f` of angular momentum `l` on the nodes `r`, and the
/// multipole `q = int f r^{L+2} dr`.
fn poisson(r: &[f64], f: &[f64], l: usize) -> (Vec<f64>, f64) {
    let c = 4. * PI / (2 * l + 1) as f64;
    let li = l as i32;
    let inner: Vec<f64> = r.iter().zip(f).map(|(r, f)| f * r.powi(li + 3)).collect();
    let outer: Vec<f64> = r.iter().zip(f).map(|(r, f)| f * r.powi(2 - li)).collect();
    let q_in = cumulative(&inner, LOG_STEP);
    let q_out_cum = cumulative(&outer, LOG_STEP);
    let total = *q_out_cum.last().unwrap_or(&0.);
    let v = (0..r.len())
        .map(|i| c * (r[i].powi(-li - 1) * q_in[i] + r[i].powi(li) * (total - q_out_cum[i])))
        .collect();
    (v, *q_in.last().unwrap_or(&0.))
}

/// What the analytic lattice potential of a crystal needs of an auxiliary function `f Y_LM`: the
/// potential of `f` less the Gaussian density `r^L exp(-alpha r^2)` of the same multipole (it
/// vanishes beyond both), its radial integral `int v0 r^2 dr` and the multipole `q`.
#[derive(Clone, Debug)]
pub struct Compensation {
    pub integral: f64,
    pub moment: f64,
}

/// The nodes of the radial grid of the one-center solves below `end`, continued to `R_OUTER`.
fn all_nodes() -> Vec<f64> {
    let count = ((R_OUTER / R_INNER).ln() / LOG_STEP).floor() as usize + 1;
    (0..count)
        .map(|i| R_INNER * (LOG_STEP * i as f64).exp())
        .collect()
}

impl AuxiliaryBasis {
    /// The same auxiliary functions with the potentials of their Gaussian-compensated densities
    /// (exponent `alpha`), and the numbers of [`Compensation`] per species and function.
    pub fn compensated(&self, ctx: &Context, alpha: f64) -> Result<(Self, Vec<Vec<Compensation>>)> {
        let r = all_nodes();
        let mut potentials = vec![];
        let mut numbers = vec![];
        for species in &self.species {
            let mut tables = vec![];
            let mut held = vec![];
            for function in &species.functions {
                let l = function.l;
                let inside = function.density.values.as_slice();
                let mut f = vec![0.; r.len()];
                f[..inside.len()].copy_from_slice(inside);
                let g: Vec<f64> = r
                    .iter()
                    .map(|r| r.powi(l as i32) * (-alpha * r * r).exp())
                    .collect();
                let (q, norm) = (poisson(&r, &f, l).1, poisson(&r, &g, l).1);
                for (f, g) in f.iter_mut().zip(&g) {
                    *f -= q / norm * g;
                }
                let v = poisson(&r, &f, l).0;
                let top = v.iter().fold(0f64, |a, v| a.max(v.abs()));
                let end = (v.iter().rposition(|v| v.abs() > 1e-12 * top).unwrap_or(0) + 2)
                    .clamp(4, r.len());
                let integral = (0..end).map(|i| LOG_STEP * r[i].powi(3) * v[i]).sum();
                let mut knots = ctx.allocate::<f64>(end)?;
                knots.as_mut_slice().copy_from_slice(&r[..end]);
                let mut values = ctx.allocate::<f64>(end)?;
                values.as_mut_slice().copy_from_slice(&v[..end]);
                tables.push(Arc::new(Cubic::new(ctx, knots, values)?));
                held.push(Compensation {
                    integral,
                    moment: q,
                });
            }
            potentials.push(tables);
            numbers.push(held);
        }
        Ok((self.with_potentials(potentials)?, numbers))
    }
}

impl AuxiliaryFunction {
    /// `4 pi int f(r) j_L(g r) r^2 dr` of the density at every `g`.
    pub fn transform(&self, g: &[f64]) -> Vec<f64> {
        let knots = self.density.knots.as_slice();
        let values = self.density.values.as_slice();
        // Every fourth node: a step of 0.016 in `ln r` resolves `j_L(g r)` for the vectors of
        // the Ewald sum out to the wall.
        const SKIP: usize = 4;
        g.iter()
            .map(|&g| {
                4. * PI
                    * knots
                        .iter()
                        .zip(values)
                        .step_by(SKIP)
                        .map(|(&r, &f)| {
                            SKIP as f64
                                * LOG_STEP
                                * r.powi(3)
                                * f
                                * mandacaru_math::special::spherical_bessel(self.l as i32, g * r)
                        })
                        .sum::<f64>()
            })
            .collect()
    }
}

/// The smooth cut of an extra function at the wall.
fn cut(r: f64, wall: f64) -> f64 {
    let start = 0.8 * wall;
    if r <= start {
        1.
    } else if r >= wall {
        0.
    } else {
        let y = (wall - r) / (wall - start);
        y * y * y * (10. - 15. * y + 6. * y * y)
    }
}

impl AuxiliarySpecies {
    /// The auxiliary functions of the radial set `radials` (`(l, table)` of every shell).
    pub fn new(
        ctx: &Context,
        radials: &[(usize, &super::radial::Table)],
        valence: usize,
        options: &AuxiliaryOptions,
    ) -> Result<Self> {
        let wall = radials.iter().map(|(_, t)| t.radius()).fold(0., f64::max);
        if radials.is_empty() || wall <= 0. {
            return Err(invalid(
                "an auxiliary basis needs the radial tables of the basis",
            ));
        }
        let grid_in: usize = ((wall / R_INNER).ln() / LOG_STEP).floor() as usize + 1;
        let grid_all: usize = ((R_OUTER / R_INNER).ln() / LOG_STEP).floor() as usize + 1;
        let radius = |i: usize| R_INNER * (LOG_STEP * i as f64).exp();
        let r_all: Vec<f64> = (0..grid_all).map(radius).collect();
        let values: Vec<Vec<f64>> = radials
            .iter()
            .map(|(_, t)| {
                (0..grid_all)
                    .map(|i| {
                        if i < grid_in {
                            t.value_slope(r_all[i]).0
                        } else {
                            0.
                        }
                    })
                    .collect()
            })
            .collect();
        let mut functions = vec![];
        let top = radials.iter().map(|(l, _)| 2 * l).max().unwrap_or(0);
        let extras = options.extras_for(top / 2, valence);
        let l_top = options
            .l_max
            .min(top.max(extras.iter().map(|e| e.0).max().unwrap_or(0)));
        for big_l in 0..=l_top {
            let mut candidates: Vec<Vec<f64>> = vec![];
            for a in 0..radials.len() {
                for b in a..radials.len() {
                    let (la, lb) = (radials[a].0, radials[b].0);
                    if big_l >= la.abs_diff(lb) && big_l <= la + lb && (la + lb + big_l) % 2 == 0 {
                        candidates
                            .push((0..grid_all).map(|i| values[a][i] * values[b][i]).collect());
                    }
                }
            }
            for &(l, zeta) in &extras {
                if l == big_l {
                    candidates.push(
                        (0..grid_all)
                            .map(|i| {
                                if i < grid_in {
                                    r_all[i].powi(l as i32)
                                        * (-zeta * r_all[i]).exp()
                                        * cut(r_all[i], wall)
                                } else {
                                    0.
                                }
                            })
                            .collect(),
                    );
                }
            }
            if candidates.is_empty() {
                continue;
            }
            let potentials: Vec<(Vec<f64>, f64)> = candidates
                .iter()
                .map(|f| poisson(&r_all, f, big_l))
                .collect();
            let n = candidates.len();
            let measure = |i: usize| LOG_STEP * r_all[i].powi(3);
            let mut metric = DMatrix::<f64>::zeros(n, n);
            for k in 0..n {
                for j in 0..n {
                    metric[(k, j)] = (0..grid_all)
                        .map(|i| candidates[j][i] * potentials[k].0[i] * measure(i))
                        .sum();
                }
            }
            let metric = (&metric + metric.transpose()) * 0.5;
            let scale: Vec<f64> = (0..n)
                .map(|k| {
                    if metric[(k, k)] > 0. {
                        1. / metric[(k, k)].sqrt()
                    } else {
                        0.
                    }
                })
                .collect();
            let unit = DMatrix::from_fn(n, n, |a, b| metric[(a, b)] * scale[a] * scale[b]);
            let (values_e, vectors) = real_eigen(unit)?;
            for j in (0..n).rev() {
                if values_e[j] <= options.threshold {
                    break;
                }
                let coefficient = |k: usize| scale[k] * vectors[(k, j)] / values_e[j].sqrt();
                let mut f = vec![0.; grid_all];
                let mut v = vec![0.; grid_all];
                let mut q = 0.;
                for k in 0..n {
                    let ck = coefficient(k);
                    for i in 0..grid_all {
                        f[i] += ck * candidates[k][i];
                        v[i] += ck * potentials[k].0[i];
                    }
                    q += ck * potentials[k].1;
                }
                // Beyond the wall the density is zero and the potential is the multipole.
                let c = 4. * PI / (2 * big_l + 1) as f64;
                for i in grid_in..grid_all {
                    v[i] = c * q * r_all[i].powi(-(big_l as i32) - 1);
                }
                let table = |values: &[f64], end: usize| -> Result<Arc<Cubic>> {
                    let mut knots = ctx.allocate::<f64>(end)?;
                    knots.as_mut_slice().copy_from_slice(&r_all[..end]);
                    let mut y = ctx.allocate::<f64>(end)?;
                    y.as_mut_slice().copy_from_slice(&values[..end]);
                    Ok(Arc::new(Cubic::new(ctx, knots, y)?))
                };
                functions.push(AuxiliaryFunction {
                    l: big_l,
                    density: table(&f, grid_in)?,
                    potential: table(&v, grid_all)?,
                });
            }
        }
        if functions.is_empty() {
            return Err(invalid("the auxiliary basis is empty"));
        }
        Ok(Self { functions })
    }
    /// The number of auxiliary functions with their `2L + 1` components.
    pub fn len(&self) -> usize {
        self.functions.iter().map(|f| 2 * f.l + 1).sum()
    }
    pub fn is_empty(&self) -> bool {
        self.functions.is_empty()
    }
}

impl AuxiliaryBasis {
    /// The auxiliary basis of `basis` (every atom's radial set, species shared by atoms of the
    /// same set). Only a basis of numerical radial tables has one.
    pub fn new(
        ctx: &Context,
        basis: &Basis,
        valence: &[usize],
        options: &AuxiliaryOptions,
    ) -> Result<Self> {
        let atoms = basis.orbitals.iter().map(|o| o.atom + 1).max().unwrap_or(0);
        let mut sets: Vec<Vec<(usize, Arc<super::radial::Table>)>> = vec![vec![]; atoms];
        for orbital in &basis.orbitals {
            if orbital.m != -(orbital.l as i32) {
                continue;
            }
            match &orbital.radial {
                Radial::Numerical(table) => sets[orbital.atom].push((orbital.l, table.clone())),
                _ => {
                    return Err(invalid(
                        "the auxiliary basis is generated from numerical radial functions (NAO)",
                    ))
                }
            }
        }
        let mut keys: BTreeMap<Vec<(usize, usize)>, usize> = BTreeMap::new();
        let mut species: Vec<Arc<AuxiliarySpecies>> = vec![];
        let mut atom_species = vec![];
        for (atom, set) in sets.iter().enumerate() {
            let key: Vec<(usize, usize)> = set
                .iter()
                .map(|(l, t)| (*l, Arc::as_ptr(t) as usize))
                .collect();
            if let Some(&index) = keys.get(&key) {
                atom_species.push(index);
                continue;
            }
            let radials: Vec<(usize, &super::radial::Table)> =
                set.iter().map(|(l, t)| (*l, t.as_ref())).collect();
            let valence = valence.get(atom).copied().unwrap_or(0);
            species.push(Arc::new(AuxiliarySpecies::new(
                ctx, &radials, valence, options,
            )?));
            keys.insert(key, species.len() - 1);
            atom_species.push(species.len() - 1);
        }
        Ok(Self {
            species,
            atom_species,
            options: options.clone(),
        })
    }
    /// The species of atom `atom`.
    pub fn species_of(&self, atom: usize) -> &Arc<AuxiliarySpecies> {
        &self.species[self.atom_species[atom]]
    }
    /// The index of the species of atom `atom`.
    pub fn species_index(&self, atom: usize) -> usize {
        self.atom_species[atom]
    }
    /// The distinct species.
    pub fn species(&self) -> &[Arc<AuxiliarySpecies>] {
        &self.species
    }
    /// The same auxiliary functions with other potentials: `potentials[s][k]` replaces the
    /// potential of function `k` of species `s` (the short-range interaction of a
    /// range-separated hybrid has its own).
    pub fn with_potentials(&self, potentials: Vec<Vec<Arc<Cubic>>>) -> Result<Self> {
        if potentials.len() != self.species.len() {
            return Err(invalid("one potential list per auxiliary species"));
        }
        let species = self
            .species
            .iter()
            .zip(potentials)
            .map(|(s, p)| {
                if p.len() != s.functions.len() {
                    return Err(invalid("one potential per auxiliary function"));
                }
                Ok(Arc::new(AuxiliarySpecies {
                    functions: s
                        .functions
                        .iter()
                        .zip(p)
                        .map(|(f, potential)| AuxiliaryFunction {
                            l: f.l,
                            density: f.density.clone(),
                            potential,
                        })
                        .collect(),
                }))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            species,
            atom_species: self.atom_species.clone(),
            options: self.options.clone(),
        })
    }
    /// The number of auxiliary functions (components included).
    pub fn len(&self) -> usize {
        self.atom_species
            .iter()
            .map(|&s| self.species[s].len())
            .sum()
    }
    pub fn is_empty(&self) -> bool {
        self.species.is_empty()
    }
    /// The auxiliary functions of atom `atom`: their number.
    pub fn count_on(&self, atom: usize) -> usize {
        self.species[self.atom_species[atom]].len()
    }
    /// The densities and the potentials as orbital-form functions at `centers`, in the order
    /// atom, function, component `m = -L..=L`.
    pub fn orbitals(&self, centers: &[[f64; 3]]) -> Result<(Vec<Orbital>, Vec<Orbital>)> {
        if centers.len() != self.atom_species.len() {
            return Err(invalid(
                "the auxiliary basis and the geometry differ in atoms",
            ));
        }
        let (mut density, mut potential) = (vec![], vec![]);
        for (atom, &center) in centers.iter().enumerate() {
            for function in &self.species[self.atom_species[atom]].functions {
                for m in -(function.l as i32)..=function.l as i32 {
                    density.push(Orbital {
                        atom,
                        l: function.l,
                        m,
                        center,
                        radial: Radial::Tabulated(function.density.clone()),
                    });
                    potential.push(Orbital {
                        atom,
                        l: function.l,
                        m,
                        center,
                        radial: Radial::Tabulated(function.potential.clone()),
                    });
                }
            }
        }
        Ok((density, potential))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mandacaru_math::{Geometry, LengthUnit};
    use serde_json::json;

    fn hydrogen(ctx: &Context) -> Basis {
        hydrogen_set(ctx, 1)
    }

    fn hydrogen_set(ctx: &Context, polarization: usize) -> Basis {
        let geometry = Geometry::new(
            vec![1],
            vec![[0.; 3]],
            [[10., 0., 0.], [0., 10., 0.], [0., 0., 10.]],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let spec = format!(
            r#"{{"name":"NAO","n_zeta":2,"n_polarization":{polarization},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}}"#
        );
        Basis::build(ctx, &geometry, &spec).unwrap()
    }

    #[test]
    fn the_options_are_parsed_and_refused_by_name() {
        let ok = AuxiliaryOptions::from_spec(
            &json!({"method": "ri-v", "threshold": 1e-5, "l_max": 6, "extra": [[0, 1.5], [3, 2.0]]}),
        )
        .unwrap();
        assert_eq!(
            (ok.threshold, ok.l_max, ok.extra.as_ref().map(Vec::len)),
            (1e-5, 6, Some(2))
        );
        for bad in [
            json!({"threshold": 0.}),
            json!({"threshold": 2.}),
            json!({"l_max": 40}),
            json!({"extra": [[1]]}),
            json!({"extra": [[1, -1.]]}),
            json!({"bogus": 1}),
        ] {
            assert!(AuxiliaryOptions::from_spec(&bad).is_err(), "{bad}");
        }
        assert!(Fit::from_spec(&json!({"name": "NAO"})).unwrap().is_none());
        let local = Fit::from_spec(&json!({"fit": {"method": "ri-lvl"}}))
            .unwrap()
            .unwrap();
        assert_eq!(local.method, FitMethod::Local);
        assert_eq!(local.options.threshold, LOCAL_THRESHOLD);
        let chosen = Fit::from_spec(&json!({"fit": {"method": "ri-lvl", "threshold": 1e-4}}))
            .unwrap()
            .unwrap();
        assert_eq!(chosen.options.threshold, DEFAULT_THRESHOLD);
        assert!(Fit::from_spec(&json!({"fit": {"method": "ri-x"}})).is_err());
    }

    #[test]
    fn the_auxiliary_functions_are_coulomb_orthonormal_and_solve_poisson() {
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        let basis = hydrogen(&ctx);
        let aux = AuxiliaryBasis::new(&ctx, &basis, &[0], &AuxiliaryOptions::default()).unwrap();
        let species = aux.species_of(0);
        assert!(!species.functions.is_empty());
        // The radial Coulomb overlap of the functions of one L is the identity (the integral of
        // the density against the potential of the other), and the potential obeys the radial
        // Poisson equation `-(r^2 v')' / r^2 + L (L+1) v / r^2 = 4 pi f`.
        let nodes = 40000;
        let (low, high) = (1e-5f64, 20.);
        let step = (high / low).ln() / nodes as f64;
        let density = |f: &AuxiliaryFunction, r: f64| {
            if r <= *f.density.knots.as_slice().last().unwrap() {
                f.density.value_slope_regular_in(r, f.l).0
            } else {
                0.
            }
        };
        for (i, a) in species.functions.iter().enumerate() {
            for (j, b) in species.functions.iter().enumerate() {
                if a.l != b.l {
                    continue;
                }
                let overlap: f64 = (0..=nodes)
                    .map(|k| {
                        let r = low * (step * k as f64).exp();
                        let v = b.potential.value_slope_regular_in(r, b.l).0;
                        let w = if k == 0 || k == nodes { 0.5 } else { 1. };
                        w * density(a, r) * v * r.powi(3) * step
                    })
                    .sum();
                let expected = if i == j { 1. } else { 0. };
                assert!(
                    (overlap - expected).abs() < 2e-4,
                    "{overlap} against {expected}"
                );
            }
            for r in [0.3f64, 1.0, 2.5, 4.0] {
                let h = 1e-3 * r;
                let v = |x: f64| a.potential.value_slope_regular_in(x, a.l).0;
                let second = (v(r + h) - 2. * v(r) + v(r - h)) / (h * h);
                let first = (v(r + h) - v(r - h)) / (2. * h);
                let lhs = -(second + 2. * first / r) + (a.l * (a.l + 1)) as f64 * v(r) / (r * r);
                let rhs = 4. * PI * density(a, r);
                let scale = rhs.abs().max(v(r).abs() / (r * r)).max(1e-3);
                assert!((lhs - rhs).abs() < 2e-3 * scale, "{r}: {lhs} {rhs}");
            }
        }
    }

    #[test]
    fn a_tighter_threshold_keeps_more_functions_and_l_max_caps_them() {
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        // A hydrogen without a polarization shell: it takes `MINIMAL_EXTRA` when the key is
        // absent, and the polarized one (a `p` shell above its `s` valence) takes none.
        let minimal = hydrogen_set(&ctx, 0);
        let basis = hydrogen(&ctx);
        let count = |options: AuxiliaryOptions| {
            AuxiliaryBasis::new(&ctx, &basis, &[0], &options)
                .unwrap()
                .len()
        };
        let bare = AuxiliaryOptions {
            extra: Some(vec![]),
            ..Default::default()
        };
        let in_minimal = |options: AuxiliaryOptions| {
            AuxiliaryBasis::new(&ctx, &minimal, &[0], &options)
                .unwrap()
                .len()
        };
        assert!(in_minimal(AuxiliaryOptions::default()) > in_minimal(bare.clone()));
        // No extra function: the baseline the knobs are measured against.
        let default = count(bare.clone());
        assert_eq!(count(AuxiliaryOptions::default()), default);
        let loose = count(AuxiliaryOptions {
            threshold: 0.3,
            ..bare.clone()
        });
        let tight = count(AuxiliaryOptions {
            threshold: 1e-8,
            ..bare.clone()
        });
        assert!(
            tight > default && default > loose,
            "{tight} {default} {loose}"
        );
        let capped = count(AuxiliaryOptions {
            l_max: 0,
            ..bare.clone()
        });
        assert!(capped < default);
        let extra = count(AuxiliaryOptions {
            extra: Some(vec![(3, 1.0)]),
            ..bare
        });
        assert!(extra > default);
    }
}
