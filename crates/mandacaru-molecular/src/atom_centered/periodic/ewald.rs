//! The electrostatics of a crystal on the atom-centered grid. Each atom's share of the density is
//! expanded in real harmonics about the atom (the partitioned multipoles of the molecular route)
//! and split into a Gaussian model of the same multipoles up to `l = LMODEL` and the remainder.
//! The remainder's potential is local: its radial solution is summed over the lattice images
//! within the atom's reach. The model's lattice potential is a reciprocal-space sum (Ewald),
//! the `G = 0` term dropped; the cell mean of the local part is removed so that every potential
//! here has zero cell average. The nuclei are point charges split the same way with erfc/erf.
use super::{
    grid::{PeriodicGrid, Symmetric},
    lattice::Cell,
    symmetry::wigner,
};
use crate::atom_centered::{
    angular::{count, harmonics},
    hartree::{place_in, radial_poisson_in, Place},
};
use mandacaru_kernels::planewave::{self, Phases, Vectors, LANES};
use mandacaru_math::{
    nufft::{Nufft, NufftPlan},
    smearing::Erfc,
    Context, Result,
};
use mandacaru_models::grid_xc::GridReal;
use mandacaru_periodic::screened_exchange::gygi_baldereschi_screened_kernel;
use rayon::prelude::*;
use std::f64::consts::PI;

mod aux;
mod batch;
mod exact_many;
mod images;
mod long;
mod metric;
mod reciprocal;
mod sources;
mod wave;
mod wave_gradient;
pub(super) use metric::Radials;
pub(super) use sources::{ForceSources, NearScratch};
pub use wave::Wave;

/// The highest multipole of the Gaussian model.
pub const LMODEL: usize = 6;
/// The Gaussian exponent (Bohr^-2) of the model and of the nuclear split.
pub const ALPHA: f64 = 0.6;
/// `G^2` beyond which `exp(-G^2 / 4 alpha)` is below 1e-12.
pub(super) const GCUT: f64 = 4. * ALPHA * 27.6;
/// The distance beyond which `erfc(sqrt(alpha) d)` is below 1e-12.
pub(super) const NUCLEAR_REACH: f64 = 7.;

fn gamma_half(l: usize) -> f64 {
    // Gamma(l + 3/2)
    let mut g = PI.sqrt() / 2.;
    for k in 0..l {
        g *= k as f64 + 1.5;
    }
    g
}

/// Solves `sinh(q0 * R_s) / (q0 * R_s) = eps0` (`eps0 > 1`, `q0 > 0`) for the Resta screening
/// radius `R_s` (Bohr) via safeguarded Newton iteration to machine precision.
pub(crate) fn resta_screening_radius(q0: f64, eps0: f64) -> f64 {
    let mut x = if eps0 < 1.5 {
        (6.0 * (eps0 - 1.0)).max(1e-12).sqrt()
    } else {
        let l = (2.0 * eps0).ln();
        (l + l.max(1.0).ln()).max(1.0)
    };
    for _ in 0..32 {
        let s = x.sinh();
        let c = x.cosh();
        let f = s / x - eps0;
        if f.abs() <= 1e-14 * eps0 {
            break;
        }
        let df = (x * c - s) / (x * x);
        if df <= 0.0 || !df.is_finite() {
            break;
        }
        x = (x - f / df).max(1e-12);
    }
    x / q0
}

pub struct Electrostatics<R: GridReal + Erfc> {
    pub lmax: usize,
    pub(super) gvectors: Vec<([i32; 3], [f64; 3])>,
    /// The same list, prepared for the batched sums over it.
    vectors: Vectors,
    /// The transforms between the points and the same list (float64).
    nufft: Nufft,
    /// Cached NUFFT spreading/interpolation plan for `sym.irr` (built lazily once per geometry).
    nufft_plan_irr: std::sync::OnceLock<NufftPlan>,
    /// Cached NUFFT spreading/interpolation plan for the full grid `0..n`.
    nufft_plan_all: std::sync::OnceLock<NufftPlan>,
    /// Optional calculation context enabling automatic temporary-disk spill for large caches.
    ctx: std::sync::OnceLock<Context>,
    /// For each point, the atoms and offsets within reach: `(atom, point - center - T)`. Built at
    /// once for a plain grid; for an invariant one only on first use (the pair densities, the
    /// fields and the virial need every point).
    near: std::sync::OnceLock<Vec<Vec<(u32, [f64; 3])>>>,
    /// The same for the irreducible points of an invariant grid, in the order of `Symmetric::irr`.
    near_irr: Vec<Vec<(u32, [f64; 3])>>,
    /// The tables that unfold sums over the irreducible points (invariant grid only).
    unfold: Option<Unfold>,
    pub nuclear: Vec<R>,
    pub nuclear_repulsion: f64,
    /// Fractional coordinates of the points.
    fractional: Vec<[f64; 3]>,
    reach: [i32; 3],
    cell: Cell,
    lmodel: usize,
    /// Per G vector and model `lm`: the Gaussian-model coefficient times the real harmonic of `G`
    /// (geometry, rounded once into `R`).
    model: Vec<R>,
    /// Per G vector and atom: `(cos, sin)` of `-G.center`.
    phase: Vec<(R, R)>,
    /// The range separation of a short-range kernel `erfc(omega r) / r` (None: Coulomb). The map
    /// is then the Coulomb one minus the long-range part in reciprocal space (`long`), with the
    /// screened `G = 0` value.
    pub(super) omega: Option<f64>,
    /// The work of the exact exchange on this kernel: points at which a pair potential was
    /// evaluated, summed over the pairs.
    pub(super) exchange_points: std::sync::atomic::AtomicUsize,
    /// The large tables of the long-range part not in use (vectors x a block of points).
    long_buffers: std::sync::Mutex<Vec<Vec<R>>>,
    /// The divergence treatment of a screened exchange kernel: its `G = 0` value is the average of
    /// the kernel over the Voronoi sphere of the cell's k-point mini-zone (Gygi-Baldereschi), not
    /// the point limit `pi / omega^2`.
    pub(super) gygi_baldereschi: bool,
    /// Number of k-points in the full Born-von Karman mesh (`1` for Gamma / folded supercell),
    /// scaling the Voronoi sphere volume to `k_mesh_size * cell.volume`.
    pub(super) k_mesh_size: usize,
    /// Whether a run that applies the map many times at one geometry asked for the tables of
    /// the images (`images`), and the tables built at their first use (`None`: over budget).
    cached: std::sync::atomic::AtomicBool,
    images: std::sync::OnceLock<Option<images::Images<R>>>,
    /// Geometry-only image cache on `near_irr` for symmetric grids, built lazily once on the
    /// first symmetric Hartree or Hartree-adjoint evaluation and reused across all SCF iterations.
    images_irr: std::sync::OnceLock<Option<images::Images<R>>>,
    /// Cached real spherical harmonics `Y_lm(u_d)` on `grid.sphere.direction` (`[d * nlm + lm]`),
    /// computed once per geometry instead of three times per SCF iteration.
    sphere_ylm: Vec<R>,
    /// Cached Gaussian-model radial projection weights `[atom][l][k] = w_k * r_k^l` for `l <= lmodel`.
    model_rw: Vec<Vec<Vec<R>>>,
    /// Cached normalized Gaussian-model radial shapes `[atom][l][k] = r_k^l exp(-ALPHA r_k^2) / norm_l`.
    model_shape: Vec<Vec<Vec<R>>>,
    /// Cached transposed radial Poisson operators `ops[atom][l][(j, k)]` (response at radial node
    /// `j` to a unit source at node `k`), built lazily on first adjoint call.
    radial_adjoint: std::sync::OnceLock<Vec<Vec<nalgebra::DMatrix<R>>>>,
    /// Geometry-only `(Place, Y_lm)` cache for `near_all` used by `hartree_wave` and
    /// `adjoint_wave` across all wave vectors `q`, batches, and iterations (spills to RAII disk
    /// when larger than 64 MiB).
    wave_near: std::sync::OnceLock<Option<wave::WaveNearGeo<R>>>,
    /// Cached long-range `Set<R>` objects (and their spillable phase tables) keyed by quantized
    /// wave vector `fraction`, avoiding repeated `half_space` and `sin_cos` recomputation in
    /// screened hybrids (HSE06).
    long_sets: std::sync::Mutex<Vec<(Option<[i64; 3]>, std::sync::Arc<long::Set<R>>)>>,
}

/// The first of every run of identical densities and, per density, its place among them: a
/// linear map gives identical densities identical results.
pub(super) fn unique_densities<R: PartialEq>(rhos: &[&[R]]) -> (Vec<usize>, Vec<usize>) {
    let mut unique: Vec<usize> = vec![];
    let place = rhos
        .iter()
        .enumerate()
        .map(|(i, rho)| {
            unique
                .iter()
                .position(|&u| rhos[u] == *rho)
                .unwrap_or_else(|| {
                    unique.push(i);
                    unique.len() - 1
                })
        })
        .collect();
    (unique, place)
}

/// What unfolds a sum over the irreducible points to the full one.
struct Unfold {
    /// Per operation and `l`, the real-harmonic rotation `W[m][m']` with `Y_lm(S v) = sum W Y_lm'(v)`.
    wigner: Vec<Vec<Vec<Vec<f64>>>>,
    /// Per operation and G vector: the index of `S^T G` in the list (or of `-S^T G`, then conjugate).
    map: Vec<Vec<(u32, bool)>>,
    /// Per operation and G vector: `e^{-i G.t}` as `(cos, -sin)`.
    phase: Vec<Vec<(f64, f64)>>,
    atom: Vec<Vec<u32>>,
}

/// `1 - exp(-G^2 / 4 omega^2)` of the screened reciprocal kernel (1 for the Coulomb one) and its
/// logarithmic derivative with respect to `G^2`.
pub(super) fn screening(omega: Option<f64>, g2: f64) -> (f64, f64) {
    match omega {
        None => (1., 0.),
        Some(w) => {
            let e = (-g2 / (4. * w * w)).exp();
            (1. - e, e / (4. * w * w) / (1. - e))
        }
    }
}

/// `e^{i 2 pi n s}` for `n = -N..=N` of one coordinate.
fn table(s: f64, n: i32) -> Vec<(f64, f64)> {
    (-n..=n)
        .map(|k| {
            let a = 2. * PI * k as f64 * s;
            (a.cos(), a.sin())
        })
        .collect()
}

/// The gradient at the offset `delta` from an atom of the potential of its radial remainder,
/// using cached 5-point Hermite end slopes (`nodes`) and per-`l` tail screening (`r_tail[l]`):
/// avoids redundant Lagrange stencil rebuilds and skips negligible high-`l` channels.
fn remainder_gradient_cached<R: GridReal>(
    potential: &[R],
    nodes: &crate::atom_centered::hartree::Nodes<R>,
    radii: &[f64],
    r_tail: &[f64],
    delta: [f64; 3],
    (y, dy): (&mut [R], &mut [Vec<R>; 3]),
) -> [R; 3] {
    let nr = radii.len();
    let d = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    let mut l_eff = None;
    for (l, &rt) in r_tail.iter().enumerate() {
        if d <= rt {
            l_eff = Some(l);
        }
    }
    let Some(l_eff) = l_eff else {
        return [R::ZERO; 3];
    };
    let d_safe = d.max(1e-30);
    let u = delta.map(|c| R::constant(c / d_safe));
    crate::atom_centered::angular::harmonics_with_gradient(l_eff, u, y, dy);
    let (site, hermite_s) = nodes.place_with_slopes(radii, d);
    let dd = R::constant(d_safe);
    let mut field = [R::ZERO; 3];
    for l in 0..=l_eff {
        if d > r_tail[l] {
            continue;
        }
        let start = l * l;
        let end = (l + 1) * (l + 1);
        for lm in start..end {
            let row = &potential[lm * nr..(lm + 1) * nr];
            let (value, slope) = match site {
                Place::Inside(ratio) => {
                    let f = row[0] * ratio.powi(l as i32);
                    (
                        f,
                        if l == 0 {
                            R::ZERO
                        } else {
                            f * R::constant(l as f64) / dd
                        },
                    )
                }
                Place::Outside(ratio) => {
                    let f = row[nr - 1] * ratio.powi(l as i32 + 1);
                    (f, -(f * R::constant((l + 1) as f64)) / dd)
                }
                Place::Between(first, c) => {
                    let (mut value, mut slope) = (R::ZERO, R::ZERO);
                    for j in 0..6 {
                        value += c[j] * row[first + j];
                        slope += hermite_s[j] * row[first + j];
                    }
                    (value, slope)
                }
            };
            let val_over_d = value / dd;
            for k in 0..3 {
                field[k] += slope * y[lm] * u[k] + val_over_d * dy[k][lm];
            }
        }
    }
    field
}

/// The gradient at the offset `delta` from an atom of the potential of its radial remainder:
/// `potential[lm * nodes + k]` on the nodes `radii` (`r` the same nodes as the atom's rule).
fn remainder_gradient<R: GridReal>(
    lmax: usize,
    (potential, radii, r): (&[R], &[R], &[R]),
    delta: [f64; 3],
    (y, dy): (&mut [R], &mut [Vec<R>; 3]),
) -> [R; 3] {
    let nr = r.len();
    let d = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    let u = delta.map(|c| R::constant(c / d.max(1e-30)));
    crate::atom_centered::angular::harmonics_with_gradient(lmax, u, y, dy);
    let site = place_in(radii, R::constant(d));
    let dd = R::constant(d.max(1e-30));
    let hermite_s = if let Place::Between(_, _) = site {
        let interval = r
            .partition_point(|&v| v <= R::constant(d))
            .saturating_sub(1)
            .min(nr - 2);
        Some(crate::atom_centered::hartree::hermite(radii, interval, dd, true).2)
    } else {
        None
    };
    let mut field = [R::ZERO; 3];
    for lm in 0..count(lmax) {
        let l = (lm as f64).sqrt().floor() as usize;
        let row = &potential[lm * nr..(lm + 1) * nr];
        let (value, slope) = match site {
            Place::Inside(ratio) => {
                let f = row[0] * ratio.powi(l as i32);
                (
                    f,
                    if l == 0 {
                        R::ZERO
                    } else {
                        f * R::constant(l as f64) / dd
                    },
                )
            }
            Place::Outside(ratio) => {
                let f = row[nr - 1] * ratio.powi(l as i32 + 1);
                (f, -(f * R::constant((l + 1) as f64)) / dd)
            }
            Place::Between(first, c) => {
                let s = hermite_s.unwrap();
                let (mut value, mut slope) = (R::ZERO, R::ZERO);
                for j in 0..6 {
                    value += c[j] * row[first + j];
                    slope += s[j] * row[first + j];
                }
                (value, slope)
            }
        };
        for k in 0..3 {
            field[k] += slope * y[lm] * u[k] + value / dd * dy[k][lm];
        }
    }
    field
}

/// Sets the phases of the points `points` (`1..=L` of them; the other lanes repeat the first).
fn set_phases<const L: usize>(
    phases: &mut Phases<L>,
    fractional: &[[f64; 3]],
    reach: [i32; 3],
    points: &[usize],
) {
    for lane in 0..L {
        let f = fractional[points[if lane < points.len() { lane } else { 0 }]];
        let t: [Vec<(f64, f64)>; 3] = std::array::from_fn(|i| table(f[i], reach[i]));
        phases.set(lane, [&t[0], &t[1], &t[2]]);
    }
}

impl<R: GridReal + Erfc> Electrostatics<R> {
    pub fn new(grid: &PeriodicGrid<R>, lmax: usize, charges: &[f64]) -> Result<Self> {
        Self::build(grid, lmax, charges, None, None)
    }

    /// [`Self::new`] on a grid invariant under `sym`: the G list is closed under the group, the
    /// nuclear potential is evaluated at the irreducible points only and the lists of nearby atoms
    /// are built for them alone.
    pub fn new_symmetric(
        grid: &PeriodicGrid<R>,
        lmax: usize,
        charges: &[f64],
        sym: &Symmetric,
    ) -> Result<Self> {
        Self::build(grid, lmax, charges, None, Some(sym))
    }

    /// Attaches the calculation [`Context`] so large geometry caches (`Images`) can spill to
    /// temporary scratch disk automatically and delete themselves on drop.
    pub fn attach_context(&self, ctx: &Context) {
        let _ = self.ctx.set(ctx.clone());
    }

    /// Cached NUFFT plan for the irreducible points `pts` (built once per geometry).
    pub(super) fn plan_for_irr_slice(&self, pts: &[u32]) -> &NufftPlan {
        self.nufft_plan_irr.get_or_init(|| {
            self.nufft
                .plan(pts.len(), |i| self.fractional[pts[i] as usize])
        })
    }

    /// Cached NUFFT plan for the full grid `0..n` (built once per geometry).
    pub(super) fn plan_for_all(&self) -> &NufftPlan {
        self.nufft_plan_all.get_or_init(|| {
            self.nufft
                .plan(self.fractional.len(), |i| self.fractional[i])
        })
    }

    /// Whether the maps of this electrostatics can run on the irreducible points.
    pub fn is_symmetric(&self) -> bool {
        self.unfold.is_some()
    }

    /// The atoms within reach of every point (built at first use for an invariant grid).
    fn near_all(&self, grid: &PeriodicGrid<R>) -> &Vec<Vec<(u32, [f64; 3])>> {
        self.near.get_or_init(|| {
            grid.points
                .par_iter()
                .map(|p| Self::near_of(grid, &self.cell, *p))
                .collect()
        })
    }

    fn near_of(grid: &PeriodicGrid<R>, cell: &Cell, p: [f64; 3]) -> Vec<(u32, [f64; 3])> {
        let mut list = vec![];
        for (a, rule) in grid.rules.iter().enumerate() {
            let delta: [f64; 3] = std::array::from_fn(|k| p[k] - rule.center[k]);
            for t in cell.translations_around(delta, rule.reach) {
                let d: [f64; 3] = std::array::from_fn(|k| delta[k] - t.vector[k]);
                list.push((a as u32, d));
            }
        }
        list
    }

    /// The electrostatics of the short-range kernel `erfc(omega r) / r` (no nuclei): a periodic
    /// sum that needs no neutralizing background, so its potential keeps the `G = 0` term.
    pub fn screened(grid: &PeriodicGrid<R>, lmax: usize, omega: f64) -> Result<Self> {
        Self::build(grid, lmax, &vec![0.; grid.rules.len()], Some(omega), None)
    }

    /// [`Self::screened`] on a grid invariant under `sym`: the potential of any density can be
    /// evaluated at the irreducible points ([`Self::hartree_irreducible`]).
    pub fn screened_symmetric(
        grid: &PeriodicGrid<R>,
        lmax: usize,
        omega: f64,
        sym: &Symmetric,
    ) -> Result<Self> {
        Self::build(
            grid,
            lmax,
            &vec![0.; grid.rules.len()],
            Some(omega),
            Some(sym),
        )
    }

    fn build(
        grid: &PeriodicGrid<R>,
        lmax: usize,
        charges: &[f64],
        omega: Option<f64>,
        sym: Option<&Symmetric>,
    ) -> Result<Self> {
        let cell = grid.cell.clone();
        let mut gvectors = cell.half_space(GCUT);
        if let Some(sym) = sym {
            close_gvectors(&cell, &mut gvectors, sym);
        }
        let mut reach = [0i32; 3];
        for (n, _) in &gvectors {
            for i in 0..3 {
                reach[i] = reach[i].max(n[i].abs());
            }
        }
        let fractional: Vec<[f64; 3]> = grid.points.iter().map(|p| cell.fractional(*p)).collect();
        let near = std::sync::OnceLock::new();
        let mut near_irr = vec![];
        if let Some(sym) = sym {
            near_irr = sym
                .irr
                .par_iter()
                .map(|&p| Self::near_of(grid, &cell, grid.points[p as usize]))
                .collect();
        } else {
            let all: Vec<Vec<(u32, [f64; 3])>> = grid
                .points
                .par_iter()
                .map(|p| Self::near_of(grid, &cell, *p))
                .collect();
            let _ = near.set(all);
        }
        let vectors = Vectors::new(gvectors.iter().map(|(n, _)| *n), reach);
        let nufft = Nufft::new(&gvectors.iter().map(|(n, _)| *n).collect::<Vec<_>>());
        let (nuclear, nuclear_repulsion) = nuclear(
            grid,
            &cell,
            (&gvectors, &vectors, &nufft),
            (&fractional, reach),
            charges,
            sym,
        );
        let lmodel = LMODEL.min(lmax);
        let nlm = count(lmax);
        let nmodel = count(lmodel);
        let mut y = vec![0.; nlm];
        let mut model = Vec::with_capacity(gvectors.len() * nmodel);
        let mut phase = Vec::with_capacity(gvectors.len() * grid.rules.len());
        for (_, g) in &gvectors {
            let norm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            harmonics(lmax, g.map(|v| v / norm), &mut y);
            let kernel = cell.kernel_factor(*g, norm * norm, None);
            for lm in 0..nmodel {
                let l = (lm as f64).sqrt().floor() as usize;
                model.push(R::constant(
                    4. * PI * PI.sqrt() / (2f64.powi(l as i32 + 1) * gamma_half(l))
                        * y[lm]
                        * norm.powi(l as i32)
                        * (-norm * norm / (4. * ALPHA)).exp()
                        * 8.
                        * PI
                        * kernel
                        / (cell.volume * norm * norm),
                ));
            }
            for rule in &grid.rules {
                let c = rule.center;
                let angle = -(g[0] * c[0] + g[1] * c[1] + g[2] * c[2]);
                phase.push((R::constant(angle.cos()), R::constant(angle.sin())));
            }
        }
        let unfold = sym.map(|sym| unfold_tables(&cell, &gvectors, sym, lmax));
        let na = grid.sphere.direction.len();
        let mut sphere_ylm = vec![R::ZERO; na * nlm];
        for d in 0..na {
            harmonics(
                lmax,
                grid.sphere.direction[d],
                &mut sphere_ylm[d * nlm..(d + 1) * nlm],
            );
        }
        let mut model_rw = Vec::with_capacity(grid.rules.len());
        let mut model_shape = Vec::with_capacity(grid.rules.len());
        for rule in &grid.rules {
            let nr = rule.radial.len();
            let mut atom_rw = Vec::with_capacity(lmodel + 1);
            let mut atom_shape = Vec::with_capacity(lmodel + 1);
            for l in 0..=lmodel {
                let rw: Vec<R> = (0..nr)
                    .map(|k| rule.radial.weight[k] * rule.radial.r[k].powi(l as i32))
                    .collect();
                let raw: Vec<R> = (0..nr)
                    .map(|k| {
                        rule.radial.r[k].powi(l as i32)
                            * (R::constant(-ALPHA) * rule.radial.r[k].powi(2)).exp()
                    })
                    .collect();
                let norm: R = (0..nr).map(|k| rw[k] * raw[k]).sum();
                let inv_norm = R::ONE / norm;
                let shape: Vec<R> = raw.into_iter().map(|v| v * inv_norm).collect();
                atom_rw.push(rw);
                atom_shape.push(shape);
            }
            model_rw.push(atom_rw);
            model_shape.push(atom_shape);
        }
        Ok(Self {
            exchange_points: Default::default(),
            long_buffers: Default::default(),
            lmax,
            gvectors,
            vectors,
            nufft,
            nufft_plan_irr: std::sync::OnceLock::new(),
            nufft_plan_all: std::sync::OnceLock::new(),
            ctx: std::sync::OnceLock::new(),
            near,
            near_irr,
            unfold,
            nuclear,
            nuclear_repulsion,
            fractional,
            reach,
            cell,
            lmodel,
            model,
            phase,
            omega,
            gygi_baldereschi: false,
            k_mesh_size: 1,
            cached: std::sync::atomic::AtomicBool::new(false),
            images: std::sync::OnceLock::new(),
            images_irr: std::sync::OnceLock::new(),
            sphere_ylm,
            model_rw,
            model_shape,
            radial_adjoint: std::sync::OnceLock::new(),
            wave_near: std::sync::OnceLock::new(),
            long_sets: std::sync::Mutex::new(Vec::new()),
        })
    }

    /// Cached transposed radial Poisson operators `ops[atom][l][(j, k)]`: response at node `j`
    /// to a unit source at node `k`, built once per geometry on first adjoint evaluation.
    pub(super) fn radial_adjoint_ops(
        &self,
        grid: &PeriodicGrid<R>,
    ) -> &[Vec<nalgebra::DMatrix<R>>] {
        self.radial_adjoint.get_or_init(|| {
            let lmax = self.lmax;
            grid.rules
                .iter()
                .map(|rule| {
                    let nr = rule.radial.len();
                    let nodes = &rule.radial.r;
                    (0..=lmax)
                        .map(|l| {
                            let columns: Vec<Vec<R>> = (0..nr)
                                .into_par_iter()
                                .map(|k| {
                                    let mut unit = vec![R::ZERO; nr];
                                    let mut solved = vec![R::ZERO; nr];
                                    unit[k] = R::ONE;
                                    radial_poisson_in(
                                        (rule.radial.step / R::constant(24.), &rule.radial.drdt),
                                        nodes,
                                        l,
                                        &unit,
                                        &mut solved,
                                    );
                                    solved
                                })
                                .collect();
                            nalgebra::DMatrix::from_fn(nr, nr, |j, k| columns[k][j])
                        })
                        .collect()
                })
                .collect()
        })
    }

    /// The radial potentials of every atom's remainder, the radial nodes, the model moments and
    /// the cell mean of the local part.
    #[allow(clippy::type_complexity)]
    pub(super) fn atom_potentials(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &[R],
    ) -> (Vec<Vec<R>>, Vec<Vec<R>>, Vec<Vec<R>>, R) {
        self.atom_potentials_sym(grid, rho, None)
    }

    /// [`Self::atom_potentials`], exploiting space-group invariance of `rho` when `sym` is `Some`:
    /// projects `rho` onto atomic multipoles over `sym.irr` only (using cached `sphere_ylm`) and
    /// unfolds across the group, avoiding `|G|`-fold redundant work over the full grid.
    #[allow(clippy::type_complexity)]
    pub(super) fn atom_potentials_sym(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &[R],
        sym: Option<&Symmetric>,
    ) -> (Vec<Vec<R>>, Vec<Vec<R>>, Vec<Vec<R>>, R) {
        let lmax = self.lmax;
        let nlm = count(lmax);
        let lmodel = self.lmodel;
        let sphere = &grid.sphere;
        let ylm = &self.sphere_ylm;
        let atoms = grid.rules.len();
        let components: Vec<Vec<R>> = if let (Some(s), Some(unfold)) = (sym, &self.unfold) {
            let n_irr = s.irr.len();
            let n_threads = rayon::current_num_threads().max(1);
            let chunk = (n_irr / (2 * n_threads)).clamp(128, 2048);
            let parts: Vec<Vec<Vec<R>>> = (0..n_irr.div_ceil(chunk))
                .into_par_iter()
                .map(|blk| {
                    let mut acc: Vec<Vec<R>> = grid
                        .rules
                        .iter()
                        .map(|r| vec![R::ZERO; nlm * r.radial.len()])
                        .collect();
                    for i in blk * chunk..((blk + 1) * chunk).min(n_irr) {
                        let g = s.irr[i] as usize;
                        let a = grid.owner[g] as usize;
                        let nr = grid.rules[a].radial.len();
                        let k = grid.node[g] as usize;
                        let d = grid.direction[g] as usize;
                        let w = sphere.weight[d] * grid.share[g] * rho[g] * R::constant(s.mult[i]);
                        if w == R::ZERO {
                            continue;
                        }
                        let row = &ylm[d * nlm..(d + 1) * nlm];
                        let nlm_eff = count(lmax.min(sphere.degree_of_dir(d)));
                        let dst = &mut acc[a];
                        for lm in 0..nlm_eff {
                            dst[lm * nr + k] += w * row[lm];
                        }
                    }
                    acc
                })
                .collect();
            let mut comp: Vec<Vec<R>> = grid
                .rules
                .iter()
                .map(|r| vec![R::ZERO; nlm * r.radial.len()])
                .collect();
            for p in parts {
                for (dst, src) in comp.iter_mut().zip(p) {
                    for (x, v) in dst.iter_mut().zip(src) {
                        *x += v;
                    }
                }
            }
            self.unfold_t(grid, s, unfold, &mut comp, lmax);
            comp
        } else {
            let n = grid.len();
            let n_threads = rayon::current_num_threads().max(1);
            // Cap block count at `n_threads` so peak temporary RAM stays `O(n_threads)` instead
            // of spawning hundreds of `3.74 MiB` copies on large supercells.
            let n_blocks = n_threads.min(n).max(1);
            let chunk = n.div_ceil(n_blocks);
            let parts: Vec<Vec<Vec<R>>> = (0..n_blocks)
                .into_par_iter()
                .map(|blk| {
                    let mut acc: Vec<Vec<R>> = grid
                        .rules
                        .iter()
                        .map(|r| vec![R::ZERO; nlm * r.radial.len()])
                        .collect();
                    for g in blk * chunk..((blk + 1) * chunk).min(n) {
                        let a = grid.owner[g] as usize;
                        let nr = grid.rules[a].radial.len();
                        let k = grid.node[g] as usize;
                        let d = grid.direction[g] as usize;
                        let w = sphere.weight[d] * grid.share[g] * rho[g];
                        if w == R::ZERO {
                            continue;
                        }
                        let row = &ylm[d * nlm..(d + 1) * nlm];
                        let nlm_eff = count(lmax.min(sphere.degree_of_dir(d)));
                        let dst = &mut acc[a];
                        for lm in 0..nlm_eff {
                            dst[lm * nr + k] += w * row[lm];
                        }
                    }
                    acc
                })
                .collect();
            let mut comp: Vec<Vec<R>> = grid
                .rules
                .iter()
                .map(|r| vec![R::ZERO; nlm * r.radial.len()])
                .collect();
            for p in parts {
                for (dst, src) in comp.iter_mut().zip(p) {
                    for (x, v) in dst.iter_mut().zip(src) {
                        *x += v;
                    }
                }
            }
            comp
        };
        let isolated = self.cell.is_isolated();
        let per_atom: Vec<(Vec<R>, Vec<R>, Vec<R>, R)> = (0..atoms)
            .into_par_iter()
            .map(|a| {
                let rule = &grid.rules[a];
                let nr = rule.radial.len();
                let r: Vec<R> = rule.radial.r.clone();
                let mut v = vec![R::ZERO; nlm * nr];
                let mut q = vec![R::ZERO; nlm];
                let mut solved = vec![R::ZERO; nr];
                let mut atom_mean = R::ZERO;
                for lm in 0..nlm {
                    let l = lm.isqrt();
                    let mut diff: Vec<R> = components[a][lm * nr..(lm + 1) * nr].to_vec();
                    if l <= lmodel {
                        let rw = &self.model_rw[a][l];
                        let shape = &self.model_shape[a][l];
                        let moment: R = (0..nr).map(|k| rw[k] * diff[k]).sum();
                        q[lm] = moment;
                        for k in 0..nr {
                            diff[k] -= moment * shape[k];
                        }
                    }
                    radial_poisson_in(
                        (rule.radial.step / R::constant(24.), &rule.radial.drdt),
                        &r,
                        l,
                        &diff,
                        &mut solved,
                    );
                    v[lm * nr..(lm + 1) * nr].copy_from_slice(&solved);
                    if lm == 0 && !isolated {
                        let integral: R = (0..nr).map(|k| rule.radial.weight[k] * solved[k]).sum();
                        atom_mean += R::constant((4. * PI).sqrt()) * integral;
                    }
                }
                (v, r, q, atom_mean)
            })
            .collect();
        let mut potential: Vec<Vec<R>> = Vec::with_capacity(atoms);
        let mut nodes: Vec<Vec<R>> = Vec::with_capacity(atoms);
        let mut moments: Vec<Vec<R>> = Vec::with_capacity(atoms);
        let mut mean = R::ZERO;
        for (v, r, q, m_a) in per_atom {
            potential.push(v);
            nodes.push(r);
            moments.push(q);
            mean += m_a;
        }
        let mean = mean * R::constant(1. / self.cell.volume);
        (potential, nodes, moments, mean)
    }

    /// Computes only the smooth Gaussian multipole moments `[atom][lm]` (`l <= lmodel`) of a
    /// grid field `rho` (without solving radial Poisson equations), using cached `sphere_ylm` and
    /// `model_rw` and sweeping only `sym.irr` when `sym` is `Some`.
    pub(crate) fn model_moments(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &[R],
        sym: Option<&Symmetric>,
    ) -> Vec<Vec<R>> {
        let lmodel = self.lmodel;
        let nmodel = count(lmodel);
        let nlm = count(self.lmax);
        let sphere = &grid.sphere;
        let ylm = &self.sphere_ylm;
        let atoms = grid.rules.len();
        let components: Vec<Vec<R>> = if let (Some(s), Some(unfold)) = (sym, &self.unfold) {
            let mut comp: Vec<Vec<R>> = grid
                .rules
                .iter()
                .map(|r| vec![R::ZERO; nmodel * r.radial.len()])
                .collect();
            for (i, &p) in s.irr.iter().enumerate() {
                let g = p as usize;
                let a = grid.owner[g] as usize;
                let nr = grid.rules[a].radial.len();
                let k = grid.node[g] as usize;
                let d = grid.direction[g] as usize;
                let w = sphere.weight[d] * grid.share[g] * rho[g] * R::constant(s.mult[i]);
                if w == R::ZERO {
                    continue;
                }
                let row = &ylm[d * nlm..d * nlm + nmodel];
                let nlm_eff = count(lmodel.min(sphere.degree_of_dir(d)));
                let dst = &mut comp[a];
                for lm in 0..nlm_eff {
                    dst[lm * nr + k] += w * row[lm];
                }
            }
            self.unfold_t(grid, s, unfold, &mut comp, lmodel);
            comp
        } else {
            let mut comp: Vec<Vec<R>> = grid
                .rules
                .iter()
                .map(|r| vec![R::ZERO; nmodel * r.radial.len()])
                .collect();
            for g in 0..grid.len() {
                let a = grid.owner[g] as usize;
                let nr = grid.rules[a].radial.len();
                let k = grid.node[g] as usize;
                let d = grid.direction[g] as usize;
                let w = sphere.weight[d] * grid.share[g] * rho[g];
                if w == R::ZERO {
                    continue;
                }
                let row = &ylm[d * nlm..d * nlm + nmodel];
                let nlm_eff = count(lmodel.min(sphere.degree_of_dir(d)));
                let dst = &mut comp[a];
                for lm in 0..nlm_eff {
                    dst[lm * nr + k] += w * row[lm];
                }
            }
            comp
        };
        let mut moments = Vec::with_capacity(atoms);
        for a in 0..atoms {
            let nr = grid.rules[a].radial.len();
            let mut q = vec![R::ZERO; nmodel];
            for lm in 0..nmodel {
                let l = lm.isqrt();
                let rw = &self.model_rw[a][l];
                let diff = &components[a][lm * nr..(lm + 1) * nr];
                q[lm] = (0..nr).map(|k| rw[k] * diff[k]).sum();
            }
            moments.push(q);
        }
        moments
    }

    /// Evaluates the reciprocal-space Kerker damping potential on the periodic grid for a
    /// charge-density residual `delta_rho = rho_out - rho_in`:
    ///
    /// `delta_V_damp(G) = [q0^2 / (|G|^2 + q0^2)] * delta_V_H^model(G)` for `G != 0`
    /// Shared reciprocal-space scalar-filter helper for isotropic damping preconditioners
    /// (Kerker and Resta): transforms `delta_rho` to multipolar reciprocal-space potential modes
    /// `delta_V_H^model(G)`, scales each `G` by `filter(G^2)`, and evaluates back on the grid.
    fn filtered_damping_potential(
        &self,
        grid: &PeriodicGrid<R>,
        delta_rho: &[R],
        sym: Option<&Symmetric>,
        filter: impl Fn(f64) -> f64,
    ) -> Vec<R> {
        let n = grid.len();
        if self.gvectors.is_empty() {
            return vec![R::ZERO; n];
        }
        let moments = self.model_moments(grid, delta_rho, sym);
        let mut dv_g = self.model_density(&moments);
        for (coeff, (_, g)) in dv_g.iter_mut().zip(&self.gvectors) {
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            let factor = R::constant(filter(g2));
            coeff.0 *= factor;
            coeff.1 *= factor;
        }
        if let Some(s) = sym {
            let pts: Vec<usize> = s.irr.iter().map(|&p| p as usize).collect();
            let irr_vals = self.at_points_planned(&dv_g, &pts, self.plan_for_irr_slice(&s.irr));
            let mut out = vec![R::ZERO; n];
            for perm in &s.perm {
                for (i, &p) in s.irr.iter().enumerate() {
                    out[perm[p as usize] as usize] = irr_vals[i];
                }
            }
            return out;
        }
        let pts: Vec<usize> = (0..n).collect();
        self.at_points_planned(&dv_g, &pts, self.plan_for_all())
    }

    /// Evaluates the reciprocal-space Kerker damping potential
    /// `delta_V_damp(G) = (q0^2 / (G^2 + q0^2)) delta_V_H^model(G)` on the periodic grid.
    pub(crate) fn kerker_damping_potential(
        &self,
        grid: &PeriodicGrid<R>,
        delta_rho: &[R],
        q0: f64,
        sym: Option<&Symmetric>,
    ) -> Vec<R> {
        if !(q0.is_finite() && q0 > 0.0) {
            return vec![R::ZERO; grid.len()];
        }
        let q0_sq = q0 * q0;
        self.filtered_damping_potential(grid, delta_rho, sym, |g2| q0_sq / (g2 + q0_sq))
    }

    /// Evaluates the reciprocal-space Resta dielectric damping potential (Resta 1977;
    /// Herbst & Levitt 2021) for semiconductors, insulators, and gapped systems.
    pub(crate) fn resta_damping_potential(
        &self,
        grid: &PeriodicGrid<R>,
        delta_rho: &[R],
        q0: f64,
        eps0: f64,
        sym: Option<&Symmetric>,
    ) -> Vec<R> {
        if !(q0.is_finite() && q0 > 0.0 && eps0.is_finite() && eps0 > 1.0) {
            return vec![R::ZERO; grid.len()];
        }
        let rs = resta_screening_radius(q0, eps0);
        let q0_sq = q0 * q0;
        let inv_eps0 = 1.0 / eps0;
        self.filtered_damping_potential(grid, delta_rho, sym, |g2| {
            let q = g2.sqrt();
            let x = q * rs;
            let sinc = if x < 1e-8 {
                1.0 - x * x / 6.0
            } else {
                x.sin() / x
            };
            let eps_q = (g2 + q0_sq * sinc) / (g2 + q0_sq * inv_eps0);
            let k_q = if eps_q > 0.0 {
                (1.0 / eps_q).clamp(inv_eps0, 1.0)
            } else {
                inv_eps0
            };
            1.0 - k_q
        })
    }

    /// Single unified dispatch for all charge-channel SCF preconditioners (`Kerker`, `Resta`,
    /// `ThomasFermi`, `HerbstLevitt`) shared across collinear NAO, spinor NAO, and PAW-NAO.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn damping_potential(
        &self,
        grid: &PeriodicGrid<R>,
        spec: mandacaru_models::scf_policy::PreconditionerSpec,
        rho: &[R],
        old_rho: &[R],
        ldos: Option<&[R]>,
        sym: Option<&Symmetric>,
        tf_fallback_qmax: f64,
    ) -> Option<Vec<R>> {
        use mandacaru_models::scf_policy::PreconditionerSpec;
        if matches!(spec, PreconditionerSpec::None) {
            return None;
        }
        let delta_rho: Vec<R> = rho.iter().zip(old_rho).map(|(a, b)| *a - *b).collect();
        let dv = match spec {
            PreconditionerSpec::None => unreachable!(),
            PreconditionerSpec::Kerker { q0 } => {
                self.kerker_damping_potential(grid, &delta_rho, q0, sym)
            }
            PreconditionerSpec::Resta { q0, eps0 } => {
                self.resta_damping_potential(grid, &delta_rho, q0, eps0, sym)
            }
            PreconditionerSpec::ThomasFermi { q_max } => {
                self.thomas_fermi_damping_potential(grid, rho, &delta_rho, q_max, sym)
            }
            PreconditionerSpec::HerbstLevitt { eps_r } => match ldos {
                Some(ldos_grid) => self
                    .herbst_levitt_damping_potential(grid, rho, ldos_grid, &delta_rho, eps_r, sym),
                None => self.thomas_fermi_damping_potential(
                    grid,
                    rho,
                    &delta_rho,
                    tf_fallback_qmax,
                    sym,
                ),
            },
        };
        Some(dv)
    }

    /// Evaluates the inhomogeneous Thomas-Fermi (inhomogeneous Kerker) damping potential on the
    /// periodic grid by solving the Galerkin-SPD screened Helmholtz equation:
    ///
    /// `(-nabla^2 + k_TF^2(r)) delta_V_damp(r) = k_TF^2(r) delta_V_H^model(r)`
    ///
    /// where `k_TF^2(r) = min(4 (3 / pi)^(1/3) max(rho(r), 0)^(1/3), q_max^2)` vanishes in vacuum
    /// and is valence-capped on all-electron cores. Solved via Preconditioned Conjugate Gradient
    /// over the exact adjoint NUFFT pair `(at_points, to_vectors)` with diagonal preconditioner
    /// `(G^2 + q_bar^2)^(-1)`.
    pub(crate) fn thomas_fermi_damping_potential(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &[R],
        delta_rho: &[R],
        q_max: f64,
        sym: Option<&Symmetric>,
    ) -> Vec<R> {
        let n = grid.len();
        let ng = self.gvectors.len();
        if !(q_max.is_finite() && q_max > 0.0) || ng == 0 {
            return vec![R::ZERO; n];
        }
        let q_max_sq = q_max * q_max;
        let tf_pref = 4.0 * (3.0 / PI).cbrt();
        let inv_half_vol = 2.0 / self.cell.volume;
        let use_sym = sym.zip(self.unfold.as_ref());
        let pts: Vec<usize> = match use_sym {
            Some((s, _)) => s.irr.iter().map(|&p| p as usize).collect(),
            None => (0..n).collect(),
        };
        let np = pts.len();
        let mut wk_tf: Vec<R> = Vec::with_capacity(np);
        let mut qbar_sum = 0.0_f64;
        let mut q2_sum = 0.0_f64;
        for (i, &g) in pts.iter().enumerate() {
            let r_val = rho[g].report().max(0.0);
            let k2 = if r_val > 0.0 {
                (tf_pref * r_val.cbrt()).min(q_max_sq)
            } else {
                0.0
            };
            let mult = use_sym.map_or(1.0, |(s, _)| s.mult[i]);
            let w = grid.weight[g].report() * mult;
            let wk = w * k2;
            qbar_sum += wk;
            q2_sum += wk * k2;
            wk_tf.push(R::constant(wk * inv_half_vol));
        }
        let qbar_sq = (qbar_sum / self.cell.volume).clamp(1e-4, q_max_sq);
        let q_active_sq = if qbar_sum > 1e-12 {
            (q2_sum / qbar_sum).clamp(qbar_sq, q_max_sq)
        } else {
            qbar_sq
        };
        let q_diag_sq = (qbar_sq * q_active_sq).sqrt();
        let moments = self.model_moments(grid, delta_rho, sym);
        let dv_model = self.model_density(&moments);
        let plan = match use_sym {
            Some((s, _)) => self.plan_for_irr_slice(&s.irr),
            None => self.plan_for_all(),
        };
        let vh_grid = self.at_points_planned(&dv_model, &pts, plan);
        let mut rhs = self.to_vectors_planned(plan, |i| wk_tf[i] * vh_grid[i]);
        if let Some((s, unfold)) = use_sym {
            self.unfold_recip(s, unfold, &mut rhs);
        }
        let g2_list: Vec<f64> = self
            .gvectors
            .iter()
            .map(|(_, g)| g[0] * g[0] + g[1] * g[1] + g[2] * g[2])
            .collect();
        let dot_g = |a: &[(R, R)], b: &[(R, R)]| -> f64 {
            a.iter()
                .zip(b)
                .map(|(x, y)| x.0.report() * y.0.report() + x.1.report() * y.1.report())
                .sum()
        };
        let rhs_norm = dot_g(&rhs, &rhs).sqrt();
        if rhs_norm <= 1e-30 {
            return vec![R::ZERO; n];
        }
        let apply_a = |c: &[(R, R)]| -> Vec<(R, R)> {
            let u = self.at_points_planned(c, &pts, plan);
            let mut out = self.to_vectors_planned(plan, |i| wk_tf[i] * u[i]);
            if let Some((s, unfold)) = use_sym {
                self.unfold_recip(s, unfold, &mut out);
            }
            for ((o, &ci), &g2) in out.iter_mut().zip(c).zip(&g2_list) {
                let g2r = R::constant(g2);
                o.0 += g2r * ci.0;
                o.1 += g2r * ci.1;
            }
            out
        };
        // Initial guess: cell-averaged homogeneous Kerker solution.
        let mut x: Vec<(R, R)> = dv_model
            .iter()
            .zip(&g2_list)
            .map(|(&v, &g2)| {
                let f = R::constant(qbar_sq / (g2 + qbar_sq));
                (v.0 * f, v.1 * f)
            })
            .collect();
        let ax0 = apply_a(&x);
        let mut r: Vec<(R, R)> = rhs
            .iter()
            .zip(&ax0)
            .map(|(b, a)| (b.0 - a.0, b.1 - a.1))
            .collect();
        let mut z: Vec<(R, R)> = r
            .iter()
            .zip(&g2_list)
            .map(|(ri, &g2)| {
                let inv = R::constant(1.0 / (g2 + q_diag_sq));
                (ri.0 * inv, ri.1 * inv)
            })
            .collect();
        let mut p = z.clone();
        let mut rz = dot_g(&r, &z);
        // Preconditioner solve only needs ~1% relative accuracy (typically 3-6 PCG steps).
        let tol_sq = (1e-2 * rhs_norm).powi(2);
        for _ in 0..6 {
            if dot_g(&r, &r) <= tol_sq || rz <= 1e-30 {
                break;
            }
            let ap = apply_a(&p);
            let pap = dot_g(&p, &ap);
            if pap <= 1e-30 {
                break;
            }
            let alpha = R::constant(rz / pap);
            for ((xi, ri), (pi, api)) in x.iter_mut().zip(&mut r).zip(p.iter().zip(&ap)) {
                xi.0 += alpha * pi.0;
                xi.1 += alpha * pi.1;
                ri.0 -= alpha * api.0;
                ri.1 -= alpha * api.1;
            }
            for ((zi, ri), &g2) in z.iter_mut().zip(&r).zip(&g2_list) {
                let inv = R::constant(1.0 / (g2 + q_diag_sq));
                zi.0 = ri.0 * inv;
                zi.1 = ri.1 * inv;
            }
            let rz_new = dot_g(&r, &z);
            let beta = R::constant(rz_new / rz);
            for (pi, zi) in p.iter_mut().zip(&z) {
                pi.0 = zi.0 + beta * pi.0;
                pi.1 = zi.1 + beta * pi.1;
            }
            rz = rz_new;
        }
        let vals = self.at_points_planned(&x, &pts, plan);
        if let Some((s, _)) = use_sym {
            return s.of.iter().map(|&idx| vals[idx as usize]).collect();
        }
        vals
    }

    /// Evaluates the Herbst-Levitt (2021) inhomogeneous dielectric + LDOS damping potential
    /// (*J. Phys.: Condens. Matter* **33**, 085503):
    ///
    /// `[-nabla . (eps_loc(r) nabla) + 4 pi LDOS(r) P_perp] delta_V_damp =
    ///   [-nabla . ((eps_loc(r) - 1) nabla) + 4 pi LDOS(r) P_perp] delta_V_H^model`
    ///
    /// where `LDOS(r) = sum_{s,k,n} w_k g_s (-f'(x)/sigma) |psi(r)|^2` is the exact Fermi-level
    /// local density of states (automatically vanishing on core electrons, insulators, and vacuum),
    /// `P_perp u = u - <u, LDOS> / <1, LDOS>` enforces exact charge conservation (Theorem 1 of
    /// Herbst & Levitt 2021), and `eps_loc(r) = 1 + (eps_r - 1) * rho / (rho + 0.02)` provides
    /// local dielectric screening in gapped regions when `eps_r > 1.0` (Eq. 27 Hybrid model;
    /// `eps_r <= 1.0` gives the Eq. 20 pure LDOS model). Solved via Galerkin-SPD PCG over the
    /// exact adjoint NUFFT pair `(at_points, to_vectors)` on `sym.irr` when symmetric.
    pub(crate) fn herbst_levitt_damping_potential(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &[R],
        ldos: &[R],
        delta_rho: &[R],
        eps_r: f64,
        sym: Option<&Symmetric>,
    ) -> Vec<R> {
        let n = grid.len();
        let ng = self.gvectors.len();
        if ng == 0 {
            return vec![R::ZERO; n];
        }
        let use_diel = eps_r.is_finite() && eps_r > 1.0;
        let inv_half_vol = 2.0 / self.cell.volume;
        let four_pi = 4.0 * PI;
        let use_sym = sym.zip(self.unfold.as_ref());
        let pts: Vec<usize> = match use_sym {
            Some((s, _)) => s.irr.iter().map(|&p| p as usize).collect(),
            None => (0..n).collect(),
        };
        let np = pts.len();
        let mut wl: Vec<f64> = Vec::with_capacity(np);
        let mut total_l = 0.0_f64;
        let mut total_l2 = 0.0_f64;
        let mut w_alpha: Vec<f64> = if use_diel {
            Vec::with_capacity(np)
        } else {
            vec![]
        };
        let mut alpha_avg = 0.0_f64;
        for (i, &g) in pts.iter().enumerate() {
            let mult = use_sym.map_or(1.0, |(s, _)| s.mult[i]);
            let w = grid.weight[g].report() * mult;
            let l_val = four_pi * ldos[g].report().max(0.0);
            let wl_g = w * l_val;
            total_l += wl_g;
            total_l2 += wl_g * l_val;
            wl.push(wl_g);
            if use_diel {
                let r_val = rho[g].report().max(0.0);
                let a = (eps_r - 1.0) * (r_val / (r_val + 0.02));
                alpha_avg += w * a;
                w_alpha.push(w * a * inv_half_vol);
            }
        }
        let has_ldos = total_l > 1e-12;
        if !has_ldos && !use_diel {
            return vec![R::ZERO; n];
        }
        let qbar_sq = (total_l / self.cell.volume).max(0.0);
        let q_active_sq = if has_ldos {
            (total_l2 / total_l).max(qbar_sq)
        } else {
            0.0
        };
        let q_diag_sq = (qbar_sq * q_active_sq).sqrt();
        let eps_bar = 1.0 + (alpha_avg / self.cell.volume).max(0.0);
        let moments = self.model_moments(grid, delta_rho, sym);
        let dv_model = self.model_density(&moments);
        let g2_list: Vec<f64> = self
            .gvectors
            .iter()
            .map(|(_, g)| g[0] * g[0] + g[1] * g[1] + g[2] * g[2])
            .collect();
        let dot_g = |a: &[(R, R)], b: &[(R, R)]| -> f64 {
            a.iter()
                .zip(b)
                .map(|(x, y)| x.0.report() * y.0.report() + x.1.report() * y.1.report())
                .sum()
        };
        let plan = match use_sym {
            Some((s, _)) => self.plan_for_irr_slice(&s.irr),
            None => self.plan_for_all(),
        };
        // Applies `B c = [-nabla . (alpha nabla) + 4 pi LDOS P_perp] c` in the half-space basis.
        let apply_b = |c: &[(R, R)]| -> Vec<(R, R)> {
            let mut out = vec![(R::ZERO, R::ZERO); ng];
            if has_ldos {
                let u = self.at_points_planned(c, &pts, plan);
                let u_bar: f64 = u
                    .iter()
                    .zip(&wl)
                    .map(|(ug, &wlg)| ug.report() * wlg)
                    .sum::<f64>()
                    / total_l;
                let proj = self.to_vectors_planned(plan, |i| {
                    R::constant((u[i].report() - u_bar) * wl[i] * inv_half_vol)
                });
                for (o, p) in out.iter_mut().zip(&proj) {
                    o.0 += p.0;
                    o.1 += p.1;
                }
            }
            if use_diel {
                let grad_u = self.gradient_at_points_planned(c, &pts, plan);
                for axis in 0..3 {
                    let proj = self.to_vectors_planned(plan, |i| {
                        R::constant(w_alpha[i] * grad_u[i][axis].report())
                    });
                    for ((o, p), (_, gv)) in out.iter_mut().zip(&proj).zip(&self.gvectors) {
                        let gj = R::constant(gv[axis]);
                        o.0 += gj * p.1;
                        o.1 -= gj * p.0;
                    }
                }
            }
            if let Some((s, unfold)) = use_sym {
                self.unfold_recip(s, unfold, &mut out);
            }
            out
        };
        let rhs = apply_b(&dv_model);
        let rhs_norm = dot_g(&rhs, &rhs).sqrt();
        if rhs_norm <= 1e-30 {
            return vec![R::ZERO; n];
        }
        let apply_a = |c: &[(R, R)]| -> Vec<(R, R)> {
            let mut out = apply_b(c);
            for ((o, &ci), &g2) in out.iter_mut().zip(c).zip(&g2_list) {
                let g2r = R::constant(g2);
                o.0 += g2r * ci.0;
                o.1 += g2r * ci.1;
            }
            out
        };
        // Initial guess: cell-averaged homogeneous dielectric+LDOS screening.
        let mut x: Vec<(R, R)> = dv_model
            .iter()
            .zip(&g2_list)
            .map(|(&v, &g2)| {
                let denom = eps_bar * g2 + qbar_sq;
                let f = if denom > 1e-30 {
                    R::constant(((eps_bar - 1.0) * g2 + qbar_sq) / denom)
                } else {
                    R::ZERO
                };
                (v.0 * f, v.1 * f)
            })
            .collect();
        let ax0 = apply_a(&x);
        let mut r: Vec<(R, R)> = rhs
            .iter()
            .zip(&ax0)
            .map(|(b, a)| (b.0 - a.0, b.1 - a.1))
            .collect();
        let mut z: Vec<(R, R)> = r
            .iter()
            .zip(&g2_list)
            .map(|(ri, &g2)| {
                let inv = R::constant(1.0 / (eps_bar * g2 + q_diag_sq).max(1e-12));
                (ri.0 * inv, ri.1 * inv)
            })
            .collect();
        let mut p = z.clone();
        let mut rz = dot_g(&r, &z);
        // Preconditioner solve only needs ~1% relative accuracy (typically 3-6 PCG steps).
        let tol_sq = (1e-2 * rhs_norm).powi(2);
        for _ in 0..6 {
            if dot_g(&r, &r) <= tol_sq || rz <= 1e-30 {
                break;
            }
            let ap = apply_a(&p);
            let pap = dot_g(&p, &ap);
            if pap <= 1e-30 {
                break;
            }
            let alpha = R::constant(rz / pap);
            for ((xi, ri), (pi, api)) in x.iter_mut().zip(&mut r).zip(p.iter().zip(&ap)) {
                xi.0 += alpha * pi.0;
                xi.1 += alpha * pi.1;
                ri.0 -= alpha * api.0;
                ri.1 -= alpha * api.1;
            }
            for ((zi, ri), &g2) in z.iter_mut().zip(&r).zip(&g2_list) {
                let inv = R::constant(1.0 / (eps_bar * g2 + q_diag_sq).max(1e-12));
                zi.0 = ri.0 * inv;
                zi.1 = ri.1 * inv;
            }
            let rz_new = dot_g(&r, &z);
            let beta = R::constant(rz_new / rz);
            for (pi, zi) in p.iter_mut().zip(&z) {
                pi.0 = zi.0 + beta * pi.0;
                pi.1 = zi.1 + beta * pi.1;
            }
            rz = rz_new;
        }
        let vals = self.at_points_planned(&x, &pts, plan);
        if let Some((s, _)) = use_sym {
            return s.of.iter().map(|&idx| vals[idx as usize]).collect();
        }
        vals
    }

    /// The `G = 0` potential of a screened kernel, `pi Q / (omega^2 V)` with `Q` the charge of
    /// the model (zero for the Coulomb kernel, whose average is dropped).
    pub(super) fn zero_term(&self, moments: &[Vec<R>]) -> R {
        match self.omega {
            None => R::ZERO,
            Some(w) => self.zero_coefficient(w) * self.model_charge(moments),
        }
    }

    pub(super) fn zero_coefficient(&self, omega: f64) -> R {
        if self.gygi_baldereschi || self.cell.is_isolated() {
            R::constant(self.zero_kernel(omega) / self.cell.volume)
        } else {
            // The point limit keeps its one expression: float64 results are bit-identical.
            R::constant(PI / (omega * omega * self.cell.volume))
        }
    }

    /// The `G = 0` value of the screened kernel: the point limit `pi / omega^2`, or the average
    /// over the Voronoi sphere of radius `(6 pi^2 / V)^(1/3)` of the one k-point of the cell.
    fn zero_kernel(&self, omega: f64) -> f64 {
        if self.gygi_baldereschi {
            gygi_baldereschi_screened_kernel(self.voronoi_radius(), omega)
        } else if self.cell.is_isolated() {
            self.cell.screened_zero(omega)
        } else {
            PI / (omega * omega)
        }
    }

    fn voronoi_radius(&self) -> f64 {
        (6. * PI * PI / (self.k_mesh_size.max(1) as f64 * self.cell.volume)).cbrt()
    }

    /// `d c / d eps_ii` of the coefficient `c = kernel(q_c(V)) / V` under a strain that scales
    /// every axis (`dV = V eps_ii`): the point limit gives `-c`, and the Voronoi-sphere average
    /// satisfies the exact identity `d(v_bar(q_c)/V)/d eps_ii = -v^omega(q_c)/V`.
    pub(super) fn zero_strain(&self, omega: f64) -> R {
        if !self.gygi_baldereschi {
            return R::ZERO - self.zero_coefficient(omega);
        }
        let q = self.voronoi_radius();
        let q2 = q * q;
        let v_q = if q2 <= 1e-12 {
            PI / (omega * omega)
        } else {
            (4. * PI / q2) * (1. - (-q2 / (4. * omega * omega)).exp())
        };
        R::constant(-v_q / self.cell.volume)
    }

    pub(super) fn model_charge(&self, moments: &[Vec<R>]) -> R {
        moments.iter().map(|q| q[0]).sum::<R>() * R::constant((4. * PI).sqrt())
    }

    /// The Hartree potential of `rho` (zero cell average) at the points.
    pub fn hartree(&self, grid: &PeriodicGrid<R>, rho: &[R]) -> Result<Vec<R>> {
        self.hartree_core(grid, rho, self.near_all(grid), None, None)
    }

    /// Evaluate the exact periodic vacuum electrostatic potential $\phi_{\text{vac}} = V_H + V_{\text{nuc}}$
    /// (zero cell average) and its spatial gradient $\nabla\phi_{\text{vac}}$ on a uniform periodic
    /// Computes the static nuclear Ewald potential and gradient on all points of a uniform 3D box
    /// where `static_mask[i]` is true, so implicit solvation can cache it once per geometry.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn nuclear_box_potential_and_gradient(
        &self,
        grid: &PeriodicGrid<R>,
        charges: &[f64],
        shape: [usize; 3],
        points: &[[f64; 3]],
        static_mask: &[bool],
        fft: &mut mandacaru_math::fft::Fft3,
    ) -> Result<(Vec<f64>, [Vec<f64>; 3])> {
        use mandacaru_math::C64;
        let np = points.len();
        let atoms = grid.rules.len();
        let ng = self.gvectors.len();
        let sa = ALPHA.sqrt();
        let volume = self.cell.volume;
        let total_z: f64 = charges.iter().sum();
        let nuc_mean = PI * total_z / (ALPHA * volume);

        let mut hat_val = vec![C64::default(); np];
        let mut hat_grad = [
            vec![C64::default(); np],
            vec![C64::default(); np],
            vec![C64::default(); np],
        ];
        let stride0 = shape[1] * shape[2];
        let stride1 = shape[2];
        let n0 = shape[0] as isize;
        let n1 = shape[1] as isize;
        let n2 = shape[2] as isize;
        let half_scale = 0.5 * np as f64;
        for ig in 0..ng {
            let (mi, gv) = self.gvectors[ig];
            if mi[0].unsigned_abs() as usize >= shape[0] / 2
                || mi[1].unsigned_abs() as usize >= shape[1] / 2
                || mi[2].unsigned_abs() as usize >= shape[2] / 2
            {
                continue;
            }
            let g2 = gv[0] * gv[0] + gv[1] * gv[1] + gv[2] * gv[2];
            let nuc_f = 8.0 * PI / (volume * g2) * (-g2 / (4.0 * ALPHA)).exp();
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for a in 0..atoms {
                let za = charges[a];
                if za == 0.0 {
                    continue;
                }
                let (pc, ps) = self.phase[ig * atoms + a];
                let r_m = -za * nuc_f;
                re += r_m * pc.report();
                im += r_m * ps.report();
            }
            let c_pos = C64::new(re * half_scale, im * half_scale);
            let c_neg = C64::new(re * half_scale, -im * half_scale);
            let p0 = (mi[0] as isize).rem_euclid(n0) as usize;
            let p1 = (mi[1] as isize).rem_euclid(n1) as usize;
            let p2 = (mi[2] as isize).rem_euclid(n2) as usize;
            let idx_p = p0 * stride0 + p1 * stride1 + p2;
            let q0 = (-mi[0] as isize).rem_euclid(n0) as usize;
            let q1 = (-mi[1] as isize).rem_euclid(n1) as usize;
            let q2 = (-mi[2] as isize).rem_euclid(n2) as usize;
            let idx_q = q0 * stride0 + q1 * stride1 + q2;
            hat_val[idx_p] += c_pos;
            hat_val[idx_q] += c_neg;
            for k in 0..3 {
                let ig_pos = C64::new(0.0, gv[k]) * c_pos;
                let ig_neg = C64::new(0.0, -gv[k]) * c_neg;
                hat_grad[k][idx_p] += ig_pos;
                hat_grad[k][idx_q] += ig_neg;
            }
        }
        fft.transform(&mut hat_val, true)?;
        for k in 0..3 {
            fft.transform(&mut hat_grad[k], true)?;
        }

        let results: Vec<(f64, [f64; 3])> = (0..np)
            .into_par_iter()
            .map(|idx| {
                if !static_mask[idx] {
                    return (0.0, [0.0; 3]);
                }
                let p = points[idx];
                let mut val = nuc_mean + hat_val[idx].re;
                let mut grad = [
                    hat_grad[0][idx].re,
                    hat_grad[1][idx].re,
                    hat_grad[2][idx].re,
                ];
                for (a, rule) in grid.rules.iter().enumerate() {
                    let za = charges[a];
                    if za == 0.0 {
                        continue;
                    }
                    let delta: [f64; 3] = std::array::from_fn(|k| p[k] - rule.center[k]);
                    for t in self.cell.translations_around(delta, NUCLEAR_REACH) {
                        let r: [f64; 3] = std::array::from_fn(|k| delta[k] - t.vector[k]);
                        let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                        if d < NUCLEAR_REACH && d > 1e-12 {
                            let erfc_ad = libm::erfc(sa * d);
                            val -= za * erfc_ad / d;
                            let df = za
                                * (erfc_ad / (d * d)
                                    + 2.0 * (ALPHA / PI).sqrt() * (-ALPHA * d * d).exp() / d);
                            for k in 0..3 {
                                grad[k] += df * r[k] / d;
                            }
                        }
                    }
                }
                (val, grad)
            })
            .collect();

        let mut phi = vec![0.0; np];
        let mut grad = [vec![0.0; np], vec![0.0; np], vec![0.0; np]];
        for (i, (v, g)) in results.into_iter().enumerate() {
            phi[i] = v;
            grad[0][i] = g[0];
            grad[1][i] = g[1];
            grad[2][i] = g[2];
        }
        Ok((phi, grad))
    }

    /// 3D grid of shape `shape` (with Cartesian `points`) where `mask[i]` is true.
    ///
    /// Evaluates the reciprocal-space Ewald sum in $O(N \log N)$ via 3D inverse FFTs instead of
    /// an $O(N \cdot N_G)$ direct sum, giving a ~1000x speedup for continuum solvation.
    #[allow(clippy::too_many_arguments)]
    pub fn vacuum_potential_and_gradient(
        &self,
        ctx: &mandacaru_math::Context,
        grid: &PeriodicGrid<R>,
        rho: &[R],
        charges: &[f64],
        shape: [usize; 3],
        points: &[[f64; 3]],
        mask: &[bool],
    ) -> Result<(Vec<f64>, [Vec<f64>; 3])> {
        let mut fft = mandacaru_math::fft::Fft3::new(ctx, shape)?;
        let atom_pots = self.atom_potentials(grid, rho);
        self.vacuum_potential_and_gradient_with(
            grid, &atom_pots, charges, shape, points, mask, &mut fft, None,
        )
    }

    /// Like [`Self::vacuum_potential_and_gradient`], reusing precomputed `atom_potentials`, a
    /// cached `Fft3` plan, and an optional precomputed static nuclear potential/gradient table.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn vacuum_potential_and_gradient_with(
        &self,
        grid: &PeriodicGrid<R>,
        atom_pots: &(Vec<Vec<R>>, Vec<Vec<R>>, Vec<Vec<R>>, R),
        charges: &[f64],
        shape: [usize; 3],
        points: &[[f64; 3]],
        mask: &[bool],
        fft: &mut mandacaru_math::fft::Fft3,
        cached_nuc: Option<(&[f64], &[Vec<f64>; 3])>,
    ) -> Result<(Vec<f64>, [Vec<f64>; 3])> {
        use mandacaru_math::C64;
        if self.cell.is_isolated() {
            return Err(crate::invalid(
                "continuum solvation of a NAO crystal is built for three periodic directions",
            ));
        }
        let np = points.len();
        let lmax_eff = self.lmax.min(4);
        let nlm = count(lmax_eff);
        let lmodel = self.lmodel;
        let nmodel = count(lmodel);
        let atoms = grid.rules.len();
        let ng = self.gvectors.len();
        let (potential, nodes, moments, mean) = atom_pots;
        let constant = self.zero_term(moments);
        let sa = ALPHA.sqrt();
        let volume = self.cell.volume;
        let total_z: f64 = charges.iter().sum();
        let nuc_mean = if cached_nuc.is_some() {
            0.0
        } else {
            PI * total_z / (ALPHA * volume)
        };

        // 1. Assemble reciprocal-space Ewald Fourier grids (value + 3 gradient components)
        //    and evaluate on the entire uniform Cartesian grid via 4 fast 3D inverse FFTs!
        let mut hat_val = vec![C64::default(); np];
        let mut hat_grad = [
            vec![C64::default(); np],
            vec![C64::default(); np],
            vec![C64::default(); np],
        ];
        let stride0 = shape[1] * shape[2];
        let stride1 = shape[2];
        let n0 = shape[0] as isize;
        let n1 = shape[1] as isize;
        let n2 = shape[2] as isize;
        let scale_fft = np as f64;
        let include_nuc = cached_nuc.is_none();
        for ig in 0..ng {
            let (mi, gv) = self.gvectors[ig];
            if mi[0].unsigned_abs() as usize >= shape[0] / 2
                || mi[1].unsigned_abs() as usize >= shape[1] / 2
                || mi[2].unsigned_abs() as usize >= shape[2] / 2
            {
                continue;
            }
            let g2 = gv[0] * gv[0] + gv[1] * gv[1] + gv[2] * gv[2];
            let nuc_f = if include_nuc {
                8.0 * PI / (volume * g2) * (-g2 / (4.0 * ALPHA)).exp()
            } else {
                0.0
            };
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for a in 0..atoms {
                let (pc, ps) = self.phase[ig * atoms + a];
                let (pc, ps) = (pc.report(), ps.report());
                let (mut r_m, mut i_m) = (0.0f64, 0.0f64);
                for lm in 0..nmodel {
                    let l = (lm as f64).sqrt().floor() as usize;
                    let coeff = (self.model[ig * nmodel + lm] * moments[a][lm]).report();
                    match l % 4 {
                        0 => r_m += coeff,
                        1 => i_m -= coeff,
                        2 => r_m -= coeff,
                        _ => i_m += coeff,
                    }
                }
                if include_nuc {
                    r_m -= charges[a] * nuc_f;
                }
                re += r_m * pc - i_m * ps;
                im += r_m * ps + i_m * pc;
            }
            let half_scale = 0.5 * scale_fft;
            let c_pos = C64::new(re * half_scale, im * half_scale);
            let c_neg = C64::new(re * half_scale, -im * half_scale);
            let p0 = (mi[0] as isize).rem_euclid(n0) as usize;
            let p1 = (mi[1] as isize).rem_euclid(n1) as usize;
            let p2 = (mi[2] as isize).rem_euclid(n2) as usize;
            let idx_p = p0 * stride0 + p1 * stride1 + p2;
            let q0 = (-mi[0] as isize).rem_euclid(n0) as usize;
            let q1 = (-mi[1] as isize).rem_euclid(n1) as usize;
            let q2 = (-mi[2] as isize).rem_euclid(n2) as usize;
            let idx_q = q0 * stride0 + q1 * stride1 + q2;
            hat_val[idx_p] += c_pos;
            hat_val[idx_q] += c_neg;
            for k in 0..3 {
                let ig_pos = C64::new(0.0, gv[k]) * c_pos;
                let ig_neg = C64::new(0.0, -gv[k]) * c_neg;
                hat_grad[k][idx_p] += ig_pos;
                hat_grad[k][idx_q] += ig_neg;
            }
        }
        fft.transform(&mut hat_val, true)?;
        for k in 0..3 {
            fft.transform(&mut hat_grad[k], true)?;
        }

        // 2. Add short-range Hartree multipole remainder (+ nuclear if not pre-cached) on masked points
        let offset = (constant - *mean).report() + nuc_mean;
        let results: Vec<(f64, [f64; 3])> = (0..np)
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![R::ZERO; nlm],
                        [vec![R::ZERO; nlm], vec![R::ZERO; nlm], vec![R::ZERO; nlm]],
                    )
                },
                |(y, dy), idx| {
                    if !mask[idx] {
                        return (0.0, [0.0; 3]);
                    }
                    let p = points[idx];
                    let mut val = offset + hat_val[idx].re;
                    let mut grad = [
                        hat_grad[0][idx].re,
                        hat_grad[1][idx].re,
                        hat_grad[2][idx].re,
                    ];
                    if let Some((np_val, np_grad)) = cached_nuc {
                        val += np_val[idx];
                        grad[0] += np_grad[0][idx];
                        grad[1] += np_grad[1][idx];
                        grad[2] += np_grad[2][idx];
                    }

                    for (a, rule) in grid.rules.iter().enumerate() {
                        let delta: [f64; 3] = std::array::from_fn(|k| p[k] - rule.center[k]);
                        let nr = rule.radial.len();
                        let reach = rule.reach.min(NUCLEAR_REACH);
                        for t in self.cell.translations_around(delta, reach) {
                            let r: [f64; 3] = std::array::from_fn(|k| delta[k] - t.vector[k]);
                            let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                            let d_safe = d.max(1e-30);
                            let u = r.map(|c| R::constant(c / d_safe));
                            crate::atom_centered::angular::harmonics_with_gradient(
                                lmax_eff, u, y, dy,
                            );
                            let site = place_in(&nodes[a], R::constant(d));
                            let dd = R::constant(d_safe);
                            let hermite_s = if let Place::Between(_, _) = site {
                                let interval = rule
                                    .radial
                                    .r
                                    .partition_point(|&v| v <= R::constant(d))
                                    .saturating_sub(1)
                                    .min(nr - 2);
                                Some(
                                    crate::atom_centered::hartree::hermite(
                                        &nodes[a], interval, dd, true,
                                    )
                                    .2,
                                )
                            } else {
                                None
                            };
                            for lm in 0..nlm {
                                let l = (lm as f64).sqrt().floor() as usize;
                                let row = &potential[a][lm * nr..(lm + 1) * nr];
                                let (v_lm, s_lm) = match site {
                                    Place::Inside(ratio) => {
                                        let f = row[0] * ratio.powi(l as i32);
                                        (
                                            f,
                                            if l == 0 {
                                                R::ZERO
                                            } else {
                                                f * R::constant(l as f64) / dd
                                            },
                                        )
                                    }
                                    Place::Outside(ratio) => {
                                        let f = row[nr - 1] * ratio.powi(l as i32 + 1);
                                        (f, -f * R::constant((l + 1) as f64) / dd)
                                    }
                                    Place::Between(first, c) => {
                                        let s = hermite_s.unwrap();
                                        let (mut f, mut df) = (R::ZERO, R::ZERO);
                                        for j in 0..6 {
                                            f += c[j] * row[first + j];
                                            df += s[j] * row[first + j];
                                        }
                                        (f, df)
                                    }
                                };
                                val += (v_lm * y[lm]).report();
                                for k in 0..3 {
                                    grad[k] +=
                                        (s_lm * y[lm] * u[k] + v_lm / dd * dy[k][lm]).report();
                                }
                            }
                        }
                        if include_nuc {
                            let za = charges[a];
                            if za != 0.0 {
                                for t in self.cell.translations_around(delta, NUCLEAR_REACH) {
                                    let r: [f64; 3] =
                                        std::array::from_fn(|k| delta[k] - t.vector[k]);
                                    let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                                    if d < NUCLEAR_REACH && d > 1e-12 {
                                        let erfc_ad = libm::erfc(sa * d);
                                        val -= za * erfc_ad / d;
                                        let df = za
                                            * (erfc_ad / (d * d)
                                                + 2.0
                                                    * (ALPHA / PI).sqrt()
                                                    * (-ALPHA * d * d).exp()
                                                    / d);
                                        for k in 0..3 {
                                            grad[k] += df * r[k] / d;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (val, grad)
                },
            )
            .collect();

        let mut phi = vec![0.0; np];
        let mut grad = [vec![0.0; np], vec![0.0; np], vec![0.0; np]];
        for (i, (v, g)) in results.into_iter().enumerate() {
            phi[i] = v;
            grad[0][i] = g[0];
            grad[1][i] = g[1];
            grad[2][i] = g[2];
        }
        Ok((phi, grad))
    }

    /// The exact adjoint of [`Self::vacuum_potential_and_gradient`]: for an energy with the
    /// derivatives `c` (with respect to the potential) and `d` (its gradient) at the box points,
    /// the derivative with respect to the density as a potential on the atom-centered grid, and
    /// the forces on the atoms from moving their multipoles and nuclei relative to the box.
    #[allow(clippy::too_many_arguments)]
    pub fn vacuum_adjoint(
        &self,
        ctx: &mandacaru_math::Context,
        grid: &PeriodicGrid<R>,
        rho: &[R],
        charges: &[f64],
        shape: [usize; 3],
        points: &[[f64; 3]],
        mask: &[bool],
        c: &[f64],
        d: &[Vec<f64>; 3],
    ) -> Result<(Vec<R>, Vec<[f64; 3]>, [[f64; 3]; 3])> {
        let mut fft = mandacaru_math::fft::Fft3::new(ctx, shape)?;
        let atom_pots = self.atom_potentials(grid, rho);
        self.vacuum_adjoint_with(
            grid, &atom_pots, charges, shape, points, mask, c, d, &mut fft, true,
        )
    }

    /// Like [`Self::vacuum_adjoint`], reusing precomputed `atom_potentials` and `fft`, and
    /// skipping the expensive force and 18-point finite-difference virial loops when
    /// `compute_forces` is `false` (during SCF iterations).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn vacuum_adjoint_with(
        &self,
        grid: &PeriodicGrid<R>,
        atom_pots: &(Vec<Vec<R>>, Vec<Vec<R>>, Vec<Vec<R>>, R),
        charges: &[f64],
        shape: [usize; 3],
        points: &[[f64; 3]],
        mask: &[bool],
        c: &[f64],
        d: &[Vec<f64>; 3],
        fft: &mut mandacaru_math::fft::Fft3,
        compute_forces: bool,
    ) -> Result<(Vec<R>, Vec<[f64; 3]>, [[f64; 3]; 3])> {
        use mandacaru_math::C64;
        let np = points.len();
        let lmax = self.lmax;
        let nlm = count(lmax);
        let lmax_eff = lmax.min(4);
        let nlm_eff = count(lmax_eff);
        let nmodel = count(self.lmodel);
        let atoms = grid.rules.len();
        let ng = self.gvectors.len();
        let (potential, nodes, moments, mean) = atom_pots;
        let sa = ALPHA.sqrt();
        let volume = self.cell.volume;
        let mut virial = [[0.0f64; 3]; 3];
        let lmodel = self.lmodel;
        let kept = |g: usize, v: f64| if mask[g] { v } else { 0.0 };

        let mut transform = |values: Vec<f64>| -> Result<Vec<C64>> {
            let mut work: Vec<C64> = values.into_iter().map(|v| C64::new(v, 0.0)).collect();
            fft.transform(&mut work, false)?;
            Ok(work)
        };
        let hat_c = transform((0..np).map(|g| kept(g, c[g])).collect())?;
        let hat_d = [
            transform((0..np).map(|g| kept(g, d[0][g])).collect())?,
            transform((0..np).map(|g| kept(g, d[1][g])).collect())?,
            transform((0..np).map(|g| kept(g, d[2][g])).collect())?,
        ];
        let mut recip = vec![(R::ZERO, R::ZERO); ng];
        let mut forces = vec![[0.0f64; 3]; atoms];
        for ig in 0..ng {
            let (mi, gv) = self.gvectors[ig];
            if (0..3).any(|k| mi[k].unsigned_abs() as usize >= shape[k] / 2) {
                continue;
            }
            let p: [usize; 3] =
                std::array::from_fn(|k| (mi[k] as isize).rem_euclid(shape[k] as isize) as usize);
            let at = (p[0] * shape[1] + p[1]) * shape[2] + p[2];
            let value = hat_c[at];
            let (mut dre, mut dim) = (0.0, 0.0);
            for k in 0..3 {
                dre += gv[k] * hat_d[k][at].re;
                dim += gv[k] * hat_d[k][at].im;
            }
            let (recip0, recip1) = (value.re + dim, value.im - dre);
            recip[ig] = (R::constant(recip0), R::constant(recip1));
            if !compute_forces {
                continue;
            }
            let g2 = gv[0] * gv[0] + gv[1] * gv[1] + gv[2] * gv[2];
            let nuc_f = 8.0 * PI / (volume * g2) * (-g2 / (4.0 * ALPHA)).exp();
            for a in 0..atoms {
                let (pc, ps) = self.phase[ig * atoms + a];
                let (pc, ps) = (pc.report(), ps.report());
                let (mut r_m, mut i_m) = (-charges[a] * nuc_f, 0.0);
                for lm in 0..nmodel {
                    let l = (lm as f64).sqrt().floor() as usize;
                    let coeff = (self.model[ig * nmodel + lm] * moments[a][lm]).report();
                    match l % 4 {
                        0 => r_m += coeff,
                        1 => i_m -= coeff,
                        2 => r_m -= coeff,
                        _ => i_m += coeff,
                    }
                }
                let (re, im) = (r_m * pc - i_m * ps, r_m * ps + i_m * pc);
                for k in 0..3 {
                    forces[a][k] -= gv[k] * (recip0 * im - recip1 * re);
                }
            }
            let term = |g: [f64; 3], vol: f64| -> f64 {
                let norm2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                let norm = norm2.sqrt();
                let mut y = vec![0.; count(lmodel)];
                crate::atom_centered::angular::harmonics(lmodel, g.map(|v| v / norm), &mut y);
                let nuc = 8.0 * PI / (vol * norm2) * (-norm2 / (4.0 * ALPHA)).exp();
                let kernel = self.cell.kernel_factor(g, norm2, self.omega);
                let shape: Vec<f64> = (0..count(lmodel))
                    .map(|lm| {
                        let l = (lm as f64).sqrt().floor() as usize;
                        4. * PI * PI.sqrt() / (2f64.powi(l as i32 + 1) * gamma_half(l))
                            * y[lm]
                            * norm.powi(l as i32)
                            * (-norm2 / (4. * ALPHA)).exp()
                            * 8.
                            * PI
                            * kernel
                            / (vol * norm2)
                    })
                    .collect();
                let (mut dre, mut dim) = (0.0, 0.0);
                for k in 0..3 {
                    dre += g[k] * hat_d[k][at].re;
                    dim += g[k] * hat_d[k][at].im;
                }
                let (recip0, recip1) = (value.re + dim, value.im - dre);
                let mut total = 0.0;
                for a in 0..atoms {
                    let (pc, ps) = self.phase[ig * atoms + a];
                    let (pc, ps) = (pc.report(), ps.report());
                    let (mut r_m, mut i_m) = (-charges[a] * nuc, 0.0);
                    for lm in 0..nmodel {
                        let l = (lm as f64).sqrt().floor() as usize;
                        let coeff = shape[lm] * moments[a][lm].report();
                        match l % 4 {
                            0 => r_m += coeff,
                            1 => i_m -= coeff,
                            2 => r_m -= coeff,
                            _ => i_m += coeff,
                        }
                    }
                    total += recip0 * (r_m * pc - i_m * ps) + recip1 * (r_m * ps + i_m * pc);
                }
                total
            };
            let h = 1e-5;
            for i in 0..3 {
                for j in 0..3 {
                    let at_strain = |e: f64| {
                        let mut g = gv;
                        let scale = if i == j { 1.0 + e } else { 1.0 };
                        g[j] -= e / scale * gv[i];
                        term(g, volume * scale)
                    };
                    virial[i][j] += (at_strain(h) - at_strain(-h)) / (2. * h);
                }
            }
        }
        let ysum: f64 = (0..np).map(|g| kept(g, c[g])).sum();
        if compute_forces {
            let nuc_mean = PI * charges.iter().sum::<f64>() / (ALPHA * volume);
            for k in 0..3 {
                virial[k][k] += ysum * (mean.report() - nuc_mean);
            }
        }

        // The short-range multipole and nuclear parts, point by point.
        type Part<R> = (Vec<Vec<R>>, Vec<[f64; 3]>, [[f64; 3]; 3]);
        let chunk = 1024;
        let parts: Vec<Part<R>> = (0..np.div_ceil(chunk))
            .into_par_iter()
            .map(|block| {
                let mut t: Vec<Vec<R>> = grid
                    .rules
                    .iter()
                    .map(|r| vec![R::ZERO; nlm * r.radial.len()])
                    .collect();
                let mut force = vec![[0.0f64; 3]; atoms];
                let mut strain = [[0.0f64; 3]; 3];
                let mut y = vec![R::ZERO; nlm_eff];
                let mut dy = [
                    vec![R::ZERO; nlm_eff],
                    vec![R::ZERO; nlm_eff],
                    vec![R::ZERO; nlm_eff],
                ];
                for idx in block * chunk..((block + 1) * chunk).min(np) {
                    if !mask[idx] {
                        continue;
                    }
                    let p = points[idx];
                    let cv = c[idx];
                    let dv = [d[0][idx], d[1][idx], d[2][idx]];
                    let length = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
                    let step = 1e-5;
                    let along = if length > 0. {
                        dv.map(|v| v / length * step)
                    } else {
                        [0.0; 3]
                    };
                    for (a, rule) in grid.rules.iter().enumerate() {
                        let delta: [f64; 3] = std::array::from_fn(|k| p[k] - rule.center[k]);
                        let nr = rule.radial.len();
                        let za = charges[a];
                        let multipoles = self
                            .cell
                            .translations_around(delta, rule.reach.min(NUCLEAR_REACH));
                        for image in multipoles {
                            let r: [f64; 3] = std::array::from_fn(|k| delta[k] - image.vector[k]);
                            let mut evaluate =
                                |r: [f64; 3], t: Option<&mut Vec<R>>, need_grad: bool| {
                                    let dist = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                                    let d_safe = dist.max(1e-30);
                                    let u = r.map(|c| R::constant(c / d_safe));
                                    crate::atom_centered::angular::harmonics_with_gradient(
                                        lmax_eff, u, &mut y, &mut dy,
                                    );
                                    let site = place_in(&nodes[a], R::constant(dist));
                                    let dd = R::constant(d_safe);
                                    let hermite_s = if let Place::Between(_, _) = site {
                                        let interval = rule
                                            .radial
                                            .r
                                            .partition_point(|&v| v <= R::constant(dist))
                                            .saturating_sub(1)
                                            .min(nr - 2);
                                        Some(
                                            crate::atom_centered::hartree::hermite(
                                                &nodes[a], interval, dd, true,
                                            )
                                            .2,
                                        )
                                    } else {
                                        None
                                    };
                                    let mut grad = [0.0; 3];
                                    if need_grad {
                                        for lm in 0..nlm_eff {
                                            let l = (lm as f64).sqrt().floor() as usize;
                                            let row = &potential[a][lm * nr..(lm + 1) * nr];
                                            let (v_lm, s_lm) = match site {
                                                Place::Inside(ratio) => {
                                                    let f = row[0] * ratio.powi(l as i32);
                                                    (
                                                        f,
                                                        if l == 0 {
                                                            R::ZERO
                                                        } else {
                                                            f * R::constant(l as f64) / dd
                                                        },
                                                    )
                                                }
                                                Place::Outside(ratio) => {
                                                    let f = row[nr - 1] * ratio.powi(l as i32 + 1);
                                                    (f, -f * R::constant((l + 1) as f64) / dd)
                                                }
                                                Place::Between(first, w) => {
                                                    let s = hermite_s.unwrap();
                                                    let (mut f, mut df) = (R::ZERO, R::ZERO);
                                                    for j in 0..6 {
                                                        f += w[j] * row[first + j];
                                                        df += s[j] * row[first + j];
                                                    }
                                                    (f, df)
                                                }
                                            };
                                            for k in 0..3 {
                                                grad[k] += (s_lm * y[lm] * u[k]
                                                    + v_lm / dd * dy[k][lm])
                                                    .report();
                                            }
                                        }
                                    }
                                    let Some(t) = t else {
                                        return grad;
                                    };
                                    for lm in 0..nlm_eff {
                                        let l = (lm as f64).sqrt().floor() as usize;
                                        let mut value = R::constant(cv) * y[lm];
                                        let mut slope = R::ZERO;
                                        for k in 0..3 {
                                            value += R::constant(dv[k]) * dy[k][lm] / dd;
                                            slope += R::constant(dv[k]) * u[k] * y[lm];
                                        }
                                        let at = lm * nr;
                                        match site {
                                            Place::Inside(ratio) => {
                                                let extra = if l == 0 {
                                                    R::ZERO
                                                } else {
                                                    slope * R::constant(l as f64) / dd
                                                };
                                                t[at] += (value + extra) * ratio.powi(l as i32);
                                            }
                                            Place::Outside(ratio) => {
                                                let extra =
                                                    slope * R::constant((l + 1) as f64) / dd;
                                                t[at + nr - 1] +=
                                                    (value - extra) * ratio.powi(l as i32 + 1);
                                            }
                                            Place::Between(first, w) => {
                                                let s = hermite_s.unwrap();
                                                for j in 0..6 {
                                                    t[at + first + j] +=
                                                        w[j] * value + s[j] * slope;
                                                }
                                            }
                                        }
                                    }
                                    grad
                                };
                            let grad = evaluate(r, Some(&mut t[a]), compute_forces);
                            if compute_forces {
                                let mut slope = grad.map(|g| cv * g);
                                if length > 0. {
                                    let plus = evaluate(
                                        std::array::from_fn(|k| r[k] + along[k]),
                                        None,
                                        true,
                                    );
                                    let minus = evaluate(
                                        std::array::from_fn(|k| r[k] - along[k]),
                                        None,
                                        true,
                                    );
                                    for k in 0..3 {
                                        slope[k] += length * (plus[k] - minus[k]) / (2. * step);
                                    }
                                }
                                for k in 0..3 {
                                    force[a][k] += slope[k];
                                    for j in 0..3 {
                                        strain[k][j] += slope[k] * r[j];
                                    }
                                }
                            }
                        }
                        if !compute_forces || za == 0.0 {
                            continue;
                        }
                        for image in self.cell.translations_around(delta, NUCLEAR_REACH) {
                            let r: [f64; 3] = std::array::from_fn(|k| delta[k] - image.vector[k]);
                            let dist = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                            if !(dist < NUCLEAR_REACH && dist > 1e-12) {
                                continue;
                            }
                            let erfc = libm::erfc(sa * dist);
                            let gauss = 2.0 * (ALPHA / PI).sqrt() * (-ALPHA * dist * dist).exp();
                            let radial = za * (erfc / (dist * dist) + gauss / dist);
                            let radial_slope = za
                                * (-2.0 * erfc / (dist * dist * dist)
                                    - 2.0 * gauss / (dist * dist)
                                    - 2.0 * ALPHA * gauss);
                            let u = r.map(|v| v / dist);
                            let du = dv[0] * u[0] + dv[1] * u[1] + dv[2] * u[2];
                            for k in 0..3 {
                                let slope = cv * radial * u[k]
                                    + radial_slope * du * u[k]
                                    + radial * (dv[k] - du * u[k]) / dist;
                                force[a][k] += slope;
                                for j in 0..3 {
                                    strain[k][j] += slope * r[j];
                                }
                            }
                        }
                    }
                }
                (t, force, strain)
            })
            .collect();
        let mut t: Vec<Vec<R>> = grid
            .rules
            .iter()
            .map(|r| vec![R::ZERO; nlm * r.radial.len()])
            .collect();
        for (pt, pf, pv) in &parts {
            for i in 0..3 {
                for j in 0..3 {
                    virial[i][j] += pv[i][j];
                }
            }
            for (a, b) in t.iter_mut().zip(pt) {
                for (x, z) in a.iter_mut().zip(b) {
                    *x += *z;
                }
            }
            for (a, b) in forces.iter_mut().zip(pf) {
                for k in 0..3 {
                    a[k] += b[k];
                }
            }
        }
        Ok((
            self.adjoint_tail(grid, t, &recip, R::constant(ysum)),
            forces,
            virial,
        ))
    }

    /// The potential of any density `rho` at the irreducible points of `sym` only (the values
    /// of [`Self::hartree`] there); the exact exchange of an invariant occupied space sweeps the
    /// pair classes of the group with it.
    pub fn hartree_irreducible(
        &self,
        grid: &PeriodicGrid<R>,
        sym: &Symmetric,
        rho: &[R],
    ) -> Result<Vec<R>> {
        self.hartree_core(grid, rho, &self.near_irr, Some(&sym.irr), None)
    }

    /// [`Self::hartree`] of a density invariant under `sym`: the potential is evaluated at the
    /// irreducible points and copied along the orbits.
    pub fn hartree_sym(
        &self,
        grid: &PeriodicGrid<R>,
        sym: &Symmetric,
        rho: &[R],
    ) -> Result<Vec<R>> {
        let irr = self.hartree_core(grid, rho, &self.near_irr, Some(&sym.irr), Some(sym))?;
        Ok(sym.of.iter().map(|&i| irr[i as usize]).collect())
    }

    /// The potential at the points `points` (all of them when `None`), whose nearby atoms are
    /// `near`. `rho_sym` is `Some` only when `rho` itself is space-group invariant.
    fn hartree_core(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &[R],
        near: &[Vec<(u32, [f64; 3])>],
        points: Option<&[u32]>,
        rho_sym: Option<&Symmetric>,
    ) -> Result<Vec<R>> {
        let lmax = self.lmax;
        let nlm = count(lmax);
        let (potential, nodes, moments, mean) = self.atom_potentials_sym(grid, rho, rho_sym);
        // Compute exact radial tail screening per atom: any image whose 6-point Hermite stencil
        // only reads radial nodes where `|v_lm(r_k)| <= 1e-15` for every `lm` contributes zero.
        let mut max_node = Vec::with_capacity(potential.len());
        let mut r_tail = Vec::with_capacity(potential.len());
        for (a, pot) in potential.iter().enumerate() {
            let nr = grid.rules[a].radial.len();
            let mut last = 0usize;
            let mut any = false;
            for lm in 0..nlm {
                let row = &pot[lm * nr..(lm + 1) * nr];
                for k in (0..nr).rev() {
                    if row[k].mag().report() > 1e-15 {
                        last = last.max(k);
                        any = true;
                        break;
                    }
                }
            }
            if !any {
                max_node.push(0);
                r_tail.push(0.0);
            } else if last + 1 >= nr {
                max_node.push(nr);
                r_tail.push(f64::INFINITY);
            } else {
                // `first` of 6-point Hermite stencil satisfies `first <= last`; pad `r_tail` by
                // 4 radial nodes so `first <= last` is guaranteed whenever `d <= r_tail`.
                let pad = (last + 4).min(nr - 1);
                max_node.push(last);
                r_tail.push(grid.rules[a].radial.r[pad].report());
            }
        }
        // The reciprocal sum of the model.
        let rho_g = self.model_density(&moments);
        let constant = self.zero_term(&moments);
        let cached = match points {
            Some(pts) => self.images_irr(grid, pts),
            None => self.images(grid),
        };
        if let Some(images) = cached {
            let mut v = self.potential_cached(
                grid,
                images,
                &potential,
                &nodes,
                &max_node,
                &r_tail,
                &rho_g,
                (mean, constant),
                points,
            );
            if let Some(long) = self.long_of(grid, rho) {
                match points {
                    Some(pts) => v
                        .iter_mut()
                        .zip(pts)
                        .for_each(|(v, &p)| *v -= long[p as usize]),
                    None => v.iter_mut().zip(long).for_each(|(v, l)| *v -= l),
                }
            }
            return Ok(v);
        }
        let chunk = 128;
        let n = near.len();
        let long = self.long_of(grid, rho);
        // Precompute Hermite interval slopes once per atom (eliminates ~300M divisions/iter) and
        // transpose `potential[a]` to harmonic-innermost `[k * nlm + lm]` for contiguous SIMD loads.
        let cached_nodes: Vec<crate::atom_centered::hartree::Nodes<R>> = nodes
            .iter()
            .map(|r| crate::atom_centered::hartree::Nodes::from_radii(r.clone()))
            .collect();
        let radii_f64: Vec<Vec<f64>> = nodes
            .iter()
            .map(|r| r.iter().map(|v| v.report()).collect())
            .collect();
        let pot_by_node: Vec<Vec<R>> = potential
            .iter()
            .enumerate()
            .map(|(a, pot)| {
                let nr = grid.rules[a].radial.len();
                let mut by_node = vec![R::ZERO; nr * nlm];
                for lm in 0..nlm {
                    let row = &pot[lm * nr..(lm + 1) * nr];
                    for k in 0..nr {
                        by_node[k * nlm + lm] = row[k];
                    }
                }
                by_node
            })
            .collect();
        let blocks: Vec<Vec<R>> = (0..n.div_ceil(chunk))
            .into_par_iter()
            .map(|block| {
                let start = block * chunk;
                let end = (start + chunk).min(n);
                let mut out = vec![R::ZERO; end - start];
                let mut y = vec![R::ZERO; nlm];
                for i in start..end {
                    let mut total = R::ZERO;
                    for &(a, delta) in &near[i] {
                        let a = a as usize;
                        let d = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                            .sqrt();
                        if d > r_tail[a] {
                            continue;
                        }
                        let nr = grid.rules[a].radial.len();
                        let u = if d > 0. {
                            delta.map(|v| R::constant(v / d))
                        } else {
                            [R::ZERO, R::ZERO, R::ONE]
                        };
                        harmonics(lmax, u, &mut y);
                        let pnode = &pot_by_node[a];
                        match cached_nodes[a].place(&radii_f64[a], d) {
                            Place::Between(first, c) => {
                                let r0 = &pnode[first * nlm..(first + 1) * nlm];
                                let r1 = &pnode[(first + 1) * nlm..(first + 2) * nlm];
                                let r2 = &pnode[(first + 2) * nlm..(first + 3) * nlm];
                                let r3 = &pnode[(first + 3) * nlm..(first + 4) * nlm];
                                let r4 = &pnode[(first + 4) * nlm..(first + 5) * nlm];
                                let r5 = &pnode[(first + 5) * nlm..(first + 6) * nlm];
                                let (c0, c1, c2, c3, c4, c5) = (c[0], c[1], c[2], c[3], c[4], c[5]);
                                for lm in 0..nlm {
                                    let val = c0 * r0[lm]
                                        + c1 * r1[lm]
                                        + c2 * r2[lm]
                                        + c3 * r3[lm]
                                        + c4 * r4[lm]
                                        + c5 * r5[lm];
                                    total += y[lm] * val;
                                }
                            }
                            Place::Inside(ratio) => {
                                let r0 = &pnode[0..nlm];
                                let mut pow = R::ONE;
                                for l in 0..=lmax {
                                    let lo = l * l;
                                    let hi = (l + 1) * (l + 1);
                                    for lm in lo..hi {
                                        total += y[lm] * r0[lm] * pow;
                                    }
                                    pow *= ratio;
                                }
                            }
                            Place::Outside(ratio) => {
                                let rlast = &pnode[(nr - 1) * nlm..nr * nlm];
                                let mut pow = ratio;
                                for l in 0..=lmax {
                                    let lo = l * l;
                                    let hi = (l + 1) * (l + 1);
                                    for lm in lo..hi {
                                        total += y[lm] * rlast[lm] * pow;
                                    }
                                    pow *= ratio;
                                }
                            }
                        }
                    }
                    out[i - start] = total;
                }
                out
            })
            .collect();
        // The reciprocal sum of the model at all the points together.
        let selected: Vec<usize> = (0..n)
            .map(|i| points.map_or(i, |p| p[i] as usize))
            .collect();
        let plan = match points {
            Some(pts) => self.plan_for_irr_slice(pts),
            None => self.plan_for_all(),
        };
        let recip = self.at_points_planned(&rho_g, &selected, plan);
        Ok(blocks
            .into_iter()
            .flatten()
            .zip(recip)
            .zip(selected)
            .map(|((near, r), g)| {
                let v = near + r - mean + constant;
                long.as_ref().map_or(v, |long| v - long[g])
            })
            .collect())
    }

    /// The gradient at every point of the potential of each atom's share of `rho` (images of the
    /// atom and its part of the reciprocal model summed): `out[atom][g]`. Moving the atom (all its
    /// images) by `d` changes the potential by `-field . d`.
    pub fn hartree_fields(&self, grid: &PeriodicGrid<R>, rho: &[R]) -> Vec<Vec<[R; 3]>> {
        self.hartree_fields_at(grid, rho, None)
    }

    /// [`Self::hartree_fields`] at the irreducible points of `sym` only (in the order of
    /// `Symmetric::irr`) when it is given.
    pub fn hartree_fields_at(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &[R],
        sym: Option<&Symmetric>,
    ) -> Vec<Vec<[R; 3]>> {
        self.hartree_fields_many_at(grid, &[rho], sym)
            .pop()
            .expect("one density, one set of fields")
    }

    /// [`Self::hartree_fields_at`] of every density of `rhos`, `out[density][atom][point]`, with
    /// the bits of one density at a time: the images, harmonics, interpolation places and plane
    /// waves of a point are formed once for all, and identical densities are mapped once.
    pub fn hartree_fields_many_at(
        &self,
        grid: &PeriodicGrid<R>,
        rhos: &[&[R]],
        sym: Option<&Symmetric>,
    ) -> Vec<Vec<Vec<[R; 3]>>> {
        /// The densities of one pass over the points.
        const TOGETHER: usize = 32;
        let (unique, place) = unique_densities(rhos);
        let mut done: Vec<Vec<Vec<[R; 3]>>> = Vec::with_capacity(unique.len());
        for group in unique.chunks(TOGETHER) {
            let rows: Vec<&[R]> = group.iter().map(|&i| rhos[i]).collect();
            done.extend(self.fields_together(grid, &rows, sym));
        }
        place.iter().map(|&p| done[p].clone()).collect()
    }

    fn fields_together(
        &self,
        grid: &PeriodicGrid<R>,
        rhos: &[&[R]],
        sym: Option<&Symmetric>,
    ) -> Vec<Vec<Vec<[R; 3]>>> {
        let near: &[Vec<(u32, [f64; 3])>] = match sym {
            Some(_) => &self.near_irr,
            None => self.near_all(grid),
        };
        let lmax = self.lmax;
        let nlm = count(lmax);
        let atoms = grid.rules.len();
        let n = near.len();
        let nd = rhos.len();
        let point_of = |i: usize| sym.map_or(i, |s| s.irr[i] as usize);
        let ng = self.gvectors.len();
        let mut potentials = Vec::with_capacity(nd);
        let mut nodes = vec![];
        // The model density's Fourier coefficients of each density and atom.
        let mut per_atom = Vec::with_capacity(nd);
        for rho in rhos {
            let (potential, radii, moments, _) = self.atom_potentials(grid, rho);
            per_atom.push(self.hartree_coefficients(&moments));
            potentials.push(potential);
            nodes = radii;
        }
        // The coefficients of one vector beside one another: `[G * sets + density * atoms + atom]`.
        let sets = nd * atoms;
        let mut coefficients = vec![(R::ZERO, R::ZERO); ng * sets];
        for (b, per_atom) in per_atom.iter().enumerate() {
            for (a, row) in per_atom.iter().enumerate() {
                for (ig, &value) in row.iter().enumerate() {
                    coefficients[ig * sets + b * atoms + a] = value;
                }
            }
        }
        let components: Vec<[f64; 3]> = self.gvectors.iter().map(|(_, g)| *g).collect();
        // Per point: `[density * atoms + atom]`, a batch of points at a time.
        let rows: Vec<Vec<[R; 3]>> = (0..n.div_ceil(LANES))
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![R::ZERO; nlm],
                        [vec![R::ZERO; nlm], vec![R::ZERO; nlm], vec![R::ZERO; nlm]],
                        self.vectors.phases::<LANES>(),
                    )
                },
                |(y, dy, phases), batch| {
                    let first = batch * LANES;
                    let count = LANES.min(n - first);
                    let mut lanes = vec![[[R::ZERO; LANES]; 3]; sets];
                    if mandacaru_math::context::is_globally_cancelled() {
                        return vec![vec![[R::ZERO; 3]; sets]; count];
                    }
                    let mut at = [0usize; LANES];
                    let mut totals = vec![[R::ZERO; 3]; sets];
                    for lane in 0..count {
                        let i = first + lane;
                        at[lane] = point_of(i);
                        totals.fill([R::ZERO; 3]);
                        for &(a, delta) in &near[i] {
                            let a = a as usize;
                            let rule = &grid.rules[a];
                            let nr = rule.radial.len();
                            let d =
                                (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                                    .sqrt();
                            let u = delta.map(|c| R::constant(c / d.max(1e-30)));
                            crate::atom_centered::angular::harmonics_with_gradient(lmax, u, y, dy);
                            let site = place_in(&nodes[a], R::constant(d));
                            let dd = R::constant(d.max(1e-30));
                            // Hoist the radial interval search and Hermite derivative weights outside
                            // the angular loop: they depend only on radius `d`, not on `(l, m)`.
                            let hermite_s = if let Place::Between(_, _) = site {
                                let interval = rule
                                    .radial
                                    .r
                                    .partition_point(|&v| v <= R::constant(d))
                                    .saturating_sub(1)
                                    .min(nr - 2);
                                Some(
                                    crate::atom_centered::hartree::hermite(
                                        &nodes[a], interval, dd, true,
                                    )
                                    .2,
                                )
                            } else {
                                None
                            };
                            for (b, potential) in potentials.iter().enumerate() {
                                let total = &mut totals[b * atoms + a];
                                for lm in 0..nlm {
                                    let l = (lm as f64).sqrt().floor() as usize;
                                    let row = &potential[a][lm * nr..(lm + 1) * nr];
                                    let (value, slope) = match site {
                                        Place::Inside(ratio) => {
                                            let f = row[0] * ratio.powi(l as i32);
                                            (
                                                f,
                                                if l == 0 {
                                                    R::ZERO
                                                } else {
                                                    f * R::constant(l as f64) / dd
                                                },
                                            )
                                        }
                                        Place::Outside(ratio) => {
                                            let f = row[nr - 1] * ratio.powi(l as i32 + 1);
                                            (f, -(f * R::constant((l + 1) as f64)) / dd)
                                        }
                                        Place::Between(first, c) => {
                                            let s = hermite_s.unwrap();
                                            let (mut value, mut slope) = (R::ZERO, R::ZERO);
                                            for j in 0..6 {
                                                value += c[j] * row[first + j];
                                                slope += s[j] * row[first + j];
                                            }
                                            (value, slope)
                                        }
                                    };
                                    for k in 0..3 {
                                        total[k] += slope * y[lm] * u[k] + value / dd * dy[k][lm];
                                    }
                                }
                            }
                        }
                        for (to, from) in lanes.iter_mut().zip(&totals) {
                            for k in 0..3 {
                                to[k][lane] = from[k];
                            }
                        }
                    }
                    set_phases(phases, &self.fractional, self.reach, &at[..count]);
                    planewave::gradients(
                        &self.vectors,
                        phases,
                        &components,
                        &coefficients,
                        &mut lanes,
                    );
                    (0..count)
                        .map(|lane| {
                            lanes
                                .iter()
                                .map(|t| std::array::from_fn(|k| t[k][lane]))
                                .collect()
                        })
                        .collect::<Vec<_>>()
                },
            )
            .flatten_iter()
            .collect();
        let mut fields: Vec<Vec<Vec<[R; 3]>>> = (0..nd)
            .map(|b| {
                (0..atoms)
                    .map(|a| rows.iter().map(|r| r[b * atoms + a]).collect())
                    .collect()
            })
            .collect();
        if let Some(set) = self.long_set(None) {
            let one = nalgebra::DMatrix::<R>::from_element(1, grid.len(), R::ONE);
            let points: Vec<usize> = (0..n).map(point_of).collect();
            // One density at a time, as its matrix products group the sums.
            for (rho, fields) in rhos.iter().zip(fields.iter_mut()) {
                let row = nalgebra::DMatrix::<R>::from_row_slice(1, rho.len(), rho);
                let long = self.long_fields(grid, &set, (&row, None), (&one, None), &points);
                for (field, long) in fields.iter_mut().zip(long) {
                    for (f, l) in field.iter_mut().zip(long) {
                        for k in 0..3 {
                            f[k] -= l[k];
                        }
                    }
                }
            }
        }
        fields
    }

    /// The gradient at the points of the potential energy of an electron in the field of each
    /// nucleus (its erfc images and its part of the reciprocal sum): `[nucleus][point]`, in
    /// float64 geometry rounded into `R`; the electron-nuclear energy of a density is
    /// `sum_g w rho v_N(g)`.
    pub fn nuclear_fields(&self, grid: &PeriodicGrid<R>, charges: &[f64]) -> Vec<Vec<[R; 3]>> {
        self.nuclear_fields_at(grid, charges, None)
    }

    /// [`Self::nuclear_fields`] at the irreducible points of `sym` only when it is given.
    pub fn nuclear_fields_at(
        &self,
        grid: &PeriodicGrid<R>,
        charges: &[f64],
        sym: Option<&Symmetric>,
    ) -> Vec<Vec<[R; 3]>> {
        let sa = ALPHA.sqrt();
        let z: Vec<f64> = charges.to_vec();
        let n = sym.map_or(grid.len(), |s| s.irr.len());
        // `(-f z_a cos(-G.R_a), -f z_a sin(-G.R_a))` once per (G, atom), not per grid point.
        let recip_atom = self.nuclear_coefficients(grid, charges);
        let rows: Vec<Vec<[f64; 3]>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let g = sym.map_or(i, |s| s.irr[i] as usize);
                let p = grid.points[g];
                let mut total = vec![[0.; 3]; z.len()];
                if mandacaru_math::context::is_globally_cancelled() {
                    return total;
                }
                for (a, rule) in grid.rules.iter().enumerate() {
                    let delta: [f64; 3] = std::array::from_fn(|k| p[k] - rule.center[k]);
                    for t in self.cell.translations_around(delta, NUCLEAR_REACH) {
                        let r: [f64; 3] = std::array::from_fn(|k| delta[k] - t.vector[k]);
                        let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                        if d < NUCLEAR_REACH && d > 1e-12 {
                            let f = z[a]
                                * (libm::erfc(sa * d) / (d * d)
                                    + 2. * (ALPHA / PI).sqrt() * (-ALPHA * d * d).exp() / d);
                            for k in 0..3 {
                                total[a][k] += f * r[k] / d;
                            }
                        }
                    }
                }
                let fr = self.fractional[g];
                let tables: [Vec<(f64, f64)>; 3] =
                    std::array::from_fn(|i| table(fr[i], self.reach[i]));
                for (ig, (m, gv)) in self.gvectors.iter().enumerate() {
                    let (c0, s0) = tables[0][(m[0] + self.reach[0]) as usize];
                    let (c1, s1) = tables[1][(m[1] + self.reach[1]) as usize];
                    let (c2, s2) = tables[2][(m[2] + self.reach[2]) as usize];
                    let (c01, s01) = (c0 * c1 - s0 * s1, c0 * s1 + s0 * c1);
                    let (c, s) = (c01 * c2 - s01 * s2, c01 * s2 + s01 * c2);
                    let per_a = &recip_atom[ig * z.len()..(ig + 1) * z.len()];
                    for (a, &(cr, ci)) in per_a.iter().enumerate() {
                        let amount = -(cr * s + ci * c);
                        for k in 0..3 {
                            total[a][k] += amount * gv[k];
                        }
                    }
                }
                total
            })
            .collect();
        (0..z.len())
            .map(|a| rows.iter().map(|r| r[a].map(R::constant)).collect())
            .collect()
    }

    /// The derivative of the electron-nuclear and Hartree energies of `rho` with respect to a
    /// homogeneous strain, at fixed density values, point weights, offsets from the owner and
    /// basis (Hartree): `[i][j] = dE/d eps_ij`. The atoms, their images and the points riding
    /// with their owner are strained; the reciprocal vectors, the volume and the pair phases
    /// follow (`d phase = -G_i o_j` with `o` the offset of the point from its owner).
    pub fn virial(&self, grid: &PeriodicGrid<R>, rho: &[R], charges: &[f64]) -> [[R; 3]; 3] {
        self.virial_at(grid, rho, charges, None)
    }

    /// [`Self::virial`] summed over the irreducible points of `sym` only, each weighted by its
    /// orbit size, when it is given: the tensor is then one that the average over the group
    /// `sum_g S_g v S_g^T / |G|` completes to the full one.
    pub fn virial_at(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &[R],
        charges: &[f64],
        sym: Option<&Symmetric>,
    ) -> [[R; 3]; 3] {
        let near: &[Vec<(u32, [f64; 3])>] = match sym {
            Some(_) => &self.near_irr,
            None => self.near_all(grid),
        };
        let lmax = self.lmax;
        let nlm = count(lmax);
        let lmodel = self.lmodel;
        let nmodel = count(lmodel);
        let atoms = grid.rules.len();
        let n = near.len();
        let ng = self.gvectors.len();
        let (potential, nodes, moments, mean) = self.atom_potentials(grid, rho);
        let z: Vec<f64> = charges.to_vec();
        let total_z: f64 = z.iter().sum();
        let sa = ALPHA.sqrt();
        let volume = self.cell.volume;
        let half = R::constant(0.5);
        // The strain derivative of ln(e^{-G^2/4a} / (V G^2)).
        let log_slope = |g: &[f64; 3]| -> [[f64; 3]; 3] {
            if self.cell.is_isolated() {
                return self.cell.truncated_slope(*g, None, ALPHA);
            }
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    -(if i == j { 1. } else { 0. })
                        + 2. * g[i] * g[j] / g2
                        + g[i] * g[j] / (2. * ALPHA)
                })
            })
        };
        // Per G: the nuclear structure factor and its coefficient, the model density B and its
        // strain derivative.
        struct Gdata<R> {
            nuclear: (f64, f64, f64),
            b: (R, R),
            db: [[(R, R); 3]; 3],
            slope: [[f64; 3]; 3],
        }
        let mut y = vec![R::ZERO; nlm];
        let mut dy: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; nlm]);
        let data: Vec<Gdata<R>> = self
            .gvectors
            .iter()
            .enumerate()
            .map(|(ig, (_, g))| {
                let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                let norm = g2.sqrt();
                let slope = log_slope(g);
                let unit = g.map(|v| R::constant(v / norm));
                crate::atom_centered::angular::harmonics_with_gradient(lmax, unit, &mut y, &mut dy);
                let (mut sre, mut sim) = (0., 0.);
                for (a, rule) in grid.rules.iter().enumerate() {
                    let phase =
                        -(g[0] * rule.center[0] + g[1] * rule.center[1] + g[2] * rule.center[2]);
                    sre += z[a] * phase.cos();
                    sim += z[a] * phase.sin();
                }
                let fnuc = 8. * PI / (volume * g2)
                    * (-g2 / (4. * ALPHA)).exp()
                    * self.cell.kernel_factor(*g, g2, None);
                let kernel = self.cell.kernel_factor(*g, g2, None);
                let mut b = (R::ZERO, R::ZERO);
                let mut db = [[(R::ZERO, R::ZERO); 3]; 3];
                for a in 0..atoms {
                    let (pc, ps) = self.phase[ig * atoms + a];
                    for lm in 0..nmodel {
                        let l = (lm as f64).sqrt().floor() as usize;
                        let k = 4. * PI * PI.sqrt() / (2f64.powi(l as i32 + 1) * gamma_half(l))
                            * (-g2 / (4. * ALPHA)).exp()
                            * 8.
                            * PI
                            * kernel
                            / (volume * g2);
                        let s = norm.powi(l as i32) * y[lm].report();
                        let q = moments[a][lm];
                        let (cr, ci): (f64, f64) = match l % 4 {
                            0 => (1., 0.),
                            1 => (0., -1.),
                            2 => (-1., 0.),
                            _ => (0., 1.),
                        };
                        let add = |c: R, out: &mut (R, R)| {
                            let (re, im) = (c * R::constant(cr), c * R::constant(ci));
                            out.0 += re * pc - im * ps;
                            out.1 += re * ps + im * pc;
                        };
                        add(R::constant(k * s) * q, &mut b);
                        for i in 0..3 {
                            for j in 0..3 {
                                let ds = if l == 0 {
                                    0.
                                } else {
                                    norm.powi(l as i32 - 1)
                                        * (l as f64 * g[j] / norm * y[lm].report()
                                            + dy[j][lm].report())
                                };
                                let d = k * (s * slope[i][j] - g[i] * ds);
                                add(R::constant(d) * q, &mut db[i][j]);
                            }
                        }
                    }
                }
                Gdata {
                    nuclear: (sre, sim, fnuc),
                    b,
                    db,
                    slope,
                }
            })
            .collect();
        // The points, in blocks of fixed order. The float32 route sums the reciprocal moments
        // with them; float64 transforms them after.
        type Part<R> = ([[R; 3]; 3], R, Vec<[R; 8]>);
        let chunk = 256;
        let single = std::mem::size_of::<R>() == 4;
        let ng_block = if single { ng } else { 0 };
        let parts: Vec<Part<R>> = (0..n.div_ceil(chunk))
            .into_par_iter()
            .map(|block| {
                let mut acc = [[R::ZERO; 3]; 3];
                let mut total = R::ZERO;
                // Per G: P_c, P_s, W_c[3], W_s[3].
                let mut sums = vec![[R::ZERO; 8]; ng_block];
                let mut phases = self.vectors.phases::<1>();
                let mut yl = vec![R::ZERO; nlm];
                let mut dyl: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; nlm]);
                for i in block * chunk..((block + 1) * chunk).min(n) {
                    let g = sym.map_or(i, |s| s.irr[i] as usize);
                    let p = grid.points[g];
                    let centre = grid.rules[grid.owner[g] as usize].center;
                    let o: [f64; 3] = std::array::from_fn(|k| p[k] - centre[k]);
                    let wr = match sym {
                        Some(s) => grid.weight[g] * R::constant(s.mult[i]) * rho[g],
                        None => grid.weight[g] * rho[g],
                    };
                    total += wr;
                    // The nuclei's erfc images.
                    for (a, rule) in grid.rules.iter().enumerate() {
                        let delta: [f64; 3] = std::array::from_fn(|k| p[k] - rule.center[k]);
                        for t in self.cell.translations_around(delta, NUCLEAR_REACH) {
                            let r: [f64; 3] = std::array::from_fn(|k| delta[k] - t.vector[k]);
                            let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                            if d < NUCLEAR_REACH && d > 1e-12 {
                                let f = z[a]
                                    * (libm::erfc(sa * d) / (d * d)
                                        + 2. * (ALPHA / PI).sqrt() * (-ALPHA * d * d).exp() / d);
                                for i in 0..3 {
                                    for jj in 0..3 {
                                        acc[i][jj] +=
                                            wr * R::constant(f * r[i] / d * (r[jj] - o[jj]));
                                    }
                                }
                            }
                        }
                    }
                    // The Hartree remainder of the atoms in reach.
                    for &(a, delta) in &near[i] {
                        let a = a as usize;
                        let field = remainder_gradient(
                            lmax,
                            (&potential[a], &nodes[a], &grid.rules[a].radial.r),
                            delta,
                            (&mut yl, &mut dyl),
                        );
                        for i in 0..3 {
                            for j in 0..3 {
                                acc[i][j] += half * wr * field[i] * R::constant(delta[j] - o[j]);
                            }
                        }
                    }
                    // The reciprocal sums.
                    if single {
                        set_phases(&mut phases, &self.fractional, self.reach, &[g]);
                        planewave::moments(
                            &self.vectors,
                            &phases,
                            wr,
                            o.map(R::constant),
                            &mut sums,
                        );
                    }
                }
                (acc, total, sums)
            })
            .collect();
        let mut vir = [[R::ZERO; 3]; 3];
        let mut electrons = R::ZERO;
        let mut sums = vec![[R::ZERO; 8]; ng];
        for (acc, total, part) in &parts {
            electrons += *total;
            for i in 0..3 {
                for j in 0..3 {
                    vir[i][j] += acc[i][j];
                }
            }
            for (a, b) in sums.iter_mut().zip(part) {
                for k in 0..8 {
                    a[k] += b[k];
                }
            }
        }
        if !single {
            // The same moments by transforms: the density, then its product with each offset.
            let point = |i: usize| sym.map_or(i, |s| s.irr[i] as usize);
            let weight = |i: usize| {
                let g = point(i);
                match sym {
                    Some(s) => grid.weight[g] * R::constant(s.mult[i]) * rho[g],
                    None => grid.weight[g] * rho[g],
                }
            };
            for (e, (re, im)) in sums.iter_mut().zip(self.to_vectors(n, point, weight)) {
                e[0] = re;
                e[1] = -im;
            }
            for j in 0..3 {
                let moment = self.to_vectors(n, point, |i| {
                    let g = point(i);
                    let centre = grid.rules[grid.owner[g] as usize].center;
                    weight(i) * R::constant(grid.points[g][j] - centre[j])
                });
                for (e, (re, im)) in sums.iter_mut().zip(moment) {
                    e[2 + j] = re;
                    e[5 + j] = -im;
                }
            }
        }
        // The reciprocal terms. sums = [P_c, P_s, W_c(3), W_s(3)].
        for (ig, (_, g)) in self.gvectors.iter().enumerate() {
            let d = &data[ig];
            let (pc, ps) = (sums[ig][0], sums[ig][1]);
            let (sre, sim, fnuc) = d.nuclear;
            let (sre, sim, fnuc) = (R::constant(sre), R::constant(sim), R::constant(fnuc));
            for i in 0..3 {
                for j in 0..3 {
                    let (wc, ws) = (sums[ig][2 + j], sums[ig][5 + j]);
                    let gi = R::constant(g[i]);
                    // Nuclear: -f [slope Re(S P) + G_i Im(S W_j)].
                    let re = sre * pc - sim * ps;
                    let im = sre * ws + sim * wc;
                    vir[i][j] -= fnuc * (R::constant(d.slope[i][j]) * re + gi * im);
                    // Hartree model: 1/2 [Re(dB P) + G_i Im(B W_j)].
                    let (dre, dim) = d.db[i][j];
                    vir[i][j] += half * (dre * pc - dim * ps + gi * (d.b.0 * ws + d.b.1 * wc));
                }
            }
        }
        // The terms in 1/V: the cell mean of the Hartree potential and the nuclear constant.
        let nuclear_constant = R::constant(self.cell.background(PI * total_z / (ALPHA * volume)));
        for i in 0..3 {
            vir[i][i] += electrons * (half * mean - nuclear_constant);
            if let Some(w) = self.omega {
                let q = self.model_charge(&moments);
                vir[i][i] += half * self.zero_strain(w) * q * q;
            }
        }
        if let Some(set) = self.long_set(None) {
            let row = nalgebra::DMatrix::<R>::from_row_slice(1, rho.len(), rho);
            let orbits = sym.map(|s| {
                let mut w = vec![R::ZERO; grid.len()];
                for (&p, &m) in s.irr.iter().zip(&s.mult) {
                    w[p as usize] = R::constant(m);
                }
                w
            });
            let long = self.long_virial(grid, &set, (&row, None), (&row, None), orbits.as_deref());
            for i in 0..3 {
                for j in 0..3 {
                    vir[i][j] -= half * long[i][j];
                }
            }
        }
        vir
    }

    /// The adjoint of the Hartree map (`u = W^{-1} M^T W rho`, `W` the point weights): the
    /// moments, the Gaussian-model subtraction, the radial Poisson solves, the evaluation at the
    /// points over the lattice images, the reciprocal model sum and the cell mean, each
    /// transposed. `(v + u) / 2` is the potential whose matrix is the exact derivative of the
    /// discrete energy `1/2 sum w rho v`, as on the molecular route.
    pub fn hartree_adjoint(&self, grid: &PeriodicGrid<R>, rho: &[R]) -> Result<Vec<R>> {
        self.adjoint_core(grid, rho, None)
    }

    /// [`Self::hartree_adjoint`] of a density invariant under `sym`: the sums over the points run
    /// over the irreducible ones (weighted by their orbit size) and are unfolded exactly over the
    /// group before the radial steps.
    pub fn hartree_adjoint_sym(
        &self,
        grid: &PeriodicGrid<R>,
        sym: &Symmetric,
        rho: &[R],
    ) -> Result<Vec<R>> {
        self.adjoint_core(grid, rho, Some(sym))
    }

    fn adjoint_core(
        &self,
        grid: &PeriodicGrid<R>,
        rho: &[R],
        sym: Option<&Symmetric>,
    ) -> Result<Vec<R>> {
        let lmax = self.lmax;
        let nlm = count(lmax);
        let n = grid.len();
        let y: Vec<R> = (0..n).map(|g| grid.weight[g] * rho[g]).collect();
        let ysum: R = y.iter().copied().sum();
        let full_near;
        let (near, points, orbit): (&[Vec<(u32, [f64; 3])>], Option<&[u32]>, Option<&[f64]>) =
            match sym {
                Some(sym) => (&self.near_irr, Some(&sym.irr), Some(&sym.mult)),
                None => {
                    full_near = self.near_all(grid);
                    (full_near, None, None)
                }
            };
        let count_points = near.len();
        let cached_nodes: Vec<crate::atom_centered::hartree::Nodes<R>> = grid
            .rules
            .iter()
            .map(|r| crate::atom_centered::hartree::Nodes::from_radii(r.radial.r.clone()))
            .collect();
        let radii_f64: Vec<Vec<f64>> = grid
            .rules
            .iter()
            .map(|r| r.radial.r.iter().map(|v| v.report()).collect())
            .collect();
        let ng = self.gvectors.len();
        // E^T y and the transposed reciprocal sum: cap block count at `n_threads` so peak RAM
        // stays `O(n_threads * atoms * nlm * nr)` (~90 MiB on 27-atom Au instead of 6.47 GiB!)
        // and accumulate in harmonic-innermost `[k * nlm + lm]` layout for contiguous SIMD stores.
        let n_threads = rayon::current_num_threads().max(1);
        type Part<R> = (Vec<Vec<R>>, Vec<(R, R)>);
        // The float32 route sums the reciprocal part with the blocks; float64 transforms it after.
        let single = std::mem::size_of::<R>() == 4;
        let ng_block = if single { ng } else { 0 };
        let cached = match points {
            Some(pts) => self.images_irr(grid, pts),
            None => self.images(grid),
        };
        let blocks = if cached.is_some() || count_points == 0 {
            0
        } else {
            n_threads.min(count_points).max(1)
        };
        let chunk = if blocks > 0 {
            count_points.div_ceil(blocks)
        } else {
            1
        };
        let parts: Vec<Part<R>> = (0..blocks)
            .into_par_iter()
            .map(|block| {
                let mut t_node: Vec<Vec<R>> = grid
                    .rules
                    .iter()
                    .map(|r| vec![R::ZERO; r.radial.len() * nlm])
                    .collect();
                let (mut re, mut im) = (vec![R::ZERO; ng_block], vec![R::ZERO; ng_block]);
                let mut phases = self.vectors.phases::<1>();
                let mut yl = vec![R::ZERO; nlm];
                for i in block * chunk..((block + 1) * chunk).min(count_points) {
                    let g = points.map_or(i, |p| p[i] as usize);
                    let weight = match orbit {
                        Some(m) => y[g] * R::constant(m[i]),
                        None => y[g],
                    };
                    if weight == R::ZERO {
                        continue;
                    }
                    for &(a, delta) in &near[i] {
                        let a = a as usize;
                        let nr = grid.rules[a].radial.len();
                        let d = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
                            .sqrt();
                        let u = if d > 0. {
                            delta.map(|v| R::constant(v / d))
                        } else {
                            [R::ZERO, R::ZERO, R::ONE]
                        };
                        harmonics(lmax, u, &mut yl);
                        let ta = &mut t_node[a];
                        match cached_nodes[a].place(&radii_f64[a], d) {
                            Place::Between(first, c) => {
                                for j in 0..6 {
                                    let wc = weight * c[j];
                                    let dst = &mut ta[(first + j) * nlm..(first + j + 1) * nlm];
                                    for lm in 0..nlm {
                                        dst[lm] += wc * yl[lm];
                                    }
                                }
                            }
                            Place::Inside(ratio) => {
                                let dst = &mut ta[0..nlm];
                                let mut pow = weight;
                                for l in 0..=lmax {
                                    let lo = l * l;
                                    let hi = (l + 1) * (l + 1);
                                    for lm in lo..hi {
                                        dst[lm] += pow * yl[lm];
                                    }
                                    pow *= ratio;
                                }
                            }
                            Place::Outside(ratio) => {
                                let dst = &mut ta[(nr - 1) * nlm..nr * nlm];
                                let mut pow = weight * ratio;
                                for l in 0..=lmax {
                                    let lo = l * l;
                                    let hi = (l + 1) * (l + 1);
                                    for lm in lo..hi {
                                        dst[lm] += pow * yl[lm];
                                    }
                                    pow *= ratio;
                                }
                            }
                        }
                    }
                    if single {
                        set_phases(&mut phases, &self.fractional, self.reach, &[g]);
                        planewave::project(&self.vectors, &phases, weight, &mut re, &mut im);
                    }
                }
                // Transpose worker accumulator once from `[k * nlm + lm]` to `[lm * nr + k]`.
                let t: Vec<Vec<R>> = t_node
                    .into_iter()
                    .enumerate()
                    .map(|(a, src)| {
                        let nr = grid.rules[a].radial.len();
                        let mut out = vec![R::ZERO; nlm * nr];
                        for k in 0..nr {
                            let row = &src[k * nlm..(k + 1) * nlm];
                            for lm in 0..nlm {
                                out[lm * nr + k] = row[lm];
                            }
                        }
                        out
                    })
                    .collect();
                (t, re.into_iter().zip(im).collect())
            })
            .collect();
        let parts: Vec<Part<R>> = match cached {
            Some(images) => self.adjoint_parts_cached(grid, images, &y, points, orbit),
            None => parts,
        };
        let mut t: Vec<Vec<R>> = grid
            .rules
            .iter()
            .map(|r| vec![R::ZERO; nlm * r.radial.len()])
            .collect();
        let mut recip = vec![(R::ZERO, R::ZERO); ng];
        for (pt, pr) in &parts {
            for (a, b) in t.iter_mut().zip(pt) {
                for (x, z) in a.iter_mut().zip(b) {
                    *x += *z;
                }
            }
            for (a, b) in recip.iter_mut().zip(pr) {
                a.0 += b.0;
                a.1 += b.1;
            }
        }
        if !single {
            let point = |i: usize| points.map_or(i, |p| p[i] as usize);
            let plan = match points {
                Some(pts) => self.plan_for_irr_slice(pts),
                None => self.plan_for_all(),
            };
            recip = self.to_vectors_planned(plan, |i| match orbit {
                Some(m) => y[point(i)] * R::constant(m[i]),
                None => y[point(i)],
            });
        }
        if let (Some(sym), Some(unfold)) = (sym, &self.unfold) {
            self.unfold_sums(grid, sym, unfold, &mut t, &mut recip);
        }
        let mut u = self.adjoint_tail_sym(grid, t, &recip, ysum, sym);
        if let Some(long) = self.long_of(grid, rho) {
            u.iter_mut().zip(long).for_each(|(u, l)| *u -= l);
        }
        Ok(u)
    }

    /// The adjoint from the radial tables `t` and the reciprocal coefficients `recip` (the
    /// transposed evaluation of the potential at any points, `ysum` the sum of the point
    /// values) back to the density at the grid points.
    fn adjoint_tail(
        &self,
        grid: &PeriodicGrid<R>,
        t: Vec<Vec<R>>,
        recip: &[(R, R)],
        ysum: R,
    ) -> Vec<R> {
        self.adjoint_tail_sym(grid, t, recip, ysum, None)
    }

    /// [`Self::adjoint_tail`], using cached `sphere_ylm` / `model_shape` / `model_rw` and
    /// evaluating only at `sym.irr` (then expanding along `sym.of`) when `sym` is `Some`.
    fn adjoint_tail_sym(
        &self,
        grid: &PeriodicGrid<R>,
        t: Vec<Vec<R>>,
        recip: &[(R, R)],
        ysum: R,
        sym: Option<&Symmetric>,
    ) -> Vec<R> {
        let lmax = self.lmax;
        let nlm = count(lmax);
        let nmodel = count(self.lmodel);
        let atoms = grid.rules.len();
        let n = grid.len();
        // The moments' adjoint from the reciprocal sum.
        let mut qbar = self.model_adjoint(recip);
        if let Some(w) = self.omega {
            let c = self.zero_coefficient(w) * ysum * R::constant((4. * PI).sqrt());
            for q in qbar.iter_mut() {
                q[0] += c;
            }
        }
        // Per atom: the cell mean, R^T, the model subtraction and S^T.
        let sphere = &grid.sphere;
        let ylm = &self.sphere_ylm;
        let ops = self.radial_adjoint_ops(grid);
        let cbar: Vec<Vec<R>> = (0..atoms)
            .into_par_iter()
            .map(|a| {
                let rule = &grid.rules[a];
                let nr = rule.radial.len();
                let mut ta = t[a].clone();
                if !self.cell.is_isolated() {
                    let scale = ysum * R::constant((4. * PI).sqrt() / self.cell.volume);
                    for k in 0..nr {
                        ta[k] -= scale * rule.radial.weight[k];
                    }
                }
                let mut transposed = vec![R::ZERO; nlm * nr];
                for l in 0..=lmax {
                    let op = &ops[a][l];
                    for k in 0..nr {
                        let col = op.column(k);
                        for m in 0..2 * l + 1 {
                            let lm = l * l + m;
                            let mut sum = R::ZERO;
                            for j in 0..nr {
                                sum += col[j] * ta[lm * nr + j];
                            }
                            transposed[lm * nr + k] = sum;
                        }
                    }
                }
                for lm in 0..nmodel {
                    let l = lm.isqrt();
                    let rw = &self.model_rw[a][l];
                    let shape = &self.model_shape[a][l];
                    let s: R = (0..nr).map(|k| shape[k] * transposed[lm * nr + k]).sum();
                    let delta = qbar[a][lm] - s;
                    for j in 0..nr {
                        transposed[lm * nr + j] += rw[j] * delta;
                    }
                }
                transposed
            })
            .collect();
        let eval_point = |g: usize| -> R {
            let a = grid.owner[g] as usize;
            let nr = grid.rules[a].radial.len();
            let k = grid.node[g] as usize;
            let d = grid.direction[g] as usize;
            let row = &ylm[d * nlm..(d + 1) * nlm];
            let nlm_eff = count(lmax.min(sphere.degree_of_dir(d)));
            let ca = &cbar[a];
            let mut sum = R::ZERO;
            for lm in 0..nlm_eff {
                sum += row[lm] * ca[lm * nr + k];
            }
            sum * grid.share_over_weight(g, sphere.weight[d])
        };
        if let Some(s) = sym {
            let u_irr: Vec<R> = s.irr.par_iter().map(|&p| eval_point(p as usize)).collect();
            return s.of.iter().map(|&idx| u_irr[idx as usize]).collect();
        }
        (0..n).into_par_iter().map(eval_point).collect()
    }

    /// Unfolds radial multipole tables `t[atom][lm * nr + k]` (`l <= lmax_eff`) from the
    /// irreducible points (weighted by orbit sizes) over the space group.
    fn unfold_t(
        &self,
        grid: &PeriodicGrid<R>,
        sym: &Symmetric,
        unfold: &Unfold,
        t: &mut [Vec<R>],
        lmax_eff: usize,
    ) {
        let inverse = R::constant(1. / sym.len() as f64);
        let irr_t = t.to_vec();
        for row in t.iter_mut() {
            row.iter_mut().for_each(|x| *x = R::ZERO);
        }
        for g in 0..sym.len() {
            for (a, source) in irr_t.iter().enumerate() {
                let b = unfold.atom[g][a] as usize;
                let nr = grid.rules[a].radial.len();
                for l in 0..=lmax_eff {
                    let w = &unfold.wigner[g][l];
                    for m in 0..2 * l + 1 {
                        let lm = l * l + m;
                        for (mp, wm) in w[m].iter().enumerate() {
                            let coefficient = R::constant(*wm) * inverse;
                            let from = (l * l + mp) * nr;
                            for k in 0..nr {
                                t[b][lm * nr + k] += coefficient * source[from + k];
                            }
                        }
                    }
                }
            }
        }
    }

    /// Unfolds reciprocal coefficients `recip[ig]` from the irreducible points over the group.
    fn unfold_recip(&self, sym: &Symmetric, unfold: &Unfold, recip: &mut [(R, R)]) {
        let inverse = R::constant(1. / sym.len() as f64);
        let irr = recip.to_vec();
        let n_ops = sym.len();
        recip.par_iter_mut().enumerate().for_each(|(ig, out)| {
            let (mut re, mut im) = (R::ZERO, R::ZERO);
            for g in 0..n_ops {
                let (j, conjugate) = unfold.map[g][ig];
                let (zr, zi) = irr[j as usize];
                let zi = if conjugate { -zi } else { zi };
                let (pc, ps) = unfold.phase[g][ig];
                let (pc, ps) = (R::constant(pc), R::constant(ps));
                re += pc * zr - ps * zi;
                im += pc * zi + ps * zr;
            }
            *out = (re * inverse, im * inverse);
        });
    }

    /// The sums over all points from those over the irreducible ones: `t[b] = (1/|G|) sum_g
    /// D(g) t[g^-1 b]` on the radial tables and `z(G) = (1/|G|) sum_g e^{-i G.t_g} z(S_g^T G)` on
    /// the reciprocal coefficients.
    fn unfold_sums(
        &self,
        grid: &PeriodicGrid<R>,
        sym: &Symmetric,
        unfold: &Unfold,
        t: &mut [Vec<R>],
        recip: &mut [(R, R)],
    ) {
        self.unfold_t(grid, sym, unfold, t, self.lmax);
        self.unfold_recip(sym, unfold, recip);
    }
}

/// The electron potential energy of the point nuclei (zero cell average) at the points, and the
/// nuclear repulsion energy of the lattice, by the Ewald split.
fn nuclear<R: GridReal + Erfc>(
    grid: &PeriodicGrid<R>,
    cell: &Cell,
    (gvectors, vectors, nufft): (&[([i32; 3], [f64; 3])], &Vectors, &Nufft),
    (fractional, reach): (&[[f64; 3]], [i32; 3]),
    charges: &[f64],
    sym: Option<&Symmetric>,
) -> (Vec<R>, f64) {
    let z: Vec<f64> = charges.to_vec();
    let total_z: f64 = z.iter().sum();
    let sa = ALPHA.sqrt();
    // Structure factor and the reciprocal coefficients of the potential energy.
    let coefficients: Vec<(f64, f64)> = gvectors
        .iter()
        .map(|(_, g)| {
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            let (mut re, mut im) = (0., 0.);
            for (a, rule) in grid.rules.iter().enumerate() {
                let phase =
                    -(g[0] * rule.center[0] + g[1] * rule.center[1] + g[2] * rule.center[2]);
                re += z[a] * phase.cos();
                im += z[a] * phase.sin();
            }
            let f = 8. * PI / (cell.volume * g2)
                * (-g2 / (4. * ALPHA)).exp()
                * cell.kernel_factor(*g, g2, None);
            (-re * f, -im * f)
        })
        .collect();
    let n = grid.len();
    let selected: Vec<usize> = match sym {
        Some(sym) => sym.irr.iter().map(|&p| p as usize).collect(),
        None => (0..n).collect(),
    };
    // The reciprocal sum at all the points together (the float32 route sums it directly), then
    // each point's erfc images.
    let recip: Vec<f64> = if std::mem::size_of::<R>() == 4 {
        selected
            .par_chunks(LANES)
            .map_init(
                || vectors.phases::<LANES>(),
                |phases, batch| {
                    set_phases(phases, fractional, reach, batch);
                    let sums = planewave::sum(vectors, phases, &coefficients);
                    sums[..batch.len()].to_vec()
                },
            )
            .flatten_iter()
            .collect()
    } else {
        nufft.evaluate(&coefficients, selected.len(), |i| fractional[selected[i]])
    };
    let values: Vec<R> = selected
        .par_iter()
        .zip(recip)
        .map(|(&g, recip)| {
            let p = grid.points[g];
            let mut direct = 0.;
            for (a, rule) in grid.rules.iter().enumerate() {
                let delta: [f64; 3] = std::array::from_fn(|k| p[k] - rule.center[k]);
                for t in cell.translations_around(delta, NUCLEAR_REACH) {
                    let d = ((delta[0] - t.vector[0]).powi(2)
                        + (delta[1] - t.vector[1]).powi(2)
                        + (delta[2] - t.vector[2]).powi(2))
                    .sqrt();
                    if d < NUCLEAR_REACH {
                        direct += z[a] * libm::erfc(sa * d) / d;
                    }
                }
            }
            // `recip` is minus the screened potential; the direct part is minus too.
            R::constant(-direct + recip + cell.background(PI * total_z / (ALPHA * cell.volume)))
        })
        .collect();
    let values: Vec<R> = match sym {
        Some(sym) => sym.of.iter().map(|&i| values[i as usize]).collect(),
        None => values,
    };
    // The repulsion energy.
    let mut e = 0.;
    for (a, rule) in grid.rules.iter().enumerate() {
        for (b, other) in grid.rules.iter().enumerate() {
            let delta: [f64; 3] = std::array::from_fn(|k| rule.center[k] - other.center[k]);
            for t in cell.translations_around(delta, NUCLEAR_REACH) {
                let d = ((delta[0] - t.vector[0]).powi(2)
                    + (delta[1] - t.vector[1]).powi(2)
                    + (delta[2] - t.vector[2]).powi(2))
                .sqrt();
                if d < 1e-9 || d >= NUCLEAR_REACH {
                    continue;
                }
                e += 0.5 * z[a] * z[b] * libm::erfc(sa * d) / d;
            }
        }
    }
    for (_, g) in gvectors {
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        let (mut re, mut im) = (0., 0.);
        for (a, rule) in grid.rules.iter().enumerate() {
            let phase = g[0] * rule.center[0] + g[1] * rule.center[1] + g[2] * rule.center[2];
            re += z[a] * phase.cos();
            im += z[a] * phase.sin();
        }
        e += 4. * PI / cell.volume * (re * re + im * im) * (-g2 / (4. * ALPHA)).exp() / g2
            * cell.kernel_factor(*g, g2, None);
    }
    e -= (ALPHA / PI).sqrt() * z.iter().map(|v| v * v).sum::<f64>();
    e -= cell.background(PI * total_z * total_z / (2. * ALPHA * cell.volume));
    (values, e)
}

/// Adds to the half-space list every `S G` (or `-S G`, kept in the positive half) the group
/// produces, so the list is closed under the group.
fn close_gvectors(cell: &Cell, list: &mut Vec<([i32; 3], [f64; 3])>, sym: &Symmetric) {
    let mut seen: std::collections::HashSet<[i32; 3]> = list.iter().map(|(n, _)| *n).collect();
    let original = list.clone();
    for s in &sym.rotations {
        for (_, g) in &original {
            let rotated: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| s[i][j] * g[j]).sum());
            let mut m = index_of(cell, rotated);
            let positive = m[0] > 0 || (m[0] == 0 && (m[1] > 0 || (m[1] == 0 && m[2] > 0)));
            let mut v = rotated;
            if !positive {
                m = m.map(|x| -x);
                v = v.map(|x| -x);
            }
            if seen.insert(m) {
                list.push((m, v));
            }
        }
    }
}

/// The integer coordinates of a reciprocal vector.
fn index_of(cell: &Cell, g: [f64; 3]) -> [i32; 3] {
    std::array::from_fn(|i| {
        ((0..3).map(|k| g[k] * cell.a[i][k]).sum::<f64>() / (2. * PI)).round() as i32
    })
}

fn unfold_tables(
    cell: &Cell,
    gvectors: &[([i32; 3], [f64; 3])],
    sym: &Symmetric,
    lmax: usize,
) -> Unfold {
    let position: std::collections::HashMap<[i32; 3], usize> = gvectors
        .iter()
        .enumerate()
        .map(|(i, (n, _))| (*n, i))
        .collect();
    let mut map = vec![];
    let mut phase = vec![];
    let mut wigners = vec![];
    for (s, t) in sym.rotations.iter().zip(&sym.translations) {
        map.push(
            gvectors
                .iter()
                .map(|(_, g)| {
                    // S^T G
                    let r: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| s[j][i] * g[j]).sum());
                    let m = index_of(cell, r);
                    match position.get(&m) {
                        Some(&i) => (i as u32, false),
                        None => (position[&m.map(|x| -x)] as u32, true),
                    }
                })
                .collect::<Vec<_>>(),
        );
        phase.push(
            gvectors
                .iter()
                .map(|(_, g)| {
                    let a = g[0] * t[0] + g[1] * t[1] + g[2] * t[2];
                    (a.cos(), -a.sin())
                })
                .collect::<Vec<_>>(),
        );
        wigners.push(
            (0..=lmax)
                .map(|l| {
                    // Y_lm(S v) = sum_m' D[m][m'] Y_lm'(v): `wigner(S^-1)` read transposed.
                    wigner(s, l)
                })
                .collect(),
        );
    }
    Unfold {
        wigner: wigners,
        map,
        phase,
        atom: sym.atom.clone(),
    }
}
