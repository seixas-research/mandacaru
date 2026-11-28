//! Isolated PAW-LCAO integrals with exact valence one-center interactions.
//! Dataset decoding and basis recipes are outside this numerical boundary.
pub mod gradient;
pub(super) mod hubbard;
mod response_terms;
mod screened;
use super::invalid;
use crate::{integrals::MolecularCorrections, integrals::PawKohnSham, MolecularIntegrals};
use mandacaru_basis::{Basis, Orbital, Radial};
use mandacaru_math::{
    linalg::real_eigen, product, projection::PointAccumulator, spline::Cubic, storage::Precision,
    storage::Sample, Context, Geometry, Result, SpatialGrid,
};
use mandacaru_paw::atom_terms;
pub use mandacaru_paw::data::Arrays;
use mandacaru_paw::{data::count, data::table, data::Species};
use mandacaru_paw::{local_split::radial_rule_panels, screened_atom::ScreenedAtom};
use mandacaru_paw::{multipole::shape_at, multipole::shape_potential_at};
use mandacaru_paw::{pair_leaves::Leaf, pair_leaves::PairCorrection};
use mandacaru_paw::{pair_tables::angular_rule, pair_tables::harmonic};
use nalgebra::DMatrix;
pub use response_terms::{XcSphere, XcSpheres};
pub use screened::{Screened, SphereKernels, SpinTerms};
use std::{collections::BTreeMap, f64::consts::PI, sync::Arc};

/// The quadrature rules `[radial, polar, azimuthal]` of the spheres around an atom, shared by
/// the setup and its analytic gradient so that the gradient differentiates the rule in use.
pub(crate) const PROJECTION: [usize; 3] = [64, 24, 48];
/// The radial points are per panel: the sphere has a panel edge on every corner of the local
/// potential ([`local_sphere`]).
pub(crate) const LOCAL: [usize; 3] = [64, 32, 64];
pub(crate) const ELECTROSTATIC: [usize; 3] = [50, 24, 48];
pub(crate) const IONIC: [usize; 3] = [48, 24, 48];

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
}
fn long_range(charge: f64, sigma: f64, radius: f64) -> f64 {
    if radius < 1e-12 * sigma {
        -charge * (2. / PI).sqrt() / sigma
    } else {
        -charge * libm::erf(radius / (2f64.sqrt() * sigma)) / radius
    }
}
fn sphere(
    radius: f64,
    panel: f64,
    radial: usize,
    polar: usize,
    azimuthal: usize,
    visit: impl FnMut([f64; 3], f64, f64) -> Result<()>,
) -> Result<()> {
    sphere_panels(radius, &[panel], radial, polar, azimuthal, visit)
}
/// [`sphere`] with one radial panel per gap of `panels` ([`radial_rule_panels`]).
fn sphere_panels(
    radius: f64,
    panels: &[f64],
    radial: usize,
    polar: usize,
    azimuthal: usize,
    mut visit: impl FnMut([f64; 3], f64, f64) -> Result<()>,
) -> Result<()> {
    let nodes = SphereNodes::new(radius, panels, radial, polar, azimuthal)?;
    for piece in 0..SPHERE_PIECES {
        nodes.visit(piece, &mut visit)?;
    }
    Ok(())
}
/// The radial pieces a split sphere is summed in: a fixed count, so that a sum formed piece by
/// piece and added in piece order does not depend on the thread count.
pub(crate) const SPHERE_PIECES: usize = 16;
/// The nodes of [`sphere_panels`], visited one radial piece at a time so that the pieces of one
/// sphere can run on separate workers ([`sphere_pieces`]).
struct SphereNodes {
    radii: Vec<f64>,
    weights: Vec<f64>,
    angular: Vec<([f64; 3], f64)>,
}
impl SphereNodes {
    fn new(
        radius: f64,
        panels: &[f64],
        radial: usize,
        polar: usize,
        azimuthal: usize,
    ) -> Result<Self> {
        let angular = angular_rule(polar, azimuthal)?;
        let (radii, weights) = radial_rule_panels(radius, panels, radial)?;
        Ok(Self {
            radii,
            weights,
            angular,
        })
    }
    /// The radial nodes of piece `piece` of [`SPHERE_PIECES`] (contiguous, in the rule's order).
    fn range(&self, piece: usize) -> std::ops::Range<usize> {
        let n = self.radii.len();
        piece * n / SPHERE_PIECES..(piece + 1) * n / SPHERE_PIECES
    }
    /// `visit(offset, r, weight)` over the points of piece `piece`, radius by radius.
    fn visit(
        &self,
        piece: usize,
        mut visit: impl FnMut([f64; 3], f64, f64) -> Result<()>,
    ) -> Result<()> {
        for node in self.range(piece) {
            let (r, w) = (self.radii[node], self.weights[node]);
            for (u, v) in &self.angular {
                visit(u.map(|x| x * r), r, w * v)?;
            }
        }
        Ok(())
    }
}
/// `piece(a, nodes, p)` for every atom `a` of `atoms` and radial piece `p` of its sphere
/// (`sphere(a)`: radius and panel edges), the pieces of one atom on the context's workers and
/// their results added by `add` in piece order, atom after atom: the sum does not depend on the
/// thread count, and at most [`SPHERE_PIECES`] partial results are held at once. A piece that
/// reserves `piece_bytes` of the context's budget while it runs runs beside only as many others
/// as half of what the budget has left holds (one, the serial route, always).
fn sphere_pieces<T: Send>(
    ctx: &Context,
    atoms: usize,
    [radial, polar, azimuthal]: [usize; 3],
    piece_bytes: usize,
    sphere: impl Fn(usize) -> (f64, Vec<f64>),
    piece: impl Fn(usize, &SphereNodes, usize) -> Result<T> + Sync,
    mut add: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    let room = ctx.memory_limit().saturating_sub(ctx.memory_used()) / 2;
    let lanes = ctx
        .lanes(mandacaru_math::Level::Threads, SPHERE_PIECES)
        .min((room / piece_bytes.max(1)).max(1));
    for a in 0..atoms {
        let (radius, edges) = sphere(a);
        let nodes = SphereNodes::new(radius, &edges, radial, polar, azimuthal)?;
        let parts = ctx.map_tasks(
            mandacaru_math::Level::Threads,
            &mut vec![(); lanes],
            SPHERE_PIECES,
            |_, p| piece(a, &nodes, p),
        )?;
        for part in parts {
            add(a, part)?;
        }
    }
    Ok(())
}
/// One sphere of projectors about an atom: its radius and, per projector, the column it fills,
/// its radial table, `l` and `m` (real harmonics).
struct ProjectorSphere<'a> {
    radius: f64,
    entries: Vec<(usize, &'a Cubic, usize, i32)>,
}

/// The scalar PAW projectors of an atom as spheres: one per channel, of radius
/// `max(channel radius, local radius)`, in channel order.
fn scalar_spheres<'a>(
    species: &'a Species,
    terms: &atom_terms::AtomTerms,
) -> Vec<ProjectorSphere<'a>> {
    species
        .channels
        .iter()
        .enumerate()
        .map(|(index, ch)| ProjectorSphere {
            radius: ch.radius.max(species.local_radius),
            entries: terms
                .projectors
                .iter()
                .enumerate()
                .filter(|(_, p)| p.channel == index)
                .map(|(b, p)| (b, &*ch.projectors[p.radial], p.l, p.m))
                .collect(),
        })
        .collect()
}

/// The quadrature of the projections of one atom, offsets from its center: the projector values
/// of every sphere, already carrying the quadrature weight, one entry per projector (`columns`).
fn projection_points(
    spheres: &[ProjectorSphere<'_>],
    columns: usize,
    mut visit: impl FnMut([f64; 3], &[f64]) -> Result<()>,
) -> Result<()> {
    let mut target = vec![0.; columns];
    for sphere_entry in spheres {
        sphere(
            sphere_entry.radius,
            0.,
            PROJECTION[0],
            PROJECTION[1],
            PROJECTION[2],
            |offset, r, weight| {
                target.fill(0.);
                for &(b, radial, l, m) in &sphere_entry.entries {
                    target[b] = radial.value_slope(r).0 * harmonic(l, m, offset) * weight;
                }
                visit(offset, &target)
            },
        )?;
    }
    Ok(())
}

fn projection(
    ctx: &Context,
    basis: &Basis,
    species: &Species,
    terms: &atom_terms::AtomTerms,
    center: [f64; 3],
) -> Result<DMatrix<f64>> {
    project_spheres(
        ctx,
        basis,
        &scalar_spheres(species, terms),
        terms.projectors.len(),
        center,
    )
}

/// `<chi_mu | p_b>` of every basis function and every projector of `spheres` about `center`
/// (`m x columns`), by the spheres' quadrature.
fn project_spheres(
    ctx: &Context,
    basis: &Basis,
    spheres: &[ProjectorSphere<'_>],
    columns: usize,
    center: [f64; 3],
) -> Result<DMatrix<f64>> {
    let m = basis.orbitals.len();
    let p = columns;
    let _memory = ctx.reserve(
        product(&[m, p, 8, 2])?
            .checked_add(product(&[m, 8, 2])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let mut accumulator = PointAccumulator::new(ctx, m, p)?;
    let mut phi = vec![0.; m];
    let max_radius = spheres.iter().map(|s| s.radius).fold(0.0f64, f64::max);
    let active_orbitals: Vec<(usize, f64)> = basis
        .orbitals
        .iter()
        .enumerate()
        .filter_map(|(i, orbital)| {
            let r_cut = match &orbital.radial {
                mandacaru_basis::Radial::Tabulated(table) => {
                    *table.knots.as_slice().last().unwrap_or(&f64::INFINITY)
                }
                _ => f64::INFINITY,
            };
            let d = distance(center, orbital.center);
            if d <= max_radius + r_cut {
                Some((
                    i,
                    if r_cut.is_finite() {
                        r_cut * r_cut
                    } else {
                        f64::INFINITY
                    },
                ))
            } else {
                None
            }
        })
        .collect();
    projection_points(spheres, p, |offset, target| {
        if target.iter().all(|&t| t == 0.) {
            return Ok(());
        }
        let point = std::array::from_fn(|i| center[i] + offset[i]);
        phi.fill(0.);
        for &(i, support2) in &active_orbitals {
            let orbital = &basis.orbitals[i];
            let r2 = (point[0] - orbital.center[0]).powi(2)
                + (point[1] - orbital.center[1]).powi(2)
                + (point[2] - orbital.center[2]).powi(2);
            if r2 <= support2 {
                phi[i] = orbital.evaluate(point);
            }
        }
        accumulator.push(&phi, target)
    })?;
    let values = accumulator.finish()?;
    Ok(DMatrix::from_column_slice(m, p, values.as_slice()))
}

/// `G[mu, b] = <grad chi_mu | p_b>` (one `m x columns` matrix per axis) of every basis function
/// and every projector of `spheres` about `center`, on the spheres' quadrature: the derivative the
/// ownership identity turns into `dC / dR` (`gradient/projections.rs`).
fn project_sphere_gradients(
    ctx: &Context,
    basis: &Basis,
    spheres: &[ProjectorSphere<'_>],
    columns: usize,
    center: [f64; 3],
) -> Result<[DMatrix<f64>; 3]> {
    let m = basis.orbitals.len();
    let _memory = ctx.reserve(product(&[m, columns, 8, 3])?)?;
    let mut out = [(); 3].map(|_| DMatrix::<f64>::zeros(m, columns));
    let max_radius = spheres.iter().map(|s| s.radius).fold(0.0f64, f64::max);
    let active: Vec<(usize, f64)> = basis
        .orbitals
        .iter()
        .enumerate()
        .filter_map(|(i, orbital)| {
            let r_cut = match &orbital.radial {
                mandacaru_basis::Radial::Tabulated(table) => {
                    *table.knots.as_slice().last().unwrap_or(&f64::INFINITY)
                }
                _ => f64::INFINITY,
            };
            (distance(center, orbital.center) <= max_radius + r_cut).then_some((
                i,
                if r_cut.is_finite() {
                    r_cut * r_cut
                } else {
                    f64::INFINITY
                },
            ))
        })
        .collect();
    projection_points(spheres, columns, |offset, target| {
        let point: [f64; 3] = std::array::from_fn(|i| center[i] + offset[i]);
        for &(i, support2) in &active {
            let orbital = &basis.orbitals[i];
            let r2 = (0..3)
                .map(|k| (point[k] - orbital.center[k]).powi(2))
                .sum::<f64>();
            if r2 > support2 {
                continue;
            }
            let gradient = orbital.gradient(point);
            for (b, &t) in target.iter().enumerate() {
                if t != 0. {
                    for axis in 0..3 {
                        out[axis][(i, b)] += gradient[axis] * t;
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// The spin-orbit projectors of one atom as spheres, with their labels in column order
/// (`l` outer, then `m = -l..l`, then radial index): the layout `models::spin_orbit::channels`
/// reads.
fn spin_orbit_spheres(
    species: &Species,
    atom: usize,
) -> (
    Vec<ProjectorSphere<'_>>,
    Vec<mandacaru_models::spin_orbit::Label>,
) {
    let (mut spheres, mut labels) = (Vec::new(), Vec::new());
    for channel in &species.spin_orbit {
        let mut entries = Vec::new();
        for m in -(channel.l as i32)..=channel.l as i32 {
            for (index, radial) in channel.radials.iter().enumerate() {
                entries.push((labels.len(), radial, channel.l, m));
                labels.push(mandacaru_models::spin_orbit::Label {
                    atom,
                    l: channel.l,
                    m,
                    index,
                });
            }
        }
        spheres.push(ProjectorSphere {
            radius: channel.radius,
            entries,
        });
    }
    (spheres, labels)
}

/// The sphere in which the short-range local potential of a species is integrated: its radius
/// (the Gaussian-filtered compensation tail, the dataset's local radius or the radius past which
/// its potential is its long-range tail) and the radii where its radial integrand has a corner
/// whatever the width: the local radius, the start of the tail, the compensation radius, the
/// projector radius of every channel and the radius of the partial core. A panel edge on each keeps the nodes from sliding across
/// one as the width moves the outer radius (the energy would ripple in the grid spacing).
fn local_sphere(species: &Species, sigma: f64) -> (f64, Vec<f64>) {
    let tail = (0..7701)
        .map(|k| 0.3 + 7.7 * k as f64 / 7700.)
        .rfind(|&r| (species.local(r) + species.charge / r).abs() > 1e-5)
        .map_or(0., |r| r + 0.01);
    let mut edges = vec![species.local_radius, tail, species.compensation_radius];
    edges.extend(species.channels.iter().map(|channel| channel.radius));
    edges.extend(species.nlcc_radius);
    ((6.5 * sigma).max(species.local_radius).max(tail), edges)
}
struct GlobalMultipole {
    atom: usize,
    l: usize,
    m: i32,
    q: DMatrix<f64>,
}
/// Atom-independent PAW tables and one-center contractions owned by a
/// calculator. Geometry-dependent projections and Coulomb terms are rebuilt
/// from these same tables, without returning to a language adapter.
pub struct Setup {
    species: Vec<Species>,
    atoms: Vec<usize>,
    basis: Basis,
    species_terms: Vec<atom_terms::AtomTerms>,
    /// The species-level terms of a screened hybrid, built once per screening.
    screened: std::sync::Mutex<Vec<(f64, Arc<Vec<ScreenedAtom>>)>>,
    hubbard: Option<mandacaru_models::hubbard_request::Request>,
    /// The basis functions that belong to a diffuse shell (flagged `"diffuse"` in the input).
    diffuse: Vec<usize>,
}

/// A function whose norm on the real-space grid falls below `1 - BOX_TOL` of its radial norm is
/// cut by the box.
pub const BOX_TOL: f64 = 1e-4;

/// What the cell of a molecule does to its diffuse functions (`Setup::diffuse_box`).
#[derive(Clone, Debug)]
pub struct DiffuseBox {
    /// `(function, atom, ratio)`: each diffuse function's squared norm sampled on the grid over its
    /// radial norm.
    pub ratios: Vec<(usize, usize, f64)>,
    /// `(atom, largest accepted r_cut, face distance, smallest ratio)` of every atom that carries
    /// diffuse functions: its largest accepted `r_cut` (NaN with none) against the distance (Bohr)
    /// from the atom to the nearest face of the grid.
    pub rows: Vec<(usize, f64, f64, f64)>,
    /// How many functions keep less than `1 - BOX_TOL` of their norm, and the worst one
    /// `(function, atom, ratio)`.
    pub short: usize,
    pub worst: Option<(usize, usize, f64)>,
}

impl Setup {
    /// How many basis functions are diffuse shells.
    pub fn diffuse_functions(&self) -> usize {
        self.diffuse.len()
    }

    /// The box diagnostic of the diffuse functions on `grid`: the check that they fit the cell.
    pub fn diffuse_box(&self, grid: &SpatialGrid, cuts: &[Vec<f64>]) -> Result<DiffuseBox> {
        let dv = grid.index.dv();
        let points = grid.index.points();
        let mut ratios = Vec::with_capacity(self.diffuse.len());
        for &i in &self.diffuse {
            let orbital = &self.basis.orbitals[i];
            let mandacaru_basis::Radial::Tabulated(table) = &orbital.radial else {
                return Err(invalid("a diffuse function is a tabulated radial shell"));
            };
            let radial =
                mandacaru_basis::pao::radial_norm(table.knots.as_slice(), table.values.as_slice());
            let sampled: f64 = (0..points)
                .map(|k| {
                    let v = orbital.evaluate(grid.point(k));
                    v * v
                })
                .sum::<f64>()
                * dv;
            ratios.push((i, orbital.atom, sampled / radial));
        }
        let atoms: std::collections::BTreeSet<usize> = ratios.iter().map(|r| r.1).collect();
        let step = grid.step;
        let rows_of_step: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| step[(i, j)]));
        let mut rows = Vec::new();
        for atom in atoms {
            let first = ratios
                .iter()
                .find(|r| r.1 == atom)
                .map(|r| r.0)
                .unwrap_or(0);
            let face = mandacaru_basis::diffuse::face_distance(
                grid.origin,
                rows_of_step,
                grid.index.shape(),
                self.basis.orbitals[first].center,
            )?;
            let smallest = ratios
                .iter()
                .filter(|r| r.1 == atom)
                .map(|r| r.2)
                .fold(f64::INFINITY, f64::min);
            let r_cut = cuts
                .get(atom)
                .map_or(f64::NAN, |c| c.iter().copied().fold(f64::NAN, f64::max));
            rows.push((atom, r_cut, face, smallest));
        }
        let short = ratios.iter().filter(|r| r.2 < 1. - BOX_TOL).count();
        let worst = ratios
            .iter()
            .filter(|r| r.2 < 1. - BOX_TOL)
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .copied();
        Ok(DiffuseBox {
            ratios,
            rows,
            short,
            worst,
        })
    }
}

impl Setup {
    /// The explicit spin-orbit term of the gradient, `dE_SO / dR_X = Re tr(D_ao dh^SO / dR_X)` per
    /// atom and axis at a fixed AO-frame spinor density `d_ao` (`2m x 2m`). `h^SO = C K C^+`
    /// ([`Self::spin_orbit`]) changes through its projections only, with the ownership identity
    /// `dC[mu, p] / dR_X = (delta_{X, atom(p)} - delta_{X, atom(mu)}) G[mu, p]`,
    /// `G = <grad chi_mu | p>`, so `d tr(D h) = 2 Re tr(D dC K C^+)`. The change of the orthonormal
    /// frame (the overlap) is the overlap term's, with `W` built from the Fock that holds `h^SO`.
    /// Per-atom PAW on-site augmentation electron count $\Delta Q_A = \operatorname{Tr}(C_A D_{\text{raw}} C_A^T q_A)$.
    pub fn atom_augmentation_charges(
        &self,
        projections: &[DMatrix<f64>],
        raw_density: &DMatrix<f64>,
    ) -> Vec<f64> {
        self.atoms
            .iter()
            .enumerate()
            .map(|(atom, &species_index)| {
                let c = &projections[atom];
                let q = &self.species_terms[species_index].overlap;
                let projected = c.transpose() * raw_density * c;
                projected.component_mul(q).sum()
            })
            .collect()
    }
    pub fn spin_orbit_gradient(
        &self,
        ctx: &Context,
        positions: &[[f64; 3]],
        d_ao: &DMatrix<num_complex::Complex64>,
    ) -> Result<Vec<[f64; 3]>> {
        use mandacaru_models::{spin_orbit::channels, spin_orbit::pair, spin_orbit::Projectors};
        use num_complex::Complex64 as C64;
        let (m, atoms) = (self.basis.orbitals.len(), self.atoms.len());
        if positions.len() != atoms || d_ao.shape() != (2 * m, 2 * m) {
            return Err(invalid(
                "one position per atom and a 2m x 2m AO-frame spinor density",
            ));
        }
        let basis = self.basis_at(ctx, positions)?;
        let mut out = vec![[0.; 3]; atoms];
        let (mut values, mut slopes, mut labels, mut owners, mut couplings) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            BTreeMap::new(),
        );
        for (atom, &s) in self.atoms.iter().enumerate() {
            let species = &self.species[s];
            if species.spin_orbit.is_empty() {
                continue;
            }
            let (spheres, own) = spin_orbit_spheres(species, atom);
            values.push(project_spheres(
                ctx,
                &basis,
                &spheres,
                own.len(),
                positions[atom],
            )?);
            slopes.push(project_sphere_gradients(
                ctx,
                &basis,
                &spheres,
                own.len(),
                positions[atom],
            )?);
            owners.extend(std::iter::repeat_n(atom, own.len()));
            labels.extend(own);
            for channel in &species.spin_orbit {
                couplings.insert((atom, channel.l), channel.coupling.clone());
            }
        }
        if labels.is_empty() {
            return Ok(out);
        }
        let count = labels.len();
        let stack = |blocks: &[DMatrix<f64>]| -> Vec<C64> {
            let mut c = vec![C64::new(0., 0.); m * count];
            let mut column = 0;
            for block in blocks {
                for j in 0..block.ncols() {
                    for i in 0..m {
                        c[i * count + column + j] = C64::new(block[(i, j)], 0.);
                    }
                }
                column += block.ncols();
            }
            c
        };
        let c = stack(&values);
        let found = channels(ctx, &labels, &couplings, true)?;
        let row_owner: Vec<usize> = basis.orbitals.iter().map(|orbital| orbital.atom).collect();
        for axis in 0..3 {
            let g: Vec<DMatrix<f64>> = slopes.iter().map(|s| s[axis].clone()).collect();
            let g = stack(&g);
            for x in 0..atoms {
                // dC_X = (columns of X's projectors) G - (rows of X's functions) G.
                let mut dc = vec![C64::new(0., 0.); m * count];
                for mu in 0..m {
                    for p in 0..count {
                        let sign = f64::from(u8::from(owners[p] == x))
                            - f64::from(u8::from(row_owner[mu] == x));
                        if sign != 0. {
                            dc[mu * count + p] = g[mu * count + p] * sign;
                        }
                    }
                }
                if dc.iter().all(|v| *v == C64::new(0., 0.)) {
                    continue;
                }
                let x_matrix = pair(
                    ctx,
                    Projectors {
                        left: &dc,
                        right: &c,
                        rows: m,
                        columns: m,
                        count,
                    },
                    &found,
                    false,
                )?;
                let x_matrix = DMatrix::from_row_slice(2 * m, 2 * m, x_matrix.as_slice());
                out[x][axis] = 2. * (d_ao * x_matrix).trace().re;
            }
        }
        Ok(out)
    }

    /// The setup's basis with every function on its atom at `positions`. A setup is shared by
    /// every geometry continued from it (`at_geometry`), so its stored `basis` keeps the centers of
    /// the geometry it was built at; a geometry-dependent term must place the functions itself.
    fn basis_at(&self, ctx: &Context, positions: &[[f64; 3]]) -> Result<Basis> {
        let mut orbitals = self.basis.orbitals.clone();
        for orbital in &mut orbitals {
            orbital.center = positions[orbital.atom];
        }
        Basis::from_orbitals(ctx, orbitals)
    }

    /// Whether any species carries a spin-orbit term (only spinor Kohn-Sham can hold it).
    pub fn has_spin_orbit(&self) -> bool {
        self.species.iter().any(|s| !s.spin_orbit.is_empty())
    }

    /// The PAW spin-orbit term of the molecule at `positions`, `h^SO` (`2m x 2m`, alpha block
    /// first) in the basis of the setup's functions: `models::spin_orbit::pair` on the projections
    /// of the basis on every atom's spin-orbit projectors, real harmonics. `None` when no species
    /// carries a spin-orbit term (a scalar-relativistic molecule, or one built without spin-orbit).
    pub fn spin_orbit(
        &self,
        ctx: &Context,
        positions: &[[f64; 3]],
    ) -> Result<Option<DMatrix<num_complex::Complex64>>> {
        use mandacaru_models::{spin_orbit::channels, spin_orbit::pair, spin_orbit::Projectors};
        if positions.len() != self.atoms.len() {
            return Err(invalid("one position per atom of the setup"));
        }
        let m = self.basis.orbitals.len();
        let basis = self.basis_at(ctx, positions)?;
        let (mut blocks, mut labels, mut couplings) = (Vec::new(), Vec::new(), BTreeMap::new());
        for (atom, &s) in self.atoms.iter().enumerate() {
            let species = &self.species[s];
            if species.spin_orbit.is_empty() {
                continue;
            }
            let (spheres, own) = spin_orbit_spheres(species, atom);
            blocks.push(project_spheres(
                ctx,
                &basis,
                &spheres,
                own.len(),
                positions[atom],
            )?);
            labels.extend(own);
            for channel in &species.spin_orbit {
                couplings.insert((atom, channel.l), channel.coupling.clone());
            }
        }
        if labels.is_empty() {
            return Ok(None);
        }
        let count = labels.len();
        let mut c = ctx.allocate::<num_complex::Complex64>(product(&[m, count])?)?;
        let mut column = 0;
        for block in &blocks {
            for j in 0..block.ncols() {
                for i in 0..m {
                    c.as_mut_slice()[i * count + column + j] =
                        num_complex::Complex64::new(block[(i, j)], 0.);
                }
            }
            column += block.ncols();
        }
        let found = channels(ctx, &labels, &couplings, true)?;
        let h = pair(
            ctx,
            Projectors {
                left: c.as_slice(),
                right: c.as_slice(),
                rows: m,
                columns: m,
                count,
            },
            &found,
            true,
        )?;
        Ok(Some(DMatrix::from_row_slice(2 * m, 2 * m, h.as_slice())))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build(
    ctx: &Context,
    geometry: Geometry,
    grid: SpatialGrid,
    metadata: &str,
    mut arrays: Arrays,
    kinetic: &str,
    tolerance: f64,
    precision: Precision,
) -> Result<MolecularIntegrals> {
    let metadata: serde_json::Value =
        serde_json::from_str(metadata).map_err(|e| invalid(e.to_string()))?;
    if metadata["format"] != "molecular-paw-input" || metadata["version"] != 1 {
        return Err(invalid("unsupported molecular PAW input"));
    }
    if metadata["length_unit"] != "bohr" || metadata["energy_unit"] != "Ha" {
        return Err(invalid("native PAW input must use Bohr and Hartree"));
    }
    if grid.periodic || geometry.pbc().iter().any(|v| *v) {
        return Err(invalid(
            "isolated PAW integrals need nonperiodic geometry and grid",
        ));
    }
    let raw = match metadata["projector_basis"].as_str() {
        Some("raw") => true,
        Some("dual") => false,
        _ => return Err(invalid("PAW projector basis must be raw or dual")),
    };
    // A molecule for spinor Kohn-Sham keeps its datasets' spin-orbit terms; every other one refuses
    // them (`Species::from_dataset`).
    let allow_spin_orbit = metadata
        .get("spin_orbit")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let hubbard = match metadata.get("hubbard") {
        Some(serde_json::Value::String(s)) => {
            Some(mandacaru_models::hubbard_request::Request::parse(s)?)
        }
        None | Some(serde_json::Value::Null) => None,
        Some(other) => {
            return Err(invalid(format!(
                "the 'hubbard' metadata must be the JSON text of the hubbard_u mapping, got {other}"
            )))
        }
    };
    let species = metadata["species"]
        .as_array()
        .ok_or_else(|| invalid("missing PAW species"))?
        .iter()
        .map(|s| {
            if let Some(file) = s.get("file").and_then(|f| f.as_str()) {
                let ds = mandacaru_paw::record::PawDataset::read(ctx, std::path::Path::new(file))?;
                Species::from_dataset(ctx, &ds, raw, allow_spin_orbit)
            } else if let Some(text) = s.get("record").and_then(|t| t.as_str()) {
                // The dataset as its record: the payload text here, the radial tables among the
                // arrays under the entry's `tables` prefix (`<prefix><column>`).
                let prefix = s["tables"]
                    .as_str()
                    .ok_or_else(|| invalid("a PAW record species needs its tables prefix"))?;
                let names: Vec<String> = arrays
                    .keys()
                    .filter(|k| k.starts_with(prefix))
                    .cloned()
                    .collect();
                let columns = names
                    .into_iter()
                    .filter_map(|k| {
                        arrays
                            .remove(&k)
                            .map(|v| (k[prefix.len()..].to_string(), v))
                    })
                    .collect();
                let ds = mandacaru_paw::record::PawDataset::from_parts(ctx, text, columns)?;
                Species::from_dataset(ctx, &ds, raw, allow_spin_orbit)
            } else {
                Species::parse_with_options(ctx, s, &mut arrays, raw, false)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let atoms = metadata["atoms"]
        .as_array()
        .filter(|v| v.len() == geometry.numbers().len())
        .ok_or_else(|| invalid("PAW atom count disagrees with geometry"))?
        .iter()
        .map(count)
        .collect::<Result<Vec<_>>>()?;
    if atoms.iter().any(|&i| i >= species.len()) {
        return Err(invalid("invalid PAW species index"));
    }
    if atoms
        .iter()
        .enumerate()
        .any(|(a, &s)| species[s].atomic_number != geometry.numbers()[a])
    {
        return Err(invalid("PAW dataset atomic numbers disagree with geometry"));
    }
    let mut orbitals = Vec::new();
    let mut diffuse = Vec::new();
    let mut cache = BTreeMap::<String, Arc<Cubic>>::new();
    for entry in metadata["basis"]
        .as_array()
        .ok_or_else(|| invalid("missing PAW basis tables"))?
    {
        let atom = count(&entry["atom"])?;
        let l = count(&entry["l"])?;
        let m = entry["m"]
            .as_i64()
            .and_then(|i| i32::try_from(i).ok())
            .ok_or_else(|| invalid("invalid PAW magnetic quantum number"))?;
        if atom >= atoms.len() {
            return Err(invalid("basis atom outside geometry"));
        }
        let key = entry["values"]
            .as_str()
            .ok_or_else(|| invalid("basis values need an array key"))?
            .to_owned();
        let radial = if let Some(radial) = cache.get(&key) {
            radial.clone()
        } else {
            let r = table(&mut arrays, &entry["r"])?;
            let values = table(&mut arrays, &entry["values"])?;
            if r.as_slice().first().is_none_or(|r| *r < 0.) {
                return Err(invalid("basis radii must be nonnegative"));
            }
            let radial = Arc::new(Cubic::new(ctx, r, values)?);
            cache.insert(key, radial.clone());
            radial
        };
        if entry["diffuse"].as_bool() == Some(true) {
            diffuse.push(orbitals.len());
        }
        orbitals.push(Orbital {
            atom,
            l,
            m,
            center: geometry.positions()[atom],
            radial: Radial::Tabulated(radial),
        });
    }
    let basis = Basis::from_orbitals(ctx, orbitals)?;
    let species_terms = species
        .iter()
        .map(|s| atom_terms::build(ctx, s))
        .collect::<Result<Vec<_>>>()?;
    let setup = Arc::new(Setup {
        species,
        atoms,
        basis,
        species_terms,
        screened: std::sync::Mutex::new(Vec::new()),
        hubbard,
        diffuse,
    });
    setup.at_geometry(ctx, geometry, grid, kinetic, tolerance, precision)
}
impl Setup {
    pub fn at_geometry(
        self: &Arc<Self>,
        ctx: &Context,
        geometry: Geometry,
        grid: SpatialGrid,
        kinetic: &str,
        tolerance: f64,
        precision: Precision,
    ) -> Result<MolecularIntegrals> {
        if geometry.numbers().len() != self.atoms.len()
            || self
                .atoms
                .iter()
                .enumerate()
                .any(|(a, &s)| self.species[s].atomic_number != geometry.numbers()[a])
            || grid.periodic
            || geometry.pbc().iter().any(|v| *v)
        {
            return Err(invalid(
                "PAW setup needs the same isolated atomic composition",
            ));
        }
        let basis = self.basis_at(ctx, geometry.positions())?;
        let species = &self.species;
        let atoms = &self.atoms;
        let species_terms = &self.species_terms;
        let m = basis.orbitals.len();
        let g = grid.index.points();
        let c = if atoms.len() <= 1 || ctx.width() <= 1 {
            atoms
                .iter()
                .enumerate()
                .map(|(a, &s)| {
                    projection(
                        ctx,
                        &basis,
                        &species[s],
                        &species_terms[s],
                        geometry.positions()[a],
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let basis_ref = &basis;
            let geom_ref = &geometry;
            ctx.run(|| {
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(atoms.len());
                    for (a, &s) in atoms.iter().enumerate() {
                        let sp = &species[s];
                        let st = &species_terms[s];
                        let pos = geom_ref.positions()[a];
                        handles.push(mandacaru_kernels::runtime::spawn(scope, move || {
                            projection(ctx, basis_ref, sp, st, pos)
                        }));
                    }
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
                        .collect::<Result<Vec<_>>>()
                })
            })?
        };
        let mut multipoles = Vec::new();
        for (a, &s) in atoms.iter().enumerate() {
            for ch in &species_terms[s].multipoles {
                multipoles.push(GlobalMultipole {
                    atom: a,
                    l: ch.l,
                    m: ch.m,
                    q: &c[a] * &ch.block * c[a].transpose(),
                });
            }
        }
        let nch = multipoles.len();
        // What the leaves hold: a frame per atom and a core per one-center leaf, then at most
        // `2 nch` dense matrices (the factors of the coupled compensation problem), and four
        // matrices of scratch.
        let mut held = product(&[2 * nch + 4, m, m, 8])?;
        for (a, &s) in atoms.iter().enumerate() {
            let r = c[a].ncols();
            held = held
                .checked_add(product(&[
                    m * r + species_terms[s].factors.len() * r * r,
                    8,
                ])?)
                .ok_or(mandacaru_math::Error::Overflow)?;
        }
        let memory = ctx.reserve(held)?;
        let _workspace = ctx.reserve(
            product(&[nch, m, m, 8, 5])?
                .checked_add(product(&[nch, nch, 8, 12])?)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let mut overlap = DMatrix::zeros(m, m);
        let mut v = DMatrix::zeros(m, m);
        let mut ks_difference = DMatrix::zeros(m, m);
        // The one-center leaves `C_a K C_a^T` stay a frame per atom and a core per leaf.
        let frames: Vec<Arc<DMatrix<f64>>> = c.iter().map(|c| Arc::new(c.clone())).collect();
        let mut leaves: Vec<(f64, Leaf)> = Vec::new();
        for (a, &s) in atoms.iter().enumerate() {
            let terms = &species_terms[s];
            overlap += &c[a] * &terms.overlap * c[a].transpose();
            v += &c[a] * &terms.coupling * c[a].transpose();
            ks_difference += &c[a] * &terms.ks_difference * c[a].transpose();
            for (factor, &weight) in terms.factors.iter().zip(&terms.weights) {
                leaves.push((weight, Leaf::centered(frames[a].clone(), factor.clone())?));
            }
        }
        let sigma = 1.4 * grid.spacings().into_iter().fold(0., f64::max);
        let mut external = ctx.allocate::<f64>(g)?;
        let workers = ctx.width().max(1).min(g.max(1));
        if workers <= 1 {
            for k in 0..g {
                external.as_mut_slice()[k] = atoms
                    .iter()
                    .enumerate()
                    .map(|(a, &s)| {
                        long_range(
                            species[s].charge,
                            sigma,
                            distance(grid.point(k), geometry.positions()[a]),
                        )
                    })
                    .sum();
            }
        } else {
            let chunk = g.div_ceil(workers);
            let ext_slice = external.as_mut_slice();
            let grid_ref = &grid;
            let geom_ref = &geometry;
            let species_ref = species;
            let atoms_ref = atoms;
            ctx.run(|| {
                std::thread::scope(|scope| {
                    for (w, part) in ext_slice.chunks_mut(chunk).enumerate() {
                        let start = w * chunk;
                        mandacaru_kernels::runtime::spawn(scope, move || {
                            for (i, val) in part.iter_mut().enumerate() {
                                let k = start + i;
                                *val = atoms_ref
                                    .iter()
                                    .enumerate()
                                    .map(|(a, &s)| {
                                        long_range(
                                            species_ref[s].charge,
                                            sigma,
                                            distance(grid_ref.point(k), geom_ref.positions()[a]),
                                        )
                                    })
                                    .sum();
                            }
                        });
                    }
                });
            });
        }
        // One accumulator per radial piece of each atom's sphere, the partial matrices added in
        // piece order, atom after atom ([`sphere_pieces`]): every route forms and adds the same
        // partials, so the matrix does not depend on the thread count.
        let active_of = |a: usize, radius: f64| -> Vec<(usize, f64)> {
            let pos = geometry.positions()[a];
            basis
                .orbitals
                .iter()
                .enumerate()
                .filter_map(|(i, orbital)| {
                    let r_cut = match &orbital.radial {
                        mandacaru_basis::Radial::Tabulated(table) => {
                            *table.knots.as_slice().last().unwrap_or(&f64::INFINITY)
                        }
                        _ => f64::INFINITY,
                    };
                    let d = distance(pos, orbital.center);
                    if d <= radius + r_cut {
                        Some((
                            i,
                            if r_cut.is_finite() {
                                r_cut * r_cut
                            } else {
                                f64::INFINITY
                            },
                        ))
                    } else {
                        None
                    }
                })
                .collect()
        };
        let local_piece =
            |a: usize, nodes: &SphereNodes, piece: usize| -> Result<mandacaru_math::Buffer<f64>> {
                let sp = &species[atoms[a]];
                let pos = geometry.positions()[a];
                let active_orbitals = active_of(a, local_sphere(sp, sigma).0);
                let mut phi = vec![0.; m];
                let mut weighted = vec![0.; m];
                let mut local = PointAccumulator::new(ctx, m, m)?;
                // `g(r)` is radial: formed once per radius, not once per direction.
                let mut radial = (f64::NAN, 0.);
                nodes.visit(piece, |offset, r, weight| {
                    if r != radial.0 {
                        radial = (r, sp.local(r) - long_range(sp.charge, sigma, r));
                    }
                    let g_r = radial.1;
                    if g_r.abs() < 1e-15 {
                        return Ok(());
                    }
                    let weight = weight * g_r;
                    let point = std::array::from_fn(|i| pos[i] + offset[i]);
                    phi.fill(0.);
                    for &(i, support2) in &active_orbitals {
                        let orbital = &basis.orbitals[i];
                        let r2 = (point[0] - orbital.center[0]).powi(2)
                            + (point[1] - orbital.center[1]).powi(2)
                            + (point[2] - orbital.center[2]).powi(2);
                        if r2 <= support2 {
                            phi[i] = orbital.evaluate(point);
                        }
                    }
                    for &(i, _) in &active_orbitals {
                        weighted[i] = weight * phi[i];
                    }
                    local.push(&phi, &weighted)
                })?;
                local.finish()
            };
        let mut values = ctx.allocate::<f64>(m * m)?;
        sphere_pieces(
            ctx,
            atoms.len(),
            LOCAL,
            // A piece's `PointAccumulator`: two tiles of 2048 points and the matrix.
            product(&[m, 2 * 2048 + m, 8])?,
            |a| local_sphere(&species[atoms[a]], sigma),
            local_piece,
            |_, partial| {
                for (tot, val) in values.as_mut_slice().iter_mut().zip(partial.as_slice()) {
                    *tot += val;
                }
                Ok(())
            },
        )?;
        v += DMatrix::from_column_slice(m, m, values.as_slice());
        drop(values);
        // The stack is built once, in the calculation's precision, and handed
        // to the integrals below; the projector and its field scratch end with
        // this block.
        let samples = basis.sample(ctx, &grid, precision)?;
        // Cross-term `ws[a] = int phi_i phi_j V_a(r - R_A) dr`: evaluated on the spatial grid
        // rather than atom-centered quadratures because `phi_i phi_j` spans two-center products
        // against long-range multipole potentials `V_a` (`~1/r^(L+1)`). It carries ~1-2% (H2) to
        // ~15-26% (O2, H2O, CO) of the fixed-grid egg-box ripple, converges monotonically with grid
        // spacing, and is differentiated consistently in `compensation_center` + `compensation_basis`
        // (`crates/mandacaru-core/tests/paw_audit.rs`).
        let mut ws = vec![DMatrix::zeros(m, m); nch];
        mandacaru_math::with_rows!(samples.rows(), |stored| {
            let mut projector = if m >= 16 {
                Some(mandacaru_math::projection::RealProjector::new(
                    ctx, stored, m, g,
                )?)
            } else {
                None
            };
            let mut field = ctx.allocate::<f64>(g)?;
            let workers = ctx.width().max(1).min(g.max(1));
            let chunk = g.div_ceil(workers);
            for (a, ch) in multipoles.iter().enumerate() {
                let sp = &species[atoms[ch.atom]];
                let ch_atom_pos = geometry.positions()[ch.atom];
                let dv = grid.index.dv();
                let field_slice = field.as_mut_slice();
                if workers <= 1 {
                    for k in 0..g {
                        let offset = std::array::from_fn(|i| grid.point(k)[i] - ch_atom_pos[i]);
                        field_slice[k] = shape_potential_at(
                            distance(offset, [0.; 3]),
                            sp.compensation_radius,
                            ch.l,
                        ) * harmonic(ch.l, ch.m, offset)
                            * dv;
                    }
                } else {
                    let grid_ref = &grid;
                    ctx.run(|| {
                        std::thread::scope(|scope| {
                            for (w, part) in field_slice.chunks_mut(chunk).enumerate() {
                                let start = w * chunk;
                                mandacaru_kernels::runtime::spawn(scope, move || {
                                    for (i, val) in part.iter_mut().enumerate() {
                                        let k = start + i;
                                        let offset = std::array::from_fn(|dim| {
                                            grid_ref.point(k)[dim] - ch_atom_pos[dim]
                                        });
                                        *val = shape_potential_at(
                                            distance(offset, [0.; 3]),
                                            sp.compensation_radius,
                                            ch.l,
                                        ) * harmonic(ch.l, ch.m, offset)
                                            * dv;
                                    }
                                });
                            }
                        });
                    });
                }
                if let Some(projector) = projector.as_mut() {
                    ws[a]
                        .as_mut_slice()
                        .copy_from_slice(projector.project(field.as_slice())?);
                } else {
                    for i in 0..m {
                        for j in 0..m {
                            for k in 0..g {
                                ws[a][(i, j)] += field_slice[k]
                                    * stored[i * g + k].widen()
                                    * stored[j * g + k].widen();
                            }
                        }
                    }
                }
            }
        });
        let mut total_ionic = vec![0.; nch];
        // As for the local matrix: one accumulator per atom, the partials added in atom order.
        let electrostatic_of = |b: usize| -> Result<(mandacaru_math::Buffer<f64>, Vec<f64>)> {
            let sp = &species[atoms[b]];
            let pos = geometry.positions()[b];
            let mut electrostatic = PointAccumulator::new(ctx, nch, nch)?;
            let mut potentials = vec![0.; nch];
            let mut densities = vec![0.; nch];
            let mut ionic = vec![0.; nch];
            sphere(
                sp.compensation_radius,
                0.,
                ELECTROSTATIC[0],
                ELECTROSTATIC[1],
                ELECTROSTATIC[2],
                |offset, r, weight| {
                    let point: [f64; 3] = std::array::from_fn(|i| pos[i] + offset[i]);
                    for (i, ci) in multipoles.iter().enumerate() {
                        let delta =
                            std::array::from_fn(|k| point[k] - geometry.positions()[ci.atom][k]);
                        potentials[i] = shape_potential_at(
                            distance(delta, [0.; 3]),
                            species[atoms[ci.atom]].compensation_radius,
                            ci.l,
                        ) * harmonic(ci.l, ci.m, delta);
                    }
                    densities.fill(0.);
                    for (j, cj) in multipoles.iter().enumerate().filter(|(_, ch)| ch.atom == b) {
                        densities[j] = shape_at(r, sp.compensation_radius, cj.l)
                            * harmonic(cj.l, cj.m, offset)
                            * weight;
                    }
                    electrostatic.push(&potentials, &densities)
                },
            )?;
            sphere(
                sp.compensation_radius,
                0.,
                IONIC[0],
                IONIC[1],
                IONIC[2],
                |offset, r, weight| {
                    let point = std::array::from_fn(|i| pos[i] + offset[i]);
                    let value: f64 = atoms
                        .iter()
                        .enumerate()
                        .filter(|(a, _)| *a != b)
                        .map(|(a, &s)| species[s].local(distance(point, geometry.positions()[a])))
                        .sum();
                    for (i, ch) in multipoles.iter().enumerate().filter(|(_, ch)| ch.atom == b) {
                        ionic[i] += weight
                            * value
                            * shape_at(r, sp.compensation_radius, ch.l)
                            * harmonic(ch.l, ch.m, offset);
                    }
                    Ok(())
                },
            )?;
            Ok((electrostatic.finish()?, ionic))
        };
        let partials: Vec<Result<(mandacaru_math::Buffer<f64>, Vec<f64>)>> = if atoms.len() <= 1
            || ctx.width() <= 1
        {
            (0..atoms.len()).map(&electrostatic_of).collect()
        } else {
            let electrostatic_of = &electrostatic_of;
            ctx.run(|| {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..atoms.len())
                        .map(|b| {
                            mandacaru_kernels::runtime::spawn(scope, move || electrostatic_of(b))
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)))
                        .collect()
                })
            })
        };
        let mut u = DMatrix::zeros(nch, nch);
        let mut ionic = vec![0.; nch];
        for partial in partials {
            let (values, ion) = partial?;
            u += DMatrix::from_column_slice(nch, nch, values.as_slice());
            for (tot, val) in ionic.iter_mut().zip(&ion) {
                *tot += val;
            }
        }
        for (i, (ch, &value)) in multipoles.iter().zip(&ionic).enumerate() {
            v += &ch.q * value;
            total_ionic[i] += value;
        }
        if nch > 0 {
            let coupled = DMatrix::from_fn(2 * nch, 2 * nch, |a, b| {
                if a < nch && b < nch {
                    0.5 * (u[(a, b)] + u[(b, a)])
                } else if a.abs_diff(b) == nch {
                    1.
                } else {
                    0.
                }
            });
            let (values, vectors) = real_eigen(coupled)?;
            for (k, weight) in values.into_iter().enumerate() {
                if weight == 0. {
                    continue;
                }
                let mut factor = DMatrix::zeros(m, m);
                for a in 0..nch {
                    factor += &multipoles[a].q * vectors[(a, k)] + &ws[a] * vectors[(a + nch, k)];
                }
                leaves.push((weight, Leaf::dense(factor)));
            }
        }
        let pairs = PairCorrection::new(leaves, memory)?;
        let charges: Vec<_> = atoms.iter().map(|&s| species[s].charge).collect();
        let count: f64 = charges.iter().sum();
        if count.fract().abs() > 1e-8 || count > usize::MAX as f64 {
            return Err(invalid("PAW valence electron count must be integral"));
        }
        // A request the molecule cannot carry raises here, by name; it never runs as plain DFT.
        let hubbard = self
            .hubbard
            .as_ref()
            .map(|request| hubbard::build(request, species, species_terms, atoms, &geometry, &c, m))
            .transpose()?;
        let corrections = MolecularCorrections {
            dft: Some(PawKohnSham {
                one: ks_difference,
                // The dense leaves of `pairs`, the same matrices: held once.
                pairs: pairs.dense_part(ctx.reserve(0)?),
                core: {
                    let mut core = ctx.allocate::<f64>(g)?;
                    let shape = grid.index.shape();
                    let [_, ny, nz] = shape;
                    let inv_step = grid
                        .step
                        .try_inverse()
                        .unwrap_or(nalgebra::Matrix3::identity());
                    let row_norms = [
                        (inv_step[(0, 0)].powi(2)
                            + inv_step[(0, 1)].powi(2)
                            + inv_step[(0, 2)].powi(2))
                        .sqrt(),
                        (inv_step[(1, 0)].powi(2)
                            + inv_step[(1, 1)].powi(2)
                            + inv_step[(1, 2)].powi(2))
                        .sqrt(),
                        (inv_step[(2, 0)].powi(2)
                            + inv_step[(2, 1)].powi(2)
                            + inv_step[(2, 2)].powi(2))
                        .sqrt(),
                    ];
                    for (a, &s) in atoms.iter().enumerate() {
                        let radial = &species[s].xc_core;
                        let r_cut = *radial.knots.as_slice().last().unwrap_or(&0.0);
                        if r_cut <= 0. {
                            continue;
                        }
                        let center = geometry.positions()[a];
                        let c_center = inv_step
                            * (nalgebra::Vector3::from(center)
                                - nalgebra::Vector3::from(grid.origin));
                        let mut min_idx = [0; 3];
                        let mut max_idx = [0; 3];
                        let mut inside = true;
                        for d in 0..3 {
                            let delta = r_cut * row_norms[d];
                            let mn = ((c_center[d] - delta).floor() as isize).max(0) as usize;
                            let mx = (c_center[d] + delta).ceil() as isize;
                            if mx < 0 {
                                inside = false;
                                break;
                            }
                            let mx = (mx as usize).min(shape[d] - 1);
                            if mn > mx {
                                inside = false;
                                break;
                            }
                            min_idx[d] = mn;
                            max_idx[d] = mx;
                        }
                        if !inside {
                            continue;
                        }
                        for ix in min_idx[0]..=max_idx[0] {
                            for iy in min_idx[1]..=max_idx[1] {
                                let base = (ix * ny + iy) * nz;
                                for iz in min_idx[2]..=max_idx[2] {
                                    let k = base + iz;
                                    let r = distance(grid.point(k), center);
                                    if r <= r_cut {
                                        core.as_mut_slice()[k] +=
                                            radial.value_slope_regular(r, 0).0.max(0.);
                                    }
                                }
                            }
                        }
                    }
                    core
                },
                core_tau: {
                    let mut tau = ctx.allocate::<f64>(g)?;
                    let shape = grid.index.shape();
                    let [_, ny, nz] = shape;
                    let inv_step = grid
                        .step
                        .try_inverse()
                        .unwrap_or(nalgebra::Matrix3::identity());
                    let row_norms = [
                        (inv_step[(0, 0)].powi(2)
                            + inv_step[(0, 1)].powi(2)
                            + inv_step[(0, 2)].powi(2))
                        .sqrt(),
                        (inv_step[(1, 0)].powi(2)
                            + inv_step[(1, 1)].powi(2)
                            + inv_step[(1, 2)].powi(2))
                        .sqrt(),
                        (inv_step[(2, 0)].powi(2)
                            + inv_step[(2, 1)].powi(2)
                            + inv_step[(2, 2)].powi(2))
                        .sqrt(),
                    ];
                    for (a, &s) in atoms.iter().enumerate() {
                        let radial = &species[s].xc_core_tau;
                        let r_cut = *radial.knots.as_slice().last().unwrap_or(&0.0);
                        if r_cut <= 0. {
                            continue;
                        }
                        let center = geometry.positions()[a];
                        let c_center = inv_step
                            * (nalgebra::Vector3::from(center)
                                - nalgebra::Vector3::from(grid.origin));
                        let mut min_idx = [0; 3];
                        let mut max_idx = [0; 3];
                        let mut inside = true;
                        for d in 0..3 {
                            let delta = r_cut * row_norms[d];
                            let mn = ((c_center[d] - delta).floor() as isize).max(0) as usize;
                            let mx = (c_center[d] + delta).ceil() as isize;
                            if mx < 0 {
                                inside = false;
                                break;
                            }
                            let mx = (mx as usize).min(shape[d] - 1);
                            if mn > mx {
                                inside = false;
                                break;
                            }
                            min_idx[d] = mn;
                            max_idx[d] = mx;
                        }
                        if !inside {
                            continue;
                        }
                        for ix in min_idx[0]..=max_idx[0] {
                            for iy in min_idx[1]..=max_idx[1] {
                                let base = (ix * ny + iy) * nz;
                                for iz in min_idx[2]..=max_idx[2] {
                                    let k = base + iz;
                                    let r = distance(grid.point(k), center);
                                    if r <= r_cut {
                                        tau.as_mut_slice()[k] +=
                                            radial.value_slope_regular(r, 0).0.max(0.);
                                    }
                                }
                            }
                        }
                    }
                    tau
                },
                constant: atoms.iter().map(|&s| species[s].dft_constant).sum(),
                relativistic_exchange: species.iter().any(|s| s.relativistic_exchange),
                memory: ctx.reserve(product(&[m, m, 8])?)?,
            }),
            external,
            overlap,
            potential: v,
            pairs: Arc::new(pairs),
            charges,
            electrons: count.round() as usize,
            core_refusal: species.iter().find_map(|s| s.core_refusal.clone()),
            hybrid_core_supported: species.iter().all(|s| s.hybrid_core_supported),
            hubbard,
            projections: Some(c),
            electrostatic: Some(u),
            ionic: Some(total_ionic),
        };
        let mut integrals = MolecularIntegrals::from_basis(
            ctx,
            geometry,
            grid,
            basis,
            samples,
            kinetic,
            Some(tolerance),
            Some(corrections),
        )?;
        integrals.paw_setup = Some(self.clone());
        Ok(integrals)
    }
}
