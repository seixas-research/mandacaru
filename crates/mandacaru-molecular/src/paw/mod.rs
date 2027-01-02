//! Isolated PAW-LCAO integrals with exact valence one-center interactions.
//! Dataset decoding and basis recipes are outside this numerical boundary.
pub mod gradient;
pub(super) mod hubbard;
pub mod nao_gate;
mod pieces;
mod response_terms;
mod screened;
use super::invalid;
use crate::{integrals::MolecularCorrections, integrals::PawKohnSham, MolecularIntegrals};
use mandacaru_basis::{Basis, Orbital, Radial, RadialMemo};
use mandacaru_math::{
    linalg::real_eigen, product, projection::PointAccumulator, projection::Series, smearing::Erfc,
    spline::Cubic, storage::Precision, storage::RealSamples, storage::Sample, Context, Geometry,
    Real, Result, SpatialGrid,
};
use mandacaru_paw::atom_terms;
pub use mandacaru_paw::data::Arrays;
use mandacaru_paw::pair_tables::harmonic;
use mandacaru_paw::screened_atom::ScreenedAtom;
use mandacaru_paw::{data::count, data::table, data::Species};
use mandacaru_paw::{multipole::shape_at, multipole::shape_potential_at_in};
use mandacaru_paw::{pair_leaves::Leaf, pair_leaves::PairCorrection};
use nalgebra::DMatrix;
use pieces::{sphere_pieces, PieceBytes, SphereNodes, SPHERE_PIECES};
pub use response_terms::{XcSphere, XcSpheres};
pub use screened::{Screened, SphereKernels, SpinTerms, VectorSphereKernels};
use std::{collections::BTreeMap, f64::consts::PI, sync::Arc};

/// The quadrature rules `[radial, polar, azimuthal]` of the spheres around an atom, shared by
/// the setup and its analytic gradient so that the gradient differentiates the rule in use.
pub(crate) const PROJECTION: [usize; 3] = [64, 24, 48];
/// The radial points are per panel: the sphere has a panel edge on every corner of the local
/// potential ([`local_sphere`]).
pub(crate) const LOCAL: [usize; 3] = [64, 32, 64];
pub(crate) const ELECTROSTATIC: [usize; 3] = [50, 24, 48];
pub(crate) const IONIC: [usize; 3] = [48, 24, 48];

/// A field of `len` points in the scalar of the stored `stack` it is projected with.
fn field_like<T: Sample>(
    ctx: &Context,
    _stack: &[T],
    len: usize,
) -> Result<mandacaru_math::Buffer<T>> {
    ctx.allocate::<T>(len)
}

fn distance<R: Real>(a: [R; 3], b: [R; 3]) -> R {
    (0..3)
        .fold(-R::ZERO, |sum, i| sum + (a[i] - b[i]).powi(2))
        .root()
}
/// The partial cores (or their kinetic densities) of `atoms` summed on the grid, one table per
/// species (`table`), the sum formed in the scalar `R` and stored widened: every grid point is
/// rounded once as it enters, each table is sampled in `R`, and the negative part of a sample is
/// cut. The box of grid indices an atom's table reaches is bookkeeping in the geometry's own
/// numbers; at float32 it is one cell wider on every side, so that a point whose rounded
/// distance falls within the table's last radius is never left out.
fn place_cores<'a, R: Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    geometry: &Geometry,
    atoms: &[usize],
    table: impl Fn(usize) -> &'a Cubic,
) -> Result<mandacaru_math::Buffer<f64>> {
    let g = grid.index.points();
    let mut sum = ctx.allocate::<R>(g)?;
    let shape = grid.index.shape();
    let [_, ny, nz] = shape;
    let inv_step = grid
        .step
        .try_inverse()
        .unwrap_or(nalgebra::Matrix3::identity());
    let row_norms: [f64; 3] = std::array::from_fn(|d| {
        (inv_step[(d, 0)].powi(2) + inv_step[(d, 1)].powi(2) + inv_step[(d, 2)].powi(2)).sqrt()
    });
    let margin = if R::PRECISION == Precision::Float32 {
        1
    } else {
        0
    };
    for (a, &s) in atoms.iter().enumerate() {
        let radial = table(s);
        let r_cut = *radial.knots.as_slice().last().unwrap_or(&0.0);
        if r_cut <= 0. {
            continue;
        }
        let center = geometry.positions()[a];
        let c_center =
            inv_step * (nalgebra::Vector3::from(center) - nalgebra::Vector3::from(grid.origin));
        let mut min_idx = [0; 3];
        let mut max_idx = [0; 3];
        let mut inside = true;
        for d in 0..3 {
            let delta = r_cut * row_norms[d];
            let mn = ((c_center[d] - delta).floor() as isize - margin).max(0) as usize;
            let mx = (c_center[d] + delta).ceil() as isize + margin;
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
        let (center, r_cut) = (center.map(R::constant), R::constant(r_cut));
        for ix in min_idx[0]..=max_idx[0] {
            for iy in min_idx[1]..=max_idx[1] {
                let base = (ix * ny + iy) * nz;
                for iz in min_idx[2]..=max_idx[2] {
                    let k = base + iz;
                    let r = distance(grid.point(k).map(R::constant), center);
                    if r <= r_cut {
                        let value = radial.value_slope_regular_in(r, 0).0;
                        sum.as_mut_slice()[k] += if value > R::ZERO { value } else { R::ZERO };
                    }
                }
            }
        }
    }
    let mut out = ctx.allocate::<f64>(g)?;
    for (to, from) in out.as_mut_slice().iter_mut().zip(sum.as_slice()) {
        *to = from.report();
    }
    Ok(out)
}

/// The potential of a Gaussian ion's long-range part (charge `charge`, width `sigma`) at `radius`,
/// in the scalar `R`.
fn long_range_in<R: Erfc>(charge: R, sigma: R, radius: R) -> R {
    if radius < R::constant(1e-12) * sigma {
        -charge * (R::constant(2.) / R::constant(PI)).root() / sigma
    } else {
        -charge * (radius / (R::constant(2.).root() * sigma)).erf() / radius
    }
}
fn sphere<R: Real>(
    radius: f64,
    panel: f64,
    radial: usize,
    polar: usize,
    azimuthal: usize,
    visit: impl FnMut([R; 3], R, R) -> Result<()>,
) -> Result<()> {
    sphere_panels(radius, &[panel], radial, polar, azimuthal, visit)
}
/// [`sphere`] with one radial panel per gap of `panels` (`radial_rule_panels`).
fn sphere_panels<R: Real>(
    radius: f64,
    panels: &[f64],
    radial: usize,
    polar: usize,
    azimuthal: usize,
    mut visit: impl FnMut([R; 3], R, R) -> Result<()>,
) -> Result<()> {
    let nodes = SphereNodes::new(
        radius,
        panels,
        radial,
        &SphereNodes::angular_rule(polar, azimuthal)?,
    )?;
    for piece in 0..SPHERE_PIECES {
        nodes.visit_in(piece, &mut visit)?;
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

/// The quadrature of the projections of one atom in the scalar `R`, offsets from its center: the
/// projector values of every sphere, already carrying the quadrature weight, one entry per
/// projector (`columns`). The rule's numbers and the tables' entries enter `R` rounded once.
fn projection_points<R: Real>(
    spheres: &[ProjectorSphere<'_>],
    columns: usize,
    mut visit: impl FnMut([R; 3], &[R]) -> Result<()>,
) -> Result<()> {
    let mut target = vec![R::ZERO; columns];
    for sphere_entry in spheres {
        sphere(
            sphere_entry.radius,
            0.,
            PROJECTION[0],
            PROJECTION[1],
            PROJECTION[2],
            |offset: [R; 3], r: R, weight: R| {
                target.fill(R::ZERO);
                for &(b, radial, l, m) in &sphere_entry.entries {
                    target[b] = radial.value_slope_in(r).0 * harmonic(l, m, offset) * weight;
                }
                visit(offset, &target)
            },
        )?;
    }
    Ok(())
}

fn projection<R: Real>(
    ctx: &Context,
    basis: &Basis,
    species: &Species,
    terms: &atom_terms::AtomTerms,
    center: [f64; 3],
) -> Result<DMatrix<f64>> {
    project_spheres::<R>(
        ctx,
        basis,
        &scalar_spheres(species, terms),
        terms.projectors.len(),
        center,
    )
}

/// The orbitals of `basis` whose support reaches within `radius` of `center`, each with the
/// square of its support radius (infinite for an orbital with none), in the scalar `R`: the
/// center and the supports enter rounded once.
fn active_orbitals_in<R: Real>(basis: &Basis, center: [R; 3], radius: R) -> Vec<(usize, R)> {
    basis
        .orbitals
        .iter()
        .enumerate()
        .filter_map(|(i, orbital)| {
            let r_cut = match &orbital.radial {
                mandacaru_basis::Radial::Tabulated(table) => {
                    R::constant(*table.knots.as_slice().last().unwrap_or(&f64::INFINITY))
                }
                _ => R::constant(f64::INFINITY),
            };
            let d = distance(center, orbital.center.map(R::constant));
            if d <= radius + r_cut {
                Some((
                    i,
                    if r_cut.is_finite_value() {
                        r_cut * r_cut
                    } else {
                        r_cut
                    },
                ))
            } else {
                None
            }
        })
        .collect()
}

/// The squared distance of the point `at` from the center of `orbital`, in the scalar `R`.
fn squared_from<R: Real>(at: [R; 3], orbital: &Orbital) -> R {
    let center = orbital.center.map(R::constant);
    (at[0] - center[0]).powi(2) + (at[1] - center[1]).powi(2) + (at[2] - center[2]).powi(2)
}

/// `<chi_mu | p_b>` of every basis function and every projector of `spheres` about `center`
/// (`m x columns`), by the spheres' quadrature, formed in the scalar `R` from `center` rounded
/// once and stored widened.
fn project_spheres<R: Real>(
    ctx: &Context,
    basis: &Basis,
    spheres: &[ProjectorSphere<'_>],
    columns: usize,
    center: [f64; 3],
) -> Result<DMatrix<f64>> {
    let m = basis.orbitals.len();
    let p = columns;
    let width = size_of::<R>();
    let _memory = ctx.reserve(
        product(&[m, p, width, 2])?
            .checked_add(product(&[m, width, 2])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let mut accumulator = PointAccumulator::<R>::new(ctx, m, p)?;
    let mut phi = vec![R::ZERO; m];
    let center = center.map(R::constant);
    let max_radius = R::constant(spheres.iter().map(|s| s.radius).fold(0.0f64, f64::max));
    let active_orbitals = active_orbitals_in(basis, center, max_radius);
    let mut memo = RadialMemo::<R>::default();
    projection_points(spheres, p, |offset: [R; 3], target: &[R]| {
        if target.iter().all(|&t| t == R::ZERO) {
            return Ok(());
        }
        let point = std::array::from_fn(|i| center[i] + offset[i]);
        phi.fill(R::ZERO);
        for &(i, support2) in &active_orbitals {
            let orbital = &basis.orbitals[i];
            if squared_from(point, orbital) <= support2 {
                phi[i] = orbital.evaluate_with_in(point, &mut memo);
            }
        }
        accumulator.push(&phi, target)
    })?;
    let values = accumulator.finish()?;
    Ok(DMatrix::from_iterator(
        m,
        p,
        values.as_slice().iter().map(|v| v.report()),
    ))
}

/// `G[mu, b] = <grad chi_mu | p_b>` (one `m x columns` matrix per axis) of every basis function
/// and every projector of `spheres` about `center`, on the spheres' quadrature: the derivative the
/// ownership identity turns into `dC / dR` (`gradient/projections.rs`). Formed in the scalar `R`
/// like [`project_spheres`], with the same rule and the same points.
fn project_sphere_gradients<R: Real>(
    ctx: &Context,
    basis: &Basis,
    spheres: &[ProjectorSphere<'_>],
    columns: usize,
    center: [f64; 3],
) -> Result<[DMatrix<f64>; 3]> {
    let m = basis.orbitals.len();
    let _memory = ctx.reserve(product(&[m, columns, size_of::<R>(), 3])?)?;
    let mut out = [(); 3].map(|_| DMatrix::<R>::zeros(m, columns));
    let center = center.map(R::constant);
    let max_radius = R::constant(spheres.iter().map(|s| s.radius).fold(0.0f64, f64::max));
    let active = active_orbitals_in(basis, center, max_radius);
    let mut memo = RadialMemo::<R>::default();
    projection_points(spheres, columns, |offset: [R; 3], target: &[R]| {
        let point: [R; 3] = std::array::from_fn(|i| center[i] + offset[i]);
        for &(i, support2) in &active {
            let orbital = &basis.orbitals[i];
            if squared_from(point, orbital) > support2 {
                continue;
            }
            let gradient = orbital.gradient_with_in(point, &mut memo);
            for (b, &t) in target.iter().enumerate() {
                if t != R::ZERO {
                    for axis in 0..3 {
                        out[axis][(i, b)] += gradient[axis] * t;
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(out.map(|matrix| matrix.map(|v| v.report())))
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
fn local_sphere<R: Real>(species: &Species, sigma: f64) -> (f64, Vec<f64>) {
    // The tail is searched in the scalar of the calculation; the radii of the rule are the
    // quadrature's description (rounded once where the rule reads them).
    let charge = R::constant(species.charge);
    let tail = (0..7701)
        .map(|k| 0.3 + 7.7 * k as f64 / 7700.)
        .rfind(|&r| {
            let r = R::constant(r);
            (species.local_in(r) + charge / r).mag() > R::constant(1e-5)
        })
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
}
/// Atom-independent PAW tables and one-center contractions owned by a
/// calculator. Geometry-dependent projections and Coulomb terms are rebuilt
/// from these same tables, without returning to a language adapter.
pub struct Setup {
    species: Vec<Species>,
    atoms: Vec<usize>,
    basis: Basis,
    species_terms: Vec<atom_terms::AtomTerms>,
    /// The spheres' exact Hartree and xc of every species ([`crate::sphere_terms`]).
    sphere_species: Vec<Arc<crate::sphere_terms::SphereSpecies>>,
    /// The species-level terms of a screened hybrid, built once per screening and fraction.
    screened: std::sync::Mutex<Vec<((f64, f64, bool), Arc<Vec<ScreenedAtom>>)>>,
    hubbard: Option<mandacaru_models::hubbard_request::Request>,
    /// The basis functions that belong to a diffuse shell (flagged `"diffuse"` in the input).
    diffuse: Vec<usize>,
    /// The Gaussian ion width (Bohr) the input pins (`"ion_width"`); `None`: the grid's default
    /// ([`mandacaru_paw::local_split::ion_width`]).
    ion_width: Option<f64>,
    /// Atom-centered integration level (`0`, `1`, or `2`) when this setup runs on the `PAW-NAO`
    /// radial-Lebedev grids; `None` for uniform-grid `PAW-LCAO`.
    pub(crate) atomic_grid: Option<u8>,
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
    pub fn diffuse_box<R: Real>(
        &self,
        grid: &SpatialGrid,
        cuts: &[Vec<f64>],
    ) -> Result<DiffuseBox> {
        let dv = R::constant(grid.index.dv());
        let points = grid.index.points();
        let mut ratios = Vec::with_capacity(self.diffuse.len());
        for &i in &self.diffuse {
            let orbital = &self.basis.orbitals[i];
            let mandacaru_basis::Radial::Tabulated(table) = &orbital.radial else {
                return Err(invalid("a diffuse function is a tabulated radial shell"));
            };
            // Both norms in the scalar of the calculation (float64: the routine it always was).
            let (knots, values) = (table.knots.as_slice(), table.values.as_slice());
            let radial = if R::PRECISION == Precision::Float64 {
                R::constant(mandacaru_basis::pao::radial_norm(knots, values))
            } else {
                let nodes: Vec<R> = knots.iter().map(|&r| R::constant(r)).collect();
                let density: Vec<R> = nodes
                    .iter()
                    .zip(values)
                    .map(|(&r, &v)| R::constant(v) * R::constant(v) * r * r)
                    .collect();
                mandacaru_math::radial::integrate_in::<R>(&nodes, &density)?
            };
            let mut memo = RadialMemo::<R>::default();
            let sampled = (0..points).fold(-R::ZERO, |sum, k| {
                let v = orbital.evaluate_with_in(grid.point(k).map(R::constant), &mut memo);
                sum + v * v
            }) * dv;
            ratios.push((i, orbital.atom, (sampled / radial).report()));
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
    pub fn atom_augmentation_charges<R: Real>(
        &self,
        projections: &[DMatrix<f64>],
        raw_density: &DMatrix<R>,
    ) -> Vec<f64> {
        self.atoms
            .iter()
            .enumerate()
            .map(|(atom, &species_index)| {
                let c = projections[atom].map(R::constant);
                let q = self.species_terms[species_index].overlap.map(R::constant);
                let projected = c.transpose() * raw_density * &c;
                projected.component_mul(&q).sum().report()
            })
            .collect()
    }
    pub fn spin_orbit_gradient<R: crate::real::MolecularReal>(
        &self,
        ctx: &Context,
        positions: &[[f64; 3]],
        d_ao: &DMatrix<num_complex::Complex<R>>,
    ) -> Result<Vec<[R; 3]>> {
        use mandacaru_models::{spin_orbit::channels, spin_orbit::pair, spin_orbit::Projectors};
        use num_complex::Complex;
        let zero = Complex::new(R::ZERO, R::ZERO);
        let (m, atoms) = (self.basis.orbitals.len(), self.atoms.len());
        if positions.len() != atoms || d_ao.shape() != (2 * m, 2 * m) {
            return Err(invalid(
                "one position per atom and a 2m x 2m AO-frame spinor density",
            ));
        }
        let basis = self.basis_at(ctx, positions)?;
        let mut out = vec![[R::ZERO; 3]; atoms];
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
            values.push(project_spheres::<R>(
                ctx,
                &basis,
                &spheres,
                own.len(),
                positions[atom],
            )?);
            slopes.push(project_sphere_gradients::<R>(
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
        let stack = |blocks: &[DMatrix<f64>]| -> Vec<Complex<R>> {
            let mut c = vec![zero; m * count];
            let mut column = 0;
            for block in blocks {
                for j in 0..block.ncols() {
                    for i in 0..m {
                        c[i * count + column + j] =
                            Complex::new(R::constant(block[(i, j)]), R::ZERO);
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
                let mut dc = vec![zero; m * count];
                for mu in 0..m {
                    for p in 0..count {
                        let sign = f64::from(u8::from(owners[p] == x))
                            - f64::from(u8::from(row_owner[mu] == x));
                        if sign != 0. {
                            dc[mu * count + p] = g[mu * count + p] * R::constant(sign);
                        }
                    }
                }
                if dc.iter().all(|v| *v == zero) {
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
                out[x][axis] = R::constant(2.) * (d_ao * x_matrix).trace().re;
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
    pub fn spin_orbit<R: crate::real::MolecularReal>(
        &self,
        ctx: &Context,
        positions: &[[f64; 3]],
    ) -> Result<Option<DMatrix<num_complex::Complex<R>>>> {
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
            blocks.push(project_spheres::<R>(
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
        let mut c = ctx.allocate::<num_complex::Complex<R>>(product(&[m, count])?)?;
        let mut column = 0;
        for block in &blocks {
            for j in 0..block.ncols() {
                for i in 0..m {
                    c.as_mut_slice()[i * count + column + j] =
                        num_complex::Complex::new(R::constant(block[(i, j)]), R::ZERO);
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
    arrays: Arrays,
    kinetic: &str,
    tolerance: f64,
) -> Result<MolecularIntegrals> {
    let (setup, geometry) = parse_setup::<f64>(ctx, geometry, &grid, metadata, arrays, None)?;
    setup.at_geometry(ctx, geometry, grid, kinetic, tolerance)
}

/// Build an isolated `PAW-NAO` molecular calculation (float64 only) using the atom-centered
/// radial-Lebedev integration grid at `integration_level` (`0`, `1`, or `2`).
#[allow(clippy::too_many_arguments)]
pub fn build_atomic(
    ctx: &Context,
    geometry: Geometry,
    output_grid: SpatialGrid,
    metadata: &str,
    arrays: Arrays,
    integration_level: u8,
    kinetic: &str,
    tolerance: f64,
) -> Result<MolecularIntegrals> {
    let (setup, geometry) = parse_setup::<f64>(
        ctx,
        geometry,
        &output_grid,
        metadata,
        arrays,
        Some(integration_level),
    )?;
    setup.at_geometry_atomic(
        ctx,
        geometry,
        output_grid,
        integration_level,
        kinetic,
        tolerance,
    )
}

/// [`build`] in float32 arithmetic: the integrals of the generic scalar `f32`, whose orbital
/// samples, one-body matrices and Cholesky factors are float32, and the reference atom's one-center
/// terms (xc blocks, core exchange, `core_offset`) are formed in float32 (the rest of the species is
/// float64 data).
#[allow(clippy::too_many_arguments)]
pub fn build_float32(
    ctx: &Context,
    geometry: Geometry,
    grid: SpatialGrid,
    metadata: &str,
    arrays: Arrays,
    kinetic: &str,
    tolerance: f64,
) -> Result<MolecularIntegrals<f32>> {
    let (setup, geometry) = parse_setup::<f32>(ctx, geometry, &grid, metadata, arrays, None)?;
    setup.at_geometry_float32(ctx, geometry, grid, kinetic, tolerance)
}
/// The setup of a molecular PAW input, and the geometry it was read against. The reference atom's
/// one-center terms of each species are formed in the scalar `R` of the calculation
/// ([`Species::from_dataset_in`]).
fn parse_setup<R: mandacaru_math::Real + mandacaru_models::xc::Scalar>(
    ctx: &Context,
    geometry: Geometry,
    grid: &SpatialGrid,
    metadata: &str,
    mut arrays: Arrays,
    atomic_grid: Option<u8>,
) -> Result<(Arc<Setup>, Geometry)> {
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
    let ion_width = match metadata.get("ion_width") {
        None | Some(serde_json::Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(width) if width.is_finite() && width > 0. => Some(width),
            _ => {
                return Err(invalid(format!(
                    "the 'ion_width' metadata must be a positive number of Bohr, got {v}"
                )));
            }
        },
    };
    let hubbard = match metadata.get("hubbard") {
        Some(serde_json::Value::String(s)) => {
            Some(mandacaru_models::hubbard_request::Request::parse(s)?)
        }
        None | Some(serde_json::Value::Null) => None,
        Some(other) => {
            return Err(invalid(format!(
                "the 'hubbard' metadata must be the JSON text of the hubbard_u mapping, got {other}"
            )));
        }
    };
    // The calculation's functional, which a meta-GGA the datasets were not generated with (r2SCAN
    // on a PBE record) reads the one-center terms of (`mandacaru_paw::meta_sphere`). A request
    // without it reads every record as it is.
    let functional = metadata.get("functional").and_then(|f| f.as_str());
    let species = metadata["species"]
        .as_array()
        .ok_or_else(|| invalid("missing PAW species"))?
        .iter()
        .map(|s| {
            if let Some(file) = s.get("file").and_then(|f| f.as_str()) {
                let ds = mandacaru_paw::record::PawDataset::read(ctx, std::path::Path::new(file))?;
                let species = Species::from_dataset_in::<R>(ctx, &ds, raw, functional)?;
                let xc = Arc::new(crate::sphere_terms::SpeciesXc::new::<R>(ctx, &ds, raw)?);
                Ok((species, Some(xc)))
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
                let species = Species::from_dataset_in::<R>(ctx, &ds, raw, functional)?;
                let xc = Arc::new(crate::sphere_terms::SpeciesXc::new::<R>(ctx, &ds, raw)?);
                Ok((species, Some(xc)))
            } else {
                if functional.is_some_and(|f| {
                    mandacaru_models::functional(f).is_ok_and(|d| d.semilocal.meta())
                }) {
                    return Err(invalid(
                        "a meta-GGA reads the one-center terms of a dataset record; \
                         the species given as radial tables carry no record to derive them from",
                    ));
                }
                Ok((
                    Species::parse_with_options_in::<R>(ctx, s, &mut arrays, raw)?,
                    None,
                ))
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let (species, sphere_xc): (Vec<_>, Vec<_>) = species.into_iter().unzip();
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
            let radial = Arc::new(Cubic::new_in::<R>(ctx, r, values)?);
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
    let sphere_species = species
        .iter()
        .zip(&species_terms)
        .zip(sphere_xc)
        .map(|((species, terms), xc)| {
            Arc::new(crate::sphere_terms::SphereSpecies::new(species, terms, xc))
        })
        .collect();
    let setup = Arc::new(Setup {
        species,
        atoms,
        basis,
        species_terms,
        sphere_species,
        screened: std::sync::Mutex::new(Vec::new()),
        hubbard,
        diffuse,
        ion_width,
        atomic_grid,
    });
    Ok((setup, geometry))
}
impl Setup {
    /// Construct a `PAW-NAO` setup directly from loaded `PawDataset` records and basis recipes
    /// (unfiltered PAO shells when `recipe.cutoff` is `None`), without JSON serialization.
    pub fn from_datasets(
        ctx: &Context,
        geometry: &Geometry,
        datasets: &[mandacaru_paw::record::PawDataset],
        atoms: Vec<usize>,
        recipes: &[mandacaru_paw::basis_recipe::Recipe],
        functional: Option<&str>,
        atomic_grid: Option<u8>,
    ) -> Result<Arc<Self>> {
        Self::from_datasets_with_hubbard(
            ctx,
            geometry,
            datasets,
            atoms,
            recipes,
            functional,
            atomic_grid,
            None,
        )
    }

    /// Like [`Self::from_datasets`], with an optional `hubbard_u` request.
    #[allow(clippy::too_many_arguments)]
    pub fn from_datasets_with_hubbard(
        ctx: &Context,
        geometry: &Geometry,
        datasets: &[mandacaru_paw::record::PawDataset],
        atoms: Vec<usize>,
        recipes: &[mandacaru_paw::basis_recipe::Recipe],
        functional: Option<&str>,
        atomic_grid: Option<u8>,
        hubbard: Option<mandacaru_models::hubbard_request::Request>,
    ) -> Result<Arc<Self>> {
        if atoms.len() != geometry.numbers().len() || datasets.len() != recipes.len() {
            return Err(invalid("PAW-NAO dataset/recipe/atom count mismatch"));
        }
        let mut species = Vec::with_capacity(datasets.len());
        let mut sphere_xc = Vec::with_capacity(datasets.len());
        let mut species_shells = Vec::with_capacity(datasets.len());
        for (ds, recipe) in datasets.iter().zip(recipes) {
            let sp = Species::from_dataset_in::<f64>(ctx, ds, true, functional)?;
            let xc = Arc::new(crate::sphere_terms::SpeciesXc::new::<f64>(ctx, ds, true)?);
            let (shells, _) = mandacaru_paw::basis_recipe::species(ctx, ds, recipe)?;
            let mut splines = Vec::with_capacity(shells.len());
            for sh in shells {
                let mut r_buf = ctx.allocate::<f64>(sh.r.len())?;
                r_buf.as_mut_slice().copy_from_slice(&sh.r);
                let mut v_buf = ctx.allocate::<f64>(sh.values.len())?;
                v_buf.as_mut_slice().copy_from_slice(&sh.values);
                let cubic = Arc::new(Cubic::new_in::<f64>(ctx, r_buf, v_buf)?);
                splines.push((sh.l, sh.diffuse, cubic));
            }
            species.push(sp);
            sphere_xc.push(Some(xc));
            species_shells.push(splines);
        }
        let mut orbitals = Vec::new();
        let mut diffuse = Vec::new();
        for (a, &s) in atoms.iter().enumerate() {
            if s >= species.len() || species[s].atomic_number != geometry.numbers()[a] {
                return Err(invalid(
                    "PAW-NAO dataset atomic numbers disagree with geometry",
                ));
            }
            let center = geometry.positions()[a];
            for (l, is_diff, cubic) in &species_shells[s] {
                for m in -(*l as i32)..=(*l as i32) {
                    if *is_diff {
                        diffuse.push(orbitals.len());
                    }
                    orbitals.push(Orbital {
                        atom: a,
                        l: *l,
                        m,
                        center,
                        radial: Radial::Tabulated(cubic.clone()),
                    });
                }
            }
        }
        let basis = Basis::from_orbitals(ctx, orbitals)?;
        let species_terms = species
            .iter()
            .map(|s| atom_terms::build(ctx, s))
            .collect::<Result<Vec<_>>>()?;
        let sphere_species = species
            .iter()
            .zip(&species_terms)
            .zip(sphere_xc)
            .map(|((sp, terms), xc)| {
                Arc::new(crate::sphere_terms::SphereSpecies::new(sp, terms, xc))
            })
            .collect();
        Ok(Arc::new(Self {
            species,
            atoms,
            basis,
            species_terms,
            sphere_species,
            screened: std::sync::Mutex::new(Vec::new()),
            hubbard,
            diffuse,
            ion_width: None,
            atomic_grid,
        }))
    }

    /// The width (Bohr) of the Gaussian ions that split the ionic potential on `grid`: the one the
    /// input pins, else the default of the grid's coarsest spacing.
    pub(crate) fn ion_width(&self, grid: &SpatialGrid) -> f64 {
        self.ion_width.unwrap_or_else(|| {
            mandacaru_paw::local_split::ion_width(grid.spacings().into_iter().fold(0., f64::max))
        })
    }

    /// Per-species Gaussian-ion split width (Bohr): dataset-intrinsic (`0.5 * compensation_radius`)
    /// for atom-centered `PAW-NAO`, or `ion_width(grid)` for uniform-grid `PAW-LCAO`.
    pub(crate) fn species_sigma(&self, s: usize, grid: &SpatialGrid) -> f64 {
        if self.atomic_grid.is_some() {
            (0.5 * self.species[s].compensation_radius).max(0.35)
        } else {
            self.ion_width(grid)
        }
    }
    pub fn at_geometry(
        self: &Arc<Self>,
        ctx: &Context,
        geometry: Geometry,
        grid: SpatialGrid,
        kinetic: &str,
        tolerance: f64,
    ) -> Result<MolecularIntegrals> {
        if let Some(level) = self.atomic_grid {
            return self.at_geometry_atomic(ctx, geometry, grid, level, kinetic, tolerance);
        }
        let (geometry, grid, basis, samples, corrections) =
            self.corrections_at::<f64>(ctx, geometry, grid)?;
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

    /// Build `PAW-NAO` molecular integrals at `geometry` on the atom-centered radial-Lebedev
    /// grid (`integration_level` in `0..=2`, float64 only).
    pub fn at_geometry_atomic(
        self: &Arc<Self>,
        ctx: &Context,
        geometry: Geometry,
        output_grid: SpatialGrid,
        integration_level: u8,
        kinetic: &str,
        tolerance: f64,
    ) -> Result<MolecularIntegrals> {
        if geometry.numbers().len() != self.atoms.len()
            || self
                .atoms
                .iter()
                .enumerate()
                .any(|(a, &s)| self.species[s].atomic_number != geometry.numbers()[a])
            || geometry.pbc().iter().any(|v| *v)
        {
            return Err(invalid(
                "PAW-NAO setup needs the same isolated atomic composition",
            ));
        }
        let mut basis = self.basis_at(ctx, geometry.positions())?;
        basis.atomic_grid = Some(integration_level);
        let species = &self.species;
        let atoms = &self.atoms;
        let species_terms = &self.species_terms;
        let m = basis.orbitals.len();
        let pos: Vec<[f64; 3]> = geometry.positions().to_vec();
        let charges: Vec<f64> = atoms.iter().map(|&s| species[s].charge).collect();
        let levels = geometry
            .numbers()
            .iter()
            .map(|&z| crate::atom_centered::Level::preset(integration_level, z))
            .collect::<Result<Vec<_>>>()?;
        let mut engine = crate::atom_centered::Engine::<f64>::new_oriented(
            ctx,
            &basis,
            geometry.numbers(),
            &pos,
            &levels,
            false,
        )?
        .with_charges(charges.clone());
        let n_pts = engine.grid.len();
        let sigma_of = |s: usize| self.species_sigma(s, &output_grid);
        // Superpose smooth core density `n~_c`, its gradient `grad n~_c`, smooth core kinetic
        // density `tau~_c`, and the C^inf long-range Gaussian-ion potential `v_lr` (dataset-intrinsic
        // width `sigma_a = 0.5 * compensation_radius`, independent of any uniform grid spacing).
        use rayon::prelude::*;
        let core_pts: Vec<(f64, [f64; 3], f64, f64)> = engine
            .grid
            .points
            .par_iter()
            .map(|&pt| {
                let mut rho_c = 0.0_f64;
                let mut grho_c = [0.0_f64; 3];
                let mut tau_c = 0.0_f64;
                let mut v_lr = 0.0_f64;
                for (a, &s) in atoms.iter().enumerate() {
                    let sp = &species[s];
                    let delta = [pt[0] - pos[a][0], pt[1] - pos[a][1], pt[2] - pos[a][2]];
                    let r =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    v_lr += long_range_in(sp.charge, sigma_of(s), r);
                    let r_core = *sp.xc_core.knots.as_slice().last().unwrap_or(&0.0);
                    if r_core > 0.0 && r <= r_core {
                        let (val, slope) = sp.xc_core.value_slope_regular_in(r, 0);
                        if val > 0.0 {
                            rho_c += val;
                            if r > 1e-14 {
                                let fac = slope / r;
                                grho_c[0] += fac * delta[0];
                                grho_c[1] += fac * delta[1];
                                grho_c[2] += fac * delta[2];
                            }
                        }
                    }
                    let r_tau = *sp.xc_core_tau.knots.as_slice().last().unwrap_or(&0.0);
                    if r_tau > 0.0 && r <= r_tau {
                        let val = sp.xc_core_tau.value_slope_regular_in(r, 0).0;
                        if val > 0.0 {
                            tau_c += val;
                        }
                    }
                }
                (rho_c, grho_c, tau_c, v_lr)
            })
            .collect();
        let mut core_rho = Vec::with_capacity(n_pts);
        let mut core_grho: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(n_pts));
        let mut core_tau = Vec::with_capacity(n_pts);
        let mut v_lr_grid = Vec::with_capacity(n_pts);
        for (rc, gc, tc, vl) in core_pts {
            core_rho.push(rc);
            core_grho[0].push(gc[0]);
            core_grho[1].push(gc[1]);
            core_grho[2].push(gc[2]);
            core_tau.push(tc);
            v_lr_grid.push(vl);
        }
        engine = engine.with_paw_core(Arc::new(crate::atom_centered::engine::PawCoreFields {
            rho: core_rho,
            grho: core_grho,
            tau: core_tau,
            relativistic_exchange: species.iter().any(|s| s.relativistic_exchange),
        }));
        let mut v_grid = engine.matrix_of(&v_lr_grid);
        // Short-range local potential `v_local - v_lr` integrated on exact panel-split atom
        // spheres (resolving piecewise corners at `r_local`, `r_cut`, `r_comp`, and `r_nlcc`).
        {
            let local_piece = |a: usize, nodes: &SphereNodes, piece: usize| -> Result<Vec<f64>> {
                let s = atoms[a];
                let sp = &species[s];
                let sigma = sigma_of(s);
                let at = pos[a];
                let active_orbitals =
                    active_orbitals_in(&basis, at, local_sphere::<f64>(sp, sigma).0);
                let mut phi = vec![0.0_f64; m];
                let mut weighted = vec![0.0_f64; m];
                let mut local = PointAccumulator::<f64>::new(ctx, m, m)?;
                let mut memo = RadialMemo::<f64>::default();
                let mut radial = (f64::NAN, 0.0_f64);
                nodes.visit_in(piece, |offset: [f64; 3], r: f64, weight: f64| {
                    if r != radial.0 {
                        radial = (r, sp.local_in(r) - long_range_in(sp.charge, sigma, r));
                    }
                    let g_r = radial.1;
                    if g_r.abs() < 1e-15 {
                        return Ok(());
                    }
                    let w = weight * g_r;
                    let point = [at[0] + offset[0], at[1] + offset[1], at[2] + offset[2]];
                    phi.fill(0.0);
                    for &(i, support2) in &active_orbitals {
                        let orbital = &basis.orbitals[i];
                        if squared_from(point, orbital) <= support2 {
                            phi[i] = orbital.evaluate_with_in(point, &mut memo);
                        }
                    }
                    for &(i, _) in &active_orbitals {
                        weighted[i] = w * phi[i];
                    }
                    local.push(&phi, &weighted)
                })?;
                Ok(local.finish()?.into_parts().0)
            };
            let mut sr_values = ctx.allocate::<f64>(m * m)?;
            sphere_pieces(
                ctx,
                "PAW-NAO short-range local",
                atoms.len(),
                LOCAL,
                PieceBytes {
                    running: PointAccumulator::<f64>::bytes(m, m)?,
                    held: product(&[m, m, size_of::<f64>()])?,
                },
                |a| local_sphere::<f64>(&species[atoms[a]], sigma_of(atoms[a])),
                local_piece,
                |_, partial| {
                    for (tot, val) in sr_values.as_mut_slice().iter_mut().zip(&partial) {
                        *tot += *val;
                    }
                    Ok(())
                },
            )?;
            v_grid += DMatrix::from_column_slice(m, m, sr_values.as_slice());
        }

        // Atom-centered projector overlaps `C_a = <chi_mu | p^a_i>` on exact atom spheres.
        let c = {
            let basis_ref = &basis;
            let pos_ref = &pos;
            ctx.run(|| {
                mandacaru_kernels::runtime::run_tasks(atoms.iter().enumerate().map(|(a, &s)| {
                    let sp = &species[s];
                    let st = &species_terms[s];
                    let pa = pos_ref[a];
                    move || projection::<f64>(ctx, basis_ref, sp, st, pa)
                }))
                .into_iter()
                .collect::<Result<Vec<_>>>()
            })?
        };
        let mut multipoles = Vec::new();
        let mut q_r: Vec<DMatrix<f64>> = Vec::new();
        for (a, &s) in atoms.iter().enumerate() {
            for ch in &species_terms[s].multipoles {
                let q = &c[a] * &ch.block * c[a].transpose();
                multipoles.push(GlobalMultipole {
                    atom: a,
                    l: ch.l,
                    m: ch.m,
                });
                q_r.push(q);
            }
        }
        let nch = multipoles.len();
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
        let mut overlap = DMatrix::<f64>::zeros(m, m);
        let mut v = DMatrix::<f64>::zeros(m, m);
        let mut ks_difference = DMatrix::<f64>::zeros(m, m);
        let frames: Vec<Arc<DMatrix<f64>>> = c.iter().map(|mat| Arc::new(mat.clone())).collect();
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
        // Smooth-compensation cross term `W_i = int chi_mu(r) chi_nu(r) V_{g_i}(r - R_a) dr`
        // evaluated directly on the atom-centered grid (zero uniform-grid egg-box).
        let mut ws = Vec::with_capacity(nch);
        for ch in &multipoles {
            let sp = &species[atoms[ch.atom]];
            let pa = pos[ch.atom];
            let radius = sp.compensation_radius;
            let field: Vec<f64> = engine
                .grid
                .points
                .par_iter()
                .map(|&pt| {
                    let offset = [pt[0] - pa[0], pt[1] - pa[1], pt[2] - pa[2]];
                    let r = (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2])
                        .sqrt();
                    shape_potential_at_in(r, radius, ch.l) * harmonic(ch.l, ch.m, offset)
                })
                .collect();
            ws.push(engine.matrix_of(&field));
        }
        // Exact compensation-compensation `U` and compensation-ionic `ionic` on atom spheres.
        let mut total_ionic = vec![0.0_f64; nch];
        let electrostatic_of = |b: usize| -> Result<(mandacaru_math::Buffer<f64>, Vec<f64>)> {
            let sp = &species[atoms[b]];
            let at = pos[b];
            let radius = sp.compensation_radius;
            let mut electrostatic = PointAccumulator::<f64>::new(ctx, nch, nch)?;
            let mut potentials = vec![0.0_f64; nch];
            let mut densities = vec![0.0_f64; nch];
            let mut ionic = vec![Series::<f64>::new(); nch];
            sphere(
                sp.compensation_radius,
                0.,
                ELECTROSTATIC[0],
                ELECTROSTATIC[1],
                ELECTROSTATIC[2],
                |offset: [f64; 3], r: f64, weight: f64| {
                    let point = [at[0] + offset[0], at[1] + offset[1], at[2] + offset[2]];
                    for (i, ci) in multipoles.iter().enumerate() {
                        let delta = [
                            point[0] - pos[ci.atom][0],
                            point[1] - pos[ci.atom][1],
                            point[2] - pos[ci.atom][2],
                        ];
                        potentials[i] = shape_potential_at_in(
                            distance(delta, [0.0; 3]),
                            species[atoms[ci.atom]].compensation_radius,
                            ci.l,
                        ) * harmonic(ci.l, ci.m, delta);
                    }
                    densities.fill(0.0);
                    for (j, cj) in multipoles.iter().enumerate().filter(|(_, ch)| ch.atom == b) {
                        densities[j] =
                            shape_at(r, radius, cj.l) * harmonic(cj.l, cj.m, offset) * weight;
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
                |offset: [f64; 3], r: f64, weight: f64| {
                    let point = [at[0] + offset[0], at[1] + offset[1], at[2] + offset[2]];
                    let value: f64 = atoms
                        .iter()
                        .enumerate()
                        .filter(|(a, _)| *a != b)
                        .map(|(a, &s)| species[s].local_in(distance(point, pos[a])))
                        .sum();
                    for (i, ch) in multipoles.iter().enumerate().filter(|(_, ch)| ch.atom == b) {
                        ionic[i].add(
                            weight
                                * value
                                * shape_at(r, radius, ch.l)
                                * harmonic(ch.l, ch.m, offset),
                        );
                    }
                    Ok(())
                },
            )?;
            Ok((
                electrostatic.finish()?,
                ionic.iter().map(|series| series.value()).collect(),
            ))
        };
        let partials: Vec<Result<(mandacaru_math::Buffer<f64>, Vec<f64>)>> = {
            let electrostatic_of = &electrostatic_of;
            ctx.run(|| {
                mandacaru_kernels::runtime::run_tasks(
                    (0..atoms.len()).map(|b| move || electrostatic_of(b)),
                )
            })
        };
        let mut u = DMatrix::<f64>::zeros(nch, nch);
        let mut ionic = vec![0.0_f64; nch];
        for partial in partials {
            let (values, ion) = partial?;
            u += DMatrix::from_column_slice(nch, nch, values.as_slice());
            for (tot, val) in ionic.iter_mut().zip(&ion) {
                *tot += *val;
            }
        }
        for (i, &value) in ionic.iter().enumerate() {
            v += &q_r[i] * value;
            total_ionic[i] += value;
        }
        if nch > 0 {
            for (weight, factor) in coupled_leaves(&u, &q_r, &ws, m)? {
                leaves.push((weight, Leaf::dense(factor)));
            }
        }
        let pairs = PairCorrection::new(leaves, memory)?;
        let count: f64 = charges.iter().sum();
        if count.fract().abs() > 1e-8 || count > usize::MAX as f64 {
            return Err(invalid("PAW-NAO valence electron count must be integral"));
        }
        let hubbard = self
            .hubbard
            .as_ref()
            .map(|request| hubbard::build(request, species, species_terms, atoms, &geometry, &c, m))
            .transpose()?;
        let spheres = crate::sphere_terms::MolecularSpheres::new(
            atoms
                .iter()
                .zip(&c)
                .map(|(&s, mat)| (self.sphere_species[s].clone(), mat.clone()))
                .collect(),
        );
        let corrections = MolecularCorrections {
            spheres: Some(spheres),
            dft: Some(PawKohnSham {
                one: ks_difference,
                pairs: pairs.dense_part(ctx.reserve(0)?),
                core: ctx.allocate::<f64>(0)?,
                core_tau: ctx.allocate::<f64>(0)?,
                constant: atoms.iter().map(|&s| species[s].dft_constant).sum(),
                relativistic_exchange: species.iter().any(|s| s.relativistic_exchange),
                memory: ctx.reserve(product(&[m, m, 8])?)?,
            }),
            external: ctx.allocate::<f64>(0)?,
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
        MolecularIntegrals::build_atomic_paw(
            ctx,
            (geometry, output_grid, basis),
            Arc::new(engine),
            v_grid,
            (kinetic, Some(tolerance)),
            corrections,
            self.clone(),
        )
    }

    /// [`Self::at_geometry`] in float32 arithmetic ([`build_float32`]).
    pub fn at_geometry_float32(
        self: &Arc<Self>,
        ctx: &Context,
        geometry: Geometry,
        grid: SpatialGrid,
        kinetic: &str,
        tolerance: f64,
    ) -> Result<MolecularIntegrals<f32>> {
        if self.atomic_grid.is_some() {
            return Err(invalid("PAW-NAO is float64 only; float32 is not supported"));
        }
        let (geometry, grid, basis, samples, corrections) =
            self.corrections_at::<f32>(ctx, geometry, grid)?;
        let mut integrals = MolecularIntegrals::<f32>::build_with(
            ctx,
            (geometry, grid, basis),
            samples,
            (kinetic, Some(tolerance)),
            Some(corrections),
        )?;
        integrals.paw_setup = Some(self.clone());
        Ok(integrals)
    }
    /// The basis at the geometry, its orbital samples on the grid in the scalar `R`, and the
    /// one-center corrections of the setup: what both assemblies of the integrals take.
    fn corrections_at<R: Real + Erfc + Sample>(
        self: &Arc<Self>,
        ctx: &Context,
        geometry: Geometry,
        grid: SpatialGrid,
    ) -> Result<(
        Geometry,
        SpatialGrid,
        Basis,
        RealSamples,
        MolecularCorrections,
    )> {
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
        // One task per atom on the context's workers, the frames in atom order.
        let c = {
            let basis_ref = &basis;
            let geom_ref = &geometry;
            ctx.run(|| {
                mandacaru_kernels::runtime::run_tasks(atoms.iter().enumerate().map(|(a, &s)| {
                    let sp = &species[s];
                    let st = &species_terms[s];
                    let pos = geom_ref.positions()[a];
                    move || projection::<R>(ctx, basis_ref, sp, st, pos)
                }))
                .into_iter()
                .collect::<Result<Vec<_>>>()
            })?
        };
        // Everything below is formed in the scalar `R` of the calculation. The geometry (atom
        // positions, grid points) is float64 input rounded once as it enters; the setup's
        // matrices (one-center terms, tables) are the stored numbers rounded once where they
        // are read; every product and sum is `R`'s; the matrices the integrals keep are stored
        // widened.
        let lift = |matrix: &DMatrix<f64>| matrix.map(R::constant);
        let widen = |matrix: &DMatrix<R>| matrix.map(|v| v.report());
        let pos: Vec<[R; 3]> = geometry
            .positions()
            .iter()
            .map(|p| p.map(R::constant))
            .collect();
        let c_r: Vec<DMatrix<R>> = c.iter().map(&lift).collect();
        let mut multipoles = Vec::new();
        let mut q_r: Vec<DMatrix<R>> = Vec::new();
        for (a, &s) in atoms.iter().enumerate() {
            for ch in &species_terms[s].multipoles {
                let q = &c_r[a] * lift(&ch.block) * c_r[a].transpose();
                multipoles.push(GlobalMultipole {
                    atom: a,
                    l: ch.l,
                    m: ch.m,
                });
                q_r.push(q);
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
        let mut overlap = DMatrix::<R>::zeros(m, m);
        let mut v = DMatrix::<R>::zeros(m, m);
        let mut ks_difference = DMatrix::<R>::zeros(m, m);
        // The one-center leaves `C_a K C_a^T` stay a frame per atom and a core per leaf.
        let frames: Vec<Arc<DMatrix<f64>>> = c.iter().map(|c| Arc::new(c.clone())).collect();
        let mut leaves: Vec<(f64, Leaf)> = Vec::new();
        for (a, &s) in atoms.iter().enumerate() {
            let terms = &species_terms[s];
            overlap += &c_r[a] * lift(&terms.overlap) * c_r[a].transpose();
            v += &c_r[a] * lift(&terms.coupling) * c_r[a].transpose();
            ks_difference += &c_r[a] * lift(&terms.ks_difference) * c_r[a].transpose();
            for (factor, &weight) in terms.factors.iter().zip(&terms.weights) {
                leaves.push((weight, Leaf::centered(frames[a].clone(), factor.clone())?));
            }
        }
        let sigma = R::constant(self.ion_width(&grid));
        let mut external = ctx.allocate::<f64>(g)?;
        let workers = ctx.width().max(1).min(g.max(1));
        let chunk = g.div_ceil(workers).max(1);
        let ext_slice = external.as_mut_slice();
        let grid_ref = &grid;
        let pos_ref = &pos;
        let species_ref = species;
        let atoms_ref = atoms;
        ctx.run(|| {
            mandacaru_kernels::runtime::region(|scope| {
                for (w, part) in ext_slice.chunks_mut(chunk).enumerate() {
                    let start = w * chunk;
                    scope.spawn(move || {
                        for (i, val) in part.iter_mut().enumerate() {
                            let k = start + i;
                            let point = grid_ref.point(k).map(R::constant);
                            *val = atoms_ref
                                .iter()
                                .enumerate()
                                .fold(-R::ZERO, |sum, (a, &s)| {
                                    sum + long_range_in(
                                        R::constant(species_ref[s].charge),
                                        sigma,
                                        distance(point, pos_ref[a]),
                                    )
                                })
                                .report();
                        }
                    });
                }
            });
        });
        // One accumulator per radial piece of each atom's sphere, the partial matrices added in
        // piece order, atom after atom ([`sphere_pieces`]): every route forms and adds the same
        // partials, so the matrix does not depend on the thread count.
        let active_of = |a: usize, radius: f64| -> Vec<(usize, R)> {
            active_orbitals_in(&basis, pos[a], R::constant(radius))
        };
        let local_piece = |a: usize, nodes: &SphereNodes, piece: usize| -> Result<Vec<R>> {
            let sp = &species[atoms[a]];
            let at = pos[a];
            let active_orbitals = active_of(a, local_sphere::<R>(sp, self.ion_width(&grid)).0);
            let mut phi = vec![R::ZERO; m];
            let mut weighted = vec![R::ZERO; m];
            let mut local = PointAccumulator::<R>::new(ctx, m, m)?;
            let mut memo = RadialMemo::<R>::default();
            let charge = R::constant(sp.charge);
            // `g(r)` is radial: formed once per radius, not once per direction.
            let mut radial = (R::constant(f64::NAN), R::ZERO);
            nodes.visit_in(piece, |offset: [R; 3], r: R, weight: R| {
                if r != radial.0 {
                    radial = (r, sp.local_in(r) - long_range_in(charge, sigma, r));
                }
                let g_r = radial.1;
                if g_r.mag() < R::constant(1e-15) {
                    return Ok(());
                }
                let weight = weight * g_r;
                let point: [R; 3] = std::array::from_fn(|i| at[i] + offset[i]);
                phi.fill(R::ZERO);
                for &(i, support2) in &active_orbitals {
                    let orbital = &basis.orbitals[i];
                    if squared_from(point, orbital) <= support2 {
                        phi[i] = orbital.evaluate_with_in(point, &mut memo);
                    }
                }
                for &(i, _) in &active_orbitals {
                    weighted[i] = weight * phi[i];
                }
                local.push(&phi, &weighted)
            })?;
            // The window of [`sphere_pieces`] reserves the result: it carries none of its own.
            Ok(local.finish()?.into_parts().0)
        };
        let mut values = ctx.allocate::<R>(m * m)?;
        sphere_pieces(
            ctx,
            "PAW sphere pieces",
            atoms.len(),
            LOCAL,
            PieceBytes {
                // A piece's `PointAccumulator`: its tiles and the matrix.
                running: PointAccumulator::<R>::bytes(m, m)?,
                // Its result is that matrix.
                held: product(&[m, m, size_of::<R>()])?,
            },
            |a| local_sphere::<R>(&species[atoms[a]], self.ion_width(&grid)),
            local_piece,
            |_, partial| {
                for (tot, val) in values.as_mut_slice().iter_mut().zip(&partial) {
                    *tot += *val;
                }
                Ok(())
            },
        )?;
        v += DMatrix::from_column_slice(m, m, values.as_slice());
        drop(values);
        // The stack is built once, in the calculation's precision, and handed
        // to the integrals below; the projector and its field scratch end with
        // this block.
        let samples = basis.sample(ctx, &grid, <R as Real>::PRECISION)?;
        // Cross-term `ws[a] = int phi_i phi_j V_a(r - R_A) dr`: evaluated on the spatial grid
        // rather than atom-centered quadratures because `phi_i phi_j` spans two-center products
        // against long-range multipole potentials `V_a` (`~1/r^(L+1)`). It carries ~1-2% (H2) to
        // ~15-26% (O2, H2O, CO) of the fixed-grid egg-box ripple, converges monotonically with grid
        // spacing, and is differentiated consistently in `compensation_center` + `compensation_basis`
        // (`crates/mandacaru-core/tests/paw_audit.rs`).
        let mut ws = vec![DMatrix::<R>::zeros(m, m); nch];
        {
            let stored = R::view(&samples).ok_or_else(|| {
                invalid("the orbital samples are not in the precision of the setup")
            })?;
            let mut projector = if m >= 16 {
                Some(mandacaru_math::projection::RealProjector::new(
                    ctx, stored, m, g,
                )?)
            } else {
                None
            };
            // The field is of the stack's type: a float32 stack is projected in float32.
            let mut field = field_like(ctx, stored, g)?;
            let workers = ctx.width().max(1).min(g.max(1));
            let chunk = g.div_ceil(workers).max(1);
            let dv = R::constant(grid.index.dv());
            for (a, ch) in multipoles.iter().enumerate() {
                let sp = &species[atoms[ch.atom]];
                let ch_atom_pos = pos[ch.atom];
                let radius = R::constant(sp.compensation_radius);
                let field_slice = field.as_mut_slice();
                let grid_ref = &grid;
                ctx.run(|| {
                    mandacaru_kernels::runtime::region(|scope| {
                        for (w, part) in field_slice.chunks_mut(chunk).enumerate() {
                            let start = w * chunk;
                            scope.spawn(move || {
                                for (i, val) in part.iter_mut().enumerate() {
                                    let k = start + i;
                                    let point = grid_ref.point(k).map(R::constant);
                                    let offset: [R; 3] =
                                        std::array::from_fn(|dim| point[dim] - ch_atom_pos[dim]);
                                    *val = shape_potential_at_in(
                                        distance(offset, [R::ZERO; 3]),
                                        radius,
                                        ch.l,
                                    ) * harmonic(ch.l, ch.m, offset)
                                        * dv;
                                }
                            });
                        }
                    });
                });
                if let Some(projector) = projector.as_mut() {
                    for (to, from) in ws[a]
                        .as_mut_slice()
                        .iter_mut()
                        .zip(projector.project(field.as_slice())?)
                    {
                        *to = *from;
                    }
                } else {
                    for i in 0..m {
                        for j in 0..m {
                            for k in 0..g {
                                ws[a][(i, j)] +=
                                    field_slice[k] * stored[i * g + k] * stored[j * g + k];
                            }
                        }
                    }
                }
            }
        }
        let mut total_ionic = vec![R::ZERO; nch];
        // As for the local matrix: one accumulator per atom, the partials added in atom order.
        let electrostatic_of = |b: usize| -> Result<(mandacaru_math::Buffer<R>, Vec<R>)> {
            let sp = &species[atoms[b]];
            let at = pos[b];
            let radius = R::constant(sp.compensation_radius);
            let mut electrostatic = PointAccumulator::<R>::new(ctx, nch, nch)?;
            let mut potentials = vec![R::ZERO; nch];
            let mut densities = vec![R::ZERO; nch];
            let mut ionic = vec![Series::<R>::new(); nch];
            sphere(
                sp.compensation_radius,
                0.,
                ELECTROSTATIC[0],
                ELECTROSTATIC[1],
                ELECTROSTATIC[2],
                |offset: [R; 3], r: R, weight: R| {
                    let point: [R; 3] = std::array::from_fn(|i| at[i] + offset[i]);
                    for (i, ci) in multipoles.iter().enumerate() {
                        let delta: [R; 3] = std::array::from_fn(|k| point[k] - pos[ci.atom][k]);
                        potentials[i] = shape_potential_at_in(
                            distance(delta, [R::ZERO; 3]),
                            R::constant(species[atoms[ci.atom]].compensation_radius),
                            ci.l,
                        ) * harmonic(ci.l, ci.m, delta);
                    }
                    densities.fill(R::ZERO);
                    for (j, cj) in multipoles.iter().enumerate().filter(|(_, ch)| ch.atom == b) {
                        densities[j] =
                            shape_at(r, radius, cj.l) * harmonic(cj.l, cj.m, offset) * weight;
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
                |offset: [R; 3], r: R, weight: R| {
                    let point: [R; 3] = std::array::from_fn(|i| at[i] + offset[i]);
                    let value: R = atoms
                        .iter()
                        .enumerate()
                        .filter(|(a, _)| *a != b)
                        .fold(-R::ZERO, |sum, (a, &s)| {
                            sum + species[s].local_in(distance(point, pos[a]))
                        });
                    for (i, ch) in multipoles.iter().enumerate().filter(|(_, ch)| ch.atom == b) {
                        ionic[i].add(
                            weight
                                * value
                                * shape_at(r, radius, ch.l)
                                * harmonic(ch.l, ch.m, offset),
                        );
                    }
                    Ok(())
                },
            )?;
            Ok((
                electrostatic.finish()?,
                ionic.iter().map(|series| series.value()).collect(),
            ))
        };
        let partials: Vec<Result<(mandacaru_math::Buffer<R>, Vec<R>)>> = {
            let electrostatic_of = &electrostatic_of;
            ctx.run(|| {
                mandacaru_kernels::runtime::run_tasks(
                    (0..atoms.len()).map(|b| move || electrostatic_of(b)),
                )
            })
        };
        let mut u = DMatrix::<R>::zeros(nch, nch);
        let mut ionic = vec![R::ZERO; nch];
        for partial in partials {
            let (values, ion) = partial?;
            u += DMatrix::from_column_slice(nch, nch, values.as_slice());
            for (tot, val) in ionic.iter_mut().zip(&ion) {
                *tot += *val;
            }
        }
        for (i, &value) in ionic.iter().enumerate() {
            v += &q_r[i] * value;
            total_ionic[i] += value;
        }
        if nch > 0 {
            for (weight, factor) in coupled_leaves(&u, &q_r, &ws, m)? {
                leaves.push((weight.report(), Leaf::dense(widen(&factor))));
            }
        }
        let pairs = PairCorrection::new(leaves, memory)?;
        let charges: Vec<_> = atoms.iter().map(|&s| species[s].charge).collect();
        let count = charges
            .iter()
            .fold(-R::ZERO, |sum, &q| sum + R::constant(q))
            .report();
        if count.fract().abs() > 1e-8 || count > usize::MAX as f64 {
            return Err(invalid("PAW valence electron count must be integral"));
        }
        // A request the molecule cannot carry raises here, by name; it never runs as plain DFT.
        let hubbard = self
            .hubbard
            .as_ref()
            .map(|request| hubbard::build(request, species, species_terms, atoms, &geometry, &c, m))
            .transpose()?;
        let spheres = crate::sphere_terms::MolecularSpheres::new(
            atoms
                .iter()
                .zip(&c)
                .map(|(&s, c)| (self.sphere_species[s].clone(), c.clone()))
                .collect(),
        );
        let corrections = MolecularCorrections {
            spheres: Some(spheres),
            dft: Some(PawKohnSham {
                one: widen(&ks_difference),
                // The dense leaves of `pairs`, the same matrices: held once.
                pairs: pairs.dense_part(ctx.reserve(0)?),
                core: place_cores::<R>(ctx, &grid, &geometry, atoms, |s| &species[s].xc_core)?,
                core_tau: place_cores::<R>(ctx, &grid, &geometry, atoms, |s| {
                    &species[s].xc_core_tau
                })?,
                constant: atoms
                    .iter()
                    .fold(-R::ZERO, |sum, &s| {
                        sum + R::constant(species[s].dft_constant)
                    })
                    .report(),
                relativistic_exchange: species.iter().any(|s| s.relativistic_exchange),
                memory: ctx.reserve(product(&[m, m, 8])?)?,
            }),
            external,
            overlap: widen(&overlap),
            potential: widen(&v),
            pairs: Arc::new(pairs),
            charges,
            electrons: count.round() as usize,
            core_refusal: species.iter().find_map(|s| s.core_refusal.clone()),
            hybrid_core_supported: species.iter().all(|s| s.hybrid_core_supported),
            hubbard,
            projections: Some(c),
            electrostatic: Some(widen(&u)),
            ionic: Some(total_ionic.iter().map(|v| v.report()).collect()),
        };
        Ok((geometry, grid, basis, samples, corrections))
    }
}

/// The dense leaves `(w_k, L_k)` of the quadratic form `sum_ab U_ab Q_a (x) Q_b + sum_a (Q_a (x) W_a
/// + W_a (x) Q_a)` of the compensation channels: `Q` are the projections `q`, `W` the wave
/// projections `ws`, `U` the (symmetrized) electrostatic matrix.
///
/// At float64 the form is factored through the eigenproblem of `[[U, 1], [1, 0]]`, which is the
/// factorization the float64 results are recorded against. At float32 that eigenproblem loses
/// the small negative eigenvalues (`-1/U`) to the rounding of the large ones (its leaves are a
/// cancellation of terms 16 times the sum): the same form is written as `x (x) y + y (x) x` with
/// `x_a = Q_a` and `y_a = W_a + (1/2) sum_b U_ab Q_b` (the congruence `[[1, 0], [U/2, 1]]` of
/// `[[0, 1], [1, 0]]`), whose leaves are `(x_a +- y_a) / sqrt 2` with the weights `+-1`, with no
/// eigensolver; `x` and `y` are balanced by an exact power of two per channel so the two leaves
/// do not cancel.
fn coupled_leaves<R: Real>(
    u: &DMatrix<R>,
    q: &[DMatrix<R>],
    ws: &[DMatrix<R>],
    m: usize,
) -> Result<Vec<(R, DMatrix<R>)>> {
    let nch = q.len();
    let half = R::constant(0.5);
    if <R as Real>::PRECISION == mandacaru_math::storage::Precision::Float64 {
        let coupled = DMatrix::from_fn(2 * nch, 2 * nch, |a, b| {
            if a < nch && b < nch {
                half * (u[(a, b)] + u[(b, a)])
            } else if a.abs_diff(b) == nch {
                R::ONE
            } else {
                R::ZERO
            }
        });
        let (values, vectors) = real_eigen(coupled)?;
        let mut leaves = Vec::with_capacity(2 * nch);
        for (k, weight) in values.into_iter().enumerate() {
            if weight == R::ZERO {
                continue;
            }
            let mut factor = DMatrix::<R>::zeros(m, m);
            for a in 0..nch {
                factor += &q[a] * vectors[(a, k)] + &ws[a] * vectors[(a + nch, k)];
            }
            leaves.push((weight, factor));
        }
        return Ok(leaves);
    }
    let norm = |matrix: &DMatrix<R>| matrix.iter().fold(R::ZERO, |sum, &v| sum + v * v).root();
    let mut leaves = Vec::with_capacity(2 * nch);
    for a in 0..nch {
        let mut y = ws[a].clone();
        for b in 0..nch {
            y += &q[b] * (half * (half * (u[(a, b)] + u[(b, a)])));
        }
        let (nx, ny) = (norm(&q[a]), norm(&y));
        let scale = if nx > R::ZERO && ny > R::ZERO {
            // The power of two nearest to sqrt(|y| / |x|).
            let exponent = (nalgebra::ComplexField::log2(ny / nx) * R::constant(0.5))
                .report()
                .round()
                .clamp(-30., 30.);
            R::constant(exponent.exp2())
        } else {
            R::ONE
        };
        let x = &q[a] * scale;
        let y = y / scale;
        let root = R::constant(std::f64::consts::FRAC_1_SQRT_2);
        leaves.push((R::ONE, (&x + &y) * root));
        leaves.push((-R::ONE, (&x - &y) * root));
    }
    Ok(leaves)
}
