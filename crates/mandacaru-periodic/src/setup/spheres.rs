//! Quadrature spheres around the atoms of the home cell, and the projections of the Bloch sums
//! on the projectors that live in them.
//!
//! A short-range term (a projector `p` of a cutoff `r_cut`, a short-range potential) is a
//! cell integral of a Bloch sum that unfolds to an all-space integral of the home-cell term. It
//! is evaluated on a product rule over the ball about the atom, streamed in chunks of points
//! sorted into 1-Bohr bins so that the kernels cull lattice images per block:
//!
//! ```text
//! C_{mu p}(k) = <chi_{mu k} | p_p> = sum_R e^{-i k.R} sum_x conj(phi_mu(x - R)) p_p(x) w_x
//! ```
//!
//! The sum over the points runs image by image before the phases of the k-points are applied,
//! so the work on the points does not grow with the number of k-points. Only the functions that
//! reach the sphere contribute ([`Shells::reaching`]); the others are exactly zero on it.
use super::images::{Images, Region};
use super::ions::LocalPotential;
use super::shells::{DenseRows, Radial, Sampling, Shell, Shells};
use crate::real::PeriodicReal;
use mandacaru_math::{
    gemm::complex_product, kernels, kernels::ShellImages, product, Buffer, Context, Error, Level,
    Reservation, Result,
};
use mandacaru_paw::{local_split::lattice_angular_rule, local_split::radial_rule_panels};
use nalgebra::{DMatrix, DMatrixView, Matrix3};
use num_complex::{Complex, Complex64};
use std::{collections::BTreeMap, ops::Range, sync::Arc};

/// Radial, polar and azimuthal points of a projector sphere.
pub const PROJECTION_RADIAL: usize = 64;
pub const PROJECTION_POLAR: usize = 24;
pub const PROJECTION_AZIMUTHAL: usize = 48;
/// Radial points per panel, polar and azimuthal points of a short-range local sphere.
pub const SHORT_RANGE_RADIAL: usize = 64;
pub const SHORT_RANGE_POLAR: usize = 16;
pub const SHORT_RANGE_AZIMUTHAL: usize = 36;
/// Points per chunk of a streamed sphere, and the bytes of Bloch sums one chunk may hold. A
/// chunk of 2048 points holds an eighth of the Bloch sums a chunk of 16384 did, and the sums
/// over the chunks are the same quadrature.
pub const CHUNK_POINTS: usize = 2048;
pub const CHUNK_BYTES: usize = 1 << 29;

/// Points per chunk when `kpoints` x `functions` Bloch sums (and their conjugates) of that many
/// points would pass [`CHUNK_BYTES`]: a function of the sizes alone, never of the thread count.
pub fn chunk_size(kpoints: usize, functions: usize) -> usize {
    let fit = CHUNK_BYTES / (32 * kpoints.max(1) * functions.max(1));
    CHUNK_POINTS.min(fit).max(512)
}

/// A product rule on a ball: points sorted into 1-Bohr bins, their weights (`w r^2 x` solid
/// angle) and the radius of each point's shell (a radial potential multiplies the weights).
#[derive(Debug)]
pub struct Sphere {
    pub center: [f64; 3],
    pub radius: f64,
    points: [Vec<f64>; 3],
    weights: Vec<f64>,
    radii: Vec<f64>,
    _held: Reservation,
}

impl Sphere {
    /// Gauss-Legendre in the radius (two panels when `panel` lies inside `(0, radius)`), a
    /// Gauss-Legendre by midpoint product over the angles, made invariant under the point group
    /// of the Bravais lattice `lattice` ([`lattice_angular_rule`]).
    pub fn rule(
        ctx: &Context,
        lattice: &Matrix3<f64>,
        center: [f64; 3],
        radius: f64,
        radial: usize,
        polar: usize,
        azimuthal: usize,
        panel: f64,
    ) -> Result<Self> {
        Self::rule_panels(
            ctx,
            lattice,
            center,
            radius,
            radial,
            polar,
            azimuthal,
            &[panel],
        )
    }
    /// [`Sphere::rule`] with one radial panel per gap of `panels` (the edges inside
    /// `(0, radius)`; see [`radial_rule_panels`]).
    pub fn rule_panels(
        ctx: &Context,
        lattice: &Matrix3<f64>,
        center: [f64; 3],
        radius: f64,
        radial: usize,
        polar: usize,
        azimuthal: usize,
        panels: &[f64],
    ) -> Result<Self> {
        if !(radius.is_finite() && radius > 0.) || center.iter().any(|x| !x.is_finite()) {
            return Err(Error::Invalid(
                "a sphere needs a finite center and a positive radius".into(),
            ));
        }
        let (r, w_r) = radial_rule_panels(radius, panels, radial)?;
        let (directions, w_ang) = lattice_angular_rule(ctx, lattice, polar, azimuthal)?;
        let n = r.len() * w_ang.len();
        let mut held = ctx.reserve(product(&[n, 6, 8])?)?;
        // Radial major, as the rule is generated; then the stable sort into bins.
        let at = |j: usize| (j / w_ang.len(), j % w_ang.len());
        let coordinate = |j: usize, axis: usize| {
            let (i, a) = at(j);
            center[axis] + r[i] * directions[axis][a]
        };
        // The 1-Bohr bin of every point, formed once: the sort reads it at every comparison.
        let bins = ctx.reserve(product(&[n, 24])?)?;
        let bin_of: Vec<[i64; 3]> = (0..n)
            .map(|j| std::array::from_fn(|axis| coordinate(j, axis).floor() as i64))
            .collect();
        let mut order: Vec<usize> = (0..n).collect();
        // Include the original index as a tie breaker to retain the stable
        // quadrature order without allocating a stable sort's scratch buffer.
        order.sort_unstable_by_key(|&j| (bin_of[j], j));
        drop(bin_of);
        drop(bins);
        let points = [0, 1, 2].map(|axis| order.iter().map(|&j| coordinate(j, axis)).collect());
        let weights = order
            .iter()
            .map(|&j| {
                let (i, a) = at(j);
                w_r[i] * w_ang[a]
            })
            .collect();
        let radii = order.iter().map(|&j| r[at(j).0]).collect();
        drop(order);
        held.shrink_to(product(&[n, 5, 8])?)?;
        Ok(Self {
            center,
            radius,
            points,
            weights,
            radii,
            _held: held,
        })
    }
    /// The rule of the short-range local potential of one atom: [`SHORT_RANGE_RADIAL`] points on
    /// each radial panel, the edges of the panels at the corners of the potential
    /// ([`LocalPotential::panel_edges`]) so that no node slides across one as the width `sigma`
    /// moves the outer radius.
    pub fn short_range(
        ctx: &Context,
        lattice: &Matrix3<f64>,
        center: [f64; 3],
        potential: &LocalPotential,
        sigma: f64,
    ) -> Result<Self> {
        Self::rule_panels(
            ctx,
            lattice,
            center,
            potential.reach(sigma)?,
            SHORT_RANGE_RADIAL,
            SHORT_RANGE_POLAR,
            SHORT_RANGE_AZIMUTHAL,
            &potential.panel_edges(),
        )
    }
    /// The rule of a projector: [`PROJECTION_RADIAL`] x [`PROJECTION_POLAR`] x
    /// [`PROJECTION_AZIMUTHAL`] points on one panel.
    pub fn projector(
        ctx: &Context,
        lattice: &Matrix3<f64>,
        center: [f64; 3],
        r_cut: f64,
    ) -> Result<Self> {
        Self::rule(
            ctx,
            lattice,
            center,
            r_cut,
            PROJECTION_RADIAL,
            PROJECTION_POLAR,
            PROJECTION_AZIMUTHAL,
            0.,
        )
    }
    pub fn len(&self) -> usize {
        self.weights.len()
    }
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }
    pub fn region(&self) -> Region {
        Region {
            center: self.center,
            radius: self.radius,
        }
    }
    /// Consecutive index ranges of at most `size` points.
    pub fn chunks(&self, size: usize) -> impl Iterator<Item = Range<usize>> {
        let n = self.len();
        (0..n)
            .step_by(size.max(1))
            .map(move |start| start..(start + size.max(1)).min(n))
    }
    pub fn points(&self, range: Range<usize>) -> [&[f64]; 3] {
        [0, 1, 2].map(|axis| &self.points[axis][range.clone()])
    }
    pub fn weights(&self, range: Range<usize>) -> &[f64] {
        &self.weights[range]
    }
    /// The radius of the shell each point of `range` sits on.
    pub fn radii(&self, range: Range<usize>) -> &[f64] {
        &self.radii[range]
    }
}

/// One projector function `p_{l m i}(r - c) = R_i(|r - c|) Y_lm`, complex Condon-Shortley
/// harmonics, with the atom it belongs to and the radius beyond which it vanishes.
#[derive(Clone, Debug)]
pub struct Projector {
    pub atom: usize,
    pub l: usize,
    pub m: i32,
    /// Radial index within the `(atom, l, m)` channel.
    pub index: usize,
    pub center: [f64; 3],
    pub r_cut: f64,
    pub radial: Arc<Radial>,
}

/// `p(x)` on `points` into `out`, by the Bloch kernel with the single image at the center.
pub(crate) fn evaluate<R: PeriodicReal>(
    ctx: &Context,
    projector: &Projector,
    points: [&[R]; 3],
    out: &mut [Complex<R>],
) -> Result<()> {
    let tables = projector.radial.tables::<R>();
    let spline = tables.spline(projector.l)?;
    // The function ends at the last node of its table (an endpoint-exclusive support).
    let support = R::c(f64::from_bits(projector.radial.extent().to_bits() + 1));
    out.fill(Complex::new(R::ZERO, R::ZERO));
    kernels::bloch_shell(
        ctx,
        &ShellImages {
            xyz: points,
            center: projector.center.map(R::constant),
            images: &[[R::ZERO; 3]],
            phases: &[Complex::new(R::ONE, R::ZERO)],
            support,
            spline: &spline,
            ms: &[projector.m],
            derivative: -1,
        },
        &[0],
        1,
        out,
    )
}

/// Adds `sum_x conj(chi_mu k(x)) columns[p, x]` for the shells that reach `region`, into
/// `out[(k * functions + mu) * P + p]`. `columns` is `(P, points)`, already weighted: one chunk
/// of a sphere's rule.
pub fn add_projections(
    ctx: &Context,
    shells: &Shells,
    lattice: &Matrix3<f64>,
    kpoints: &[[f64; 3]],
    region: &Region,
    points: [&[f64]; 3],
    columns: &[Complex64],
    out: &mut [Complex64],
) -> Result<()> {
    let n = points[0].len();
    let count = columns.len() / n.max(1);
    let functions = shells.functions();
    if n == 0 || columns.len() != count * n || out.len() != kpoints.len() * functions * count {
        return Err(Error::Invalid(
            "projection columns or output do not match the points".into(),
        ));
    }
    let pieces = projection_shells::<f64>(ctx, shells, lattice, kpoints, region)?;
    let points = points.map(kernels::rounded::<f64>);
    let blocks = projection_blocks(
        ctx,
        &pieces,
        [&points[0], &points[1], &points[2]],
        columns,
        None,
    )?;
    add_projection_blocks(&pieces, kpoints.len(), functions, count, &blocks, out);
    Ok(())
}

/// What the projection of a shell's Bloch sums on a sphere's columns needs of the shell, the same
/// for every chunk of the sphere: its images that reach the sphere, their phases at the k-points
/// (a projection conjugates the function: sign `-1`), the kernel's spline and the images
/// alone for the kernel, which sums over the points image by image.
struct ProjectionShell<'a, R: PeriodicReal> {
    shell: &'a Shell,
    images: Images,
    /// The images as the kernel reads them, in `R`.
    vectors: Vec<[R; 3]>,
    center: [R; 3],
    phases: Buffer<Complex<R>>,
    unit: Vec<Complex<R>>,
    tables: super::shells::RadialTables<'a, R>,
}

/// The shells of `shells` with an image that reaches `region`, ready to project.
fn projection_shells<'a, R: PeriodicReal>(
    ctx: &Context,
    shells: &'a Shells,
    lattice: &Matrix3<f64>,
    kpoints: &[[f64; 3]],
    region: &Region,
) -> Result<Vec<ProjectionShell<'a, R>>> {
    let mut pieces = Vec::new();
    for shell in shells.shells() {
        let images = Images::around(ctx, lattice, region, shell.center, shell.radial.support())?;
        if images.is_empty() {
            continue;
        }
        let tables = shell.radial.tables::<R>();
        let unit = vec![Complex::new(R::ONE, R::ZERO); images.len()];
        let phases = images.phases::<R>(ctx, kpoints, -1.)?;
        let vectors = images
            .vectors()
            .iter()
            .map(|v| v.map(R::constant))
            .collect();
        pieces.push(ProjectionShell {
            shell,
            images,
            vectors,
            center: shell.center.map(R::constant),
            phases,
            unit,
            tables,
        });
    }
    Ok(pieces)
}

/// The bytes of the blocks [`projection_blocks`] returns for `count` columns.
fn projection_bytes<R: PeriodicReal>(
    pieces: &[ProjectionShell<'_, R>],
    count: usize,
) -> Result<usize> {
    pieces.iter().try_fold(0usize, |bytes, piece| {
        bytes
            .checked_add(product(&[
                piece.images.len(),
                piece.shell.ms.len(),
                count,
                16,
            ])?)
            .ok_or(Error::Overflow)
    })
}

/// `sum_x conj(chi_mu(x - R)) columns[p, x]` over the points of one chunk, image by image and
/// without the k-point phases, for every shell of `pieces`: `(images, ms, count)` row-major.
/// `columns` is `(count, points)`, already weighted; with `axis` the Bloch sums are replaced by
/// their Cartesian derivative along it (`conj(d chi / d x_axis)`: the projection's derivative with
/// respect to minus the center of the function, the projector and its quadrature sphere held
/// fixed). Each call forms its blocks from zero and reads nothing of any other chunk.
fn projection_blocks<R: PeriodicReal>(
    ctx: &Context,
    pieces: &[ProjectionShell<'_, R>],
    points: [&[R]; 3],
    columns: &[Complex<R>],
    axis: Option<usize>,
) -> Result<Vec<Buffer<Complex<R>>>> {
    let derivative = axis.map_or(-1, |a| a.min(3) as i32);
    let n = points[0].len();
    if n == 0 || columns.len() % n != 0 {
        return Err(Error::Invalid(
            "projection columns do not match the points".into(),
        ));
    }
    pieces
        .iter()
        .map(|piece| {
            let spline = piece.tables.spline(piece.shell.l)?;
            kernels::bloch_project(
                ctx,
                &ShellImages {
                    xyz: points,
                    center: piece.center,
                    images: &piece.vectors,
                    phases: &piece.unit,
                    support: piece.tables.support(),
                    spline: &spline,
                    ms: &piece.shell.ms,
                    derivative,
                },
                columns,
            )
        })
        .collect()
}

/// Adds the `blocks` of one chunk ([`projection_blocks`]) with the k-point phases into
/// `out[(k * functions + mu) * count + p]`. The chunks of a sphere are added in the order of the
/// sphere's rule, each entry receiving its image terms one after another.
fn add_projection_blocks<R: PeriodicReal>(
    pieces: &[ProjectionShell<'_, R>],
    kpoints: usize,
    functions: usize,
    count: usize,
    blocks: &[Buffer<Complex<R>>],
    out: &mut [Complex<R>],
) {
    for (piece, blocks) in pieces.iter().zip(blocks) {
        let nm = piece.shell.ms.len();
        for k in 0..kpoints {
            for (i, &row) in piece.shell.rows.iter().enumerate() {
                let target = &mut out[(k * functions + row) * count..][..count];
                for r in 0..piece.images.len() {
                    let phase = piece.phases.as_slice()[k * piece.images.len() + r];
                    let block = &blocks.as_slice()[(r * nm + i) * count..][..count];
                    for (to, from) in target.iter_mut().zip(block) {
                        *to += phase * from;
                    }
                }
            }
        }
    }
}

/// `C[k, mu, p] = <chi_{mu k} | p_p>`, `(k, function, projector)` row-major.
///
/// Projectors of one atom with the same cutoff share one sphere and one set of Bloch-sum images.
pub fn projections<R: PeriodicReal>(
    ctx: &Context,
    shells: &Shells,
    lattice: &Matrix3<f64>,
    kpoints: &[[f64; 3]],
    projectors: &[Projector],
) -> Result<Buffer<Complex<R>>> {
    projection_slopes::<R>(ctx, shells, lattice, kpoints, projectors, None)
}

/// [`projections`] with the functions replaced by their Cartesian derivative along `axis`
/// (`<d_axis chi_mu | p_p>`; the center derivative of `C` is minus this, see
/// [`super::pulay::projection_gradient`]).
pub fn projection_slopes<R: PeriodicReal>(
    ctx: &Context,
    shells: &Shells,
    lattice: &Matrix3<f64>,
    kpoints: &[[f64; 3]],
    projectors: &[Projector],
    axis: Option<usize>,
) -> Result<Buffer<Complex<R>>> {
    weighted_projections(
        ctx,
        shells,
        lattice,
        kpoints,
        projectors,
        axis,
        Weight::Plain,
    )
}

/// [`projections`] with each projector times its Cartesian coordinate from its own center along
/// `axis`: `<chi_{mu k} | (r - R_p)_axis p_p>`, the projections the commutator of a separable
/// operator with the position needs.
pub fn moment_projections(
    ctx: &Context,
    shells: &Shells,
    lattice: &Matrix3<f64>,
    kpoints: &[[f64; 3]],
    projectors: &[Projector],
    axis: usize,
) -> Result<Buffer<Complex64>> {
    if axis > 2 {
        return Err(Error::Invalid("a moment axis is 0, 1 or 2".into()));
    }
    weighted_projections(
        ctx,
        shells,
        lattice,
        kpoints,
        projectors,
        None,
        Weight::Moment(axis),
    )
}

/// [`projections`] under a uniform vector potential `field` (Bohr^-1): each projector times the
/// gauge phase `exp(-i A.(r - R_p))`, so `sum |p_A> W <p_A|` is `exp(-i A.r) h exp(i A.r)` of a
/// separable `h`. The finite-field oracle of [`super::spin_orbit::velocity`].
pub fn phased_projections(
    ctx: &Context,
    shells: &Shells,
    lattice: &Matrix3<f64>,
    kpoints: &[[f64; 3]],
    projectors: &[Projector],
    field: [f64; 3],
) -> Result<Buffer<Complex64>> {
    if field.iter().any(|a| !a.is_finite()) {
        return Err(Error::Invalid("the vector potential must be finite".into()));
    }
    weighted_projections(
        ctx,
        shells,
        lattice,
        kpoints,
        projectors,
        None,
        Weight::Phase(field),
    )
}

/// `<chi_{mu k} | (r - R_p)_a (r - R_p)_b p_p>`, the second moment of each projector about its
/// atom's center (`axis_a`, `axis_b` in `0..3`), for the Hubbard second-moment commutator
/// `-[r_a, [r_b, V_U]]`.
pub fn second_moment_projections(
    ctx: &Context,
    shells: &Shells,
    lattice: &Matrix3<f64>,
    kpoints: &[[f64; 3]],
    projectors: &[Projector],
    axis_a: usize,
    axis_b: usize,
) -> Result<Buffer<Complex64>> {
    if axis_a >= 3 || axis_b >= 3 {
        return Err(Error::Invalid("Cartesian axes are 0, 1 or 2".into()));
    }
    weighted_projections(
        ctx,
        shells,
        lattice,
        kpoints,
        projectors,
        None,
        Weight::SecondMoment(axis_a, axis_b),
    )
}

/// What multiplies each projector on its sphere.
#[derive(Clone, Copy)]
enum Weight {
    Plain,
    /// `(r - R)_axis`.
    Moment(usize),
    /// `(r - R)_a * (r - R)_b`.
    SecondMoment(usize, usize),
    /// `exp(-i A.(r - R))`.
    Phase([f64; 3]),
}

fn weighted_projections<R: PeriodicReal>(
    ctx: &Context,
    shells: &Shells,
    lattice: &Matrix3<f64>,
    kpoints: &[[f64; 3]],
    projectors: &[Projector],
    axis: Option<usize>,
    weight: Weight,
) -> Result<Buffer<Complex<R>>> {
    let (functions, count) = (shells.functions(), projectors.len());
    if kpoints.is_empty() {
        return Err(Error::Invalid("projections need a k-point".into()));
    }
    let mut out = ctx.allocate::<Complex<R>>(product(&[kpoints.len(), functions, count])?)?;
    let mut spheres: BTreeMap<(usize, i64), Vec<usize>> = BTreeMap::new();
    for (p, projector) in projectors.iter().enumerate() {
        if !(projector.r_cut.is_finite() && projector.r_cut > 0.) {
            return Err(Error::Invalid(
                "a projector needs a positive cutoff radius".into(),
            ));
        }
        spheres
            .entry((projector.atom, (projector.r_cut * 1e12).round() as i64))
            .or_default()
            .push(p);
    }
    for members in spheres.values() {
        let first = &projectors[members[0]];
        let region = Region {
            center: first.center,
            radius: first.r_cut,
        };
        let reached = shells.reaching(ctx, lattice, &region)?;
        if reached.rows.is_empty() {
            continue;
        }
        let sphere = Sphere::projector(ctx, lattice, first.center, first.r_cut)?;
        let near = reached.rows.len();
        let mut block =
            ctx.allocate::<Complex<R>>(product(&[kpoints.len(), near, members.len()])?)?;
        let pieces = projection_shells::<R>(ctx, &reached.shells, lattice, kpoints, &region)?;
        // One chunk of the rule is formed whole and independently of every other (its weighted
        // columns, then its image blocks from zero); the blocks are added to the sphere's in the
        // order of the chunks, so the sum does not depend on which lane formed which chunk. The
        // lanes and the window of chunks held at a time are cut by the free budget: they decide
        // how many chunks are in flight, never how the sum is grouped.
        let ranges: Vec<Range<usize>> = sphere.chunks(CHUNK_POINTS).collect();
        let held = projection_bytes(&pieces, members.len())?;
        let per_lane =
            product(&[members.len(), CHUNK_POINTS, 16])?.saturating_add(held.saturating_mul(2));
        let free = ctx.free_budget_bytes();
        let lanes = ctx
            .lanes(Level::Threads, ranges.len().max(1))
            .min((free / 4 / per_lane.max(1)).max(1));
        // One lane is the serial loop, with the memory it always had: one chunk's blocks at a time.
        let window = if lanes == 1 {
            1
        } else {
            (free / 8 / held.max(1)).clamp(lanes, ranges.len().max(lanes))
        };
        for batch in ranges.chunks(window) {
            let formed = ctx.map_tasks(
                Level::Threads,
                &mut vec![(); lanes.min(batch.len())],
                batch.len(),
                |_, i| {
                    let range = batch[i].clone();
                    // The sphere's points and weights are the rule's own numbers: rounded once
                    // into `R` (at float64 the rule's tables themselves).
                    let rule_points = sphere.points(range.clone()).map(kernels::rounded::<R>);
                    let points = [&*rule_points[0], &*rule_points[1], &*rule_points[2]];
                    let weights = kernels::rounded::<R>(sphere.weights(range));
                    let chunk_len = weights.len();
                    let mut columns =
                        ctx.allocate::<Complex<R>>(product(&[members.len(), chunk_len])?)?;
                    for (row, &p) in columns.as_mut_slice().chunks_mut(chunk_len).zip(members) {
                        evaluate(ctx, &projectors[p], points, row)?;
                        for (value, w) in row.iter_mut().zip(weights.iter()) {
                            *value = value.scale(*w);
                        }
                        let center = projectors[p].center.map(R::constant);
                        match weight {
                            Weight::Plain => {}
                            Weight::Moment(a) => {
                                for (value, x) in row.iter_mut().zip(points[a]) {
                                    *value = value.scale(*x - center[a]);
                                }
                            }
                            Weight::SecondMoment(a, b) => {
                                for (i, value) in row.iter_mut().enumerate() {
                                    *value = value.scale(
                                        (points[a][i] - center[a]) * (points[b][i] - center[b]),
                                    );
                                }
                            }
                            Weight::Phase(field) => {
                                let field = field.map(R::constant);
                                for (i, value) in row.iter_mut().enumerate() {
                                    let phase: R =
                                        (0..3).map(|a| field[a] * (points[a][i] - center[a])).sum();
                                    let angle = -phase;
                                    *value *=
                                        Complex::new(R::ONE * angle.cos(), R::ONE * angle.sin());
                                }
                            }
                        }
                    }
                    projection_blocks(ctx, &pieces, points, columns.as_slice(), axis)
                },
            )?;
            for blocks in &formed {
                add_projection_blocks(
                    &pieces,
                    kpoints.len(),
                    near,
                    members.len(),
                    blocks,
                    block.as_mut_slice(),
                );
            }
        }
        for k in 0..kpoints.len() {
            for (a, &mu) in reached.rows.iter().enumerate() {
                for (b, &p) in members.iter().enumerate() {
                    out.as_mut_slice()[(k * functions + mu) * count + p] +=
                        block.as_slice()[(k * near + a) * members.len() + b];
                }
            }
        }
    }
    Ok(out)
}

/// The matrix `sum_x conj(chi_a(x)) w(x) chi_b(x)` of a weighted sphere between the functions
/// that reach it: `values` is `(k, rows, columns)` row-major, with the positions of the rows and
/// the columns in the full bases.
#[derive(Debug)]
pub struct Gram<R = f64> {
    pub rows: Vec<usize>,
    pub columns: Vec<usize>,
    pub values: Buffer<Complex<R>>,
}

/// `<bra_k | w | ket_k>` over `sphere` for every k-point; `ket = None` is the bra set again (its
/// Bloch sums are then formed once). `weights` is one value per point of the sphere, in its
/// order (quadrature weight times the radial potential), streamed in chunks of
/// [`chunk_size`] points. Only the functions that reach the sphere appear.
pub fn weighted_gram<R: PeriodicReal>(
    ctx: &Context,
    bra: &Shells,
    ket: Option<&Shells>,
    lattice: &Matrix3<f64>,
    kpoints: &[[f64; 3]],
    sphere: &Sphere,
    weights: &[f64],
) -> Result<Gram<R>> {
    weighted_cross(ctx, bra, None, ket, lattice, kpoints, sphere, weights)
}

/// [`weighted_gram`] with the bra functions replaced by their Cartesian derivative along
/// `bra_axis` (`<d_axis chi_a | w | chi_b>`, the row-center derivative of a matrix term with the
/// sphere fixed). A derivative bra needs a ket set of its own.
pub fn weighted_cross<R: PeriodicReal>(
    ctx: &Context,
    bra: &Shells,
    bra_axis: Option<usize>,
    ket: Option<&Shells>,
    lattice: &Matrix3<f64>,
    kpoints: &[[f64; 3]],
    sphere: &Sphere,
    weights: &[f64],
) -> Result<Gram<R>> {
    weighted_cross_among(
        ctx,
        bra,
        bra_axis,
        ket,
        lattice,
        (kpoints, kpoints.len()),
        sphere,
        weights,
    )
}

/// [`weighted_cross`] for the `kpoints` that are some of the `among` points of a crystal: the
/// chunk size of the quadrature is that of the whole list ([`chunk_size`]), so a point's matrix
/// is the one the whole list gives, bit for bit, whichever points the call holds.
pub(crate) fn weighted_cross_among<R: PeriodicReal>(
    ctx: &Context,
    bra: &Shells,
    bra_axis: Option<usize>,
    ket: Option<&Shells>,
    lattice: &Matrix3<f64>,
    (kpoints, among): (&[[f64; 3]], usize),
    sphere: &Sphere,
    weights: &[f64],
) -> Result<Gram<R>> {
    if weights.len() != sphere.len() || kpoints.is_empty() || among < kpoints.len() {
        return Err(Error::Invalid(
            "a sphere matrix needs one weight per point and a k-point".into(),
        ));
    }
    if bra_axis.is_some() && ket.is_none() {
        return Err(Error::Invalid(
            "a derivative bra needs a ket set of its own".into(),
        ));
    }
    let region = sphere.region();
    let left = bra.reaching(ctx, lattice, &region)?;
    let right = match ket {
        Some(set) => Some(set.reaching(ctx, lattice, &region)?),
        None => None,
    };
    let columns = right.as_ref().map_or(left.rows.clone(), |r| r.rows.clone());
    let (nb, nc, nk) = (left.rows.len(), columns.len(), kpoints.len());
    let mut values = ctx.allocate::<Complex<R>>(product(&[nk, nb, nc])?)?;
    if nb == 0 || nc == 0 {
        return Ok(Gram {
            rows: left.rows,
            columns,
            values,
        });
    }
    let sampling = Sampling {
        lattice,
        region,
        kpoints,
    };
    let functions = nb + if right.is_some() { nc } else { 0 };
    let size = chunk_size(among, functions);
    // One chunk's `nk` blocks `<bra_k| w |ket_k>`, its Bloch sums formed by single-threaded
    // kernels on the lane that runs it.
    let chunk = |range: Range<usize>| -> Result<Vec<DMatrix<Complex<R>>>> {
        let points = sphere.points(range.clone());
        let n = range.len();
        let mut chi_b = ctx.allocate::<Complex<R>>(product(&[nk, nb, n])?)?;
        let mut sink = DenseRows::new(chi_b.as_mut_slice(), nb, n);
        match bra_axis {
            None => left.shells.values(ctx, &sampling, points, &mut sink)?,
            Some(axis) => left
                .shells
                .derivatives(ctx, &sampling, points, axis, &mut sink)?,
        }
        let mut chi_c = None;
        if let Some(reached) = &right {
            let mut buffer = ctx.allocate::<Complex<R>>(product(&[nk, nc, n])?)?;
            reached.shells.values(
                ctx,
                &sampling,
                points,
                &mut DenseRows::new(buffer.as_mut_slice(), nc, n),
            )?;
            chi_c = Some(buffer);
        }
        let ket_rows = chi_c.as_ref().unwrap_or(&chi_b);
        let w = &weights[range];
        (0..nk)
            .map(|k| {
                // Column-major `(points, functions)` views of the row-major `(function, point)`.
                let a =
                    DMatrixView::from_slice(&chi_b.as_slice()[k * nb * n..(k + 1) * nb * n], n, nb);
                let source = &ket_rows.as_slice()[k * nc * n..(k + 1) * nc * n];
                let b = DMatrix::from_fn(n, nc, |x, j| source[j * n + x] * R::constant(w[x]));
                // The platform product of the real planes, not nalgebra's generic complex loops.
                complex_product(a, true, b.as_view())
            })
            .collect()
    };
    // The chunks run on the context's lanes, a window at a time, and their blocks are added in
    // chunk order: the chunk size is a function of the sizes alone, so the sum does not depend on
    // the thread count. A chunk's own kernels then spawn no threads of their own (one batch of
    // threads per shell and chunk cost more than the sums on a small crystal). The lanes are
    // capped so that the Bloch sums in flight stay within [`CHUNK_BYTES`] and within half of what
    // the context's budget has left (the other half for each lane's smaller work buffers); one
    // lane is the serial loop, with the memory it always had.
    let ranges: Vec<Range<usize>> = sphere.chunks(size).collect();
    let chunk_bytes = product(&[nk.max(1), functions.max(1), size, 16])?;
    let room = ctx.free_budget_bytes() / 2;
    let lanes = ctx
        .lanes(mandacaru_math::Level::Threads, ranges.len())
        .min((CHUNK_BYTES / chunk_bytes).max(1))
        .min((room / chunk_bytes).max(1));
    // A window of up to eight chunks per lane is in flight at once (the lanes take the next chunk
    // as they finish one, so no lane waits for the slowest of a batch of exactly `lanes`); the
    // blocks the window holds are reserved, and the window is cut by an eighth of the free budget.
    let held = product(&[nk.max(1), nb, nc, 16])?;
    let per_lane = if lanes == 1 {
        1
    } else {
        (ctx.free_budget_bytes() / 8 / held.max(1) / lanes).clamp(1, 8)
    };
    let window = lanes * per_lane;
    let _window_blocks = ctx.reserve(product(&[window.min(ranges.len().max(1)), held])?)?;
    for batch in ranges.chunks(window) {
        let blocks = ctx.map_tasks(
            mandacaru_math::Level::Threads,
            &mut vec![(); lanes.min(batch.len())],
            batch.len(),
            |_, i| chunk(batch[i].clone()),
        )?;
        for chunk_blocks in blocks {
            for (k, block) in chunk_blocks.iter().enumerate() {
                let target = &mut values.as_mut_slice()[k * nb * nc..(k + 1) * nb * nc];
                for i in 0..nb {
                    for j in 0..nc {
                        target[i * nc + j] += block[(i, j)];
                    }
                }
            }
        }
    }
    Ok(Gram {
        rows: left.rows,
        columns,
        values,
    })
}
