//! The screened exact exchange of a plane-wave state (HSE06): the grid part of the pair densities
//! of the occupied states with the compensation charges of their pairs, the kernel `v^omega(Q)` of
//! the LCAO route's hybrid, and the one-center terms of the PAW spheres from the same model.
//!
//! **What is shared with the orbital crystal.** The range-separated kernel and its divergence
//! treatment ([`screened_kernel`], [`gygi_baldereschi_screened_kernel`], [`ExxDivTreatment`]), the
//! shapes of the compensation charges of a pair (`Augmentation::pair_shapes`,
//! [`add_compensation`]), the moment blocks `B_a` of the medium and the one-center model
//! (`screened_onecenter::SphereModel`, through `Augmentation::one_center`: the exact
//! exchange of the partial waves in the sphere, the frozen short-range semilocal potential, the spin
//! remainder and the per-atom constant, with the core-valence exchange inside its species tables).
//! The semilocal functional of HSE06 is the registry's, evaluated on the grid by the same
//! `exchange_correlation_in` that the other functionals use.
//!
//! **The operator.** For a spin channel the exchange of the occupied states `psi_m` (at `k'`, weight
//! `w`, occupation `f` of a spin orbital) acts on a vector `x` at `k` as
//!
//! ```text
//! (K x)(r) = sum_m w f psi_m(r) V_m(r),    V_m = v^omega * (conj(psi_m) x + sum_a Q^a_m T_a)
//! Q^a_m = sum_pq conj(<p_p|psi_m>) B_a[p, q] <p_q|x>
//! ```
//!
//! plus the term through the projectors that the compensation charges of `x` give back
//! (`Proj * sum_a S_a B_a^+ <p|psi_m>`, `S_a = sum_Q conj(T_a) V_m`), so that `<x|K|x>` is the
//! quadratic form `sum_Q v |rho|^2` of the augmented pair density that the orbital crystal sums. The
//! `G = 0` term of the kernel follows `exxdiv_treatment`. The Hamiltonian takes `-fraction K`, the
//! one-center operator `-fraction O_s` through the projector coupling, and the energy
//! `-fraction/2 sum w f <x|K x>` plus the one-center energy (which carries its fraction).
//!
//! **Compression.** `K` is applied to the `bands` vectors of the current states once per
//! self-consistency iteration (`W = K X`, a pair transform for every occupied state and every band),
//! then compressed on their span, `K = xi xi^+` with `M = X^+ W = L L^+` and `xi = W L^-+`
//! (an adaptively compressed exchange: `xi xi^+ X = W`), so that the band solver applies a rank
//! `bands` operator. The rank-deficient directions of `M` (a pivot at rounding) carry no column.
//!
//! **The mesh.** The exchange of a state sums over the occupied states of every point of the
//! whole mesh, whatever the medium lists ([`super::stars`]): the targets are the listed points; the
//! sources are the states of each listed point moved to every point of its star (rotated on the
//! grid, conjugated when reached through time reversal), at the weight of one whole-mesh point and
//! with the wave vector of that point in the kernel and the compensation shapes. A listing that is
//! the whole mesh moves nothing.
//!
//! **Derivatives.** The forces and the stress of a whole mesh differentiate the projections of the
//! source and of the target of every pair. On a mesh the listing reduces, the sources are rotated
//! copies, so the derivative is taken through the target alone, twice (the exchange energy is
//! symmetric in the two states of a pair), and the sum over the listed targets is completed to the
//! whole mesh by the group average of the forces and of the stress that the caller applies.

use super::{
    basis::Basis,
    projectors::Projections,
    stars::{How, Place, Stars},
};
use crate::{
    input::Crystal,
    invalid,
    real::PeriodicReal,
    screened_augmentation::{add_compensation, Augmentation},
    screened_exchange::{
        gygi_baldereschi_screened_kernel, screened_kernel, ExxDivTreatment, Screening,
    },
    setup::strain_grid::VOIGT,
    solver::open::OpenCoulomb,
};
use mandacaru_communications::Ranks;
use mandacaru_math::{fft::Fft3, reciprocal, Context, Real, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::{borrow::Cow, f64::consts::PI, ops::Range};

/// What a state below this occupation (of a spin orbital) adds to the exchange: nothing.
const EMPTY: f64 = 1e-12;

/// The exchange of the states of one self-consistency iteration.
pub struct Fock<R: Real> {
    /// `sqrt(fraction) xi` of every (spin channel, k-point), `n_G x bands`: the Hamiltonian takes
    /// `-compressed compressed^+`.
    pub compressed: Vec<DMatrix<Complex<R>>>,
    /// `-fraction O_s` of every spin channel (`p x p`), added to the projector coupling.
    pub one_center: Vec<DMatrix<Complex<R>>>,
    /// The exchange energy of the grid pair densities and their compensation charges.
    pub grid_energy: R,
    /// The energy of the spheres (fraction and constant included).
    pub one_center_energy: R,
    /// The largest `|M - M^+|` of the matrices `M = X^+ K X` of the points, relative to their largest
    /// element: the exchange operator is Hermitian, so this is rounding (a diagnostic; the matrix
    /// is symmetrized before it is compressed).
    pub asymmetry: R,
}

impl<R: Real> Fock<R> {
    /// The exchange energy (Hartree).
    pub fn energy(&self) -> R {
        self.grid_energy + self.one_center_energy
    }
}

/// An occupied state of the whole mesh seen from a target: its field on the grid, its weight and
/// the `y_a = B_a^+ <p|psi>` of the compensation charge of every pair with it.
struct Source<'a, R: Real> {
    /// The listed point the state was moved from, and its band.
    point: usize,
    band: usize,
    /// `w f`: the weight of the point of the whole mesh times the occupation of the spin orbital.
    weight: R,
    /// The periodic part of the state on the grid, backward transformed (carries `1 / N`).
    field: Cow<'a, [Complex<R>]>,
    /// `components * p` rows by `channels`.
    y: DMatrix<Complex<R>>,
}

/// An occupied state of a listed point, before it is moved to the points of its star.
struct Listed<R: Real> {
    band: usize,
    /// The occupation of the spin orbital, degeneracy included.
    occupation: R,
    /// The backward transform of the state's box (carries `1 / N`).
    field: Vec<Complex<R>>,
    /// `<p | psi>`.
    projected: Vec<Complex<R>>,
}

/// How the interaction is cut and its `Q = 0` term treated: a periodic crystal takes the screened
/// kernel with the [`ExxDivTreatment`] of its option; a molecule alone in a box
/// ([`crate::setup::PeriodicSetup::with_open_boundaries`]) takes the screened interaction of open
/// space on its box ([`OpenCoulomb::screened_potential`]), which has no `Q = 0` term to treat.
#[derive(Clone, Copy, Debug)]
pub enum Divergence {
    Periodic(ExxDivTreatment),
    /// A cluster in its box: the interaction is solved in open space ([`OpenCoulomb`]), not tabulated.
    Truncated,
}

impl Divergence {
    /// The option `treatment` of a crystal, or a cluster in its box (`truncation` set).
    pub fn of(treatment: ExxDivTreatment, truncation: Option<f64>) -> Self {
        truncation.map_or(Self::Periodic(treatment), |_| Self::Truncated)
    }
}

/// The kernel `v^omega(Q)` on the reciprocal set of a pair of total wave vector `kappa`, `Q =
/// G + kappa`, with the divergence of the `Q = 0` term treated by `exxdiv` for a point of weight
/// `weight` in a cell of volume `volume`. A table of the geometry: float64, rounded once.
fn kernel<R: PeriodicReal>(
    ctx: &Context,
    medium: &Crystal<R>,
    kappa: [f64; 3],
    weight: f64,
    omega: f64,
    exxdiv: Divergence,
    volume: f64,
) -> Result<std::sync::Arc<Vec<R>>> {
    let tag: u8 = match exxdiv {
        Divergence::Truncated => 0,
        Divergence::Periodic(ExxDivTreatment::None) => 1,
        Divergence::Periodic(ExxDivTreatment::GygiBaldereschi) => 2,
    };
    let key = (
        kappa.map(|v| (v * 1e9).round() as i64),
        weight.to_bits(),
        omega.to_bits(),
        tag,
    );
    if let Ok(cache) = medium.exchange_kernel_cache.lock() {
        if let Some(hit) = cache.get(&key) {
            return Ok(hit.clone());
        }
    }
    let symbols = reciprocal::bloch(ctx, &medium.grid, kappa)?;
    let squares = symbols.squares.as_slice();
    let exxdiv = match exxdiv {
        Divergence::Periodic(treatment) => treatment,
        Divergence::Truncated if medium.open.is_some() => {
            return Ok(std::sync::Arc::new(Vec::new()))
        }
        Divergence::Truncated => {
            return Err(invalid(
                "a cluster in a box needs its open-space solver: the crystal has none",
            ))
        }
    };
    let built = std::sync::Arc::new(
        squares
            .iter()
            .map(|&q2| {
                R::constant(if q2 > 1e-12 {
                    screened_kernel(q2, omega)
                } else {
                    match exxdiv {
                        ExxDivTreatment::GygiBaldereschi => {
                            let qc = (6.0 * PI * PI * weight / volume).cbrt();
                            gygi_baldereschi_screened_kernel(qc, omega)
                        }
                        ExxDivTreatment::None => screened_kernel(0.0, omega),
                    }
                })
            })
            .collect::<Vec<R>>(),
    );
    if let Ok(mut cache) = medium.exchange_kernel_cache.lock() {
        cache.entry(key).or_insert_with(|| built.clone());
    }
    Ok(built)
}

/// The constants of the pair loop of a crystal: the grid and the compensation channels.
struct Frame<R: Real> {
    n: usize,
    p: usize,
    channels: usize,
    /// The spin components of a state: 1, or 2 for a spinor, whose fields and projections are
    /// stacked component after component (`components * n` grid values, `components * p`
    /// projections) and whose pair density sums over the components.
    components: usize,
    /// `N / dv`: the pair density of the grid products in the units of the kernel.
    to_pair: R,
    /// `dv / N`: a sum over `Q` as a charge.
    to_charge: Complex<R>,
}

impl<R: Real> Frame<R> {
    /// The rows of a state's stacked projections.
    fn stack(&self) -> usize {
        self.components * self.p
    }

    fn of(medium: &Crystal<R>) -> Self {
        let n = medium.grid.index.points();
        let dv = medium.grid.index.dv();
        Self {
            n,
            p: medium.p,
            channels: medium.channels,
            components: if medium.spinor { 2 } else { 1 },
            to_pair: R::constant(n as f64 / dv),
            to_charge: Complex::new(R::constant(dv / n as f64), R::ZERO),
        }
    }
}

/// The state `column` of a sphere on the grid, `backward` transformed (carries `1 / N`); a spinor's
/// two components are transformed one after the other and stacked.
fn field_of<R: PeriodicReal>(
    fft: &mut Fft3<R>,
    sphere: &mandacaru_math::wave_sphere::WaveSphere,
    column: &[Complex<R>],
    n: usize,
    components: usize,
) -> Result<Vec<Complex<R>>> {
    let waves = column.len() / components;
    let mut field = vec![Complex::new(R::ZERO, R::ZERO); components * n];
    for (part, to) in column.chunks_exact(waves).zip(field.chunks_exact_mut(n)) {
        sphere.scatter(1, part, to)?;
        fft.transform(to, true)?;
    }
    Ok(field)
}

/// `P^+ x` of every spin component of the states `x`, stacked (`components * p` rows): the
/// projections of a collinear state, or of the two halves of a spinor.
pub(super) fn project_stacked<R: PeriodicReal>(
    projector: &DMatrix<Complex<R>>,
    x: &DMatrix<Complex<R>>,
    components: usize,
) -> DMatrix<Complex<R>> {
    if components == 1 {
        return projector.adjoint() * x;
    }
    let waves = x.nrows() / components;
    let p = projector.ncols();
    let mut out = DMatrix::<Complex<R>>::zeros(components * p, x.ncols());
    for s in 0..components {
        let block = projector.adjoint() * x.rows(s * waves, waves);
        out.rows_mut(s * p, p).copy_from(&block);
    }
    out
}

/// The occupied states of the channel `s`, listed point after point.
fn listed_states<R: PeriodicReal>(
    occupied: &Occupied<'_, R>,
    fft: &mut Fft3<R>,
    frame: &Frame<R>,
    s: usize,
) -> Result<Vec<Vec<Listed<R>>>> {
    let medium = occupied.medium;
    let nk = medium.points.len();
    let mut all = Vec::with_capacity(nk);
    for k in 0..nk {
        let x = &occupied.vectors[s * nk + k];
        let a = project_stacked(occupied.projections.matrix(k), x, frame.components);
        let mut states = Vec::new();
        for (m, &f) in occupied.occupations[s * nk + k].iter().enumerate() {
            if f.report() <= EMPTY {
                continue;
            }
            states.push(Listed {
                band: m,
                occupation: f,
                field: field_of(
                    fft,
                    occupied.basis.sphere(k),
                    &x.as_slice()[m * x.nrows()..(m + 1) * x.nrows()],
                    frame.n,
                    frame.components,
                )?,
                projected: a.column(m).iter().copied().collect(),
            });
        }
        all.push(states);
    }
    Ok(all)
}

/// The sources that the listed states of point `q` give at `place` of its star: their fields and
/// projections moved there, at the weight of that point.
fn sources_at<'a, R: PeriodicReal>(
    medium: &Crystal<R>,
    augmentation: &Augmentation<'_, R>,
    stars: &Stars<R>,
    frame: &Frame<R>,
    q: usize,
    place: &Place<R>,
    listed: &'a [Listed<R>],
) -> Result<Vec<Source<'a, R>>> {
    let (p, channels) = (frame.p, frame.channels);
    let degeneracy = medium.degeneracy();
    let k = medium.points[q].k;
    let mut sources = Vec::with_capacity(listed.len());
    for state in listed {
        let field = stars.field(medium, k, place, &state.field)?;
        let a = stars.projections(medium, augmentation, k, place, &state.projected)?;
        // y_a[q] = sum_p conj(B_a[p, q]) a_p
        let mut y = DMatrix::<Complex<R>>::zeros(frame.stack(), channels);
        for ch in 0..channels {
            let block = &medium.blocks.as_slice()[ch * p * p..(ch + 1) * p * p];
            for s in 0..frame.components {
                for row in 0..p {
                    y[(s * p + row, ch)] = (0..p)
                        .map(|pp| block[pp * p + row].conj() * a[s * p + pp])
                        .sum();
                }
            }
        }
        sources.push(Source {
            point: q,
            band: state.band,
            weight: place.weight * state.occupation / R::constant(degeneracy),
            field,
            y,
        });
    }
    Ok(sources)
}

/// The potential `V = v^omega rho` of the augmented pair density of `source` with the target state
/// whose field is `target` and whose compensation moments with the source are `moment`: `buffer`
/// holds the pair density `rho` and `potential` the product with the kernel `table`.
#[allow(clippy::too_many_arguments)]
fn pair_potential<R: PeriodicReal>(
    fft: &mut Fft3<R>,
    frame: &Frame<R>,
    source: &Source<'_, R>,
    target: &[Complex<R>],
    moment: &[Complex<R>],
    shapes: &[Complex<R>],
    table: &[R],
    open: Option<(&OpenCoulomb<R>, f64)>,
    buffer: &mut [Complex<R>],
    potential: &mut [Complex<R>],
) -> Result<()> {
    let n = buffer.len();
    for (r, out) in buffer.iter_mut().enumerate() {
        let mut sum = source.field[r].conj() * target[r];
        for s in 1..frame.components {
            sum += source.field[s * n + r].conj() * target[s * n + r];
        }
        *out = sum;
    }
    fft.transform(buffer, false)?;
    for value in buffer.iter_mut() {
        *value = value.scale(frame.to_pair);
    }
    add_compensation(buffer, moment, shapes);
    if let Some((cluster, omega)) = open {
        // A cluster in its box: the pair density in open space (every pair of points inside the box
        // with its full screened interaction, no image), not the density times a cut kernel in
        // reciprocal space.
        potential.copy_from_slice(buffer);
        fft.transform(potential, true)?;
        cluster.screened_potential(omega, potential)?;
        fft.transform(potential, false)?;
        return Ok(());
    }
    for (v, (rho, &weight)) in potential.iter_mut().zip(buffer.iter().zip(table)) {
        *v = rho.scale(weight);
    }
    Ok(())
}

/// `S_a = (dv / N) sum_Q conj(T_a) V`: the compensation's share of the potential `V`.
fn returned_charges<R: PeriodicReal>(
    frame: &Frame<R>,
    shapes: &[Complex<R>],
    potential: &[Complex<R>],
) -> Vec<Complex<R>> {
    (0..frame.channels)
        .map(|ch| {
            let row = &shapes[ch * frame.n..(ch + 1) * frame.n];
            let sum: Complex<R> = row.iter().zip(potential).map(|(t, v)| t.conj() * v).sum();
            sum * frame.to_charge
        })
        .collect()
}

/// The shapes and the kernel of the pairs whose wave vectors differ by `kappa = k_target - k_source`.
struct Pairing<R: Real> {
    /// The weight of the source's point (the `Q = 0` treatment reads it).
    weight: f64,
    kappa: [f64; 3],
    table: std::sync::Arc<Vec<R>>,
    shapes: mandacaru_math::Buffer<Complex<R>>,
}

fn pairing<R: PeriodicReal>(
    medium: &Crystal<R>,
    augmentation: &crate::screened_augmentation::Augmentation<'_, R>,
    target: [f64; 3],
    place: &Place<R>,
    omega: f64,
    exxdiv: Divergence,
    volume: f64,
) -> Result<Pairing<R>> {
    let kappa: [f64; 3] = std::array::from_fn(|c| target[c] - place.k[c]);
    let weight = place.weight.report();
    Ok(Pairing {
        weight,
        kappa,
        table: kernel(
            &medium.context,
            medium,
            kappa,
            weight,
            omega,
            exxdiv,
            volume,
        )?,
        shapes: augmentation.pair_shapes(medium, kappa)?,
    })
}

/// The occupied states that act as the sources of the exchange: the converged (or current) states
/// of the points a crystal lists, with their occupations (degeneracy included, as the density takes
/// them). The whole mesh they stand for is [`Stars`] of the crystal.
pub struct Occupied<'a, R: PeriodicReal> {
    pub medium: &'a Crystal<R>,
    pub basis: &'a Basis<R>,
    pub projections: &'a Projections<R>,
    /// `spins * nk` blocks of `n_G x bands`, spin-major.
    pub vectors: &'a [DMatrix<Complex<R>>],
    pub occupations: &'a [Vec<R>],
}

/// The states on which the exchange acts: `spins * nk'` blocks of `n_G x bands` at the points of
/// `medium` (the crystal of the sources, or another listing of the same cell: the points of a band
/// path).
pub struct Targets<'a, R: PeriodicReal> {
    pub medium: &'a Crystal<R>,
    pub basis: &'a Basis<R>,
    pub projections: &'a Projections<R>,
    pub vectors: &'a [DMatrix<Complex<R>>],
}

/// `W = K X` of every (spin channel, target point of `range`): the grid part of the exchange of the
/// occupied states applied to the target vectors `X`, the compensation through the projectors.
/// `done` takes `(spin, point, X, W, <p|X>)` of each, in order. The sources are the occupied states
/// of every point whatever the range: a rank of a group applies the exchange to its own targets.
fn apply<R: PeriodicReal>(
    occupied: &Occupied<'_, R>,
    targets: &Targets<'_, R>,
    range: Range<usize>,
    fft: &mut Fft3<R>,
    exxdiv: Divergence,
    mut done: impl FnMut(
        usize,
        usize,
        &DMatrix<Complex<R>>,
        &DMatrix<Complex<R>>,
        &DMatrix<Complex<R>>,
    ) -> Result<()>,
) -> Result<()> {
    let medium = occupied.medium;
    let Screening { omega, .. } = Screening::of(medium)?;
    let augmentation = medium.hybrid_augmentation()?;
    let ctx = &medium.context;
    let (nk, spins, p) = (medium.points.len(), medium.spins, medium.p);
    if occupied.vectors.len() != spins * nk || occupied.occupations.len() != occupied.vectors.len()
    {
        return Err(invalid(
            "the exchange needs the states and occupations of every spin channel and k-point",
        ));
    }
    let targets_nk = targets.vectors.len() / spins.max(1);
    if targets_nk * spins != targets.vectors.len() || targets_nk != targets.medium.points.len() {
        return Err(invalid(
            "the exchange needs the states of every spin channel and point of its targets",
        ));
    }
    let stars = Stars::new(medium)?;
    let frame = Frame::of(medium);
    let (n, channels) = (frame.n, frame.channels);
    let volume = medium.grid.index.dv() * n as f64;
    let bands = targets.vectors.first().map_or(0, DMatrix::ncols);
    let scalar = std::mem::size_of::<Complex<R>>();
    // The fields of every occupied state of a spin channel, the working fields of a target and, on a
    // listing the whole mesh is not, the moved states of one place.
    let components = frame.components;
    let _held = ctx.reserve(
        (nk * bands * n * 2 * scalar * components)
            .saturating_add(bands * n * 2 * scalar * components)
            .saturating_add(if stars.is_whole() {
                0
            } else {
                bands * n * 2 * scalar * components
            })
            .saturating_add(4 * n * scalar * (1 + channels)),
    )?;
    let mut buffer = vec![Complex::new(R::ZERO, R::ZERO); n];
    let mut potential = vec![Complex::new(R::ZERO, R::ZERO); n];
    for s in 0..spins {
        let listed = listed_states(occupied, fft, &frame, s)?;
        for k in range.clone() {
            let x = &targets.vectors[s * targets_nk + k];
            let sphere = targets.basis.sphere(k);
            let (rows, count) = x.shape();
            let a_target = project_stacked(targets.projections.matrix(k), x, components);
            let mut fields = Vec::with_capacity(count);
            for j in 0..count {
                fields.push(field_of(
                    fft,
                    sphere,
                    &x.as_slice()[j * rows..(j + 1) * rows],
                    n,
                    components,
                )?);
            }
            let mut accumulated = vec![vec![Complex::new(R::ZERO, R::ZERO); components * n]; count];
            let mut back = DMatrix::<Complex<R>>::zeros(frame.stack(), count);
            let wave_vector = targets.medium.points[k].k;
            for (q, states) in listed.iter().enumerate() {
                for place in stars.places(q) {
                    // The sources of one point of the whole mesh share the kernel and the shapes.
                    let pairs = pairing(
                        medium,
                        &augmentation,
                        wave_vector,
                        place,
                        omega,
                        exxdiv,
                        volume,
                    )?;
                    let shapes = pairs.shapes.as_slice();
                    let sources =
                        sources_at(medium, &augmentation, &stars, &frame, q, place, states)?;
                    for source in &sources {
                        // Q^a_j = sum_q conj(y_a[q]) a_target[q, j]
                        let moments = source.y.adjoint() * &a_target;
                        for j in 0..count {
                            let moment: Vec<Complex<R>> =
                                moments.column(j).iter().copied().collect();
                            pair_potential(
                                fft,
                                &frame,
                                source,
                                &fields[j],
                                &moment,
                                shapes,
                                &pairs.table,
                                medium.open.as_deref().map(|open| (open, omega)),
                                &mut buffer,
                                &mut potential,
                            )?;
                            // The compensation's share of the potential, handed back to the projectors.
                            let returned = returned_charges(&frame, shapes, &potential);
                            let returned = DMatrix::from_column_slice(channels, 1, &returned);
                            let give = &source.y * returned;
                            for row in 0..frame.stack() {
                                back[(row, j)] += give[(row, 0)].scale(source.weight);
                            }
                            fft.transform(&mut potential, true)?;
                            for (to, (m, v)) in accumulated[j]
                                .iter_mut()
                                .zip(source.field.iter().zip(potential.iter().cycle()))
                            {
                                *to += (m * v).scale(source.weight);
                            }
                        }
                    }
                }
            }
            // W = K X: the grid part back to coefficients, the compensation through the projectors.
            let mut w = DMatrix::<Complex<R>>::zeros(rows, count);
            let mut coefficients = vec![Complex::new(R::ZERO, R::ZERO); rows];
            let waves = rows / components;
            for (j, field) in accumulated.iter_mut().enumerate() {
                for (part, out) in field
                    .chunks_exact_mut(n)
                    .zip(coefficients.chunks_exact_mut(waves))
                {
                    fft.transform(part, false)?;
                    sphere.gather(1, part, out)?;
                }
                w.column_mut(j).copy_from_slice(&coefficients);
            }
            if components == 1 {
                w += targets.projections.matrix(k) * &back;
            } else {
                for s in 0..components {
                    let give = targets.projections.matrix(k) * back.rows(s * p, p);
                    let mut rows_of = w.rows_mut(s * waves, waves);
                    rows_of += give;
                }
            }
            done(s, k, x, &w, &a_target)?;
        }
    }
    Ok(())
}

/// The exchange of the states `vectors` (`spins * nk` blocks of `n_G x bands`, spin-major) with the
/// occupations `occupations` (degeneracy included, as the density takes them).
#[allow(clippy::too_many_arguments)]
pub fn build<R: PeriodicReal>(
    medium: &Crystal<R>,
    basis: &Basis<R>,
    projections: &Projections<R>,
    fft: &mut Fft3<R>,
    vectors: &[DMatrix<Complex<R>>],
    occupations: &[Vec<R>],
    exxdiv: Divergence,
) -> Result<Fock<R>> {
    build_on(
        Ranks::whole(),
        medium,
        basis,
        projections,
        fft,
        vectors,
        occupations,
        exxdiv,
    )
}

/// [`build`] on the ranks of a group: every rank holds the states and occupations of every point
/// (the sources), applies the exchange to the targets of its own block of k-points
/// ([`Ranks::block`]) and keeps their compressed operators (the other entries of `compressed` are
/// empty placeholders); the energy is the fixed-order fold of the terms of the points (the
/// accumulator passes from rank to rank, each continuing the serial loop) and the sphere terms are
/// formed by every rank from the same sources, so each rank holds the exchange energy and the
/// sphere operators of one process to the bit, at any rank count. One rank owns every point and
/// the result is [`build`]'s.
#[allow(clippy::too_many_arguments)]
pub fn build_on<R: PeriodicReal>(
    ranks: Ranks<'_>,
    medium: &Crystal<R>,
    basis: &Basis<R>,
    projections: &Projections<R>,
    fft: &mut Fft3<R>,
    vectors: &[DMatrix<Complex<R>>],
    occupations: &[Vec<R>],
    exxdiv: Divergence,
) -> Result<Fock<R>> {
    let Screening { fraction, .. } = Screening::of(medium)?;
    let nk = medium.points.len();
    let occupied = Occupied {
        medium,
        basis,
        projections,
        vectors,
        occupations,
    };
    let targets = Targets {
        medium,
        basis,
        projections,
        vectors,
    };
    let owned = ranks.block(0..nk);
    let sqrt_fraction = R::constant(fraction.sqrt());
    let half_fraction = R::constant(0.5 * fraction);
    let mut compressed = vec![DMatrix::<Complex<R>>::zeros(0, 0); vectors.len()];
    // The terms of the energy of every (spin channel, own point), in the order the serial loop
    // subtracts them.
    let mut terms: Vec<Vec<R>> = Vec::with_capacity(vectors.len());
    let (mut skew, mut scale) = (R::ZERO, R::ZERO);
    let local = apply(
        &occupied,
        &targets,
        owned.clone(),
        fft,
        exxdiv,
        |s, k, x, w, _| {
            // The energy of the points' own states.
            let weight = medium.points[k].weight;
            let occupation = &occupations[s * nk + k];
            let count = x.ncols();
            let exchange_matrix = x.adjoint() * w;
            for i in 0..count {
                for j in 0..count {
                    let off = (exchange_matrix[(i, j)] - exchange_matrix[(j, i)].conj())
                        .norm_sqr()
                        .sqrt();
                    if off > skew {
                        skew = off;
                    }
                    let size = exchange_matrix[(i, j)].norm_sqr().sqrt();
                    if size > scale {
                        scale = size;
                    }
                }
            }
            terms.push(
                occupation
                    .iter()
                    .enumerate()
                    .map(|(j, &f)| half_fraction * weight * f * exchange_matrix[(j, j)].re)
                    .collect(),
            );
            compressed[s * nk + k] = compress(&exchange_matrix, w, sqrt_fraction);
            Ok(())
        },
    );
    // A rank that failed (out of memory, say) must not leave the others waiting in the fold.
    ranks.together(local)?;
    let spins = medium.spins;
    let mut wire = [R::ZERO];
    for s in 0..spins {
        let own = &terms[s * owned.len()..(s + 1) * owned.len()];
        ranks.fold(&mut wire, &mut |wire| {
            for row in own {
                for &term in row {
                    wire[0] -= term;
                }
            }
            Ok(())
        })?;
    }
    let grid_energy = wire[0];
    let (skew, scale) = (ranks.largest(skew)?, ranks.largest(scale)?);
    let (one_center, one_center_energy) = one_center_terms(&occupied, fraction)?;
    Ok(Fock {
        compressed,
        one_center,
        grid_energy,
        one_center_energy,
        asymmetry: if scale > R::ZERO {
            skew / scale
        } else {
            R::ZERO
        },
    })
}

/// `sqrt(fraction) xi` of every (spin channel, target point): the exchange of the `occupied` states
/// compressed on the span of the `targets` ([`compress`]), for points the occupied states are not
/// listed at (the points of a band path). The sphere terms are those of the occupied states
/// ([`one_center_terms`]).
pub fn build_at<R: PeriodicReal>(
    occupied: &Occupied<'_, R>,
    targets: &Targets<'_, R>,
    fft: &mut Fft3<R>,
    exxdiv: Divergence,
) -> Result<Vec<DMatrix<Complex<R>>>> {
    let Screening { fraction, .. } = Screening::of(occupied.medium)?;
    let sqrt_fraction = R::constant(fraction.sqrt());
    let mut compressed = Vec::with_capacity(targets.vectors.len());
    apply(
        occupied,
        targets,
        0..targets.medium.points.len(),
        fft,
        exxdiv,
        |_, _, x, w, _| {
            compressed.push(compress(&(x.adjoint() * w), w, sqrt_fraction));
            Ok(())
        },
    )?;
    Ok(compressed)
}

/// The one-center terms of the exact exchange of the `occupied` states: `-fraction O_s` of every
/// spin channel (`p x p`, added to the projector coupling) and the energy of the spheres. The
/// projected density `sum w f a a^+` is the whole mesh's: every listed point's, moved to each point
/// of its star.
pub fn one_center_terms<R: PeriodicReal>(
    occupied: &Occupied<'_, R>,
    fraction: f64,
) -> Result<(Vec<DMatrix<Complex<R>>>, R)> {
    let medium = occupied.medium;
    let augmentation = medium.hybrid_augmentation()?;
    let stars = Stars::new(medium)?;
    let (nk, spins) = (medium.points.len(), medium.spins);
    // A spinor's density is the `2p x 2p` matrix of its stacked projections.
    let components = if medium.spinor { 2 } else { 1 };
    let p = components * medium.p;
    let mut projected: Vec<DMatrix<Complex<R>>> = vec![DMatrix::zeros(p, p); spins];
    for (s, total) in projected.iter_mut().enumerate() {
        for k in 0..nk {
            let x = &occupied.vectors[s * nk + k];
            let a = project_stacked(occupied.projections.matrix(k), x, components);
            let occupation = &occupied.occupations[s * nk + k];
            let weight = medium.points[k].weight;
            if stars.is_whole() {
                let density =
                    DMatrix::from_fn(p, a.ncols(), |i, j| a[(i, j)].scale(weight * occupation[j]));
                *total += density * a.adjoint();
            } else {
                let own = DMatrix::from_fn(p, a.ncols(), |i, j| a[(i, j)].scale(occupation[j]))
                    * a.adjoint();
                for place in stars.places(k) {
                    *total +=
                        stars.density(medium, &augmentation, medium.points[k].k, place, &own)?
                            * Complex::new(place.weight, R::ZERO);
                }
            }
        }
    }
    // A time-reversal-symmetric spinor has a charge density the reversal leaves alone, whatever the
    // residual of the states it was summed from: the sphere model needs exactly that.
    if medium.spinor && medium.time_reversal {
        let reversal = Place {
            how: How::Reversed,
            k: [0.; 3],
            weight: R::ONE,
        };
        let half = Complex::new(R::constant(0.5), R::ZERO);
        for total in projected.iter_mut() {
            let reversed = stars.density(medium, &augmentation, [0.; 3], &reversal, total)?;
            *total = (&*total + reversed) * half;
        }
    }
    let model = augmentation
        .one_center()
        .ok_or_else(|| invalid("the hybrid crystal carries no one-center model"))?;
    let terms = if medium.spinor {
        model.spinor(&medium.context, &projected[0])?
    } else {
        model.collinear(&medium.context, &projected)?
    };
    let minus_fraction = Complex::new(R::constant(-fraction), R::ZERO);
    Ok((
        terms.operators.iter().map(|o| o * minus_fraction).collect(),
        terms.energy,
    ))
}

/// `sqrt(fraction) xi` with `xi xi^+ X = W` on the span of `X`: `M = X^+ W = L L^+` (Cholesky of a
/// positive semidefinite matrix, a pivot at rounding leaves its column empty) and `xi = W L^-+`.
fn compress<R: PeriodicReal>(
    m: &DMatrix<Complex<R>>,
    w: &DMatrix<Complex<R>>,
    sqrt_fraction: R,
) -> DMatrix<Complex<R>> {
    let b = m.nrows();
    let half = Complex::new(R::constant(0.5), R::ZERO);
    let m = (m + m.adjoint()) * half;
    let largest = (0..b).fold(
        R::ZERO,
        |a, i| if m[(i, i)].re > a { m[(i, i)].re } else { a },
    );
    let floor = largest * R::EPS * R::constant(64.);
    let mut l = DMatrix::<Complex<R>>::zeros(b, b);
    let mut empty = vec![false; b];
    for j in 0..b {
        let mut d = m[(j, j)].re;
        for t in 0..j {
            d -= l[(j, t)].norm_sqr();
        }
        if d <= floor {
            empty[j] = true;
            continue;
        }
        let root = d.sqrt();
        l[(j, j)] = Complex::new(root, R::ZERO);
        for i in j + 1..b {
            let mut s = m[(i, j)];
            for t in 0..j {
                s -= l[(i, t)] * l[(j, t)].conj();
            }
            l[(i, j)] = s.unscale(root);
        }
    }
    let mut xi = DMatrix::<Complex<R>>::zeros(w.nrows(), b);
    for j in 0..b {
        if empty[j] {
            continue;
        }
        let mut column: Vec<Complex<R>> = w.column(j).iter().copied().collect();
        for t in 0..j {
            if empty[t] {
                continue;
            }
            let c = l[(j, t)].conj();
            for (value, x) in column.iter_mut().zip(xi.column(t).iter()) {
                *value -= *x * c;
            }
        }
        let root = l[(j, j)].re;
        for (to, value) in xi.column_mut(j).iter_mut().zip(column) {
            *to = value.unscale(root);
        }
    }
    // The recursion above needs the unscaled columns; the fraction goes in last.
    xi.iter_mut().for_each(|z| *z = z.scale(sqrt_fraction));
    xi
}

/// One (target state, source state) pair of the sweep of [`sweep`].
struct PairView<'a, R: Real> {
    /// The spin channel, the target's k-point and its band.
    spin: usize,
    k: usize,
    band: usize,
    source: &'a Source<'a, R>,
    /// Whether the mesh is listed whole: the source is a state of the listing itself, so its own
    /// projections can be differentiated. A source moved from another listed point is a rotated
    /// copy; the derivative is then taken through the target alone, twice.
    listed: bool,
    /// `fraction w_k f_j sw`: minus twice the weight of the pair in the exchange energy
    /// `E = -fraction / 2 sum w f sw N`, `N = (dv / N) sum_Q conj(rho) V`.
    coefficient: R,
    /// The augmented pair density `rho` and its potential `V = v rho`.
    density: &'a [Complex<R>],
    potential: &'a [Complex<R>],
    /// The compensation moments `Q^a` of the pair, `S_a = (dv / N) sum_Q conj(T_a) V`, and `B_a a_j`
    /// of every channel.
    moment: &'a [Complex<R>],
    returned: &'a [Complex<R>],
    ba: &'a [Vec<Complex<R>>],
}

/// What a derivative of the exchange energy takes from the pairs of the sweep.
trait PairVisitor<R: PeriodicReal> {
    /// The kernel and the shapes of the next group of pairs are `pairing`.
    fn pairing(
        &mut self,
        medium: &Crystal<R>,
        augmentation: &Augmentation<'_, R>,
        pairing: &Pairing<R>,
    ) -> Result<()>;
    fn pair(&mut self, medium: &Crystal<R>, frame: &Frame<R>, pair: &PairView<'_, R>)
        -> Result<()>;
}

/// Every pair of an occupied source state of the whole mesh with an occupied target state of the
/// listing (a state of nonzero occupation), with its potential: the sweep the forces and the stress
/// differentiate.
#[allow(clippy::too_many_arguments)]
fn sweep<R: PeriodicReal>(
    medium: &Crystal<R>,
    basis: &Basis<R>,
    projections: &Projections<R>,
    fft: &mut Fft3<R>,
    vectors: &[DMatrix<Complex<R>>],
    occupations: &[Vec<R>],
    exxdiv: Divergence,
    visitor: &mut dyn PairVisitor<R>,
) -> Result<()> {
    let Screening { omega, fraction } = Screening::of(medium)?;
    let augmentation = medium.hybrid_augmentation()?;
    let (nk, spins, p) = (medium.points.len(), medium.spins, medium.p);
    let stars = Stars::new(medium)?;
    let frame = Frame::of(medium);
    let (n, channels, components) = (frame.n, frame.channels, frame.components);
    let volume = medium.grid.index.dv() * n as f64;
    let occupied = Occupied {
        medium,
        basis,
        projections,
        vectors,
        occupations,
    };
    let mut buffer = vec![Complex::new(R::ZERO, R::ZERO); n];
    let mut potential = vec![Complex::new(R::ZERO, R::ZERO); n];
    for s in 0..spins {
        let listed = listed_states(&occupied, fft, &frame, s)?;
        for k in 0..nk {
            let x = &vectors[s * nk + k];
            let sphere = basis.sphere(k);
            let (rows, count) = x.shape();
            let a_target = project_stacked(projections.matrix(k), x, components);
            let mut targets = Vec::with_capacity(count);
            for j in 0..count {
                targets.push(field_of(
                    fft,
                    sphere,
                    &x.as_slice()[j * rows..(j + 1) * rows],
                    n,
                    components,
                )?);
            }
            for (q, states) in listed.iter().enumerate() {
                for place in stars.places(q) {
                    let pairs = pairing(
                        medium,
                        &augmentation,
                        medium.points[k].k,
                        place,
                        omega,
                        exxdiv,
                        volume,
                    )?;
                    visitor.pairing(medium, &augmentation, &pairs)?;
                    let shapes = pairs.shapes.as_slice();
                    let sources =
                        sources_at(medium, &augmentation, &stars, &frame, q, place, states)?;
                    for source in &sources {
                        let moments = source.y.adjoint() * &a_target;
                        for j in 0..count {
                            let f = occupations[s * nk + k][j];
                            if f.report() <= EMPTY {
                                continue;
                            }
                            let moment: Vec<Complex<R>> =
                                moments.column(j).iter().copied().collect();
                            pair_potential(
                                fft,
                                &frame,
                                source,
                                &targets[j],
                                &moment,
                                shapes,
                                &pairs.table,
                                medium.open.as_deref().map(|open| (open, omega)),
                                &mut buffer,
                                &mut potential,
                            )?;
                            let returned = returned_charges(&frame, shapes, &potential);
                            let ba: Vec<Vec<Complex<R>>> = (0..channels)
                                .map(|ch| {
                                    let block =
                                        &medium.blocks.as_slice()[ch * p * p..(ch + 1) * p * p];
                                    (0..components * p)
                                        .map(|q| {
                                            let (s, q) = (q / p, q % p);
                                            (0..p)
                                                .map(|r| {
                                                    block[q * p + r] * a_target[(s * p + r, j)]
                                                })
                                                .sum()
                                        })
                                        .collect()
                                })
                                .collect();
                            visitor.pair(
                                medium,
                                &frame,
                                &PairView {
                                    spin: s,
                                    k,
                                    band: j,
                                    source,
                                    listed: stars.is_whole(),
                                    coefficient: R::constant(fraction)
                                        * medium.points[k].weight
                                        * f
                                        * source.weight,
                                    density: &buffer,
                                    potential: &potential,
                                    moment: &moment,
                                    returned: &returned,
                                    ba: &ba,
                                },
                            )?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// `sum_Q conj(V) rows`, as a charge (`dv / N` times the sum).
fn overlap<R: PeriodicReal>(
    frame: &Frame<R>,
    potential: &[Complex<R>],
    rows: &[Complex<R>],
) -> Complex<R> {
    rows.iter()
        .zip(potential)
        .map(|(t, v)| v.conj() * t)
        .sum::<Complex<R>>()
        * frame.to_charge
}

/// The forces' visitor: `dE_x / dR` of the atoms.
struct ForceVisitor<'a, R: PeriodicReal> {
    /// `T_x = P^+ (k + G)_x c` of every state (`da / dR = i T` on the projectors of the atom).
    shifted: Vec<[DMatrix<Complex<R>>; 3]>,
    nk: usize,
    owners: &'a [usize],
    channel_atom: Vec<usize>,
    slopes: Vec<mandacaru_math::Buffer<Complex<R>>>,
    out: &'a mut [[R; 3]],
}

impl<R: PeriodicReal> PairVisitor<R> for ForceVisitor<'_, R> {
    fn pairing(
        &mut self,
        medium: &Crystal<R>,
        augmentation: &Augmentation<'_, R>,
        pairing: &Pairing<R>,
    ) -> Result<()> {
        self.slopes = (0..3)
            .map(|axis| augmentation.pair_shape_slopes(medium, pairing.kappa, axis))
            .collect::<Result<_>>()?;
        Ok(())
    }

    fn pair(
        &mut self,
        _medium: &Crystal<R>,
        frame: &Frame<R>,
        pair: &PairView<'_, R>,
    ) -> Result<()> {
        let imaginary = Complex::new(R::ZERO, R::ONE);
        let spin = pair.spin;
        let source_shift = &self.shifted[spin * self.nk + pair.source.point];
        let own = &self.shifted[spin * self.nk + pair.k];
        let (p, n) = (frame.p, frame.n);
        for axis in 0..3 {
            // dQ^a / dR of the atom of every projector (of every spin component).
            for q in 0..frame.stack() {
                let from_target = own[axis][(q, pair.band)];
                let mut sum = R::ZERO;
                for ch in 0..frame.channels {
                    let through_target = pair.source.y[(q, ch)].conj() * from_target;
                    let d = if pair.listed {
                        let from_source = source_shift[axis][(q, pair.source.band)].conj();
                        imaginary * (through_target - from_source * pair.ba[ch][q])
                    } else {
                        // A rotated source: the pair's other half is the same through the target.
                        imaginary * (through_target + through_target)
                    };
                    sum += (d * pair.returned[ch].conj()).re;
                }
                self.out[self.owners[q % p]][axis] -= pair.coefficient * sum;
            }
            // Q^a dT_a / dR.
            for ch in 0..frame.channels {
                let row = &self.slopes[axis].as_slice()[ch * n..(ch + 1) * n];
                let integral = overlap(frame, pair.potential, row);
                self.out[self.channel_atom[ch]][axis] -=
                    pair.coefficient * (pair.moment[ch] * integral).re;
            }
        }
        Ok(())
    }
}

/// `dE_x / dR_a` of the grid exchange energy at the fixed states (Hartree per Bohr, added to `out`):
/// the pair densities depend on the atoms through the projections `a = P^+ c` of the states
/// (`da / dR = i P^+ (k + G) c` on the projectors of the atom) and through the shapes of the
/// compensation charges (`dT_a / dR = -i Q T_a`, [`Augmentation::pair_shape_slopes`]). The sphere
/// terms depend on the atoms through `a` alone and are the projector term of the forces, with the
/// operator [`Fock::one_center`] in the coupling. `owners[p]` is the atom of the projector `p`.
///
/// With `E = -fraction / 2 sum w f sw N` and `N = (dv / N) sum_Q conj(rho) V` the derivative is
/// `-fraction sum w f sw Re (dv / N) sum_Q conj(V) d rho`, `d rho = sum_a (dQ^a T_a + Q^a dT_a)`,
/// `dQ^a = d a_m^+ B_a a_j + a_m^+ B_a d a_j`.
#[allow(clippy::too_many_arguments)]
pub fn forces<R: PeriodicReal>(
    medium: &Crystal<R>,
    basis: &Basis<R>,
    projections: &Projections<R>,
    fft: &mut Fft3<R>,
    vectors: &[DMatrix<Complex<R>>],
    occupations: &[Vec<R>],
    exxdiv: Divergence,
    owners: &[usize],
    out: &mut [[R; 3]],
) -> Result<()> {
    let nk = medium.points.len();
    let augmentation = medium.hybrid_augmentation()?;
    let channel_atom: Vec<usize> = augmentation.sites().channels.iter().map(|c| c.0).collect();
    let mut shifted: Vec<[DMatrix<Complex<R>>; 3]> = Vec::with_capacity(vectors.len());
    let components = if medium.spinor { 2 } else { 1 };
    for (t, x) in vectors.iter().enumerate() {
        let k = t % nk;
        let momenta = basis.sphere(k).cartesian::<R>(&medium.context)?;
        let waves = x.nrows() / components;
        shifted.push(std::array::from_fn(|axis| {
            let moved = DMatrix::from_fn(x.nrows(), x.ncols(), |g, b| {
                x[(g, b)].scale(momenta.as_slice()[3 * (g % waves) + axis])
            });
            project_stacked(projections.matrix(k), &moved, components)
        }));
    }
    let mut visitor = ForceVisitor {
        shifted,
        nk,
        owners,
        channel_atom,
        slopes: Vec::new(),
        out,
    };
    sweep(
        medium,
        basis,
        projections,
        fft,
        vectors,
        occupations,
        exxdiv,
        &mut visitor,
    )
}

/// The stress's visitor: `g_ab = dE_x / d eps_ab` at the fixed coefficients.
struct StressVisitor<'a, R: PeriodicReal> {
    /// `(dP / d eps_ab)^+ c` of every state, nine `p x bands` matrices (`3 a + b`).
    strain: &'a [Vec<DMatrix<Complex<R>>>],
    nk: usize,
    omega: f64,
    exxdiv: ExxDivTreatment,
    /// `d v / d eps` (six Voigt rows) and the form-factor parts of `dT / d eps_ab` (nine rows of
    /// `channels x n`) of the pairing in hand.
    kernel: Option<mandacaru_math::Buffer<f64>>,
    forms: Vec<mandacaru_math::Buffer<Complex<R>>>,
    out: [[R; 3]; 3],
}

impl<R: PeriodicReal> PairVisitor<R> for StressVisitor<'_, R> {
    fn pairing(
        &mut self,
        medium: &Crystal<R>,
        augmentation: &Augmentation<'_, R>,
        pairing: &Pairing<R>,
    ) -> Result<()> {
        use crate::stress_terms::hybrid::{Production, Sources};
        self.kernel = Some(Sources::<R>::kernel(
            &Production,
            medium,
            pairing.kappa,
            pairing.weight,
            self.omega,
            self.exxdiv,
        )?);
        let strain = Sources::<R>::shapes(&Production, augmentation, medium, pairing.kappa)?;
        self.forms.clear();
        for a in 0..3 {
            for b in 0..3 {
                let form = strain.form(&medium.context, a, b)?;
                let mut rounded = medium
                    .context
                    .allocate::<Complex<R>>(form.as_slice().len())?;
                for (to, from) in rounded.as_mut_slice().iter_mut().zip(form.as_slice()) {
                    *to = Complex::new(R::constant(from.re), R::constant(from.im));
                }
                self.forms.push(rounded);
            }
        }
        Ok(())
    }

    fn pair(
        &mut self,
        _medium: &Crystal<R>,
        frame: &Frame<R>,
        pair: &PairView<'_, R>,
    ) -> Result<()> {
        let n = frame.n;
        let kernel = self
            .kernel
            .as_ref()
            .ok_or_else(|| invalid("the exchange stress has no kernel derivative"))?;
        let e0 = R::constant(-0.5) * pair.coefficient;
        let total = overlap(frame, pair.potential, pair.density).re;
        let source_strain = &self.strain[pair.spin * self.nk + pair.source.point];
        let target_strain = &self.strain[pair.spin * self.nk + pair.k];
        for a in 0..3 {
            for b in 0..3 {
                let mut value = R::ZERO;
                // The pair density scales as 1 / Omega (the nodes' wavefunctions and the shapes) and
                // the kernel weight as dv: the net -E.
                if a == b {
                    value -= e0 * total;
                }
                let row = VOIGT
                    .iter()
                    .position(|&(p, q)| (p, q) == (a, b) || (q, p) == (a, b))
                    .unwrap_or(0);
                let slope = &kernel.as_slice()[row * n..(row + 1) * n];
                let squares: R = slope
                    .iter()
                    .zip(pair.density)
                    .map(|(&d, rho)| R::constant(d) * rho.norm_sqr())
                    .sum();
                value += e0 * frame.to_charge.re * squares;
                let form = &self.forms[3 * a + b];
                let mut projection = R::ZERO;
                for ch in 0..frame.channels {
                    let row = &form.as_slice()[ch * n..(ch + 1) * n];
                    value += R::constant(2.)
                        * e0
                        * (pair.moment[ch] * overlap(frame, pair.potential, row)).re;
                    let mut moved = Complex::new(R::ZERO, R::ZERO);
                    for q in 0..frame.stack() {
                        let through_target = pair.source.y[(q, ch)].conj()
                            * target_strain[3 * a + b][(q, pair.band)];
                        moved += if pair.listed {
                            source_strain[3 * a + b][(q, pair.source.band)].conj() * pair.ba[ch][q]
                                + through_target
                        } else {
                            // A rotated source: the pair's other half is the same through the target.
                            through_target + through_target
                        };
                    }
                    projection += (moved * pair.returned[ch].conj()).re;
                }
                value += R::constant(2.) * e0 * projection;
                self.out[a][b] += value;
            }
        }
        Ok(())
    }
}

/// `g_ab = dE_x / d eps_ab` of the grid exchange energy at the fixed coefficients (Hartree), from the
/// nine strain derivatives `strain[state][3 a + b] = (dP / d eps_ab)^+ c` of the projections of every
/// state: the Jacobian and the `1 / Omega` of the pair density (net `-E`), the kernel, the form
/// factors of the shapes and the projections. The sphere terms are the projector term of the stress,
/// with [`Fock::one_center`] in the coupling.
#[allow(clippy::too_many_arguments)]
pub fn stress<R: PeriodicReal>(
    medium: &Crystal<R>,
    basis: &Basis<R>,
    projections: &Projections<R>,
    fft: &mut Fft3<R>,
    vectors: &[DMatrix<Complex<R>>],
    occupations: &[Vec<R>],
    exxdiv: Divergence,
    strain: &[Vec<DMatrix<Complex<R>>>],
) -> Result<[[R; 3]; 3]> {
    let Divergence::Periodic(treatment) = exxdiv else {
        return Err(crate::invalid(
            "a cluster in a box has no stress: its open-space interaction has no strain derivative",
        ));
    };
    let Screening { omega, .. } = Screening::of(medium)?;
    let mut visitor = StressVisitor {
        strain,
        nk: medium.points.len(),
        omega,
        exxdiv: treatment,
        kernel: None,
        forms: Vec::new(),
        out: [[R::ZERO; 3]; 3],
    };
    sweep(
        medium,
        basis,
        projections,
        fft,
        vectors,
        occupations,
        exxdiv,
        &mut visitor,
    )?;
    Ok(visitor.out)
}
