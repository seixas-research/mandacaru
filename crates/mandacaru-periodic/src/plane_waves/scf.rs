//! The self-consistent loop of the plane-wave ground state: potentials from the mixed density
//! (the medium's electrostatics and exchange-correlation, `solver::fields`), the short-range
//! ionic potential on the grid, one block eigenproblem per k-point, occupations, the density and
//! the compensation moments, the energy of the orbital crystal's slots, and Pulay mixing with the
//! Kerker smoothing of the medium.

use super::{
    basis::Basis,
    density::{Accumulator, States},
    gather::{self, Layout},
    guess::start_block,
    operator::KOperator,
    projectors::{species_tables, Projections},
};
use crate::{
    input::Crystal,
    invalid,
    real::PeriodicReal,
    setup::PeriodicSetup,
    solver::{
        fields::{
            electrostatic_energy_in, exchange_correlation_in, local_potential_in, sym_spin_fields,
        },
        mixer::{minimizes, MIXER_RESTART},
        smeared_occupations_in, Options, ScfAlgorithm,
    },
};
use mandacaru_communications::Ranks;
use mandacaru_math::{
    block_eigen::{lowest, Options as EigenOptions, Solution, Stop},
    fft::{frequency, Fft3},
    product,
    pulay::pulay_weights,
    running_sum, Context, Level, Result,
};
use mandacaru_paw::reciprocal_tables::SpeciesTables;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::f64::consts::PI;
use std::ops::Range;

/// What the plane-wave calculation is asked for beyond the SCF's [`Options`].
#[derive(Clone, Debug)]
pub struct Request {
    /// The kinetic-energy cutoff of the plane waves (Hartree).
    pub cutoff: f64,
    /// The number of bands solved at every k-point; `None`: the occupied ones and the larger of
    /// four and a fifth of them (the empty bands the smearing and the solver converge with).
    pub bands: Option<usize>,
    /// Whether the forces on the atoms are formed at the converged state ([`super::forces`]).
    pub forces: bool,
    /// Whether the stress is formed at the converged state ([`super::stress`]).
    pub stress: bool,
}

/// The ground state of a plane-wave calculation, in the scalar `R`.
pub struct PlaneWaveResult<R: PeriodicReal> {
    /// The Kohn-Sham energy (Hartree) at the occupations of the smearing.
    pub energy: R,
    /// `energy - T S` of the smearing.
    pub free_energy: R,
    /// The energy extrapolated to zero width, `(energy + free_energy) / 2`.
    pub extrapolated_energy: R,
    /// The Fermi level (Hartree, with the medium's reference as the orbital crystal reports it).
    pub fermi: R,
    pub converged: bool,
    pub iterations: usize,
    /// The levels of every k-point (Hartree, the reference added).
    pub eigenvalues: Vec<Vec<R>>,
    pub occupations: Vec<Vec<R>>,
    /// The plane waves of every k-point.
    pub plane_waves: Vec<usize>,
    /// The pseudo density of the last iteration's states.
    pub density: Vec<R>,
    /// Its compensation moments.
    pub moments: Vec<Complex<R>>,
    /// The one-body, electrostatic, exchange-correlation and constant terms of the energy.
    pub terms: [R; 4],
    /// The energy and the density residual of every iteration.
    pub history: Vec<(R, R)>,
    /// The worst eigenproblem residual of the last iteration.
    pub worst_residual: R,
    /// The force on every atom (Hartree per Bohr, Cartesian), when the request asked for it.
    pub forces: Option<Vec<[R; 3]>>,
    /// The spin channels (1, or 2 for a collinear run: the levels and occupations are `spins` blocks
    /// of one row per k-point, spin-major, and the density `spins` blocks of one value per node).
    pub spins: usize,
    /// The total magnetic moment `sum_k w_k sum_n (f_up - f_down)` (electrons; zero without spin).
    pub magnetization: R,
    /// The stress `sigma_ab = (g_ab + g_ba) / (2 Omega)` (Hartree per Bohr^3, `g = dF / d eps` of
    /// the free energy at the fixed plane-wave set), when the request asked for it.
    pub stress: Option<[[R; 3]; 3]>,
    /// The DFT+U energy (Hartree; zero without the correction), already in `energy`.
    pub hubbard_energy: R,
    /// The exact-exchange energy of a screened hybrid (Hartree; zero for the other functionals),
    /// already in `energy`.
    pub exchange_energy: R,
    /// The converged shell occupations of the correction, as [`crate::hubbard::Spec::occupations`]
    /// lays them out (empty without the correction).
    pub hubbard_occupations: Vec<Vec<Complex<R>>>,
    /// The converged state of the PAW spheres' exact one-center terms
    /// ([`crate::sphere_hartree::SphereHartree::blocks`]; empty when the crystal has none).
    pub sphere_state: Vec<Vec<Complex<R>>>,
    /// What of the sphere terms stays at the dataset's linearization, and why
    /// ([`Crystal::sphere_linearization`]); `None` when all of it is exact.
    pub sphere_linearization: Option<String>,
    /// The converged states: one `plane waves x bands` block of coefficients per k-point and spin
    /// channel, spin-major; a spinor crystal's blocks hold its two components stacked (`2 n_G` rows,
    /// the alpha block first), one block per k-point.
    pub states: Vec<DMatrix<Complex<R>>>,
    /// A meta-GGA's kinetic-energy density of the converged states, one block per spin channel (per
    /// Pauli channel for a spinor crystal): what a band path rebuilds `v_tau` from.
    pub kinetic_density: Option<Vec<R>>,
}

/// A state to start the self-consistency from, as a state file holds it: the coefficients of every
/// k-point and spin channel, the density, the compensation moments, the DFT+U occupations and the
/// band occupations (empty in a file written before they were saved: a hybrid then starts from
/// the semilocal Hamiltonian, as from the atoms).
pub struct Start<R: PeriodicReal> {
    pub states: Vec<DMatrix<Complex<R>>>,
    pub occupations: Vec<Vec<R>>,
    pub density: Vec<R>,
    pub moments: Vec<Complex<R>>,
    pub hubbard_occupations: Vec<Vec<Complex<R>>>,
    /// The spheres' exact one-center state (empty for a file written without it: the run then
    /// starts it from the reference atom's).
    pub sphere_state: Vec<Vec<Complex<R>>>,
}

/// The eigensolver tolerance of an iteration as a fraction of the density residual of the one
/// before. A tenth (the first choice) left a floor under the SCF of a cell whose Fermi level cuts
/// two nearly degenerate doublets (the compressed Si pair at Gamma, 0.02 eV: levels 0.2322 and
/// 0.2350 Ha, occupations 1.74 and 0.26): an error `t` in the vectors rotates the doublets into
/// each other, the density answers with `t` times the difference of the occupations, and the
/// residual stalled near 2e-4. At 0.003 that cell converges in 43 iterations (v4 and v3 alike).
pub(super) const EIGEN_RESIDUAL_FACTOR: f64 = 0.003;
/// A level is full or empty when its filling (the occupation over the degeneracy) is within this
/// of one or zero.
const FILLED_MARGIN: f64 = 1e-3;
/// A band is empty when its occupation is below this fraction of the degeneracy.
const EMPTY_OCCUPATION: f64 = 1e-12;
/// The lowest empty bands of every k-point converge like the filled ones (the gap, the next level
/// a smearing may reach); the empty bands above them are a margin for the eigensolver.
const KEPT_EMPTY_BANDS: usize = 2;
/// The residual at which that margin has converged: it only keeps the subspace complete.
const EMPTY_BAND_TOLERANCE: f64 = 1e-3;

/// The smallest `|f_i - f_j|` (of occupations per orbital, 0 to 1) that makes two levels' mixing
/// matter to the density.
const PARTIAL_OCCUPATION: f64 = 1e-3;

/// The least eigensolver tolerance of a cluster's bands (Hartree), where [`degenerate_tolerance`] asks for more than the ordinary one.
const CLUSTER_EIGEN_FLOOR: f64 = 1e-11;

/// The eigensolver residual at which the density of the levels `eigenvalues` (with the
/// `occupations` they were given) is accurate to [`EIGEN_RESIDUAL_FACTOR`] of the density
/// `residual`. Two neighboring levels `gap` apart whose occupations per orbital differ by `df`
/// rotate into each other by `r / gap` for an eigensolver residual `r`, and the density answers
/// with `df` times that: `r = factor residual gap / df`. The ordinary tolerance bounds `r` by the
/// residual alone, which leaves a floor on the SCF where the gap is smaller than the residual
/// (the p levels of an atom in a box: 1 meV, occupations 0.675 and 0.660, a floor of 1.4e-4).
/// `None` when no two levels of different occupation lie within the smearing `width` of each
/// other: a gapped system (a closed shell, a lone electron) keeps the ordinary tolerance.
pub(super) fn degenerate_tolerance<R: PeriodicReal>(
    eigenvalues: &[Vec<R>],
    occupations: &[Vec<R>],
    degeneracy: f64,
    width: f64,
    residual: R,
) -> Option<R> {
    let mut least = f64::INFINITY;
    for (levels, filling) in eigenvalues.iter().zip(occupations) {
        for (e, f) in levels.windows(2).zip(filling.windows(2)) {
            let different = (f[1] - f[0]).report().abs() / degeneracy;
            let gap = (e[1] - e[0]).report().abs();
            if different > PARTIAL_OCCUPATION && gap < width {
                least = least.min(gap / different);
            }
        }
    }
    least
        .is_finite()
        .then(|| R::constant(EIGEN_RESIDUAL_FACTOR * residual.report() * least))
}

/// Refuse what the plane-wave route does not build.
fn require_supported<R: PeriodicReal>(setup: &PeriodicSetup, medium: &Crystal<R>) -> Result<()> {
    use mandacaru_models::capability::{check, Feature, Property, System};
    let refuse = |feature, xc: &str| check(feature, System::Crystal, Property::Options, xc);
    if setup.has_orbitals() || medium.m != 0 {
        return Err(invalid(
            "the plane-wave ground state needs the medium of a setup without an orbital basis",
        ));
    }
    let definition = mandacaru_models::functional(&medium.functional)?;
    if !matches!(
        definition.semilocal,
        mandacaru_models::Semilocal::Lda
            | mandacaru_models::Semilocal::Pbe
            | mandacaru_models::Semilocal::R2scan
            | mandacaru_models::Semilocal::Hse06
    ) {
        return refuse(Feature::PlaneWaves, &medium.functional);
    }
    if medium
        .hubbard
        .as_ref()
        .is_some_and(|h| h.is_active() && h.projector != mandacaru_models::hubbard::Projector::Raw)
    {
        return Err(mandacaru_math::Error::Unsupported(
            "DFT+U on plane waves is built for the raw projector, not the orthonormalized one \
             (it needs the overlap of an orbital basis)"
                .into(),
        ));
    }
    if (medium.hybrid.is_some() && definition.screened_exchange.is_none())
        || medium.solvent.is_some()
        || medium
            .electric_field
            .as_ref()
            .is_some_and(|f| f.is_active())
    {
        return refuse(Feature::PlaneWavesTerms, &medium.functional);
    }
    Ok(())
}

/// The short-range part of the ionic potentials on the grid, `sum_a v_sr(r - R_a)` of the cell,
/// from the reciprocal tables: `V(G) = (1 / Omega) sum_a v_sr(|G|) exp(-i G . R_a)` at every grid
/// vector, then the synthesis `v(r_j) = N * backward(V)` (the backward transform carries `1/N`).
pub(super) fn short_range_grid<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    tables: &[SpeciesTables],
    fft: &mut Fft3<R>,
) -> Result<Vec<R>> {
    let shape = setup.grid.index.shape();
    let total = setup.grid.index.points();
    let volume = setup.lattice.determinant().abs();
    let inverse = setup
        .lattice
        .try_inverse()
        .ok_or_else(|| invalid("singular crystal lattice matrix"))?;
    let reciprocal = 2. * PI * inverse.transpose();
    let mut field = ctx.allocate::<Complex<R>>(total)?;
    let mut at = 0;
    for ix in 0..shape[0] {
        for iy in 0..shape[1] {
            for iz in 0..shape[2] {
                let g = reciprocal
                    * nalgebra::Vector3::new(
                        frequency(ix, shape[0]),
                        frequency(iy, shape[1]),
                        frequency(iz, shape[2]),
                    );
                let length = g.norm();
                let mut sum = num_complex::Complex64::new(0., 0.);
                for (atom, &species) in setup.atoms_species.iter().enumerate() {
                    if setup.is_ghost(atom) {
                        continue;
                    }
                    let c = setup.centers[atom];
                    let angle = -(g[0] * c[0] + g[1] * c[1] + g[2] * c[2]);
                    sum += num_complex::Complex64::from_polar(
                        tables[species].local.at(length)?,
                        angle,
                    );
                }
                let sum = sum / volume;
                field.as_mut_slice()[at] = Complex::new(R::constant(sum.re), R::constant(sum.im));
                at += 1;
            }
        }
    }
    fft.transform(field.as_mut_slice(), true)?;
    let scale = R::constant(total as f64);
    Ok(field.as_slice().iter().map(|z| z.re * scale).collect())
}

/// The sum over the grid of `a[k] b[k]`, the energy of a density in a potential. A grid sum has
/// tens of thousands of terms of mixed sign: at float32 the accumulator keeps the rounding of
/// every addition (the plain running sum of the Cu cell, 35937 points, was 1.8 mHa off its
/// 59.4 Ha); at float64 it is the sum in order, the same bits as before.
pub(super) fn grid_integral<R: PeriodicReal>(a: &[R], b: &[R]) -> R {
    let mut sum = mandacaru_math::Accumulator::new(-R::ZERO);
    for (&x, &y) in a.iter().zip(b) {
        sum.add(x * y);
    }
    sum.total()
}

/// The coupling `D_ion + sum_a w_a B_a` of the projector space.
pub(super) fn coupling<R: PeriodicReal>(
    medium: &Crystal<R>,
    ion: &DMatrix<Complex<R>>,
    moments: &[Complex<R>],
) -> DMatrix<Complex<R>> {
    let p = medium.p;
    DMatrix::from_fn(p, p, |i, j| {
        ion[(i, j)]
            + (0..medium.channels)
                .map(|a| moments[a] * medium.blocks.as_slice()[(a * p + i) * p + j])
                .fold(Complex::new(R::ZERO, R::ZERO), |s, t| s + t)
    })
}

/// What one k-point eigenproblem is built from, shared by the k-points of a diagonalization.
pub(super) struct Problem<'a, R: PeriodicReal> {
    pub ctx: &'a Context,
    pub basis: &'a Basis<R>,
    pub projections: &'a Projections<R>,
    pub couple: &'a DMatrix<Complex<R>>,
    pub augmentation: &'a DMatrix<Complex<R>>,
    pub potential: &'a [R],
    /// A meta-GGA's `v_tau` of the channel on the grid.
    pub kinetic_potential: Option<&'a [R]>,
    /// The compressed exchange of a hybrid, one block per k-point of the channel.
    pub exchange: Option<&'a [DMatrix<Complex<R>>]>,
    /// The exact sphere terms in the dual layout (a float32 run in a raw projector basis): the
    /// dual projections and the operator of the channel ([`Couplings`]).
    pub sphere: Option<(&'a Projections<R>, &'a DMatrix<Complex<R>>)>,
    /// Whether the bands are corrected by RMM-DIIS from the vectors they hold ([`uses_rmm`]).
    pub rmm: bool,
}

/// Whether iteration `iteration` (the density residual of the one before being `residual`) solves
/// its bands by RMM-DIIS from the previous vectors: `rmm-diis` from the second iteration on, `mixed`
/// from the first one whose residual is under the switch tolerance, `davidson` never. The first
/// iteration has no vectors to start from, so it is always Davidson's. The dense `direct` solver
/// does not exist for a basis of plane waves.
pub(super) fn uses_rmm(options: &Options, iteration: usize, residual: f64) -> Result<bool> {
    use crate::solver::Eigensolver;
    match options.eigensolver {
        Eigensolver::Davidson => Ok(false),
        Eigensolver::RmmDiis => Ok(iteration > 1),
        Eigensolver::Mixed => Ok(iteration > 1 && residual < options.switch_tolerance),
        Eigensolver::Direct => Err(mandacaru_math::Error::Unsupported(
            "the dense eigensolver is not built for a basis of plane waves (davidson, rmm-diis or mixed)"
                .into(),
        )),
    }
}

/// Whether an iteration has converged: the density residual and the energy change are under the
/// tolerances, each raised at float32 to what the arithmetic resolves (zero at float64, where the
/// tolerances are as entered). The density residual keeps a floor of 64 rounding units, and the
/// energy change one of four units of the energy itself: a float32 energy of a hundred Hartree moves
/// by whole units in the last place from one iteration to the next, which no `1e-8` can meet.
pub(super) fn is_converged<R: PeriodicReal>(
    options: &Options,
    residual: R,
    change: R,
    energy: R,
) -> bool {
    let unit = R::TOLERANCE_UNIT.report();
    let density = options.density_tolerance.max(64. * unit);
    let energy_bound = options
        .tolerance
        .max(4. * unit * energy.report().abs().max(1.));
    residual.report() < density && change.report() < energy_bound
}

/// The lowest bands of one k-point: Davidson's, or RMM-DIIS from the vectors in `start`.
pub(super) fn solve_bands<R: PeriodicReal, Op: mandacaru_math::block_eigen::HermitianPair<R>>(
    ctx: &Context,
    operator: &mut Op,
    start: &DMatrix<Complex<R>>,
    options: &EigenOptions<R>,
    rmm: bool,
) -> Result<Solution<R>> {
    if rmm {
        mandacaru_math::block_eigen::rmm_diis(ctx, operator, start, options)
    } else {
        lowest(ctx, operator, start, options)
    }
}

/// The lowest levels of the k-point `k` from `start` (which holds the result on return) and the
/// worst residual of its bands.
fn diagonalize_point<R: PeriodicReal>(
    problem: &Problem<'_, R>,
    fft: &mut Fft3<R>,
    k: usize,
    start: &mut DMatrix<Complex<R>>,
    options: &EigenOptions<R>,
    when: &str,
) -> Result<(Vec<R>, R)> {
    let mut operator = KOperator::new(
        problem.ctx,
        problem.basis.sphere(k),
        problem.basis.kinetic(k),
        problem.projections.matrix(k),
        problem.couple,
        problem.augmentation,
        problem.potential,
        fft,
    )?;
    if let Some(v_tau) = problem.kinetic_potential {
        let momenta = problem
            .basis
            .momenta(k)
            .ok_or_else(|| invalid("the basis holds no k + G for the meta-GGA operator"))?;
        operator = operator.with_kinetic_potential(v_tau, momenta);
    }
    if let Some(xi) = problem.exchange {
        operator = operator.with_exchange(&xi[k]);
    }
    if let Some((dual, sphere)) = problem.sphere {
        operator = operator.with_sphere(dual.matrix(k), sphere);
    }
    let solution: Solution<R> =
        solve_bands(problem.ctx, &mut operator, start, options, problem.rmm)?;
    if solution.stop == Stop::Stagnated {
        return Err(invalid(format!(
            "the eigensolver stagnated at k-point {k} in {when} (worst residual {:.3e}, floor {:.3e}, tolerance {:.3e}, {} iterations)",
            solution
                .residuals
                .iter()
                .fold(R::ZERO, |a, &r| if r > a { r } else { a })
                .report(),
            solution.floor.report(),
            options.tolerance.report(),
            solution.iterations
        )));
    }
    // The wanted bands' worst residual: the margin's bands answer to their own tolerance.
    let wanted = solution
        .residuals
        .len()
        .saturating_sub(options.buffer_bands);
    let worst = solution.residuals[..wanted]
        .iter()
        .fold(R::ZERO, |a, &r| if r > a { r } else { a });
    let values = solution.values.clone();
    *start = solution.vectors;
    Ok((values, worst))
}

/// The k-points of a plane-wave calculation that this process works on: the ranks of the group and
/// the contiguous block of points this rank owns (`Ranks::block`). A group of one rank (the single
/// process) owns every point, and the same code runs on it.
#[derive(Clone, Copy)]
pub(super) struct Group<'a> {
    pub ranks: Ranks<'a>,
    pub points: usize,
    /// The bands solved at every point.
    pub bands: usize,
}

impl<'a> Group<'a> {
    pub(super) fn whole(points: usize, bands: usize) -> Self {
        Self {
            ranks: Ranks::whole(),
            points,
            bands,
        }
    }

    /// The points this rank owns.
    pub(super) fn owned(&self) -> Range<usize> {
        self.ranks.block(0..self.points)
    }
}

/// The lowest levels of every k-point, started from `vectors` (which hold the result on return, for
/// the points the rank owns; the others are empty placeholders): the levels of every point (the
/// rank's own, gathered from the others') and the worst residual of the group. `when` names the
/// stage in the stagnation error.
///
/// The k-points are independent eigenproblems: a rank solves its block, and within it, on a layout
/// with `kpts` lanes, the points run on that many lanes of the context, dealt round-robin, each
/// lane with its own transform workspace. A point's solve does not read another's, so the levels
/// and the vectors are the same at any lane and any rank count, and the levels are returned in the
/// order of the points.
pub(super) fn diagonalize<R: PeriodicReal>(
    problem: &Problem<'_, R>,
    fft: &mut Fft3<R>,
    vectors: &mut [DMatrix<Complex<R>>],
    group: &Group<'_>,
    options: &EigenOptions<R>,
    when: &str,
) -> Result<(Vec<Vec<R>>, R)> {
    let ctx = problem.ctx;
    let shape = fft.shape();
    let owned = group.owned();
    let workspace = product(&[shape[0], shape[1], shape[2], 16, 8])?;
    let lanes = ctx.fit_lanes(Level::Kpts, ctx.lanes(Level::Kpts, owned.len()), workspace)?;
    let mut local: Vec<Vec<R>> = Vec::with_capacity(owned.len());
    let mut worst = R::ZERO;
    if lanes <= 1 {
        for k in owned.clone() {
            let (values, residual) =
                diagonalize_point(problem, fft, k, &mut vectors[k], options, when)?;
            if residual > worst {
                worst = residual;
            }
            local.push(values);
        }
    } else {
        struct Lane<'a, R: PeriodicReal> {
            fft: Fft3<R>,
            points: Vec<(usize, &'a mut DMatrix<Complex<R>>)>,
            done: Vec<(usize, Vec<R>, R)>,
        }
        let _lane_memory = ctx.reserve(product(&[workspace, lanes])?)?;
        let mut work: Vec<Lane<'_, R>> = Vec::with_capacity(lanes);
        for _ in 0..lanes {
            work.push(Lane {
                fft: Fft3::<R>::new(ctx, shape)?,
                points: Vec::new(),
                done: Vec::new(),
            });
        }
        for (k, start) in vectors.iter_mut().enumerate() {
            if owned.contains(&k) {
                work[(k - owned.start) % lanes].points.push((k, start));
            }
        }
        ctx.run_lanes(Level::Kpts, &mut work, |_, lane| {
            let Lane { fft, points, done } = lane;
            for (k, start) in points.iter_mut() {
                let (values, residual) = diagonalize_point(problem, fft, *k, start, options, when)?;
                done.push((*k, values, residual));
            }
            Ok(())
        })?;
        let mut found: Vec<Option<Vec<R>>> = vec![None; owned.len()];
        for lane in work {
            for (k, values, residual) in lane.done {
                if residual > worst {
                    worst = residual;
                }
                found[k - owned.start] = Some(values);
            }
        }
        for row in found {
            local.push(row.ok_or_else(|| invalid("a k-point was not solved"))?);
        }
    }
    // Every rank holds the levels of every point (the occupations, the density's weights and the
    // energy read them all) and the group's worst residual.
    let flat: Vec<R> = local.iter().flatten().copied().collect();
    let all = group.ranks.gather(group.points, group.bands, &flat)?;
    let eigenvalues = all
        .chunks_exact(group.bands.max(1))
        .map(<[R]>::to_vec)
        .collect();
    Ok((eigenvalues, group.ranks.largest(worst)?))
}

/// The Pulay mixer of the state `[rho (n); q (channels)]` with the medium's Kerker factor.
pub(super) struct Mixer<R: PeriodicReal> {
    /// The entries of the state that are grid fields (the total density, the magnetization, the
    /// kinetic-energy density of a meta-GGA).
    grid: usize,
    /// The end of the density and magnetization blocks: the magnetization (the second block)
    /// mixes with its own factor.
    spin_end: usize,
    /// `Some(factor)`: start the history again when the residual grows past `factor` times the
    /// smallest squared residual in it ([`MIXER_RESTART`]).
    restart: Option<f64>,
    /// Whether the density part of the residual is multiplied by the medium's Kerker factor
    /// `G^2 / (G^2 + 1)`, which damps the long-wavelength charge sloshing of a metal or a slab. A
    /// cluster in a box whose levels are all full or empty has none: its truncated Coulomb kernel
    /// carries no long-range response, and the factor only slows the components of the residual of
    /// wave number below one (a tenth of them at the box's own `G`), so the mixer of such a
    /// cluster leaves it out (CO in a box: 32 iterations with the factor, 13 without). A cluster
    /// with a partly filled shell keeps it: its occupations answer to the slightest rotation of
    /// the states and the SCF settles on the broken-symmetry state only along the damped path
    /// (`a_carbon_atom_in_a_box_of_unequal_sides_settles_in_its_broken_symmetry_state`).
    kerker: bool,
    inputs: Vec<Vec<Complex<R>>>,
    residuals: Vec<Vec<Complex<R>>>,
    gram: Vec<Vec<R>>,
}

impl<R: PeriodicReal> Mixer<R> {
    pub(super) fn new(grid: usize, spin_end: usize) -> Self {
        Self {
            grid,
            spin_end,
            restart: None,
            kerker: true,
            inputs: Vec::new(),
            residuals: Vec::new(),
            gram: Vec::new(),
        }
    }

    /// Starts the history again (the Hamiltonian the earlier steps describe has changed).
    pub(super) fn clear(&mut self) {
        self.inputs.clear();
        self.residuals.clear();
        self.gram.clear();
    }

    /// The metric of the mixer: the grid weighs `dv`, the moments one.
    pub(super) fn weight(&self, k: usize, dv: R) -> R {
        if k < self.grid {
            dv
        } else {
            R::ONE
        }
    }

    pub(super) fn next(
        &mut self,
        medium: &Crystal<R>,
        fft: &mut Fft3<R>,
        options: &Options,
        input: Vec<Complex<R>>,
        output: Vec<Complex<R>>,
        plain: bool,
    ) -> Result<Vec<Complex<R>>> {
        let n = medium.grid.index.points();
        let dv = R::constant(medium.grid.index.dv());
        let residual: Vec<Complex<R>> = output.iter().zip(&input).map(|(a, b)| *a - *b).collect();
        let use_diis = !plain && options.algorithm == ScfAlgorithm::Diis && options.history >= 2;
        let (mut x, mut r) = if !use_diis {
            (input, residual)
        } else {
            if self.inputs.len() >= options.history {
                self.inputs.remove(0);
                self.residuals.remove(0);
                self.gram.remove(0);
                for row in &mut self.gram {
                    row.remove(0);
                }
            }
            let mut row = Vec::with_capacity(self.residuals.len() + 1);
            for (i, old) in self.residuals.iter().enumerate() {
                let dot = running_sum(
                    old.iter()
                        .zip(&residual)
                        .enumerate()
                        .map(|(k, (a, b))| (a.conj() * *b).re * self.weight(k, dv)),
                );
                self.gram[i].push(dot);
                row.push(dot);
            }
            let own = running_sum(
                residual
                    .iter()
                    .enumerate()
                    .map(|(k, a)| a.norm_sqr() * self.weight(k, dv)),
            );
            row.push(own);
            // A residual that has grown past the best one stored means the steps in the history
            // describe a region the iteration has left (an unstable direction of the mixed state,
            // such as the occupations of a partly filled, nearly degenerate shell): the
            // extrapolation from them is no longer a descent. Start the history again.
            if let Some(factor) = self.restart {
                let smallest = self
                    .gram
                    .iter()
                    .enumerate()
                    .map(|(i, line)| line[i])
                    .fold(R::constant(f64::INFINITY), |a, b| if b < a { b } else { a });
                if own > R::constant(factor) * smallest {
                    self.clear();
                    row = vec![own];
                }
            }
            self.gram.push(row);
            self.inputs.push(input);
            self.residuals.push(residual);
            let h = self.inputs.len();
            let gram = DMatrix::from_fn(h, h, |i, j| self.gram[i][j]);
            let alpha = pulay_weights(&gram, R::PULAY_MINIMUM_NORM, R::PULAY_TRUNCATION, |w| {
                minimizes(&gram, w, R::PULAY_MARGIN)
            });
            let zero = Complex::new(R::ZERO, R::ZERO);
            let mut x = vec![zero; output.len()];
            let mut r = x.clone();
            for i in 0..h {
                let a = alpha
                    .as_ref()
                    .map_or(if i == h - 1 { R::ONE } else { R::ZERO }, |a| a[i]);
                for k in 0..x.len() {
                    x[k] += self.inputs[i][k].scale(a);
                    r[k] += self.residuals[i][k].scale(a);
                }
            }
            (x, r)
        };
        // Kerker: the density part of the residual, multiplied in reciprocal space.
        if self.kerker {
            let mut spectrum = medium.context.allocate::<Complex<R>>(n)?;
            spectrum.as_mut_slice().copy_from_slice(&r[..n]);
            fft.transform(spectrum.as_mut_slice(), false)?;
            for (s, &k) in spectrum
                .as_mut_slice()
                .iter_mut()
                .zip(medium.kerker.as_slice())
            {
                *s = s.scale(k);
            }
            fft.transform(spectrum.as_mut_slice(), true)?;
            for (to, from) in r[..n].iter_mut().zip(spectrum.as_slice()) {
                *to = Complex::new(from.re, R::ZERO);
            }
        }
        // Adaptive damping for `ScfAlgorithm::Damped`: scale the linear step down when the
        // residual norm exceeds the previous iteration's (stored in `self.gram`).
        let damp_scale = if options.algorithm == ScfAlgorithm::Damped {
            let norm_sq = running_sum(
                r.iter()
                    .enumerate()
                    .map(|(k, v)| v.norm_sqr() * self.weight(k, dv)),
            );
            let prev = self.gram.last().and_then(|row| row.last().copied());
            self.gram.clear();
            self.gram.push(vec![norm_sq]);
            match prev {
                Some(p) if p > R::ZERO && norm_sq > p => 0.5,
                _ => 1.0,
            }
        } else {
            1.0
        };
        let beta = R::constant(options.mixing * damp_scale);
        let spin_beta = R::constant(options.spin_mixing.unwrap_or(options.mixing) * damp_scale);
        for (k, (xv, rv)) in x.iter_mut().zip(&r).enumerate() {
            // The magnetization (the second grid block) mixes with its own factor, without Kerker.
            *xv += rv.scale(if k >= n && k < self.spin_end {
                spin_beta
            } else {
                beta
            });
        }
        if x.iter()
            .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
        {
            return Err(mandacaru_math::Error::Kernel(
                "nonfinite plane-wave density mixing".into(),
            ));
        }
        Ok(x)
    }
}

/// The solution of the plane-wave ground state of `medium`, the medium of `setup`
/// ([`PeriodicSetup::medium_in`]).
pub fn solve<R: PeriodicReal>(
    setup: &PeriodicSetup,
    medium: &Crystal<R>,
    request: &Request,
    options: &Options,
) -> Result<PlaneWaveResult<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    solve_from(setup, medium, request, options, None)
}

/// [`solve`] started from `start` (a saved state) instead of the atomic guess: the states, the
/// density, the moments and the DFT+U occupations of the file are the input of the first
/// iteration, so a converged state converges again in the second.
pub fn solve_from<R: PeriodicReal>(
    setup: &PeriodicSetup,
    medium: &Crystal<R>,
    request: &Request,
    options: &Options,
    start: Option<Start<R>>,
) -> Result<PlaneWaveResult<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    solve_from_on(Ranks::whole(), setup, medium, request, options, start)
}

/// [`solve`] on the ranks of a group: the k-points are split in contiguous blocks, a rank solves
/// the bands of its own (its states are the only ones it keeps, `PlaneWaveResult::states`), the
/// levels of every point are gathered, and the density and the compensation moments are the
/// fixed-order fold of the points ([`Ranks::fold`]: the accumulator passes from rank to rank, each
/// continuing the serial loop), so every rank holds the energy, the levels and the density of one
/// process to the bit, at any rank count. A scalar crystal (collinear or not spin polarized, with a
/// semilocal, meta-GGA or screened hybrid functional, with DFT+U), a start from a saved state, the
/// forces and the stress run, a spinor crystal included. A hybrid completes every rank's
/// blocks with the others' for the step that reads all the states (the exchange: each rank applies
/// it to its own targets, the energy is the fixed-order fold of the points'; the forces and the
/// stress, formed by every rank on the whole mesh) and drops them again, so only the blocks of a
/// rank's own points stay between the steps.
pub fn solve_on<R: PeriodicReal>(
    ranks: Ranks<'_>,
    setup: &PeriodicSetup,
    medium: &Crystal<R>,
    request: &Request,
    options: &Options,
) -> Result<PlaneWaveResult<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    solve_from_on(ranks, setup, medium, request, options, None)
}

/// [`solve_on`] started from `start` (a saved state, [`super::load_state`]: every rank reads the
/// file and keeps the blocks of its own points).
pub fn solve_from_on<R: PeriodicReal>(
    ranks: Ranks<'_>,
    setup: &PeriodicSetup,
    medium: &Crystal<R>,
    request: &Request,
    options: &Options,
    start: Option<Start<R>>,
) -> Result<PlaneWaveResult<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    require_supported(setup, medium)?;
    if !(request.cutoff.is_finite() && request.cutoff > 0.) {
        return Err(invalid("the plane-wave cutoff must be positive (Hartree)"));
    }
    if request.stress && setup.pins.truncation.is_some() {
        return Err(mandacaru_math::Error::Unsupported(
            "a cluster in a box has no stress: the cell is not a periodic crystal's".into(),
        ));
    }
    let hybrid = mandacaru_models::functional(&medium.functional)?
        .screened_exchange
        .is_some();
    if medium.spinor {
        return super::spinor::solve(ranks, setup, medium, request, options, start);
    }
    let ctx = &medium.context;
    let n = medium.grid.index.points();
    let nk = medium.points.len();
    let p = medium.p;
    let volume = R::constant(setup.lattice.determinant().abs());
    let dv = R::constant(medium.grid.index.dv());

    let meta = mandacaru_models::functional(&medium.functional)?.requires_tau;
    let mut basis = Basis::<R>::new(ctx, setup, request.cutoff)?;
    if meta {
        basis = basis.with_momenta(ctx)?;
    }
    let counts = basis.counts();
    let degeneracy = medium.degeneracy();
    let spins = medium.spins;
    let nsets = spins * nk;
    // Half the electrons: the most one spin channel holds without moment (a polarized run's
    // majority channel is covered by the margin).
    let occupied = (medium.electrons.report() / 2.).ceil() as usize;
    let bands = request
        .bands
        .unwrap_or(occupied + 4.max(occupied.div_ceil(5)));
    let smallest = counts.iter().copied().min().unwrap_or(0);
    if bands < occupied || bands > smallest {
        return Err(invalid(format!(
            "{bands} bands cannot hold {occupied} occupied ones in the {smallest} plane waves of \
             the smallest k-point"
        )));
    }
    let tables = species_tables(ctx, setup, &basis)?;
    let _projection_memory = ctx.reserve(Projections::<R>::bytes(&counts, p))?;
    let projections = Projections::new(ctx, setup, &basis, &tables)?;
    let group = Group {
        ranks,
        points: nk,
        bands,
    };
    let owned = group.owned();
    let layout = Layout {
        spins,
        nk,
        rows: &counts,
        bands,
    };
    let state_bytes = counts[owned.clone()]
        .iter()
        .map(|&c| {
            c.saturating_mul(bands)
                .saturating_mul(2 * std::mem::size_of::<Complex<R>>())
        })
        .fold(0usize, usize::saturating_add)
        .saturating_mul(spins);
    let _state_memory = ctx.reserve(state_bytes)?;

    let operators = setup.operators_in::<R>()?;
    let mut fft = Fft3::<R>::new(ctx, medium.grid.index.shape())?;
    let v_sr = short_range_grid(ctx, setup, &tables, &mut fft)?;

    let mut rho_in: Vec<R> = initial_channels(medium, n);
    let mut q_in: Vec<Complex<R>> = medium.initial_q.as_slice().to_vec();
    // A rank holds the states of its own points; the others' are empty placeholders.
    let mut vectors: Vec<DMatrix<Complex<R>>> = (0..nsets)
        .map(|t| {
            if owned.contains(&(t % nk)) {
                start_block::<R>(counts[t % nk], bands, t as u64)
            } else {
                DMatrix::zeros(0, 0)
            }
        })
        .collect();
    // The exact one-center terms of the spheres: their blocks are mixed with the density, and their
    // operator is added to the coupling of every spin channel like the DFT+U one.
    let sphere = medium.sphere_hartree()?;
    // A float32 run in a raw projector basis forms them in the dual layout: from the projections
    // on the dual projectors, with the working spheres ([`SphereHartree::working`]).
    let sphere_dual = sphere.as_ref().is_some_and(|s| s.is_dual());
    let _dual_memory = ctx.reserve(if sphere_dual {
        Projections::<R>::bytes(&counts, p)
    } else {
        0
    })?;
    let dual_projections: Option<Projections<R>> = if sphere_dual {
        Some(Projections::dual(ctx, setup, &basis)?)
    } else {
        None
    };
    let mut sphere_in: Vec<Vec<Complex<R>>> = sphere
        .as_ref()
        .map_or_else(Vec::new, |s| s.working().reference_blocks());
    let mut saved_occupations = Vec::new();
    // The band occupations the exchange of a hybrid is built from: those of the iteration before, or
    // of the saved state at the first.
    let mut last_occupations: Vec<Vec<R>> = Vec::new();
    if let Some(start) = start {
        let fits = start.states.len() == nsets
            && start
                .states
                .iter()
                .enumerate()
                .all(|(t, block)| block.shape() == (counts[t % nk], bands))
            && start.density.len() == rho_in.len()
            && start.moments.len() == q_in.len();
        if !fits {
            return Err(invalid(
                "the saved state does not fit this crystal, cutoff and number of bands",
            ));
        }
        vectors = start.states;
        // A rank keeps the blocks of its own points; a hybrid's steps bring the others' back.
        gather::release_foreign(ranks, nk, &mut vectors);
        rho_in = start.density;
        q_in = start.moments;
        saved_occupations = start.hubbard_occupations;
        if !start.sphere_state.is_empty() {
            let blocks = sphere_in.iter().map(Vec::len);
            if start.sphere_state.iter().map(Vec::len).ne(blocks) {
                return Err(invalid(
                    "the saved state holds sphere blocks of another size than this crystal's",
                ));
            }
            sphere_in = match &sphere {
                Some(spheres) => spheres.to_working(&start.sphere_state),
                None => start.sphere_state,
            };
        }
        if hybrid && start.occupations.len() == nsets {
            last_occupations = start.occupations;
        }
    }
    // The exact sphere terms enter once the SCF has settled ([`SPHERE_START_RESIDUAL`]); a run that
    // continues from a state with sphere blocks has them from the start.
    let mut sphere_live = sphere
        .as_ref()
        .is_some_and(|spheres| sphere_in != spheres.working().reference_blocks());
    // A meta-GGA's kinetic-energy density starts from the Thomas-Fermi value of the density and is
    // replaced by that of the first states; from then on it is mixed with the density.
    let mut tau_in: Option<Vec<R>> = meta.then(|| thomas_fermi(&rho_in, spins, n));
    let mut mixer = Mixer::<R>::new(spins * n + if meta { spins * n } else { 0 }, spins * n);
    // The DFT+U correction: the shell occupations are mixed with the density, the operator of the
    // input occupations is added to the coupling of every spin channel.
    let hubbard = medium.hubbard.as_ref().filter(|h| h.is_active());
    let mut n_in: Vec<Vec<Complex<R>>> = match hubbard {
        Some(spec) if !saved_occupations.is_empty() => {
            let shape: Vec<usize> = spec.start(medium)?.iter().map(Vec::len).collect();
            if saved_occupations.iter().map(Vec::len).ne(shape) {
                return Err(invalid(
                    "the saved DFT+U occupations do not fit this crystal's correlated shells",
                ));
            }
            saved_occupations
        }
        Some(spec) => spec.start(medium)?,
        None => Vec::new(),
    };
    // The exact exchange of a hybrid, rebuilt every iteration from the states and occupations of
    // the one before (the first iteration has none).
    let mut fock: Option<super::exchange::Fock<R>> = None;
    let mut history: Vec<(R, R)> = Vec::new();
    let mut residual = R::ONE;
    let mut previous = R::ZERO;
    let tolerance_floor = R::constant(1e-8);
    // The levels and occupations of the iteration before. A cluster in a box (open boundaries) has
    // no Fermi surface: its partly filled levels are those of a degenerate shell (an open-shell
    // atom), which the box splits by less than the smearing. Their occupations then answer to the
    // slightest rotation of the states among them, and the SCF wanders on a flat free-energy
    // surface unless its bands are accurate to what the occupations need
    // ([`degenerate_tolerance`]) and the mixer drops a history the residual has left
    // ([`MIXER_RESTART`]). A crystal is solved as it was.
    let mut levels: Option<(Vec<Vec<R>>, Vec<Vec<R>>)> = None;
    // The empty bands the last iteration left above its filled ones, at every k-point and spin:
    // the margin the eigensolver needs, which converges loosely ([`EMPTY_BAND_TOLERANCE`]).
    let mut empty_bands = 0usize;
    let isolated = setup.pins.truncation.is_some();
    if isolated {
        mixer.restart = Some(MIXER_RESTART);
    }
    // Some level of a cluster has been partly filled: the mixer keeps its Kerker factor from then on.
    let mut partly_filled = false;

    for iteration in 1..=options.max_iterations {
        ctx.check_cancelled()?;
        let potential_stage = ctx.stage("SCF potential");
        let terms = exchange_correlation_in(medium, &mut fft, &rho_in, tau_in.as_deref())?;
        // The first iteration diagonalizes without `v_tau`: its states give the kinetic-energy
        // density the guess stands for.
        let kinetic: Option<Vec<Vec<R>>> = match (&terms.kinetic_potential, iteration) {
            (Some(v), 2..) => Some(
                (0..spins)
                    .map(|s| v.as_slice()[s * n..(s + 1) * n].to_vec())
                    .collect(),
            ),
            _ => None,
        };
        let local = local_potential_in(medium, &mut fft, &rho_in, &q_in, terms.potential, None)?;
        let potentials: Vec<Vec<R>> = (0..spins)
            .map(|s| {
                local.local.as_slice()[s * n..(s + 1) * n]
                    .iter()
                    .zip(&v_sr)
                    .map(|(&a, &b)| a + b)
                    .collect()
            })
            .collect();
        let couple = coupling(medium, &operators.ion_operator, local.moments.as_slice());
        let sphere_evaluation = match &sphere {
            Some(spheres) if sphere_live => Some(spheres.working().evaluate(ctx, p, &sphere_in)?),
            _ => None,
        };
        // The dual layout's operator is applied through the dual projections, apart from the
        // coupling of the raw projections.
        let mut couples = spin_couplings_with(
            hubbard,
            medium,
            &couple,
            &n_in,
            sphere_evaluation
                .as_ref()
                .filter(|_| !sphere_dual)
                .map(|e| e.operators.as_slice()),
        )?;
        let dual_operators: Option<&[DMatrix<Complex<R>>]> = sphere_evaluation
            .as_ref()
            .filter(|_| sphere_dual)
            .map(|e| e.operators.as_slice());
        if hybrid && !last_occupations.is_empty() {
            // Every point's states are the sources of the exchange of a rank's own targets.
            let brought = gather::fill_foreign(ranks, ctx, &layout, &mut vectors)?;
            let built = super::exchange::build_on(
                ranks,
                medium,
                &basis,
                &projections,
                &mut fft,
                &vectors,
                &last_occupations,
                super::exchange::Divergence::of(options.exxdiv_treatment, setup.pins.truncation),
            );
            gather::release_foreign(ranks, nk, &mut vectors);
            drop(brought);
            let built = built?;
            for (couple, one_center) in couples.iter_mut().zip(&built.one_center) {
                *couple += one_center;
            }
            fock = Some(built);
        }

        drop(potential_stage);
        // The eigenproblem of every k-point, started from the previous iteration's states.
        let eigen_stage = ctx.stage("k-point eigensolves");
        let cap = if iteration == 1 {
            1e-3
        } else {
            1e-3f64.min(EIGEN_RESIDUAL_FACTOR * residual.report())
        };
        let eigen_tolerance = {
            let t = R::constant(cap);
            let t = if t > tolerance_floor {
                t
            } else {
                tolerance_floor
            };
            // A cluster asks the bands of nearly degenerate, partly filled levels for the
            // accuracy their occupations need.
            match (&levels, isolated) {
                (Some((values, filling)), true) => {
                    match degenerate_tolerance(values, filling, degeneracy, options.width, residual)
                    {
                        Some(g) if g < t => g.max(R::constant(CLUSTER_EIGEN_FLOOR)),
                        _ => t,
                    }
                }
                _ => t,
            }
        };
        let mut eigen_options = EigenOptions::with_tolerance(eigen_tolerance);
        eigen_options.max_iterations = if iteration == 1 { 80 } else { 30 };
        eigen_options.buffer_bands = empty_bands.saturating_sub(KEPT_EMPTY_BANDS);
        eigen_options.buffer_tolerance = R::constant(EMPTY_BAND_TOLERANCE);
        let (eigenvalues, worst) = diagonalize_spins(
            &potentials,
            kinetic.as_deref(),
            fock.as_ref().map(|f| f.compressed.as_slice()),
            ctx,
            &basis,
            &projections,
            &couples,
            dual_projections.as_ref().zip(dual_operators),
            &operators.augmentation,
            &mut fft,
            &mut vectors,
            &group,
            &eigen_options,
            uses_rmm(options, iteration, residual.report())?,
            &format!("iteration {iteration}"),
        )?;

        drop(eigen_stage);
        let occupations_stage = ctx.stage("SCF occupations");
        let (mu, occupations, entropy) =
            smeared_occupations_in(medium, &eigenvalues, options, R::constant(degeneracy))?;
        if hybrid {
            last_occupations = occupations.clone();
        }
        empty_bands = occupations
            .iter()
            .map(|o| {
                o.iter()
                    .rev()
                    .take_while(|&&f| f.report() < EMPTY_OCCUPATION * degeneracy)
                    .count()
            })
            .min()
            .unwrap_or(0);
        if isolated {
            partly_filled |= occupations.iter().flatten().any(|f| {
                let filling = f.report() / degeneracy;
                filling > FILLED_MARGIN && filling < 1. - FILLED_MARGIN
            });
            mixer.kerker = partly_filled;
            levels = Some((eigenvalues.clone(), occupations.clone()));
        }
        drop(occupations_stage);
        let density_stage = ctx.stage("SCF density");

        // The density and the moments of the states.
        let mut sums = Accumulator::<R>::new(ctx, n, p, medium.grid.index.points())?;
        let mut channels = vec![R::ZERO; spins * n];
        let mut tau_channels = vec![R::ZERO; if meta { spins * n } else { 0 }];
        let mut spin_projected: Vec<DMatrix<Complex<R>>> = Vec::with_capacity(spins);
        let mut spin_dual: Vec<DMatrix<Complex<R>>> = Vec::with_capacity(spins);
        for s in 0..spins {
            let mut one = Accumulator::<R>::new(ctx, n, p, medium.grid.index.points())?;
            if meta {
                one = one.with_tau();
            }
            if sphere_dual {
                one = one.with_dual();
            }
            // The points are added in their order: the accumulator passes from rank to rank, each
            // adding its block to what the lower ranks left (a single process adds all of them).
            let mut wire = ctx.allocate::<R>(one.wire_len())?;
            one.pack(wire.as_mut_slice());
            ranks.fold(wire.as_mut_slice(), &mut |wire| {
                one.unpack(wire);
                for k in owned.clone() {
                    one.add(
                        &mut fft,
                        &States {
                            sphere: basis.sphere(k),
                            kinetic: basis.kinetic(k),
                            projections: projections.matrix(k),
                            dual: dual_projections.as_ref().map(|d| d.matrix(k)),
                            momenta: basis.momenta(k),
                            vectors: &vectors[s * nk + k],
                            occupations: &occupations[s * nk + k],
                            weight: medium.points[k].weight,
                        },
                        volume,
                    )?;
                }
                one.pack(wire);
                Ok(())
            })?;
            one.unpack(wire.as_slice());
            channels[s * n..(s + 1) * n].copy_from_slice(&one.rho);
            if let Some(tau) = &one.tau {
                tau_channels[s * n..(s + 1) * n].copy_from_slice(tau);
            }
            sums.projected += &one.projected;
            sums.kinetic += one.kinetic;
            if hubbard.is_some() || sphere.is_some() {
                spin_projected.push(one.projected.clone());
            }
            if let Some(dual) = &one.dual_projected {
                spin_dual.push(dual.clone());
            }
        }
        let q_out = sums.moments(
            medium.blocks.as_slice(),
            medium.qsym.as_slice(),
            medium.channels,
        );
        // The sum over the k points of the reduced mesh, completed to the whole mesh's by the group
        // average (the moments by `qsym` above); the identity without symmetry operations.
        let mut rho_out = vec![R::ZERO; spins * n];
        sym_spin_fields(medium, &channels, &mut rho_out)?;
        let total_out = total_density(&rho_out, spins, n);
        let tau_out: Option<Vec<R>> = if meta {
            let mut tau = vec![R::ZERO; spins * n];
            sym_spin_fields(medium, &tau_channels, &mut tau)?;
            Some(tau)
        } else {
            None
        };

        drop(density_stage);
        let energy_stage = ctx.stage("SCF energy");
        // The energy of the states.
        let mut ion_term = R::ZERO;
        for i in 0..p {
            for j in 0..p {
                ion_term += (sums.projected[(i, j)] * operators.ion_operator[(j, i)]).re;
            }
        }
        let short = grid_integral(&total_out, &v_sr) * dv;
        let one_body = sums.kinetic + ion_term + short;
        // The sphere remainders of the projected density, completed over the star of the mesh's
        // operations like the moments: the state the mixer carries and the energies it adds.
        let (sphere_out, sphere_hartree, sphere_xc) = match &sphere {
            Some(spheres) => {
                let mut blocks = spheres.working().blocks(if sphere_dual {
                    &spin_dual
                } else {
                    &spin_projected
                });
                spheres.working().complete(medium, &mut blocks)?;
                // The energies of the output state from the evaluation at the input state that made
                // the Hamiltonian (exact Hartree, first-order step of the xc).
                match &sphere_evaluation {
                    Some(at) => {
                        let (hartree, xc) =
                            spheres.working().energies_toward(at, &sphere_in, &blocks)?;
                        (blocks, hartree, xc)
                    }
                    None => (blocks, R::ZERO, R::ZERO),
                }
            }
            None => (Vec::new(), R::ZERO, R::ZERO),
        };
        let hartree =
            electrostatic_energy_in(medium, &mut fft, &total_out, &q_out)? + sphere_hartree;
        let xc =
            crate::fields::energy_with_in(medium, &mut fft, &rho_out, tau_out.as_deref(), spins)?
                + sphere_xc;
        let constant = medium.constant;
        let (n_out, hubbard_energy) = match hubbard {
            Some(spec) => {
                let occupations = spec.occupations_of_projected(medium, &spin_projected)?;
                let energy = spec.energy(medium, &occupations)?;
                (occupations, energy)
            }
            None => (Vec::new(), R::ZERO),
        };
        let exchange = fock.as_ref().map_or(R::ZERO, super::exchange::Fock::energy);
        let energy = one_body + hartree + xc + constant + hubbard_energy + exchange;
        let free = energy + entropy;

        // The residual of the density the potentials were made from.
        let input_state = pack(
            spins,
            n,
            &rho_in,
            tau_in.as_deref(),
            &with_occupations(&q_in, &[n_in.clone(), sphere_in.clone()].concat()),
        );
        let output_state = pack(
            spins,
            n,
            &rho_out,
            tau_out.as_deref(),
            &with_occupations(
                &q_out,
                &[
                    n_out.clone(),
                    // Before the terms are switched on the blocks have no residual.
                    if sphere_live {
                        sphere_out.clone()
                    } else {
                        sphere_in.clone()
                    },
                ]
                .concat(),
            ),
        );
        // The sphere blocks (the last entries of the state) are stored in the projector basis of
        // the dataset, whose entries are as large as the basis is far from orthonormal: at float32
        // their rounding alone leaves a residual no iteration removes. Each of their differences is
        // taken beyond the rounding of the two values, `64` units of the larger (zero at float64,
        // where the residual is as it was).
        let sphere_from = input_state.len() - sphere_in.iter().map(Vec::len).sum::<usize>();
        let rounding = R::TOLERANCE_UNIT * R::constant(64.);
        residual = running_sum(input_state.iter().zip(&output_state).enumerate().map(
            |(k, (a, b))| {
                let mut gap = (*b - *a).norm_sqr();
                if k >= sphere_from {
                    let larger = a.norm_sqr().root().max(b.norm_sqr().root());
                    let resolved = gap.root() - rounding * larger;
                    gap = if resolved > R::ZERO {
                        resolved * resolved
                    } else {
                        R::ZERO
                    };
                }
                gap * mixer.weight(k, dv)
            },
        ))
        .root();
        history.push((energy, residual));
        drop(energy_stage);
        let delta = if iteration > 1 {
            Some((energy - previous).report())
        } else {
            None
        };
        let change = (energy - previous).mag();
        previous = energy;
        ctx.report(|| {
            mandacaru_math::progress::Progress::new("scf")
                .count("iteration", iteration)
                .energy("energy", energy.report())
                .energy_if("delta", delta)
                .number("residual", residual.report())
        });
        let converged = iteration > 1
            && (sphere.is_none() || sphere_live)
            && is_converged(options, residual, change, energy);
        if converged || iteration == options.max_iterations {
            let reference = medium.reference;
            let shifted: Vec<Vec<R>> = eigenvalues
                .iter()
                .map(|row| row.iter().map(|&e| e + reference).collect())
                .collect();
            // The forces and the stress read the states of every point: each rank forms them on the
            // whole mesh from the same numbers, so every rank holds those of one process.
            let brought = if request.forces || request.stress {
                gather::fill_foreign(ranks, ctx, &layout, &mut vectors)?
            } else {
                None
            };
            // A result's sphere state is in the raw layout of the crystal.
            let sphere_raw: Vec<Vec<Complex<R>>> = sphere
                .as_ref()
                .map_or_else(Vec::new, |spheres| spheres.to_raw(&sphere_out));
            let (forces, stress) = if request.forces || request.stress {
                let converged = super::forces::Converged {
                    setup,
                    medium,
                    basis: &basis,
                    projections: &projections,
                    spin_orbit: None,
                    tables: &tables,
                    v_sr: &v_sr,
                    density: &rho_out,
                    tau: tau_out.as_deref(),
                    moments: &q_out,
                    hubbard: hubbard.map(|spec| (spec, n_out.as_slice())),
                    sphere: sphere_raw.as_slice(),
                    dual_projections: dual_projections.as_ref(),
                    vectors: &vectors,
                    occupations: &occupations,
                    options,
                    tolerance: eigen_tolerance,
                };
                let frozen = super::forces::freeze(&converged, &mut fft)?;
                let geometry = super::forces::Geometry::new(setup, medium)?;
                let forces = if request.forces {
                    Some(super::forces::forces(
                        &converged, &frozen, &geometry, &mut fft,
                    )?)
                } else {
                    None
                };
                let stress = if request.stress {
                    Some(super::stress::stress(
                        &converged, &frozen, &geometry, &mut fft,
                    )?)
                } else {
                    None
                };
                (forces, stress)
            } else {
                (None, None)
            };
            gather::release_foreign(ranks, nk, &mut vectors);
            drop(brought);
            let magnetization = if spins == 2 {
                running_sum((0..nk).map(|k| {
                    medium.points[k].weight
                        * (occupations[k].iter().copied().sum::<R>()
                            - occupations[nk + k].iter().copied().sum::<R>())
                }))
            } else {
                R::ZERO
            };
            return Ok(PlaneWaveResult {
                energy,
                free_energy: free,
                extrapolated_energy: R::constant(0.5) * (energy + free),
                fermi: mu + reference,
                converged,
                iterations: iteration,
                eigenvalues: shifted,
                occupations,
                plane_waves: counts,
                density: rho_out,
                moments: q_out,
                terms: [one_body, hartree, xc, constant],
                history,
                worst_residual: worst,
                forces,
                stress,
                spins,
                magnetization,
                hubbard_energy,
                exchange_energy: exchange,
                hubbard_occupations: n_out,
                // Empty before the terms were switched on: a resume then starts them afresh.
                sphere_state: if sphere_live { sphere_raw } else { Vec::new() },
                sphere_linearization: if sphere.is_some() && !sphere_live {
                    Some("the SCF stopped before the sphere terms were switched on".to_string())
                } else {
                    medium.sphere_linearization()
                },
                states: vectors,
                kinetic_density: tau_out,
            });
        }
        let mixing_stage = ctx.stage("SCF mixer");
        let next = mixer.next(
            medium,
            &mut fft,
            options,
            input_state,
            output_state,
            iteration == 1,
        )?;
        drop(mixing_stage);
        let mut mixed = with_occupations(&q_in, &[n_in.clone(), sphere_in.clone()].concat());
        unpack(
            spins,
            n,
            &next,
            &mut rho_in,
            tau_in.as_deref_mut(),
            &mut mixed,
        );
        let (moments, occupations) = mixed.split_at(q_in.len());
        q_in.copy_from_slice(moments);
        let (shells, spheres) = occupations.split_at(crate::hubbard::flatten(&n_in).len());
        crate::hubbard::restore(&mut n_in, shells);
        crate::hubbard::restore(&mut sphere_in, spheres);
        if !sphere_live
            && sphere.is_some()
            && residual.report() < crate::sphere_hartree::SPHERE_START_RESIDUAL
        {
            sphere_in = sphere_out.clone();
            sphere_live = true;
            mixer.clear();
        }
        if let (1, Some(tau_in), Some(tau_out)) = (iteration, &mut tau_in, &tau_out) {
            tau_in.copy_from_slice(tau_out);
        }
    }
    Err(invalid("the plane-wave SCF ran no iteration"))
}

/// The compensation moments `q` followed by the DFT+U shell occupations `n`, flattened: the part of
/// the mixed state that is not on the grid.
pub(super) fn with_occupations<R: PeriodicReal>(
    q: &[Complex<R>],
    n: &[Vec<Complex<R>>],
) -> Vec<Complex<R>> {
    let mut all = q.to_vec();
    all.extend(crate::hubbard::flatten(n));
    all
}

/// The coupling of every spin channel: `couple` plus, with DFT+U, the operator of the occupations
/// `n` of that channel (one matrix for a restricted run, one per spin for a collinear one).
pub(super) fn spin_couplings<R: PeriodicReal>(
    hubbard: Option<&crate::hubbard::Spec>,
    medium: &Crystal<R>,
    couple: &DMatrix<Complex<R>>,
    n: &[Vec<Complex<R>>],
    sphere: &[Vec<Complex<R>>],
) -> Result<Couplings<R>> {
    // The operators of the spheres' exact one-center terms at the state `sphere` (the raw layout
    // of a result), per spin channel (an empty state: the terms are not switched on yet, or this
    // route keeps the linear ones).
    let spheres = medium.sphere_hartree()?.filter(|_| !sphere.is_empty());
    let Some(spheres) = spheres else {
        return Ok(Couplings {
            couples: spin_couplings_with(hubbard, medium, couple, n, None)?,
            dual: None,
        });
    };
    let evaluated = spheres
        .working()
        .evaluate(&medium.context, medium.p, &spheres.to_working(sphere))?
        .operators;
    if spheres.is_dual() {
        Ok(Couplings {
            couples: spin_couplings_with(hubbard, medium, couple, n, None)?,
            dual: Some(DualOperators {
                raw: spheres.operators_to_raw(medium.p, &evaluated),
                dual: evaluated,
            }),
        })
    } else {
        Ok(Couplings {
            couples: spin_couplings_with(hubbard, medium, couple, n, Some(&evaluated))?,
            dual: None,
        })
    }
}

/// The exact sphere operators of a float32 run in a raw projector basis, per spin channel: in the
/// dual layout (applied through the dual projections) and in the raw one (what the forces and the
/// stress contract the raw projector derivatives with).
pub(super) struct DualOperators<R: PeriodicReal> {
    pub dual: Vec<DMatrix<Complex<R>>>,
    pub raw: Vec<DMatrix<Complex<R>>>,
}

/// The coupling of every spin channel and, when the sphere terms are formed in the dual layout,
/// their operators apart (`couples` then holds none of them).
pub(super) struct Couplings<R: PeriodicReal> {
    pub couples: Vec<DMatrix<Complex<R>>>,
    pub dual: Option<DualOperators<R>>,
}

impl<R: PeriodicReal> Couplings<R> {
    /// A coupling without a dual-layout sphere term.
    pub(super) fn plain(couples: Vec<DMatrix<Complex<R>>>) -> Self {
        Self {
            couples,
            dual: None,
        }
    }

    /// The couplings with the raw-layout sphere operator included, the form the derivatives of the
    /// raw projectors are contracted with.
    pub(super) fn with_raw_sphere(&self) -> Vec<DMatrix<Complex<R>>> {
        let mut couples = self.couples.clone();
        if let Some(sphere) = &self.dual {
            for (couple, operator) in couples.iter_mut().zip(&sphere.raw) {
                *couple += operator;
            }
        }
        couples
    }

    /// The dual projections and the dual operators in the form [`diagonalize_spins`] takes.
    pub(super) fn sphere<'a>(
        &'a self,
        projections: Option<&'a Projections<R>>,
    ) -> Option<(&'a Projections<R>, &'a [DMatrix<Complex<R>>])> {
        projections.zip(self.dual.as_ref().map(|d| d.dual.as_slice()))
    }
}

/// [`spin_couplings`] with the sphere operators already evaluated.
pub(super) fn spin_couplings_with<R: PeriodicReal>(
    hubbard: Option<&crate::hubbard::Spec>,
    medium: &Crystal<R>,
    couple: &DMatrix<Complex<R>>,
    n: &[Vec<Complex<R>>],
    sphere_operators: Option<&[DMatrix<Complex<R>>]>,
) -> Result<Vec<DMatrix<Complex<R>>>> {
    let mut couples = match hubbard {
        None => vec![couple.clone(); medium.spins],
        Some(spec) => spec
            .operators(medium, n)?
            .into_iter()
            .map(|operator| couple + operator)
            .collect(),
    };
    for (couple, operator) in couples.iter_mut().zip(sphere_operators.unwrap_or(&[])) {
        *couple += operator;
    }
    Ok(couples)
}

/// The state the mixer works on: the total density, the magnetization of a collinear run, and the
/// compensation moments.
fn pack<R: PeriodicReal>(
    spins: usize,
    n: usize,
    rho: &[R],
    tau: Option<&[R]>,
    q: &[Complex<R>],
) -> Vec<Complex<R>> {
    let mut x = Vec::with_capacity(2 * spins * n + q.len());
    x.extend(
        total_density(rho, spins, n)
            .iter()
            .map(|&r| Complex::new(r, R::ZERO)),
    );
    if spins == 2 {
        x.extend((0..n).map(|k| Complex::new(rho[k] - rho[n + k], R::ZERO)));
    }
    if let Some(tau) = tau {
        x.extend(tau.iter().map(|&t| Complex::new(t, R::ZERO)));
    }
    x.extend_from_slice(q);
    x
}

/// The channels (up and down of a collinear run) and moments of a mixed state.
fn unpack<R: PeriodicReal>(
    spins: usize,
    n: usize,
    state: &[Complex<R>],
    rho: &mut [R],
    tau: Option<&mut [R]>,
    q: &mut [Complex<R>],
) {
    if spins == 2 {
        let half = R::constant(0.5);
        for k in 0..n {
            rho[k] = half * (state[k].re + state[n + k].re);
            rho[n + k] = half * (state[k].re - state[n + k].re);
        }
    } else {
        for k in 0..n {
            rho[k] = state[k].re;
        }
    }
    let mut at = spins * n;
    if let Some(tau) = tau {
        for (to, from) in tau.iter_mut().zip(&state[at..]) {
            *to = from.re;
        }
        at += spins * n;
    }
    q.copy_from_slice(&state[at..]);
}

/// The Thomas-Fermi kinetic-energy density of the channels `rho` (a total for one channel).
pub(super) fn thomas_fermi<R: PeriodicReal>(rho: &[R], spins: usize, n: usize) -> Vec<R> {
    // (3/10) (3 pi^2)^(2/3) for the total, (3/10) (6 pi^2)^(2/3) for a spin channel.
    let coefficient = R::constant(if spins == 1 { 2.871234 } else { 4.557799 });
    rho.iter()
        .take(spins * n)
        .map(|&r| {
            let r = if r > R::ZERO { r } else { R::ZERO };
            let c = nalgebra::ComplexField::cbrt(r);
            coefficient * r * c * c
        })
        .collect()
}

/// The charge density of the channels `rho`.
pub(super) fn total_density<R: PeriodicReal>(rho: &[R], spins: usize, n: usize) -> Vec<R> {
    (0..n)
        .map(|k| running_sum((0..spins).map(|s| rho[s * n + k])))
        .collect()
}

/// The starting density in the medium's channels: the superposed atoms, split by the initial
/// magnetization of a collinear run.
fn initial_channels<R: PeriodicReal>(medium: &Crystal<R>, n: usize) -> Vec<R> {
    if medium.spins == 1 {
        return medium.initial.as_slice()[..n].to_vec();
    }
    let half = R::constant(0.5);
    let (charge, moment) = (
        &medium.initial.as_slice()[..n],
        &medium.initial_m.as_slice()[..n],
    );
    let mut rho = Vec::with_capacity(2 * n);
    rho.extend(charge.iter().zip(moment).map(|(&c, &m)| half * (c + m)));
    rho.extend(charge.iter().zip(moment).map(|(&c, &m)| half * (c - m)));
    rho
}

/// [`diagonalize`] of every spin channel with its own potential and coupling (the DFT+U operator
/// differs between the spins): the levels spin-major.
#[allow(clippy::too_many_arguments)]
pub(super) fn diagonalize_spins<R: PeriodicReal>(
    potentials: &[Vec<R>],
    kinetic: Option<&[Vec<R>]>,
    exchange: Option<&[DMatrix<Complex<R>>]>,
    ctx: &Context,
    basis: &Basis<R>,
    projections: &Projections<R>,
    couples: &[DMatrix<Complex<R>>],
    sphere: Option<(&Projections<R>, &[DMatrix<Complex<R>>])>,
    augmentation: &DMatrix<Complex<R>>,
    fft: &mut Fft3<R>,
    vectors: &mut [DMatrix<Complex<R>>],
    group: &Group<'_>,
    options: &EigenOptions<R>,
    rmm: bool,
    when: &str,
) -> Result<(Vec<Vec<R>>, R)> {
    let nk = vectors.len() / potentials.len();
    let mut levels = Vec::with_capacity(vectors.len());
    let mut worst = R::ZERO;
    for (s, potential) in potentials.iter().enumerate() {
        let (values, residual) = diagonalize(
            &Problem {
                ctx,
                basis,
                projections,
                couple: &couples[s],
                augmentation,
                potential,
                kinetic_potential: kinetic.map(|v| v[s].as_slice()),
                exchange: exchange.map(|x| &x[s * nk..(s + 1) * nk]),
                sphere: sphere.map(|(dual, ops)| (dual, &ops[s.min(ops.len() - 1)])),
                rmm,
            },
            fft,
            &mut vectors[s * nk..(s + 1) * nk],
            group,
            options,
            when,
        )?;
        levels.extend(values);
        if residual > worst {
            worst = residual;
        }
    }
    Ok((levels, worst))
}
