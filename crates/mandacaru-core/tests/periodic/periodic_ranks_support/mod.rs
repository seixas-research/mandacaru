//! Shared by the `periodic_ranks_*` tests: one small crystal whose k-point work is split across
//! simulated ranks, and the numbers of a run named and hashed so that two runs are compared by
//! their bits.
//!
//! The cell is two carbon atoms in a box, spin polarized, on four k-points with complex Bloch
//! phases (none is its own partner under `-k`), so the Hamiltonians are complex, both spin
//! channels carry different bands, and an atom holds more than one basis function (a sum over the
//! functions of an atom that is regrouped per k-point would change its bits). Every rank builds
//! its own datasets and setup from the same request: a rank's `Context` owns what it reads.
#![allow(dead_code)]

use mandacaru_communications::{InProcess, InProcessRank, Ranks, Traffic, Transport};
use mandacaru_math::{Context, Error, Result, C64};
use mandacaru_periodic::real::PeriodicReal;
use mandacaru_periodic::{
    gradient::Breakdown, response::Response, setup::parse::create_setup, setup::parse::AtomSpec,
    setup::parse::SetupInput, setup::PeriodicSetup, solver::Options, stress_terms::Stress, Crystal,
    Distributed, PeriodicResult, SharedState,
};
use nalgebra::{Matrix3, Vector3};
use std::sync::{Arc, OnceLock};

use crate::setup_shells_support as shells;

/// One named list of numbers a run produces.
pub type Item = (String, Vec<f64>);

/// The k-points of the cell, fractional, each with the weight `1/4`.
pub const KPOINTS: [[f64; 3]; 4] = [
    [0., 0., 0.],
    [0.25, 0., 0.],
    [0.5, 0.25, 0.],
    [0.25, 0.25, 0.5],
];

/// The setup of the cell on `ctx`: PAW-LCAO SZ carbon, `lda-sr`, two spin channels.
pub fn setup(ctx: &Context) -> PeriodicSetup {
    setup_with(ctx, "lda-sr", |_| {})
}

/// The setup of the cell on `ctx` from the shipped datasets of `library`, after `change` has
/// altered its request (the tests of the refusals ask for a feature the split does not run).
pub fn setup_with(
    ctx: &Context,
    library: &str,
    change: impl FnOnce(&mut SetupInput),
) -> PeriodicSetup {
    let path = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH")
            .filter(|v| !v.is_empty())
            .expect("MANDACARU_PAW_PATH is unset: the rank tests read the shipped datasets"),
    )
    .join(library)
    .join("C.parquet");
    let digest = mandacaru_paw::digest::dataset_content_sha256(ctx, &path).unwrap();
    let atom = |x: f64| AtomSpec {
        species: 0,
        symbol: "C".into(),
        fractional: [x, 0.5, 0.5],
        moment: 1.,
    };
    let mut input = SetupInput {
        mesh: None,
        recipes: None,
        projector_basis: "raw".into(),
        lattice: Matrix3::from_diagonal(&Vector3::new(7., 7., 7.)),
        grid_shape: [14, 14, 14],
        atoms: vec![atom(0.5 - 1.2 / 7.), atom(0.5 + 1.2 / 7.)],
        kpoints_frac: KPOINTS.to_vec(),
        weights: vec![0.25; KPOINTS.len()],
        functional: "lda".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin: true,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(vec![(path.to_string_lossy().into_owned(), digest)]),
        hubbard_u: None,
        charge: None,
    };
    change(&mut input);
    create_setup(
        ctx,
        input,
        vec![Arc::new(shells::dataset(ctx, library, "C"))],
    )
    .unwrap()
}

/// The options every run of the tests uses: a smeared occupation that converges the dimer.
pub fn options() -> Options {
    Options {
        width: 0.2 / 27.211386245988,
        ..Default::default()
    }
}

/// The whole crystal on one process, on `ctx`.
pub fn whole(ctx: &Context) -> Crystal {
    setup(ctx).build(ctx).unwrap()
}

/// A group of `ranks` simulated ranks: one rank per simulated node, so that every rank has the
/// same 1 GiB budget whatever the size of the group, and one worker thread each.
pub fn group(ranks: usize) -> InProcess {
    InProcess::new(ranks, 1 << 30)
        .unwrap()
        .with_ranks_per_node(1)
        .unwrap()
        .with_threads_per_rank(1)
}

/// What one rank of a distributed run reports.
pub struct Run {
    pub rank: usize,
    /// The self-consistent state.
    pub state: Vec<Item>,
    /// The force and the stress, when they were asked for.
    pub derivatives: Vec<Item>,
    pub traffic: Traffic,
    /// The bytes the rank's context held after the crystal was built, and its high-water mark
    /// after the build, the SCF and the derivatives.
    pub held_after_build: usize,
    pub peak_after_build: usize,
    pub peak_after_scf: usize,
    pub peak: usize,
}

/// The cell on a mesh of `points` generic k-points, none the partner of another under `-k`, each
/// with the weight `1 / points`: every point owns matrices, so a rank's memory shows its share.
pub fn setup_on_a_mesh(ctx: &Context, points: usize) -> PeriodicSetup {
    setup_with(ctx, "lda-sr", |input| {
        input.kpoints_frac = (0..points)
            .map(|i| {
                [
                    0.0625 + 0.25 * (i % 4) as f64,
                    0.1 + 0.4 * ((i / 4) % 2) as f64,
                    0.2 + 0.3 * (i / 8) as f64,
                ]
            })
            .collect();
        input.weights = vec![1. / points as f64; points];
    })
}

/// The cell built on this rank of its group (its share of the k-points formed here), solved on
/// the group, and, when `derivatives` is asked for, differentiated on it.
pub fn run_on(rank: &InProcessRank, derivatives: bool) -> Result<Run> {
    run_cell_on(rank, derivatives, setup)
}

/// [`run_on`] of the cell `cell` forms on this rank's context.
pub fn run_cell_on(
    rank: &InProcessRank,
    derivatives: bool,
    cell: impl FnOnce(&Context) -> PeriodicSetup,
) -> Result<Run> {
    let ranks = Ranks::on(rank);
    let ctx = rank.context();
    let crystal = cell(ctx).build_on(ranks)?;
    let (held_after_build, peak_after_build) = (ctx.memory_used(), ctx.memory_peak());
    let state = crystal.solve_on(ranks, &options())?;
    if !state.converged() {
        return Err(Error::Invalid("the SCF did not converge".into()));
    }
    let peak_after_scf = ctx.memory_peak();
    let items = if derivatives {
        derivative_items_on(ranks, &crystal, &state)?
    } else {
        Vec::new()
    };
    Ok(Run {
        rank: rank.rank(),
        state: shared_items(&state),
        derivatives: items,
        traffic: rank.traffic(),
        held_after_build,
        peak_after_build,
        peak_after_scf,
        peak: ctx.memory_peak(),
    })
}

/// The reference every group is compared with: the state, and the force and the stress, of the
/// cell on one process, solved and differentiated once for the whole run of the harness.
pub fn reference() -> &'static (Vec<Item>, Vec<Item>) {
    static REFERENCE: OnceLock<(Vec<Item>, Vec<Item>)> = OnceLock::new();
    REFERENCE.get_or_init(|| {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let crystal = whole(&ctx);
        let state = crystal.solve(&options()).unwrap();
        assert!(state.converged, "the SCF did not converge");
        (state_items(&state), derivative_items(&crystal, &state))
    })
}

/// The traffic of every rank of a run, as `sent/received` bytes and messages.
pub fn traffic_line(runs: &[Run]) -> String {
    runs.iter()
        .map(|run| {
            format!(
                "rank {}: {} B / {} B in {} / {} messages",
                run.rank,
                run.traffic.bytes_sent,
                run.traffic.bytes_received,
                run.traffic.messages_sent,
                run.traffic.messages_received
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn complex(values: &[C64]) -> Vec<f64> {
    values.iter().flat_map(|v| [v.re, v.im]).collect()
}

/// The self-consistent state as named numbers: energies, the Fermi level, every eigenvalue and
/// occupation of every `(spin, k)`, the density, the potential and the channel moments.
pub fn state_items<R: PeriodicReal>(state: &PeriodicResult<R>) -> Vec<Item>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    named_state(
        (state.energy, state.free_energy, state.fermi),
        &state.terms,
        &state.history,
        (&state.eigenvalues, &state.occupations),
        (
            state.density.as_slice(),
            state.potential.as_slice(),
            state.moments.as_slice(),
        ),
    )
}

/// [`state_items`] of the state a rank of a split crystal holds: the same lists, read from what
/// every rank holds alike.
pub fn shared_items<R: PeriodicReal>(state: &SharedState<R>) -> Vec<Item> {
    named_state(
        (state.energy(), state.free_energy(), state.fermi()),
        state.terms(),
        state.history(),
        (state.eigenvalues(), state.occupations()),
        (state.density(), state.potential(), state.moments()),
    )
}

fn named_state<R: PeriodicReal>(
    (energy, free_energy, fermi): (R, R, R),
    terms: &[R; 5],
    history: &[mandacaru_periodic::solver::Iteration],
    (eigenvalues, occupations): (&[Vec<R>], &[Vec<R>]),
    (density, potential, moments): (&[R], &[R], &[num_complex::Complex<R>]),
) -> Vec<Item> {
    let wide = |values: &[R]| -> Vec<f64> { values.iter().map(|v| v.report()).collect() };
    vec![
        ("energy".into(), vec![energy.report()]),
        ("free energy".into(), vec![free_energy.report()]),
        ("fermi".into(), vec![fermi.report()]),
        ("terms".into(), wide(terms)),
        (
            "iterations".into(),
            history.iter().map(|it| it.free_energy).collect(),
        ),
        (
            "eigenvalues".into(),
            eigenvalues.iter().flatten().map(|v| v.report()).collect(),
        ),
        (
            "occupations".into(),
            occupations.iter().flatten().map(|v| v.report()).collect(),
        ),
        ("density".into(), wide(density)),
        ("potential".into(), wide(potential)),
        (
            "moments".into(),
            complex(
                &moments
                    .iter()
                    .map(|z| C64::new(z.re.report(), z.im.report()))
                    .collect::<Vec<_>>(),
            ),
        ),
    ]
}

/// The term-by-term force and the stress of the converged state as named numbers.
pub fn derivative_items<R: PeriodicReal>(
    crystal: &Crystal<R>,
    state: &PeriodicResult<R>,
) -> Vec<Item>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let response = Response::new(crystal).unwrap();
    let breakdown = response.breakdown(crystal, state).unwrap();
    let stress = response.stress(crystal, state).unwrap();
    derivative_list(&breakdown, &stress)
}

/// [`derivative_items`] of a crystal split across `ranks`.
pub fn derivative_items_on<R: mandacaru_periodic::real::PeriodicReal>(
    ranks: Ranks<'_>,
    crystal: &Distributed<R>,
    state: &SharedState<R>,
) -> Result<Vec<Item>>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let response = crystal.response()?;
    let breakdown = response.breakdown_on(ranks, crystal, state)?;
    let stress = response.stress_on(ranks, crystal, state)?;
    Ok(derivative_list(&breakdown, &stress))
}

fn derivative_list(breakdown: &Breakdown, stress: &Stress) -> Vec<Item> {
    let mut items: Vec<Item> = breakdown
        .terms()
        .iter()
        .map(|(name, term)| {
            (
                format!("force {name}"),
                term.iter().flatten().copied().collect(),
            )
        })
        .collect();
    items.push((
        "force".into(),
        breakdown.forces().iter().flatten().copied().collect(),
    ));
    items.push((
        "stress gradient".into(),
        stress.gradient.iter().flatten().copied().collect(),
    ));
    items.push((
        "stress sigma".into(),
        stress.sigma.iter().flatten().copied().collect(),
    ));
    items
}

/// FNV-1a of every bit of the numbers, in order.
pub fn digest(items: &[Item]) -> u64 {
    items.iter().flat_map(|(_, values)| values.iter()).fold(
        0xcbf2_9ce4_8422_2325u64,
        |hash, value| {
            value.to_bits().to_le_bytes().iter().fold(hash, |h, byte| {
                (h ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
            })
        },
    )
}

/// The first number of every list that differs between two runs, by bits: empty for equal runs.
pub fn differing(label: &str, reference: &[Item], items: &[Item]) -> Vec<String> {
    let mut differences = Vec::new();
    if reference.len() != items.len() {
        differences.push(format!(
            "{label}: {} lists against {}",
            items.len(),
            reference.len()
        ));
    }
    for ((name, a), (_, b)) in reference.iter().zip(items) {
        if a.len() != b.len() {
            differences.push(format!(
                "{label}: {name} has {} numbers against {}",
                b.len(),
                a.len()
            ));
            continue;
        }
        let apart: Vec<usize> = (0..a.len())
            .filter(|&k| a[k].to_bits() != b[k].to_bits())
            .collect();
        if let Some(&first) = apart.first() {
            differences.push(format!(
                "{label}: {name} differs in {} of {} numbers (first at {first}: {:e} against {:e})",
                apart.len(),
                a.len(),
                b[first],
                a[first]
            ));
        }
    }
    differences
}
