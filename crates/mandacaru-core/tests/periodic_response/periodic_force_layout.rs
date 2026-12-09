//! The analytic force and stress of a crystal do not depend on how many workers run them: the
//! term-by-term force and the stress give the same bits (`to_bits`) at one, two and four threads
//! and under a layout of k-point lanes; a second test gives the same run less free memory than the
//! unrestricted run used, so the tables the differentiation forms in windows must shrink to
//! it, and finds the same bits; a third gives a context a quarter of the memory limit and finds
//! the same self-consistent state, force and stress to the bit. A hydrogen molecule in a periodic
//! box (SZ, two k-points) is solved on each context, then differentiated; every sum of the force
//! is over units the problem fixes (the k-points of a window, the chunks of a sphere's quadrature
//! rule, the atoms, the blocks of reciprocal vectors of the setup) and is combined in a fixed
//! order.
//!
//! A comparison of serial runs would pass for one of parallel runs, so on a context of more than
//! one processor the differentiation itself must have started parallel regions
//! (`workers_total()` grows across it), not only the SCF before it. Needs `MANDACARU_PAW_PATH`.
use crate::setup_shells_support::dataset;

use mandacaru_math::Context;
use mandacaru_periodic::{
    response::Response, setup::parse::create_setup, setup::parse::AtomSpec,
    setup::parse::SetupInput, solver::Options,
};
use nalgebra::{Matrix3, Vector3};
use std::sync::Arc;

/// One named list of numbers a run produces.
type Item = (String, Vec<f64>);

/// A fresh context for every layout compared, with the label a failure names.
fn contexts() -> Vec<(&'static str, Context)> {
    let new = |threads| Context::new(Some(threads), 1 << 30).unwrap();
    vec![
        ("1 thread", new(1)),
        ("2 threads", new(2)),
        ("4 threads", new(4)),
        (
            "2 threads x 2 k-point lanes",
            new(2).with_layout(2, 1).unwrap(),
        ),
    ]
}

/// The term-by-term force and the stress of a hydrogen molecule stretched to 1.5 Bohr in a
/// periodic box, on two k-points, solved and differentiated on `ctx`.
/// The hydrogen molecule stretched to 1.5 Bohr in a periodic box, on two k-points, built on `ctx`.
fn hydrogen_pair(ctx: &Context) -> mandacaru_periodic::Crystal {
    let path = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH")
            .filter(|v| !v.is_empty())
            .expect("MANDACARU_PAW_PATH is unset: the force tests read the shipped datasets"),
    )
    .join("lda-sr")
    .join("H.parquet");
    let digest = mandacaru_paw::digest::dataset_content_sha256(ctx, &path).unwrap();
    let atom = |fractional: [f64; 3]| AtomSpec {
        species: 0,
        symbol: "H".into(),
        fractional,
        moment: 0.,
    };
    let input = SetupInput {
        mesh: None,
        recipes: None,
        projector_basis: "raw".into(),
        lattice: Matrix3::from_diagonal(&Vector3::new(6., 8., 8.)),
        grid_shape: [12, 16, 16],
        atoms: vec![atom([2.25 / 6., 0.5, 0.5]), atom([3.75 / 6., 0.5, 0.5])],
        kpoints_frac: vec![[0.; 3], [0.5, 0., 0.]],
        weights: vec![0.5, 0.5],
        functional: "lda".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(vec![(path.to_string_lossy().into_owned(), digest)]),
        hubbard_u: None,
        charge: None,
    };
    let crystal = create_setup(ctx, input, vec![Arc::new(dataset(ctx, "lda-sr", "H"))])
        .unwrap()
        .build(ctx)
        .unwrap();
    crystal
}

fn molecule_in_a_box(ctx: &Context) -> (Vec<Item>, Footprint) {
    let crystal = hydrogen_pair(ctx);
    let state = crystal.solve(&Options::default()).unwrap();
    assert!(state.converged, "the SCF did not converge");
    let response = Response::new(&crystal).unwrap();
    let regions = ctx.workers_total();
    let peak_before = ctx.memory_peak();
    let breakdown = response.breakdown(&crystal, &state).unwrap();
    let stress = response.stress(&crystal, &state).unwrap();
    // The differentiation is a region of its own: the SCF before it does not count.
    println!(
        "force and stress on {} processors: {} parallel regions",
        ctx.layout().workers(),
        ctx.workers_total() - regions
    );
    if ctx.layout().workers() > 1 {
        assert!(
            ctx.workers_total() > regions,
            "the force and the stress started no parallel region on {} processors",
            ctx.layout().workers()
        );
    }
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
    let scf = vec![
        ("scf energy".to_string(), vec![state.energy]),
        (
            "scf eigenvalues".to_string(),
            state.eigenvalues.iter().flatten().copied().collect(),
        ),
        ("scf density".to_string(), state.density.as_slice().to_vec()),
        (
            "scf potential".to_string(),
            state.potential.as_slice().to_vec(),
        ),
    ];
    let footprint = Footprint {
        before_differentiation: peak_before,
        peak: ctx.memory_peak(),
        regions: ctx.workers_total() - regions,
        scf,
    };
    (items, footprint)
}

/// What the run held and did: the high-water mark of the context's memory when the
/// differentiation began and when it ended, the parallel regions the differentiation started, and
/// the self-consistent state the forces were differentiated at.
struct Footprint {
    before_differentiation: usize,
    peak: usize,
    regions: usize,
    scf: Vec<Item>,
}

/// One run on `ctx`, which already holds `held` bytes, checked: the calculation drops everything
/// it built (the chunks of the sphere tables included), never starts more workers than the
/// processors, and on more than one processor starts two at once.
fn checked_run(label: &str, ctx: &Context, held: usize) -> (Vec<Item>, Footprint) {
    let run = molecule_in_a_box(ctx);
    assert_eq!(ctx.memory_used(), held, "{label} leaks its budget");
    assert!(
        ctx.workers_peak() <= ctx.layout().workers(),
        "{label}: {} workers at once on {} processors",
        ctx.workers_peak(),
        ctx.layout().workers()
    );
    if ctx.layout().workers() > 1 {
        assert!(
            ctx.workers_total() > 1,
            "{label}: no region handed to workers"
        );
    } else {
        assert_eq!(ctx.workers_peak(), 0, "{label}: the reference ran a region");
    }
    run
}

/// The first number of every list that differs between two runs, by bits: empty for equal runs.
fn differing(label: &str, reference: &[Item], items: &[Item]) -> Vec<String> {
    let mut differences = Vec::new();
    for ((name, a), (_, b)) in reference.iter().zip(items) {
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

/// Less free memory than the unrestricted run used leaves its numbers alone and shrinks its
/// tables. The tables of the differentiation are formed in windows of chunks, as many as a
/// quarter of the free budget holds, so a context that has only what lies between the peak of
/// the SCF and the peak of the differentiation to spare must hold fewer chunks at a time (one
/// lane, or a smaller window) and still finish. The two contexts have the same limit, so every
/// rule that reads the limit alone (the size of the setup's blocks, the arrays sent to disk)
/// decides alike; the second holds a reservation of the rest of its budget, which only the
/// rules that read the free memory see. That the run finishes inside what is left is what the
/// cap guarantees (without it the table would ask for the roomy run's peak and the budget would
/// refuse it); that the tables really took another route shows in the parallel regions the
/// differentiation starts, which differ from the roomy run's.
#[test]
fn less_free_memory_shrinks_the_tables_and_leaves_the_bits() {
    const LIMIT: usize = 1 << 30;
    let roomy = Context::new(Some(4), LIMIT).unwrap();
    let (reference, roomy_run) = checked_run("roomy", &roomy, 0);
    let spare = (roomy_run.before_differentiation + roomy_run.peak) / 2;
    assert!(
        spare > roomy_run.before_differentiation && spare < roomy_run.peak,
        "the free memory of the second run lies between the two peaks"
    );
    let squeezed = Context::new(Some(4), LIMIT).unwrap();
    let held = squeezed.reserve(LIMIT - spare).unwrap();
    let (items, squeezed_run) = checked_run("with less free memory", &squeezed, held.bytes());
    let working_peak = squeezed_run.peak - held.bytes();
    println!(
        "{spare} bytes free: the run peaked at {working_peak} bytes against {} with a roomy \
         budget, and started {} parallel regions against {}",
        roomy_run.peak, squeezed_run.regions, roomy_run.regions
    );
    assert!(
        working_peak < roomy_run.peak,
        "the run with less free memory peaked at {working_peak} bytes, the roomy one at {}",
        roomy_run.peak
    );
    assert_ne!(
        squeezed_run.regions, roomy_run.regions,
        "the tables took the same route with {spare} bytes free as with a roomy budget"
    );
    let differences = differing("with less free memory", &reference, &items);
    assert!(
        differences.is_empty(),
        "the free memory changed the force or the stress:\n{}",
        differences.join("\n")
    );
}

/// The memory limit is not a parameter of the result: a context with a quarter of the roomy limit
/// solves the same self-consistent state and differentiates it to the same bits. The limit sizes
/// the blocks of the setup's reciprocal-lattice sums (`min(limit / 16, 20 MiB)` of transient
/// memory); the smaller limit cuts the same fixed units of those sums into smaller blocks, so
/// the energy, the eigenvalues, the density, the potential, every term of the force and the
/// stress must be the bits of the roomy run.
#[test]
fn a_smaller_memory_limit_leaves_the_state_the_force_and_the_stress_bitwise_alone() {
    let roomy = Context::new(Some(2), 1 << 30).unwrap();
    let (items, run) = checked_run("1024 MiB", &roomy, 0);
    let tight = Context::new(Some(2), 256 << 20).unwrap();
    let (tight_items, tight_run) = checked_run("256 MiB", &tight, 0);
    let mut differences = differing("256 MiB", &run.scf, &tight_run.scf);
    differences.extend(differing("256 MiB", &items, &tight_items));
    assert!(
        differences.is_empty(),
        "the memory limit changed the result:\n{}",
        differences.join("\n")
    );
}

#[test]
fn the_force_and_the_stress_are_bitwise_the_same_on_every_layout() {
    let mut runs: Vec<(&str, Vec<Item>)> = Vec::new();
    for (label, ctx) in contexts() {
        runs.push((label, checked_run(label, &ctx, 0).0));
    }
    let (reference_label, reference) = &runs[0];
    assert!(
        reference.iter().any(|(_, values)| !values.is_empty()),
        "nothing was compared"
    );
    let differences: Vec<String> = runs[1..]
        .iter()
        .flat_map(|(label, items)| differing(label, reference, items))
        .collect();
    // A digest of every compared bit (FNV-1a), printed so that two builds of the library can be
    // compared by their output lines: equal digests are equal bits.
    let digest = reference.iter().flat_map(|(_, values)| values.iter()).fold(
        0xcbf2_9ce4_8422_2325u64,
        |hash, value| {
            value.to_bits().to_le_bytes().iter().fold(hash, |h, byte| {
                (h ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
            })
        },
    );
    println!(
        "crystal force and stress: {} results, identical on {} layouts, digest {digest:016x}",
        reference.len(),
        runs.len()
    );
    assert!(
        differences.is_empty(),
        "the force and the stress are not bit-identical to {reference_label}:\n{}",
        differences.join("\n")
    );
}

#[test]
fn the_geometry_tables_are_kept_across_calls_of_one_crystal_and_rebuilt_when_the_geometry_moves() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut crystal = hydrogen_pair(&ctx);
    let state = crystal.solve(&Options::default()).unwrap();
    // A force and a stress of one crystal, each from a fresh engine, read the same tables.
    let first = Response::new(&crystal).unwrap();
    let forces = first.forces(&crystal, &state).unwrap();
    let second = Response::new(&crystal).unwrap();
    assert!(second.shares_tables_with(&first));
    let again = second.forces(&crystal, &state).unwrap();
    assert!(forces
        .iter()
        .flatten()
        .zip(again.iter().flatten())
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    // A moved atom is another geometry: its tables are formed again (the description's center is
    // the one the tables are made from).
    crystal.description.as_mut().unwrap().centers[0][0] += 0.01;
    let moved = Response::new(&crystal).unwrap();
    assert!(!moved.shares_tables_with(&first));
}

/// The kept tables are memory kept only for reuse: free to the context while no engine reads
/// them, taken back when another reservation needs it, formed again to the same bits.
#[test]
fn the_kept_geometry_tables_give_way_to_a_reservation_that_needs_the_memory() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let crystal = hydrogen_pair(&ctx);
    let state = crystal.solve(&Options::default()).unwrap();
    let engine = Response::new(&crystal).unwrap();
    let forces = engine.forces(&crystal, &state).unwrap();
    // Read by an engine: the tables are in use, nothing is kept for reuse.
    assert_eq!(ctx.memory_reclaimable(), 0);
    drop(engine);
    let kept = ctx.memory_reclaimable();
    println!("geometry tables kept for reuse: {kept} bytes");
    assert!(kept > 0, "the idle tables are not marked reclaimable");
    // The kept bytes are free: a reservation of all the free memory is granted, and takes them.
    let free = ctx.free_budget_bytes();
    let used_before = ctx.memory_used();
    let everything = ctx.reserve(free).unwrap();
    assert_eq!(
        ctx.memory_reclaimable(),
        0,
        "the tables were not given back"
    );
    assert!(ctx.memory_used() + kept > used_before);
    drop(everything);
    // The next engine forms them again, to the same bits, and keeps them in turn.
    let rebuilt = Response::new(&crystal).unwrap();
    assert_eq!(ctx.memory_reclaimable(), 0);
    let again = rebuilt.forces(&crystal, &state).unwrap();
    assert!(forces
        .iter()
        .flatten()
        .zip(again.iter().flatten())
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    drop(rebuilt);
    assert_eq!(
        ctx.memory_reclaimable(),
        kept,
        "the rebuilt tables are another size"
    );
}
