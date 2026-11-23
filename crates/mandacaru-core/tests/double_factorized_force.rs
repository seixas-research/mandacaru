//! The analytic variational force of a double-factorized model at a truncation of exactly zero
//! (`dev_plan/FACTORIZED_FORCES_PLAN.md`, FF-4a, gate G-F4a). At `truncation = 0` the
//! representation drops only the round-off pairs and equals the dense model, and the force path
//! reads no two-body element, so the force must equal the dense force. Any larger truncation
//! keeps raising by name (pinned in `cholesky_force_consistency.rs`).
//!
//! Each case builds the dense and the double-factorized model of one active space on the same
//! reference, takes the ADAPT-VQE sequence of the dense problem, and evaluates both forces at the
//! same state: the Hartree-Fock determinant, the converged ADAPT state, and a fixed ansatz
//! (VQE) at displaced parameters, whose Lagrangian correction enters the force.
mod paw_forces_support;
mod paw_molecular_support;
mod paw_supercell_support;
mod setup_shells_support;
mod variational_forces_support;

use mandacaru_core::{
    molecular::{
        double_factorized::Representation,
        response::{self, Gradient, MeasuredDensities},
        transform, MeanField, MolecularIntegrals, ScfOptions,
    },
    paw::molecular::Arrays,
    quantum::{lagrangian::Ansatz, properties, SolveOptions, C64},
    Context, Geometry, LengthUnit,
};
use paw_forces_support::synthetic::{integrals, solve, Method, H2};
use variational_forces_support::oracle;

/// The bound of G-F4a, Hartree per Bohr.
const GATE: f64 = 1e-9;

/// Linear H4: two occupied orbitals, degenerate pi pairs, a frozen orbital.
const H4: [[f64; 3]; 4] = [[0., 0., -2.5], [0., 0., -0.8], [0., 0., 0.9], [0., 0., 2.6]];

const WATER: [[f64; 3]; 3] = [
    [0.11, 0.07, 0.12],
    [1.55, 0.04, -0.93],
    [-1.43, -0.05, -0.97],
];

/// The state a force is taken at: `None` is the Hartree-Fock determinant (no ansatz), otherwise
/// the ADAPT sequence with every parameter moved by `shift * cos(k + 1)` (0 is the converged
/// ADAPT state, a nonzero shift a fixed VQE ansatz off its optimum).
#[derive(Clone, Copy)]
enum State {
    Determinant,
    Ansatz { shift: f64 },
}

fn models(
    base: &MolecularIntegrals,
    reference: &MeanField,
    spec: &str,
) -> (transform::Model, transform::Model) {
    let dense = reference.active_model(base, spec).unwrap();
    let zero = reference
        .active_model_with(
            base,
            spec,
            Representation::DoubleFactorized { truncation: 0. },
        )
        .unwrap();
    assert_eq!(dense.representation(), "dense");
    assert_eq!(zero.representation(), "double-factorized");
    (dense, zero)
}

fn force(
    base: &MolecularIntegrals,
    reference: &MeanField,
    model: &transform::Model,
    sequence: &(Vec<usize>, Vec<f64>),
    state: State,
) -> Gradient {
    let problem = model
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let (indices, parameters): (&[usize], Vec<f64>) = match state {
        State::Determinant => (&[], vec![]),
        State::Ansatz { shift } => (
            &sequence.0,
            sequence
                .1
                .iter()
                .enumerate()
                .map(|(k, t)| t + shift * ((k + 1) as f64).cos())
                .collect(),
        ),
    };
    let prepared = problem.prepare_state(indices, &parameters, true).unwrap();
    let psi = prepared.complex128().unwrap();
    let options = match state {
        State::Determinant => response::Options::default(),
        State::Ansatz { .. } => response::Options {
            ansatz: Some(Ansatz {
                indices,
                parameters: &parameters,
                product_form: true,
            }),
            ..Default::default()
        },
    };
    response::gradient(base, reference, model, &problem, psi, &options).unwrap()
}

/// The ADAPT sequence of the dense problem, which both models then evaluate.
fn sequence(base: &MolecularIntegrals, model: &transform::Model) -> (Vec<usize>, Vec<f64>) {
    let problem = model
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let solved = problem
        .solve(
            &SolveOptions {
                adapt: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    (solved.indices, solved.parameters)
}

/// Dense and zero-truncation forces of `spec` at each of `states`, compared; prints each gap.
fn compare(base: &MolecularIntegrals, reference: &MeanField, spec: &str, states: &[State]) {
    let (dense, zero) = models(base, reference, spec);
    let sequence = sequence(base, &dense);
    for &state in states {
        let a = force(base, reference, &dense, &sequence, state);
        let b = force(base, reference, &zero, &sequence, state);
        assert_eq!(a.scheme, "analytic");
        assert_eq!(b.scheme, "analytic");
        let (label, shift) = match state {
            State::Determinant => ("determinant", 0.),
            State::Ansatz { shift } => ("ansatz", shift),
        };
        let gap = a
            .gradient
            .as_slice()
            .iter()
            .zip(b.gradient.as_slice())
            .map(|(x, y)| (x - y).abs())
            .fold(0f64, f64::max);
        println!(
            "[G-F4a] {spec} {label} shift {shift}: |dE| {:.2e} Ha, max |F_df0 - F_dense| \
             {gap:.3e} Ha/Bohr ({} operators), forms {} / {}",
            (a.energy - b.energy).abs(),
            sequence.0.len(),
            a.forms,
            b.forms
        );
        assert!(
            (a.energy - b.energy).abs() < 1e-10,
            "energy {} vs {}",
            a.energy,
            b.energy
        );
        assert!(gap < GATE, "{spec} {label}: {gap:.3e} Ha/Bohr");
    }
}

/// The determinant, the converged ADAPT state and, when `shift` is nonzero, a fixed ansatz
/// displaced by it. A displaced state needs the Lagrangian correction of a nonstationary ansatz,
/// whose parameter Hessian must be positive definite: each case takes the shift the dense oracle
/// gate of `variational_forces.rs` takes for its active space.
fn states(shift: f64) -> Vec<State> {
    let mut states = vec![State::Determinant, State::Ansatz { shift: 0. }];
    if shift != 0. {
        states.push(State::Ansatz { shift });
    }
    states
}

#[test]
#[ignore = "slow: 10.2 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact h2_force_at_truncation_zero_equals_the_dense_force"]
fn h2_force_at_truncation_zero_equals_the_dense_force() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let reference = solve(&base, Method::Hf("rhf"), [1, 1]);
        compare(&base, &reference, r#"{"orbitals": 4}"#, &states(0.));
        compare(
            &base,
            &reference,
            r#"{"orbitals": 4, "method": "mp2"}"#,
            &states(0.02),
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 24.2 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact h4_force_at_truncation_zero_equals_the_dense_force_with_a_frozen_orbital_and_mp2"]
fn h4_force_at_truncation_zero_equals_the_dense_force_with_a_frozen_orbital_and_mp2() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H4, "lda");
        let reference = solve(&base, Method::Hf("rhf"), [2, 2]);
        compare(
            &base,
            &reference,
            r#"{"orbitals": 5, "method": "mp2", "frozen": [0]}"#,
            &states(0.02),
        );
        compare(
            &base,
            &reference,
            r#"{"orbitals": 6, "method": "mp2"}"#,
            &states(0.),
        );
        compare(&base, &reference, r#"{"orbitals": 5}"#, &states(0.));
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The device route (`response::device_gradient`, the measured spatial RDMs of the state) of the
/// dense and the zero-truncation model, on the real RDMs of an ADAPT state: the guard of the
/// third refusal site is lifted for exactly this model.
#[test]
fn h2_device_force_at_truncation_zero_equals_the_dense_device_force() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let reference = solve(&base, Method::Hf("rhf"), [1, 1]);
        let spec = r#"{"orbitals": 4, "method": "mp2"}"#;
        let (dense, zero) = models(&base, &reference, spec);
        let sequence = sequence(&base, &dense);
        let device = |model: &transform::Model| {
            let problem = model
                .problem(&base.context, "jordan_wigner", true, false, true)
                .unwrap();
            let prepared = problem
                .prepare_state(&sequence.0, &sequence.1, true)
                .unwrap();
            let basis = problem.register("double-factorized device force").unwrap();
            let rdms = properties::spatial_rdms(
                &ctx,
                &problem.encoding,
                basis,
                prepared.complex128().unwrap(),
            )
            .unwrap();
            let one: Vec<f64> = rdms.one.as_slice().iter().map(|v| v.re).collect();
            let two: Vec<f64> = rdms.two.as_slice().iter().map(|v| v.re).collect();
            let measured = MeasuredDensities {
                one: &one,
                two: &two,
                one_error: None,
                two_error: None,
            };
            response::device_gradient(&base, &reference, model, &measured, None, false).unwrap()
        };
        let (a, b) = (device(&dense), device(&zero));
        let gap = a
            .gradient
            .as_slice()
            .iter()
            .zip(b.gradient.as_slice())
            .map(|(x, y)| (x - y).abs())
            .fold(0f64, f64::max);
        println!(
            "[G-F4a] device {spec}: {} operators, max |F_df0 - F_dense| {gap:.3e} Ha/Bohr",
            sequence.0.len()
        );
        assert!(gap < GATE, "{gap:.3e} Ha/Bohr");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Neutral water on the shipped `lda-sr` set: the six-orbital MP2 active space of
/// `variational_forces.rs`, on a 1 GB `Context`.
fn water(ctx: &Context) -> (MolecularIntegrals, MeanField) {
    use paw_molecular_support::{analytic_shells, dataset, molecule};
    let mut arrays = Arrays::new();
    let mut species = Vec::new();
    for element in ["O", "H"] {
        let data = dataset::read(ctx, "lda-sr", element);
        species.push(dataset::species(ctx, &mut arrays, &data));
    }
    let particles = dataset::neutral(ctx, "lda-sr", &["O", "H", "H"], [4, 4]);
    let base = molecule(
        ctx,
        &[8, 1, 1],
        &WATER,
        12.,
        0.5,
        (species, vec![0, 1, 1], arrays),
        "raw",
        &analytic_shells(&[0, 1, 2]),
    );
    let reference = solve(&base, Method::Hf("rhf"), particles);
    (base, reference)
}

const WATER_SPEC: &str = r#"{"orbitals": 6, "method": "mp2", "frozen": "auto"}"#;

#[test]
#[ignore = "slow: 26.4 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact water_force_at_truncation_zero_equals_the_dense_force"]
fn water_force_at_truncation_zero_equals_the_dense_force() {
    let ctx = Context::new(Some(3), 1 << 30).unwrap();
    {
        let (base, reference) = water(&ctx);
        compare(&base, &reference, WATER_SPEC, &states(0.01));
        compare(
            &base,
            &reference,
            r#"{"orbitals": 6, "frozen": "auto"}"#,
            &states(0.),
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The water force of one representation alone, for the peak process RSS of a fresh process
/// (`/usr/bin/time -l` around the test binary); prints the force it computed.
fn water_force_probe(representation: Representation) {
    let ctx = Context::new(Some(3), 1 << 30).unwrap();
    {
        let (base, reference) = water(&ctx);
        let model = reference
            .active_model_with(&base, WATER_SPEC, representation)
            .unwrap();
        let sequence = sequence(&base, &model);
        let gradient = force(
            &base,
            &reference,
            &model,
            &sequence,
            State::Ansatz { shift: 0.01 },
        );
        println!(
            "[probe] {} energy {:.12} force {:?}",
            model.representation(),
            gradient.energy,
            gradient.gradient.as_slice()
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "memory probe: run alone under /usr/bin/time -l; run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact water_dense_force_probe"]
fn water_dense_force_probe() {
    water_force_probe(Representation::Dense);
}

#[test]
#[ignore = "memory probe: run alone under /usr/bin/time -l; run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact water_zero_truncation_force_probe"]
fn water_zero_truncation_force_probe() {
    water_force_probe(Representation::DoubleFactorized { truncation: 0. });
}

/// The lift of FF-4a is a property of the model, not of the Hamiltonian it sits on: a PAW-LCAO
/// supercell model at truncation 0 would reach the force path with no replay gate (its orbit-block
/// factors are not covered, FF-5, G-F5). Both force routes refuse it by name; a truncation above 0
/// keeps its own message.
#[test]
fn a_double_factorized_supercell_force_is_refused_by_name() {
    use mandacaru_core::{molecular::ScfOptions, Error};
    use paw_supercell_support::{cells_of, hydrogen_chain_cell};
    use std::sync::Arc;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
        let base = MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), [2, 1, 1], None)
            .unwrap();
        let reference = base
            .mean_field(
                "rhf",
                [2, 2],
                &ScfOptions {
                    tolerance: 1e-11,
                    ..ScfOptions::default()
                },
            )
            .unwrap();
        for (truncation, wording) in [(0., "not yet gated"), (1e-3, "truncation")] {
            let model = reference
                .active_model_with(
                    &base,
                    r#"{"orbitals": 4}"#,
                    Representation::DoubleFactorized { truncation },
                )
                .unwrap();
            let problem = model
                .problem(&ctx, "jordan_wigner", true, false, true)
                .unwrap();
            let prepared = problem.prepare_state(&[], &[], true).unwrap();
            let psi = prepared.complex128().unwrap();
            let refused = |error: Error| {
                assert!(matches!(error, Error::Unsupported(_)), "{error}");
                let message = error.to_string();
                assert!(message.contains(wording), "truncation {truncation}: {message}");
                assert!(
                    message.contains("double-factorized"),
                    "truncation {truncation}: {message}"
                );
                message
            };
            let message = refused(
                response::gradient(&base, &reference, &model, &problem, psi, &Default::default())
                    .err()
                    .expect("the state-vector force is refused"),
            );
            println!("[supercell refusal] gradient, truncation {truncation} Ha: {message}");
            let basis = problem.register("supercell refusal").unwrap();
            let rdms = properties::spatial_rdms(&ctx, &problem.encoding, basis, psi).unwrap();
            let one: Vec<f64> = rdms.one.as_slice().iter().map(|v| v.re).collect();
            let two: Vec<f64> = rdms.two.as_slice().iter().map(|v| v.re).collect();
            let measured = MeasuredDensities {
                one: &one,
                two: &two,
                one_error: None,
                two_error: None,
            };
            let message = refused(
                response::device_gradient(&base, &reference, &model, &measured, None, false)
                    .err()
                    .expect("the device force is refused"),
            );
            println!("[supercell refusal] device, truncation {truncation} Ha: {message}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The ADAPT state of `model` (the sequence solved on its own problem) as a vector, with the
/// spatial RDMs it carries.
fn adapt_state(
    base: &MolecularIntegrals,
    model: &transform::Model,
) -> (
    mandacaru_core::quantum::QuantumProblem,
    (Vec<usize>, Vec<f64>),
    properties::SpatialRdms,
) {
    let problem = model
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let sequence = sequence(base, model);
    let prepared = problem
        .prepare_state(&sequence.0, &sequence.1, true)
        .unwrap();
    let basis = problem.register("double-factorized replay").unwrap();
    let rdms = properties::spatial_rdms(
        &base.context,
        &problem.encoding,
        basis,
        prepared.complex128().unwrap(),
    )
    .unwrap();
    (problem, sequence, rdms)
}

/// `<rdm, H>` of `model` at the frame of the model it was taken in (identity alignment).
fn energy_of(model: &transform::Model, rdms: &properties::SpatialRdms) -> f64 {
    let identity: Vec<usize> = (0..model.m).collect();
    oracle::contracted(model, rdms, &identity, &vec![C64::new(1., 0.); model.m]).unwrap()
}

/// G-F4b, the seam: a model rebuilt with the fixed Coulomb pivots at the unchanged geometry and
/// replayed with the fixed per-leaf kept counts reproduces the truncated energy. All in Hartree:
/// the replay on the same integrals (the mechanism alone: bitwise), the replay against a fresh
/// truncation of the rebuilt integrals (the same kept set: the replay adds nothing), the replay
/// against the original model on the rebuilt integrals with the same reference orbitals (the
/// rebuild's own roundoff through the leaf decompositions), the same path for the dense model (the
/// control: a miss there is the rebuild, not the seam), and the end-to-end path with the SCF
/// reconverged and the orbitals aligned, as the oracle does.
fn replay_seam(base: &MolecularIntegrals, reference: &MeanField, spec: &str, truncation: f64) {
    let ctx = &base.context;
    let model = reference
        .active_model_with(base, spec, Representation::DoubleFactorized { truncation })
        .unwrap();
    let factorized = model.factorized.as_ref().unwrap();
    let plan = factorized.replay();
    let (_, _, rdms) = adapt_state(base, &model);
    let e0 = energy_of(&model, &rdms);
    // The index convention of the rebuilt tensor, against the dense one, untruncated.
    let dense = reference.active_model(base, spec).unwrap();
    let zero = reference
        .active_model_with(
            base,
            spec,
            Representation::DoubleFactorized { truncation: 0. },
        )
        .unwrap();
    let tensor_gap = oracle::two_body_elements(&zero)
        .iter()
        .zip(dense.two.as_slice())
        .map(|(a, b)| (a - b).norm())
        .fold(0f64, f64::max);
    assert!(tensor_gap < 1e-10, "rebuilt tensor off by {tensor_gap:.2e} Ha");

    let same = reference.active_model_replaying(base, spec, &plan).unwrap();
    let mechanism = (energy_of(&same, &rdms) - e0).abs();
    let identical = same
        .factorized
        .as_ref()
        .unwrap()
        .leaves
        .iter()
        .zip(&factorized.leaves)
        .all(|(a, b)| a.values == b.values && a.vectors == b.vectors);
    let rebuilt = base
        .at_geometry_with_fixed_pivots(base.geometry.clone())
        .unwrap();
    let replayed = reference
        .active_model_replaying(&rebuilt, spec, &plan)
        .unwrap();
    let fresh = reference
        .active_model_with(&rebuilt, spec, Representation::DoubleFactorized { truncation })
        .unwrap();
    let against_fresh = (energy_of(&replayed, &rdms) - energy_of(&fresh, &rdms)).abs();
    let again = replayed.factorized.as_ref().unwrap();
    assert_eq!(again.kept_counts, plan.kept);
    assert_eq!(again.truncation, plan.truncation);
    let eigenvalue_gap = factorized
        .leaves
        .iter()
        .zip(&again.leaves)
        .flat_map(|(a, b)| a.values.iter().zip(&b.values).map(|(x, y)| (x - y).abs()))
        .fold(0f64, f64::max);
    let seam = (energy_of(&replayed, &rdms) - e0).abs();
    let control = (energy_of(&reference.active_model(&rebuilt, spec).unwrap(), &rdms)
        - energy_of(&dense, &rdms))
    .abs();

    let scf = rebuilt
        .continue_mean_field(
            reference,
            &ScfOptions {
                tolerance: 1e-11,
                guesses: 1,
                max_iterations: 500,
                diis: true,
            },
        )
        .unwrap();
    assert!(scf.converged);
    let reduced = scf.active_model_replaying(&rebuilt, spec, &plan).unwrap();
    let alignment = oracle::align_orbitals(
        ctx,
        &response::orbitals(reference, &model).unwrap(),
        &response::orbitals(&scf, &reduced).unwrap(),
        model.particles,
        0.5,
        oracle::degeneracy_labels(reference, &model).as_deref(),
        oracle::degeneracy_labels(&scf, &reduced).as_deref(),
    )
    .unwrap();
    let end_to_end = (oracle::contracted_aligned(&reduced, &rdms, &alignment).unwrap() - e0).abs();
    println!(
        "[G-F4b] {spec} truncation {truncation:.1e} Ha: {} of {} eigenpairs kept in {} leaves; \
         rebuilt tensor vs dense {tensor_gap:.2e} Ha; max leaf eigenvalue gap {eigenvalue_gap:.2e}; \
         |dE|: replay on the same integrals {mechanism:.2e} Ha (leaves bitwise equal: {identical}), \
         replay vs fresh truncation of the rebuilt integrals {against_fresh:.2e} Ha, replay vs \
         original on the rebuilt integrals {seam:.2e} Ha, dense control {control:.2e} Ha, end to \
         end (SCF reconverged) {end_to_end:.2e} Ha",
        factorized.kept,
        factorized.eigenpairs,
        factorized.leaves.len()
    );
    assert!(identical && mechanism == 0., "replay on the same integrals: {mechanism:.2e} Ha");
    assert!(against_fresh < 1e-14, "replay vs fresh {against_fresh:.2e} Ha");
    // The rebuild's roundoff (about 1e-11 in a leaf eigenvalue) through the leaf decompositions:
    // far below what a finite difference of 1e-3 Bohr resolves (1e-9 Ha/Bohr), above 1e-14.
    assert!(seam < 1e-13, "replay vs original {seam:.2e} Ha");

    // A plan that does not match the leaves raises by name.
    for kept in [vec![0; plan.kept.len() + 1], vec![usize::MAX; plan.kept.len()]] {
        let error = reference
            .active_model_replaying(base, spec, &mandacaru_core::molecular::double_factorized::Replay {
                truncation,
                kept,
            })
            .err()
            .expect("a mismatched plan is refused");
        assert!(error.to_string().contains("kept counts"), "{error}");
    }
}

#[test]
fn h4_replay_seam_reproduces_the_energy_of_the_unchanged_geometry() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H4, "lda");
        let reference = solve(&base, Method::Hf("rhf"), [2, 2]);
        for truncation in [0., 1e-4, 1e-2] {
            replay_seam(&base, &reference, r#"{"orbitals": 5, "frozen": [0]}"#, truncation);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: TIMEPENDING s; run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact water_replay_seam_reproduces_the_energy_of_the_unchanged_geometry"]
fn water_replay_seam_reproduces_the_energy_of_the_unchanged_geometry() {
    let ctx = Context::new(Some(3), 1 << 30).unwrap();
    {
        let (base, reference) = water(&ctx);
        for truncation in [0., 1e-3, 1e-2] {
            replay_seam(&base, &reference, WATER_SPEC, truncation);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// FF-4b item 2: what the operator build of a double-factorized model costs, one configuration per
/// process (`/usr/bin/time -l` around the test binary gives the peak resident set; the reservation
/// of the `Context` is not the process). `FF4B_PROBE` is `scf` (the floor: the mean field only),
/// `dense`, or `all:<tau>` / `cholesky:<tau>` (truncation in eV; every leaf, or the Cholesky leaves
/// with every augmentation leaf kept whole); `FF4B_ORBITALS` the active orbitals (20).
#[test]
#[ignore = "probe: one configuration per process, run alone under /usr/bin/time -l; run: FF4B_PROBE=cholesky:0.1 cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact operator_build_probe --nocapture"]
fn operator_build_probe() {
    use mandacaru_core::molecular::double_factorized::CHOLESKY_LEAVES_ONLY;
    use std::sync::atomic::Ordering;
    let config = std::env::var("FF4B_PROBE").expect("FF4B_PROBE names the configuration");
    let n: usize = std::env::var("FF4B_ORBITALS").map_or(20, |v| v.parse().unwrap());
    let ctx = Context::new(Some(3), 2 << 30).unwrap();
    {
        let started = std::time::Instant::now();
        let (base, reference) = water(&ctx);
        let scf_seconds = started.elapsed().as_secs_f64();
        if config != "scf" {
            let (mode, tau_ev) = config.split_once(':').unwrap_or((config.as_str(), "0"));
            CHOLESKY_LEAVES_ONLY.store(mode == "cholesky", Ordering::Relaxed);
            let representation = match mode {
                "dense" => Representation::Dense,
                _ => Representation::DoubleFactorized {
                    truncation: tau_ev.parse::<f64>().unwrap()
                        / mandacaru_core::units::HARTREE_TO_EV,
                },
            };
            let spec = format!(r#"{{"orbitals": {n}}}"#);
            let model = reference
                .active_model_with(&base, &spec, representation)
                .unwrap();
            let built = std::time::Instant::now();
            let operator = model.operator(&ctx, "jordan_wigner").unwrap();
            let seconds = built.elapsed().as_secs_f64();
            let report = model.factorized.as_ref().map_or_else(
                || "dense".to_string(),
                |f| {
                    format!(
                        "kept {} of {} eigenpairs, {} numbers stored, bound {:.3e} Ha, \
                         {} of {} augmentation leaves lose a pair",
                        f.kept,
                        f.eigenpairs,
                        f.stored_numbers(),
                        f.error_bound,
                        f.corrections_truncated,
                        f.corrections
                    )
                },
            );
            println!(
                "[probe] {config} m {} n {n}: {report}; {} Pauli terms; SCF {scf_seconds:.1} s, \
                 operator {seconds:.1} s",
                base.m(),
                operator.terms.len()
            );
        } else {
            println!("[probe] scf m {} n {n}: SCF {scf_seconds:.1} s", base.m());
        }
    }
}

/// Hartree per Bohr to eV per Angstrom.
const HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: f64 = 27.211386245988 / 0.529177210903;

/// FF-4b item 3, option (A) of `FACTORIZED_FORCES_PLAN.md` 3.2: the force of the untruncated
/// model at the RDMs of the truncated state. Defined here as the dense model on its own problem
/// (`response::gradient`, no ansatz: stationarity assumed, rigid internal directions) evaluated at
/// the ADAPT state vector of the truncated problem; the reference is the replay oracle on the same
/// state (no ansatz, the same assumption), a reconverged finite difference of the energy of the
/// truncated operator at its fixed kept set. Both sides therefore differ only in the operator whose
/// derivative is taken. Prints Ha/Bohr and eV/A; the truncation of the row is in eV and Ha.
fn option_a_row(base: &MolecularIntegrals, reference: &MeanField, spec: &str, truncation: f64) {
    let truncation_ev = truncation * mandacaru_core::units::HARTREE_TO_EV;
    let to_ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
    let df = reference
        .active_model_with(base, spec, Representation::DoubleFactorized { truncation })
        .unwrap();
    let dense = reference.active_model(base, spec).unwrap();
    let (problem, sequence, rdms) = adapt_state(base, &df);
    let prepared = problem
        .prepare_state(&sequence.0, &sequence.1, true)
        .unwrap();
    let psi = prepared.complex128().unwrap();
    let stationarity = problem
        .lagrangian(
            &Ansatz {
                indices: &sequence.0,
                parameters: &sequence.1,
                product_form: true,
            },
            psi,
            &Default::default(),
        )
        .unwrap()
        .gradient_norm();
    let dense_problem = dense
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let analytic = response::gradient(
        base,
        reference,
        &dense,
        &dense_problem,
        psi,
        &response::Options {
            internal: true,
            ..Default::default()
        },
    )
    .unwrap();
    let factorized = df.factorized.as_ref().unwrap();
    let replay = factorized.replay();
    let oracle = oracle::gradient(
        base,
        reference,
        &df,
        &problem,
        psi,
        &oracle::Options {
            active_spec: Some(spec),
            internal: true,
            replay: Some(&replay),
            ..Default::default()
        },
    )
    .unwrap();
    let gap = analytic
        .gradient
        .as_slice()
        .iter()
        .zip(oracle.gradient.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max);
    let size = oracle
        .gradient
        .as_slice()
        .iter()
        .fold(0f64, |a, b| a.max(b.abs()));
    let estimate = oracle.estimate.unwrap();
    println!(
        "[A] truncation {truncation_ev:.1e} eV = {truncation:.3e} Ha: kept {} of {} eigenpairs, \
         bound {:.2e} Ha, |E_df - E_dense| {:.2e} Ha at the state, ADAPT gradient norm {stationarity:.1e}, \
         |F_dense - F_replay| max {gap:.3e} Ha/Bohr = {:.3e} eV/A (oracle estimate {:.2e} eV/A; \
         |F_replay| max {size:.3e} Ha/Bohr; truncation per Bohr {truncation:.2e} Ha/Bohr)",
        factorized.kept,
        factorized.eigenpairs,
        factorized.error_bound,
        (energy_of(&df, &rdms) - energy_of(&dense, &rdms)).abs(),
        gap * to_ev,
        estimate * to_ev,
    );
    if truncation == 0. {
        assert!(
            gap * to_ev < (estimate * to_ev).max(1e-6),
            "{:.3e} eV/A",
            gap * to_ev
        );
    }
}

#[test]
#[ignore = "slow: TIMEPENDING s; run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact water_option_a_baseline"]
fn water_option_a_baseline() {
    let ctx = Context::new(Some(3), 1 << 30).unwrap();
    {
        let (base, reference) = water(&ctx);
        // The control at 0, then 1e-4, 1e-3 and 1e-2 Hartree.
        for truncation in [0., 1e-4, 1e-3, 1e-2] {
            option_a_row(&base, &reference, WATER_SPEC, truncation);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The SCF of `base` displaced by `step` Bohr along `direction` (Cartesian, one entry per
/// coordinate), on the fixed Coulomb pivots, continued from `reference`.
fn displaced(
    base: &MolecularIntegrals,
    reference: &MeanField,
    direction: &[f64],
    step: f64,
) -> (MolecularIntegrals, MeanField) {
    let positions = base
        .geometry
        .positions()
        .iter()
        .enumerate()
        .map(|(a, r)| std::array::from_fn(|i| r[i] + step * direction[3 * a + i]))
        .collect();
    let geometry = Geometry::new(
        base.geometry.numbers().to_vec(),
        positions,
        *base.geometry.cell(),
        base.geometry.pbc(),
        LengthUnit::Bohr,
    )
    .unwrap();
    let rebuilt = base.at_geometry_with_fixed_pivots(geometry).unwrap();
    let scf = rebuilt
        .continue_mean_field(
            reference,
            &ScfOptions {
                tolerance: 1e-11,
                guesses: 1,
                max_iterations: 500,
                diis: true,
            },
        )
        .unwrap();
    assert!(scf.converged);
    (rebuilt, scf)
}

/// `|lambda|` of every first-factorization leaf of an untruncated model, descending, by candidate
/// leaf (empty for a leaf that has no eigenpair above the roundoff floor).
fn spectra(model: &transform::Model) -> Vec<Vec<f64>> {
    let factorized = model.factorized.as_ref().unwrap();
    let mut leaves = factorized.leaves.iter();
    factorized
        .kept_counts
        .iter()
        .map(|&kept| {
            if kept == 0 {
                return vec![];
            }
            let mut magnitudes: Vec<f64> = leaves
                .next()
                .unwrap()
                .values
                .iter()
                .map(|v| v.abs())
                .collect();
            magnitudes.sort_by(|a, b| b.total_cmp(a));
            magnitudes
        })
        .collect()
}

/// The relative gap of the cut that keeps the `keep` largest `|lambda|` of a leaf and drops the
/// rest: `(|lambda_keep| - |lambda_keep+1|) / |lambda_keep|`, the inverse of the amplification of
/// the Frechet map of `FACTORIZED_FORCES_PLAN.md` 2.7.
fn relative_gap(spectrum: &[f64], keep: usize) -> f64 {
    (spectrum[keep - 1] - spectrum[keep]) / spectrum[keep - 1]
}

/// FF-4b item 4, `delta_min`: where the finite difference of a truncated energy at a fixed kept set
/// stops being smooth as the gap between the last kept and the first dropped eigenvalue of one leaf
/// closes. The cut is placed by the plan, not by a truncation: starting from the untruncated model,
/// one leaf at a time keeps its `c` largest eigenvalues, `c` chosen so the cut's relative gap is
/// near each of a ladder of targets, among the leaves whose first dropped `|lambda|` is at least
/// `WEIGHT` (a roundoff-weight pair gives no signal). Each row prints the gap and the two
/// eigenvalues at the geometry, the gap at `-h` and `+h` along the direction (so the displacement at
/// which the cut would cross, taken linearly), and the Richardson estimate of the finite difference
/// of the energy at two steps. The estimate is the roughness measure: a smooth energy gives a
/// value of the order of `h^2` times a third derivative, a cut crossing inside the stencil gives
/// the energy jump over `h`.
#[test]
#[ignore = "slow: TIMEPENDING s; run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact water_truncation_gap_scan"]
fn water_truncation_gap_scan() {
    const WEIGHT: f64 = 1e-3;
    let to_ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
    let spec = r#"{"orbitals": 6, "frozen": "auto"}"#;
    let ctx = Context::new(Some(3), 1 << 30).unwrap();
    {
        let (base, reference) = water(&ctx);
        let zero = reference
            .active_model_with(
                &base,
                spec,
                Representation::DoubleFactorized { truncation: 0. },
            )
            .unwrap();
        let (problem, sequence, _) = adapt_state(&base, &zero);
        let prepared = problem
            .prepare_state(&sequence.0, &sequence.1, true)
            .unwrap();
        let psi = prepared.complex128().unwrap();
        let mut direction: Vec<f64> = (0..9).map(|i| ((i + 1) as f64).sin()).collect();
        let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
        direction.iter_mut().for_each(|v| *v /= norm);
        let direction_matrix = nalgebra::DMatrix::from_column_slice(9, 1, &direction);

        let probe = 1e-3;
        let centre = spectra(&zero);
        let [before, after] = [-probe, probe].map(|step| {
            let (rebuilt, scf) = displaced(&base, &reference, &direction, step);
            spectra(&scf.active_model_with(
                &rebuilt,
                spec,
                Representation::DoubleFactorized { truncation: 0. },
            )
            .unwrap())
        });
        // Every cut `(leaf, keep)` with a first dropped eigenvalue that carries weight.
        let mut cuts: Vec<(usize, usize, f64)> = Vec::new();
        for (l, spectrum) in centre.iter().enumerate() {
            for keep in 1..spectrum.len() {
                if spectrum[keep] >= WEIGHT {
                    cuts.push((l, keep, relative_gap(spectrum, keep)));
                }
            }
        }
        println!(
            "[delta] {} leaves, {} cuts with a first dropped |lambda| >= {WEIGHT:.0e} Ha^(1/2); \
             smallest relative gap among them {:.2e}",
            centre.iter().filter(|s| !s.is_empty()).count(),
            cuts.len(),
            cuts.iter().map(|c| c.2).fold(f64::INFINITY, f64::min)
        );
        let mut chosen: Vec<(usize, usize, f64)> = Vec::new();
        for target in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5] {
            if let Some(&cut) = cuts
                .iter()
                .filter(|c| !chosen.contains(c))
                .min_by(|a, b| {
                    (a.2.ln() - f64::ln(target))
                        .abs()
                        .total_cmp(&(b.2.ln() - f64::ln(target)).abs())
                })
            {
                chosen.push(cut);
            }
        }
        let run = |plan: &mandacaru_core::molecular::double_factorized::Replay, step: f64| {
            oracle::gradient(
                &base,
                &reference,
                &zero,
                &problem,
                psi,
                &oracle::Options {
                    active_spec: Some(spec),
                    directions: Some(&direction_matrix),
                    replay: Some(plan),
                    step,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let derivative = |g: &oracle::Gradient| {
            g.gradient
                .as_slice()
                .iter()
                .zip(&direction)
                .map(|(a, b)| a * b)
                .sum::<f64>()
        };
        let control = zero.factorized.as_ref().unwrap().replay();
        for step in [1e-3, 1e-2] {
            let g = run(&control, step);
            println!(
                "[delta] control (no cut) step {step:.0e} Bohr: dE/dx {:.9e} Ha/Bohr, estimate {:.2e} Ha/Bohr = {:.2e} eV/A",
                derivative(&g),
                g.estimate.unwrap(),
                g.estimate.unwrap() * to_ev
            );
        }
        for &(l, keep, delta) in &chosen {
            let (spectrum, low, high) = (&centre[l], &before[l], &after[l]);
            let moving = low.len() == spectrum.len() && high.len() == spectrum.len();
            let rate = if moving {
                (relative_gap(high, keep) - relative_gap(low, keep)) / (2. * probe)
            } else {
                f64::NAN
            };
            let mut plan = control.clone();
            // The candidate leaf's position among the kept counts is its index.
            plan.kept[l] = keep;
            for step in [1e-3, 1e-2] {
                let g = run(&plan, step);
                println!(
                    "[delta] leaf {l} keeps {keep} of {}: |lambda| kept {:.3e} dropped {:.3e} Ha^(1/2), \
                     gap {delta:.2e} (at -h {:.2e}, +h {:.2e}, h {probe:.0e} Bohr; linear crossing at {:.2e} Bohr); \
                     step {step:.0e} Bohr: dE/dx {:.9e} Ha/Bohr, estimate {:.2e} Ha/Bohr = {:.2e} eV/A",
                    spectrum.len(),
                    spectrum[keep - 1],
                    spectrum[keep],
                    if moving { relative_gap(low, keep) } else { f64::NAN },
                    if moving { relative_gap(high, keep) } else { f64::NAN },
                    delta / rate.abs(),
                    derivative(&g),
                    g.estimate.unwrap(),
                    g.estimate.unwrap() * to_ev
                );
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
