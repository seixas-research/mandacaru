//! The analytic variational force of a double-factorized model at a truncation of exactly zero
//! (`dev_plan/FACTORIZED_FORCES_PLAN.md`, FF-4a, gate G-F4a). At `truncation = 0` the
//! representation drops only the round-off pairs and equals the dense model, and the force path
//! reads no two-body element, so the force must equal the dense force. A truncation above zero has
//! the exact derivative of its truncated operator on the state-vector route of a closed-shell
//! molecule (FF-4c, the `*_truncated_force_*` tests below); the device, subspace and unrestricted
//! routes have it too, and the refusals that stay are pinned (FF-5, `double_factorized_routes.rs`).
//!
//! Each case builds the dense and the double-factorized model of one active space on the same
//! reference, takes the ADAPT-VQE sequence of the dense problem, and evaluates both forces at the
//! same state: the Hartree-Fock determinant, the converged ADAPT state, and a fixed ansatz
//! (VQE) at displaced parameters, whose Lagrangian correction enters the force.
//!
//! FF-4b (`FACTORIZED_FORCES_PLAN.md` section 10) adds, in the same file: the refusal of a
//! double-factorized PAW supercell force at truncation 0 (`a_double_factorized_supercell_...`), the
//! replay seam (`*_replay_seam_...`: kept counts replayed at a rebuilt geometry), the operator-build
//! memory probe, the option (A) baseline and the `delta_min` scan of the replay oracle.
//!
//! FF-4c (`FACTORIZED_FORCES_PLAN.md` section 12) adds gate G-F4c: the analytic force of the truncated
//! model against the replay oracle at 1e-4, 1e-3 and 1e-2 Ha (`water_truncated_force_...`,
//! `h4_truncated_force_...`), the refusal of a kept set within a gap tolerance of a crossing, the
//! route of a replayed cut at a truncation of zero, and the axis-aligned water.
//!
//! FF-4d (`FACTORIZED_FORCES_PLAN.md` section 13) replaced the fixed relative gap of that refusal
//! by the crossing distance of the cut leaves; FF-4e (section 15) measures the force error against
//! the relative gap (`water_force_error_against_the_gap`), deletes the distance refusal and keeps
//! the crossing as a reported number: every G-F4c row prints the crossing its force measured and
//! records a refusal instead of stopping (`water_a_cut_near_a_crossing_...`,
//! `water_axis_aligned_truncations_...`).
mod paw_forces_support;
mod paw_molecular_support;
mod paw_supercell_support;
mod setup_shells_support;
mod variational_forces_support;

use mandacaru_core::{
    molecular::{
        cholesky_force::{truncation_response, MIN_TRUNCATION_GAP},
        double_factorized::{straddling_gap, Representation},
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
    water_at(ctx, &WATER)
}

/// [`water`] at `positions` (Bohr, O then the two H).
fn water_at(ctx: &Context, positions: &[[f64; 3]; 3]) -> (MolecularIntegrals, MeanField) {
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
        positions,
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

#[test]
#[ignore = "memory probe: run alone under /usr/bin/time -l; run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact water_truncated_force_probe"]
fn water_truncated_force_probe() {
    water_force_probe(Representation::DoubleFactorized { truncation: 1e-3 });
}

/// A PAW-LCAO supercell model that drops pairs stores its Cholesky factors per translation orbit
/// (`Eri::Translated`), whose derivative is not implemented: both force routes refuse it by name.
/// A truncation of exactly 0 equals the dense model and has the dense force (FF-5, G-F5:
/// `a_supercell_force_at_truncation_zero_equals_the_dense_force` in `double_factorized_routes.rs`).
#[test]
fn a_double_factorized_supercell_force_is_refused_by_name() {
    use mandacaru_core::{molecular::ScfOptions, Error};
    use paw_supercell_support::{cells_of, hydrogen_chain_cell};
    use std::sync::Arc;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
        let base =
            MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), [2, 1, 1], None).unwrap();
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
        for (truncation, wording) in [(1e-3, "Eri::Translated")] {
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
                assert!(
                    message.contains(wording),
                    "truncation {truncation}: {message}"
                );
                assert!(
                    message.contains("double-factorized"),
                    "truncation {truncation}: {message}"
                );
                message
            };
            let message = refused(
                response::gradient(
                    &base,
                    &reference,
                    &model,
                    &problem,
                    psi,
                    &Default::default(),
                )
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
    // The augmentation leaves are never truncated (`double_factorized.rs`, FF-4b item 2): their
    // kept counts at this truncation are those of the untruncated model.
    let whole = factorized.kept_counts.len() - factorized.augmentation;
    assert_eq!(
        factorized.kept_counts[whole..],
        zero.factorized.as_ref().unwrap().kept_counts[whole..]
    );
    let tensor_gap = oracle::two_body_elements(&zero)
        .iter()
        .zip(dense.two.as_slice())
        .map(|(a, b)| (a - b).norm())
        .fold(0f64, f64::max);
    assert!(
        tensor_gap < 1e-10,
        "rebuilt tensor off by {tensor_gap:.2e} Ha"
    );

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
        .active_model_with(
            &rebuilt,
            spec,
            Representation::DoubleFactorized { truncation },
        )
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
    // One unit in the last place of the energy being compared.
    let ulp = f64::from_bits(e0.abs().to_bits() + 1) - e0.abs();
    println!(
        "[G-F4b] {spec} truncation {truncation:.1e} Ha: {} of {} eigenpairs kept in {} leaves; \
         rebuilt tensor vs dense {tensor_gap:.2e} Ha; max leaf eigenvalue gap {eigenvalue_gap:.2e}; \
         |dE|: replay on the same integrals {mechanism:.2e} Ha (leaves bitwise equal: {identical}), \
         replay vs fresh truncation of the rebuilt integrals {against_fresh:.2e} Ha, replay vs \
         original on the rebuilt integrals {seam:.2e} Ha, dense control {control:.2e} Ha, end to \
         end (SCF reconverged) {end_to_end:.2e} Ha; E {e0:.12} Ha, one ulp {ulp:.2e} Ha, so the \
         replay vs original is {:.1} ulp and the dense control {:.1} ulp",
        factorized.kept,
        factorized.eigenpairs,
        factorized.leaves.len(),
        seam / ulp,
        control / ulp
    );
    assert!(
        identical && mechanism == 0.,
        "replay on the same integrals: {mechanism:.2e} Ha"
    );
    assert!(
        against_fresh < 1e-14,
        "replay vs fresh {against_fresh:.2e} Ha"
    );
    // The rebuild's roundoff (about 1e-11 in a leaf eigenvalue) through the leaf decompositions:
    // far below what a finite difference of 1e-3 Bohr resolves (1e-9 Ha/Bohr), above 1e-14.
    assert!(seam < 1e-13, "replay vs original {seam:.2e} Ha");

    // A plan that does not match the leaves raises by name.
    for kept in [
        vec![0; plan.kept.len() + 1],
        vec![usize::MAX; plan.kept.len()],
    ] {
        let error = reference
            .active_model_replaying(
                base,
                spec,
                &mandacaru_core::molecular::double_factorized::Replay { truncation, kept },
            )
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
            replay_seam(
                &base,
                &reference,
                r#"{"orbitals": 5, "frozen": [0]}"#,
                truncation,
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Measured 2026-11-23: 9.2 s (under the 10 s of the slow tier).
#[test]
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
/// of the `Context` is not the process). `OPERATOR_BUILD_CONFIGURATION` is `scf` (the floor: the
/// mean field only), `dense`, or `df:<tau>` (truncation in eV; the recorded runs used `df:0.1` and
/// the truncations 0 to 1 eV); `OPERATOR_BUILD_ORBITALS` the active orbitals (20, the 2026-11-10
/// table's largest). Edit the constants to measure another configuration. Measured 2026-11-23 on this water (27 orbitals, 20 active): scf
/// 33 MB (footprint 25 MB), dense 870 MB (footprint 837 MB), double-factorized 77 to 101 MB for every
/// truncation from 0 to 1 eV, with a peak footprint of 90 to 93 MB in all of them (the RSS noise of
/// the loaded machine is about 12 MB, the footprint's 2 MB), and 233001 Pauli terms in each.
/// The representation `operator_build_probe` builds: `scf`, `dense` or `df:<tau in eV>`.
const OPERATOR_BUILD_CONFIGURATION: &str = "df:0.1";

/// The active orbitals of the water of `operator_build_probe`.
const OPERATOR_BUILD_ORBITALS: usize = 20;

#[test]
#[ignore = "probe: one configuration per process, run alone under /usr/bin/time -l; run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact operator_build_probe --nocapture"]
fn operator_build_probe() {
    let config = OPERATOR_BUILD_CONFIGURATION;
    let n = OPERATOR_BUILD_ORBITALS;
    // The dense operator build reserves about 1.2 GB; the process peak is what `time -l` reports.
    let ctx = Context::new(Some(3), 4 << 30).unwrap();
    {
        let started = std::time::Instant::now();
        let (base, reference) = water(&ctx);
        let scf_seconds = started.elapsed().as_secs_f64();
        if config == "scf" {
            println!("[probe] scf m {} n {n}: SCF {scf_seconds:.1} s", base.m());
        } else {
            let representation = match config.split_once(':') {
                None if config == "dense" => Representation::Dense,
                Some(("df", tau_ev)) => Representation::DoubleFactorized {
                    truncation: tau_ev.parse::<f64>().unwrap()
                        / mandacaru_core::units::HARTREE_TO_EV,
                },
                _ => panic!(
                    "OPERATOR_BUILD_CONFIGURATION is scf, dense or df:<tau in eV>, not {config}"
                ),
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
                        "kept {} of {} eigenpairs, {} numbers stored, bound {:.3e} Ha, {} \
                         augmentation leaves kept whole",
                        f.kept,
                        f.eigenpairs,
                        f.stored_numbers(),
                        f.error_bound,
                        f.augmentation
                    )
                },
            );
            println!(
                "[probe] {config} m {} n {n}: {report}; {} Pauli terms; SCF {scf_seconds:.1} s, \
                 operator {seconds:.1} s",
                base.m(),
                operator.terms.len()
            );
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
        // The control: the same state through the dense and the untruncated route agrees to the
        // gate of the force tests. The oracle's own Richardson estimate is not the bound here: it
        // is 1.6e-4 eV/A for this MP2 active space whatever the truncation.
        assert!(gap * to_ev < 1e-6, "{:.3e} eV/A", gap * to_ev);
    }
}

#[test]
#[ignore = "slow: 75 s (130.6 s on a loaded machine, measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact water_option_a_baseline"]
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

/// The signed eigenvalues of every first-factorization leaf of an untruncated model, by
/// descending `|lambda|`, by candidate leaf (empty for a leaf that has no eigenpair above the
/// roundoff floor).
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
            let mut values = leaves.next().unwrap().values.clone();
            values.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
            values
        })
        .collect()
}

/// The relative gap of the cut that keeps the `keep` largest `|lambda|` of a leaf and drops the
/// rest: `(|lambda_keep| - |lambda_keep+1|) / |lambda_keep|`. The replay switches kept sets when
/// magnitudes cross, a `+` and a `-` eigenvalue included, so the gap is the magnitude one; it is
/// the inverse of the amplification of the Frechet map of `FACTORIZED_FORCES_PLAN.md` 2.7 (which
/// for a `+`/`-` pair of equal magnitude is the larger signed gap, so this is the smaller).
fn relative_gap(spectrum: &[f64], keep: usize) -> f64 {
    (spectrum[keep - 1].abs() - spectrum[keep].abs()) / spectrum[keep - 1].abs()
}

/// FF-4b item 4, `delta_min`: where the finite difference of a truncated energy at a fixed kept set
/// stops being smooth as the gap between the last kept and the first dropped eigenvalue of one
/// Cholesky leaf closes (the augmentation leaves are never cut: their gauge moves with the
/// geometry). The cut is placed by the plan, not by a truncation: starting from the untruncated
/// model, one leaf at a time keeps its `c` largest eigenvalues in magnitude, among the cuts whose
/// first dropped `|lambda|` is at least `WEIGHT` (a roundoff-weight pair gives no signal). The cuts
/// are chosen by the displacement at which the gap would close linearly, `x* = gap / |d gap / dx|`
/// (the gap at `-h` and `+h` of 1e-3 Bohr along the direction), at a ladder of values from 2e-3 to
/// 1e-1 Bohr, and each is differenced at three steps. A row prints the gap, the signed eigenvalues
/// and the Richardson estimate of the finite difference of the energy, flagged rough when it is
/// over ten times the estimate of the uncut model at the same step (the `h^2` scaling of a smooth
/// energy). The estimate is the roughness measure: a cut crossing inside the stencil gives the
/// energy jump over `h`.
#[test]
#[ignore = "slow: 108 s (122 s on a loaded machine, measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact water_truncation_gap_scan"]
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
        let center = spectra(&zero);
        let cholesky_leaves = {
            let f = zero.factorized.as_ref().unwrap();
            f.kept_counts.len() - f.augmentation
        };
        let [before, after] = [-probe, probe].map(|step| {
            let (rebuilt, scf) = displaced(&base, &reference, &direction, step);
            spectra(
                &scf.active_model_with(
                    &rebuilt,
                    spec,
                    Representation::DoubleFactorized { truncation: 0. },
                )
                .unwrap(),
            )
        });
        // Every Cholesky cut `(leaf, keep)` with a first dropped eigenvalue that carries weight:
        // its gap, the rate of the gap along the direction and the linear crossing distance.
        struct Cut {
            leaf: usize,
            keep: usize,
            gap: f64,
            rate: f64,
            crossing: f64,
        }
        let mut cuts: Vec<Cut> = Vec::new();
        for (leaf, spectrum) in center.iter().enumerate().take(cholesky_leaves) {
            for keep in 1..spectrum.len() {
                let moving =
                    before[leaf].len() == spectrum.len() && after[leaf].len() == spectrum.len();
                if spectrum[keep].abs() >= WEIGHT && moving {
                    let gap = relative_gap(spectrum, keep);
                    let rate = (relative_gap(&after[leaf], keep)
                        - relative_gap(&before[leaf], keep))
                        / (2. * probe);
                    cuts.push(Cut {
                        leaf,
                        keep,
                        gap,
                        rate,
                        crossing: gap / rate.abs(),
                    });
                }
            }
        }
        let mut rates: Vec<f64> = cuts.iter().map(|c| c.rate.abs()).collect();
        rates.sort_by(f64::total_cmp);
        println!(
            "[delta] {cholesky_leaves} Cholesky leaves of {}, {} cuts with a first dropped |lambda| >= \
             {WEIGHT:.0e} Ha^(1/2); smallest relative gap {:.2e}; |d gap/dx| per Bohr: median {:.2e}, \
             99th percentile {:.2e}, largest {:.2e}",
            center.iter().filter(|s| !s.is_empty()).count(),
            cuts.len(),
            cuts.iter().map(|c| c.gap).fold(f64::INFINITY, f64::min),
            rates[rates.len() / 2],
            rates[rates.len() * 99 / 100],
            rates[rates.len() - 1]
        );
        let mut chosen: Vec<&Cut> = Vec::new();
        for target in [2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2, 1e-1] {
            if let Some(cut) = cuts
                .iter()
                .filter(|c| {
                    c.rate != 0. && !chosen.iter().any(|d| d.leaf == c.leaf && d.keep == c.keep)
                })
                .min_by(|a, b| {
                    (a.crossing.ln() - f64::ln(target))
                        .abs()
                        .total_cmp(&(b.crossing.ln() - f64::ln(target)).abs())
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
        let steps = [1e-3, 3e-3, 1e-2];
        let floor: Vec<f64> = steps
            .iter()
            .map(|&step| {
                let g = run(&control, step);
                let estimate = g.estimate.unwrap();
                println!(
                    "[delta] uncut model, step {step:.0e} Bohr: dE/dx {:.9e} Ha/Bohr, estimate {estimate:.2e} Ha/Bohr = {:.2e} eV/A",
                    derivative(&g),
                    estimate * to_ev
                );
                estimate
            })
            .collect();
        for cut in &chosen {
            let spectrum = &center[cut.leaf];
            let mut plan = control.clone();
            // The candidate leaf's position among the kept counts is its index.
            plan.kept[cut.leaf] = cut.keep;
            for (&step, &uncut) in steps.iter().zip(&floor) {
                let g = run(&plan, step);
                let estimate = g.estimate.unwrap();
                println!(
                    "[delta] Cholesky leaf {} keeps {} of {}: lambda kept {:+.3e} dropped {:+.3e} Ha^(1/2), gap {:.2e}, \
                     d gap/dx {:+.2e} per Bohr, linear crossing at {:.2e} Bohr; step {step:.0e} Bohr: dE/dx {:.9e} Ha/Bohr, \
                     estimate {estimate:.2e} Ha/Bohr = {:.2e} eV/A, {}",
                    cut.leaf,
                    cut.keep,
                    spectrum.len(),
                    spectrum[cut.keep - 1],
                    spectrum[cut.keep],
                    cut.gap,
                    cut.rate,
                    cut.crossing,
                    derivative(&g),
                    estimate * to_ev,
                    if estimate > 10. * uncut { "ROUGH" } else { "smooth" }
                );
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The linear H4 of `FACTORIZED_FORCES_PLAN.md` FF-0, bent so that no orbital pair is degenerate
/// (the exactly degenerate pi pairs of the linear chain are a different test, FF-4a).
const BENT_H4: [[f64; 3]; 4] = [
    [0., 0., -2.5],
    [0.35, 0.1, -0.8],
    [-0.2, 0.3, 0.9],
    [0.1, -0.15, 2.6],
];

/// The smallest relative magnitude gap `(|lambda_t| - |lambda_s|) / |lambda_t|` between a kept
/// and a dropped eigenvalue over the Cholesky leaves of a truncated model: how close the kept set
/// is to a crossing (`FACTORIZED_FORCES_PLAN.md` 10.5).
fn minimum_gap(base: &MolecularIntegrals, reference: &MeanField, model: &transform::Model) -> f64 {
    let eri = base.eri().unwrap();
    let orbitals = response::orbitals(reference, model).unwrap().map(|v| v.re);
    let splits = model
        .factorized
        .as_ref()
        .unwrap()
        .split_leaves(&eri, &orbitals)
        .unwrap();
    splits
        .iter()
        .filter(|s| !s.augmentation)
        .filter_map(|split| straddling_gap(&split.values, &split.kept))
        .map(|(_, _, gap)| gap)
        .fold(f64::INFINITY, f64::min)
}

/// What one row of G-F4c measured, in eV/A.
struct Truncated {
    /// `max |F_df - F_replay|`: the analytic force of the truncated model against the
    /// reconverged finite difference of its energy at the fixed kept set.
    error: f64,
    /// Option (A), the force of the untruncated model at the same state, against the same
    /// reference.
    option_a: f64,
    /// The Richardson estimate of the reference.
    estimate: f64,
    /// `max |F_df - F_dense|` at the state.
    shift: f64,
    gap: f64,
}

/// FF-4c, G-F4c, one row: the analytic force of the truncated double-factorized model of `spec`
/// at `truncation` Hartree (`internal` directions, the state the determinant or the ADAPT
/// state of the truncated problem) against the replay oracle (fixed pivots and kept counts),
/// with option (A) measured against the same reference.
fn truncated_row(
    base: &MolecularIntegrals,
    reference: &MeanField,
    label: &str,
    spec: &str,
    truncation: f64,
    adapt: bool,
) -> Result<Truncated, String> {
    let to_ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
    let df = reference
        .active_model_with(base, spec, Representation::DoubleFactorized { truncation })
        .unwrap();
    let dense = reference.active_model(base, spec).unwrap();
    let problem = df
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let (indices, parameters) = if adapt {
        sequence(base, &df)
    } else {
        (vec![], vec![])
    };
    let prepared = problem.prepare_state(&indices, &parameters, true).unwrap();
    let psi = prepared.complex128().unwrap();
    let options = response::Options {
        internal: true,
        ..Default::default()
    };
    let analytic = match response::gradient(base, reference, &df, &problem, psi, &options) {
        Ok(analytic) => analytic,
        Err(refusal) => {
            println!(
                "[G-F4e] {label} {} truncation {truncation:.1e} Ha: REFUSED: {refusal}",
                if adapt { "adapt" } else { "determinant" }
            );
            return Err(format!(
                "{label} {spec} {truncation:.1e} Ha refused: {refusal}"
            ));
        }
    };
    let dense_problem = dense
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let untruncated =
        response::gradient(base, reference, &dense, &dense_problem, psi, &options).unwrap();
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
    let worst = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f64, f64::max)
    };
    let row = Truncated {
        error: worst(analytic.gradient.as_slice(), oracle.gradient.as_slice()) * to_ev,
        option_a: worst(untruncated.gradient.as_slice(), oracle.gradient.as_slice()) * to_ev,
        estimate: oracle.estimate.unwrap() * to_ev,
        shift: worst(
            analytic.gradient.as_slice(),
            untruncated.gradient.as_slice(),
        ) * to_ev,
        gap: minimum_gap(base, reference, &df),
    };
    let size = oracle
        .gradient
        .as_slice()
        .iter()
        .fold(0f64, |a, b| a.max(b.abs()));
    println!(
        "[G-F4c] {label} {} truncation {:.1e} Ha ({:.1e} eV): kept {} of {}, |F_replay| max {:.3e} Ha/Bohr, \
         |E_df - E_replay-state| {:.1e}; analytic - replay {:.3e} eV/A (oracle estimate {:.2e}), \
         option A - replay {:.3e} eV/A, analytic - dense {:.3e} eV/A, ratio A/analytic {:.1e}, \
         minimum relative gap {:.2e}",
        if adapt { "adapt" } else { "determinant" },
        truncation,
        truncation * mandacaru_core::units::HARTREE_TO_EV,
        factorized.kept,
        factorized.eigenpairs,
        size,
        (analytic.energy - oracle.energy).abs(),
        row.error,
        row.estimate,
        row.option_a,
        row.shift,
        row.option_a / row.error.max(1e-12),
        row.gap
    );
    let crossing = factorized
        .crossing()
        .expect("the force of a cut model measures the crossing of its smallest gap");
    println!(
        "[G-F4e] {label} {} truncation {truncation:.1e} Ha: crossing of leaf {} gap {:.3e} rate {:.3e} \
         per Bohr distance {:.3e} Bohr",
        if adapt { "adapt" } else { "determinant" },
        crossing.leaf,
        crossing.gap,
        crossing.rate,
        crossing.distance
    );
    Ok(row)
}

/// A fixed ansatz off its optimum: the ADAPT sequence of the truncated problem with every parameter
/// moved by `shift * cos(k + 1)`, whose Lagrangian correction (the transition densities of
/// `E - z . g`) enters the force. The analytic force of the truncated model against the replay
/// oracle with the same ansatz (`oracle::Options::ansatz`), Cartesian directions.
fn shifted_row(
    base: &MolecularIntegrals,
    reference: &MeanField,
    label: &str,
    spec: &str,
    truncation: f64,
    shift: f64,
) -> Result<f64, String> {
    let df = reference
        .active_model_with(base, spec, Representation::DoubleFactorized { truncation })
        .unwrap();
    let problem = df
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let (indices, optimum) = sequence(base, &df);
    let parameters: Vec<f64> = optimum
        .iter()
        .enumerate()
        .map(|(k, t)| t + shift * ((k + 1) as f64).cos())
        .collect();
    let ansatz = Ansatz {
        indices: &indices,
        parameters: &parameters,
        product_form: true,
    };
    let prepared = problem.prepare_state(&indices, &parameters, true).unwrap();
    let psi = prepared.complex128().unwrap();
    let analytic = match response::gradient(
        base,
        reference,
        &df,
        &problem,
        psi,
        &response::Options {
            ansatz: Some(ansatz),
            ..Default::default()
        },
    ) {
        Ok(analytic) => analytic,
        Err(refusal) => {
            println!(
                "[G-F4e] {label} shifted ansatz (shift {shift}) truncation {truncation:.1e} Ha: REFUSED: {refusal}"
            );
            return Err(format!(
                "{label} shifted {truncation:.1e} Ha refused: {refusal}"
            ));
        }
    };
    let replay = df.factorized.as_ref().unwrap().replay();
    let oracle = oracle::gradient(
        base,
        reference,
        &df,
        &problem,
        psi,
        &oracle::Options {
            active_spec: Some(spec),
            ansatz: Some(ansatz),
            replay: Some(&replay),
            ..Default::default()
        },
    )
    .unwrap();
    let error = analytic
        .gradient
        .as_slice()
        .iter()
        .zip(oracle.gradient.as_slice())
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max)
        * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
    println!(
        "[G-F4c] {label} shifted ansatz (shift {shift}) truncation {truncation:.1e} Ha: analytic - replay \
         {error:.3e} eV/A (oracle estimate {:.2e} eV/A)",
        oracle.estimate.unwrap() * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
    );
    if let Some(crossing) = df.factorized.as_ref().unwrap().crossing() {
        println!(
            "[G-F4e] {label} shifted ansatz truncation {truncation:.1e} Ha: crossing of leaf {} gap {:.3e} rate {:.3e} \
             per Bohr distance {:.3e} Bohr",
            crossing.leaf, crossing.gap, crossing.rate, crossing.distance
        );
    }
    Ok(error)
}

/// The three truncations of the gate, Hartree.
const TRUNCATIONS: [f64; 3] = [1e-4, 1e-3, 1e-2];

/// G-F4c: the analytic force of the truncated model against the replay oracle to `GATE_F4C` eV/A
/// (the plan's `estimate.max(1e-6)` with the estimate dropped: the oracle's Richardson estimate of
/// these active spaces is 1e-5 to 1.6e-4 eV/A, a bound that would pass a force wrong by it), and
/// (where option A is large enough to resolve it) at least a thousand times closer to the
/// reference than option (A).
const GATE_F4C: f64 = 1e-6;

/// A row's outcome against the gate: a refusal or an error above `GATE_F4C` is a failure, recorded
/// so that the rows after it still run.
fn gate(failures: &mut Vec<String>, label: &str, outcome: Result<f64, String>) {
    match outcome {
        Ok(error) if error < GATE_F4C => {}
        Ok(error) => failures.push(format!("{label}: analytic - replay {error:.3e} eV/A")),
        Err(refusal) => failures.push(refusal),
    }
}

fn check_truncated_rows(
    base: &MolecularIntegrals,
    reference: &MeanField,
    label: &str,
    spec: &str,
    states: &[bool],
    failures: &mut Vec<String>,
) {
    for &truncation in &TRUNCATIONS {
        for &adapt in states {
            let row = truncated_row(base, reference, label, spec, truncation, adapt);
            let what = format!("{label} {spec} {truncation:.1e} Ha");
            if let Ok(row) = &row {
                if row.error * 1e3 >= row.option_a && row.option_a >= 1e3 * GATE_F4C {
                    failures.push(format!(
                        "{what}: {:.3e} eV/A is not 1e3 below option A ({:.3e})",
                        row.error, row.option_a
                    ));
                }
            }
            gate(failures, &what, row.map(|row| row.error));
        }
    }
}

#[test]
#[ignore = "slow: 448 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact --nocapture water_truncated_force_equals_the_replay_oracle"]
fn water_truncated_force_equals_the_replay_oracle() {
    let ctx = Context::new(Some(3), 1 << 30).unwrap();
    {
        let (base, reference) = water(&ctx);
        let mut failures = Vec::new();
        for spec in [
            WATER_SPEC,
            r#"{"orbitals": 8, "method": "mp2", "frozen": "auto"}"#,
        ] {
            check_truncated_rows(&base, &reference, "water", spec, &[true], &mut failures);
        }
        // A fixed ansatz off its optimum: the Lagrangian correction of a nonstationary state.
        for truncation in [1e-3, 1e-2] {
            let outcome = shifted_row(&base, &reference, "water", WATER_SPEC, truncation, 0.01);
            gate(&mut failures, "water shifted ansatz", outcome);
        }
        // The Hartree-Fock determinant, no active-space selection.
        check_truncated_rows(
            &base,
            &reference,
            "water",
            r#"{"orbitals": 6, "frozen": "auto"}"#,
            &[false],
            &mut failures,
        );
        assert!(failures.is_empty(), "{failures:#?}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 431 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact --nocapture h4_truncated_force_equals_the_replay_oracle"]
fn h4_truncated_force_equals_the_replay_oracle() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &BENT_H4, "lda");
        let reference = solve(&base, Method::Hf("rhf"), [2, 2]);
        let mut failures = Vec::new();
        for (spec, states) in [
            (r#"{"orbitals": 6, "method": "mp2"}"#, &[false, true][..]),
            (r#"{"orbitals": 8, "method": "mp2"}"#, &[true][..]),
            (r#"{"orbitals": 6}"#, &[false][..]),
        ] {
            check_truncated_rows(&base, &reference, "H4", spec, states, &mut failures);
        }
        let outcome = shifted_row(
            &base,
            &reference,
            "H4",
            r#"{"orbitals": 6, "method": "mp2"}"#,
            1e-3,
            0.02,
        );
        gate(&mut failures, "H4 shifted ansatz", outcome);
        assert!(failures.is_empty(), "{failures:#?}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The Cholesky vectors of an untruncated water model whose spectra carry a cut `(leaf, keep)`:
/// `keep` of the leaf's eigenvalues, by magnitude, are kept, the first dropped one has `|lambda|` of
/// at least `weight`, and the relative magnitude gap satisfies `wanted`.
fn find_cut(
    spectra: &[Vec<f64>],
    cholesky_leaves: usize,
    weight: f64,
    wanted: impl Fn(f64) -> bool,
) -> Option<(usize, usize, f64)> {
    for (leaf, spectrum) in spectra.iter().enumerate().take(cholesky_leaves) {
        for keep in 1..spectrum.len() {
            let gap = relative_gap(spectrum, keep);
            if spectrum[keep].abs() >= weight && wanted(gap) {
                return Some((leaf, keep, gap));
            }
        }
    }
    None
}

/// The route follows what the model dropped, not the truncation that was requested: a replayed
/// kept set cut at a truncation of zero (as the gap scan of FF-4b builds) is a truncated model, and
/// gets the derivative of its truncated leaves (the oracle's replay is the reference), not the
/// dense force (option A). A cut of one leaf of the untruncated water model.
#[test]
#[ignore = "slow: 21 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact --nocapture water_a_replayed_cut_takes_the_truncated_derivative"]
fn water_a_replayed_cut_takes_the_truncated_derivative() {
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
        assert!(!zero.factorized.as_ref().unwrap().cut);
        let control = zero.factorized.as_ref().unwrap().replay();
        let center = spectra(&zero);
        let cholesky_leaves = {
            let f = zero.factorized.as_ref().unwrap();
            f.kept_counts.len() - f.augmentation
        };
        let (leaf, keep, gap) = find_cut(&center, cholesky_leaves, 1e-2, |g| g > 0.2)
            .expect("a wide cut of a leaf with weight");
        println!(
            "[G-F4c] cut of the untruncated water model: leaf {leaf} keeps {keep} of {} (gap {gap:.2e})",
            center[leaf].len(),
        );
        let dense = reference.active_model(&base, spec).unwrap();
        let dense_problem = dense
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        let options = response::Options {
            internal: true,
            ..Default::default()
        };
        let mut plan = control.clone();
        plan.kept[leaf] = keep;
        let cut = reference
            .active_model_replaying(&base, spec, &plan)
            .unwrap();
        let factorized = cut.factorized.as_ref().unwrap();
        assert_eq!(factorized.truncation, 0.);
        assert!(factorized.cut, "the replayed cut drops a pair with weight");
        let problem = cut
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        let prepared = problem.prepare_state(&[], &[], true).unwrap();
        let psi = prepared.complex128().unwrap();
        let analytic =
            response::gradient(&base, &reference, &cut, &problem, psi, &options).unwrap();
        let untruncated =
            response::gradient(&base, &reference, &dense, &dense_problem, psi, &options).unwrap();
        let oracle = oracle::gradient(
            &base,
            &reference,
            &cut,
            &problem,
            psi,
            &oracle::Options {
                active_spec: Some(spec),
                internal: true,
                replay: Some(&plan),
                ..Default::default()
            },
        )
        .unwrap();
        let worst = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f64, f64::max)
                * to_ev
        };
        let error = worst(analytic.gradient.as_slice(), oracle.gradient.as_slice());
        let option_a = worst(untruncated.gradient.as_slice(), oracle.gradient.as_slice());
        println!(
            "[G-F4c] replayed cut at truncation 0: analytic - replay {error:.3e} eV/A, option A - replay \
             {option_a:.3e} eV/A (oracle estimate {:.2e})",
            oracle.estimate.unwrap() * to_ev
        );
        assert!(error < GATE_F4C, "{error:.3e} eV/A");
        assert!(
            option_a > 10. * error.max(1e-7),
            "the cut must move the force"
        );
        // The same cut on a route without the derivative stays refused by name.
        assert!(response::subspace_gradient(
            &base,
            &reference,
            &cut,
            &problem,
            psi,
            &response::SubspaceOptions {
                weights: &[1.],
                ansatz: None,
                lagrangian: Default::default(),
                internal: false,
            },
        )
        .is_err());
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// G-F4e: a cut within a relative gap of `NEAR` of a crossing (FF-4b's leaf 12) gives its force
/// (FF-4d refused it by crossing distance), and the model reports the crossing of its smallest-gap
/// leaf: the leaf, the gap the model recorded, the rate, the distance `gap / rate`.
#[test]
fn water_a_cut_near_a_crossing_gives_its_force_and_reports_the_crossing() {
    const NEAR: f64 = 8.8e-3;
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
        let control = zero.factorized.as_ref().unwrap().replay();
        let center = spectra(&zero);
        let cholesky_leaves = {
            let f = zero.factorized.as_ref().unwrap();
            f.kept_counts.len() - f.augmentation
        };
        let (leaf, keep, gap) = find_cut(&center, cholesky_leaves, 1e-3, |g| g < NEAR)
            .expect("a cut within a relative gap of NEAR of a crossing");
        let mut plan = control.clone();
        plan.kept[leaf] = keep;
        let near = reference
            .active_model_replaying(&base, spec, &plan)
            .unwrap();
        let factorized = near.factorized.as_ref().unwrap();
        let recorded = factorized
            .truncation_gap
            .expect("a cut model records its gap");
        assert_eq!(recorded.leaf, leaf);
        assert!((recorded.relative - gap).abs() < 1e-12 * gap.max(1.));
        assert!(factorized.crossing().is_none(), "no force has run yet");
        let problem = near
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        let prepared = problem.prepare_state(&[], &[], true).unwrap();
        let force = response::gradient(
            &base,
            &reference,
            &near,
            &problem,
            prepared.complex128().unwrap(),
            &response::Options {
                internal: true,
                ..Default::default()
            },
        )
        .expect("a cut far above the degeneracy tolerance gives its force");
        let crossing = factorized
            .crossing()
            .expect("the force records the crossing it measured");
        println!(
            "[G-F4e] hand-built cut: leaf {leaf} keeps {keep} of {}, gap {gap:.3e}; crossing {crossing:?}; largest force \
             component {:.3e} Ha/Bohr",
            center[leaf].len(),
            force.gradient.as_slice().iter().fold(0f64, |a, b| a.max(b.abs()))
        );
        assert_eq!(crossing.leaf, leaf);
        assert!((crossing.gap - recorded.relative).abs() < 1e-12 * gap.max(1.));
        assert!(crossing.rate > 0.);
        assert!((crossing.distance - crossing.gap / crossing.rate).abs() < 1e-12);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// G-F4d, the rates: the Hellmann-Feynman rate of the gap of each cut of the FF-4b scan (leaves
/// 43, 64, 12, 120 keep 1 of 6) along the scan's direction against the finite-difference rate of
/// its log (`delta` lines of `water_truncation_gap_scan`: +1.04, -0.360, -0.657, -1.18 per Bohr,
/// with the orbitals of the displaced reference). The analytic rate is at fixed orbital
/// coefficients. Measurement: prints both.
#[test]
#[ignore = "measurement: 8 s (2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact --nocapture water_gap_rates_against_the_gap_scan"]
fn water_gap_rates_against_the_gap_scan() {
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
        let control = zero.factorized.as_ref().unwrap().replay();
        let mut direction: Vec<f64> = (0..9).map(|i| ((i + 1) as f64).sin()).collect();
        let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
        direction.iter_mut().for_each(|v| *v /= norm);
        let eri = base.eri().unwrap();
        for (leaf, scan) in [(43, 1.04), (64, -0.360), (12, -0.657), (120, -1.18)] {
            let mut plan = control.clone();
            plan.kept[leaf] = 1;
            let model = reference
                .active_model_replaying(&base, spec, &plan)
                .unwrap();
            let orbitals = response::orbitals(&reference, &model)
                .unwrap()
                .map(|v| v.re);
            let n = orbitals.ncols();
            let truncation = truncation_response(
                &ctx,
                &eri,
                model.factorized.as_ref().unwrap(),
                &orbitals,
                &vec![0.; n.pow(4)],
            )
            .unwrap();
            let frame = &base.lowdin * &truncation.orbitals;
            assert_eq!(truncation.probes.len(), 1);
            let (cut_leaf, gap) = truncation.probes.cut(0);
            assert_eq!(cut_leaf, leaf);
            let gradient = base
                .gap_gradient(&truncation.plan, &frame, &truncation.probes, 0)
                .unwrap();
            let along: f64 = gradient.iter().zip(&direction).map(|(g, d)| g * d).sum();
            let largest = gradient.iter().fold(0f64, |a, b| a.max(b.abs()));
            println!(
                "[G-F4d] leaf {leaf} gap {gap:.3e}: analytic d gap/dx along the scan direction {along:+.3e} per \
                 Bohr (scan {scan:+.3e}), largest component {largest:.3e}"
            );
            assert!(
                along * scan > 0.,
                "leaf {leaf}: the rate has the scan's sign"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// G-F4e, the planar water on the axes (C2v, every orbital of the 6-orbital space even or odd under
/// the mirror planes) at the three truncations: FF-4d's refusal let all three through at a crossing
/// distance of 2.5e-2 Bohr or more; each gives its force, and the crossing it measured is printed.
#[test]
#[ignore = "slow: 14.3 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact --nocapture water_axis_aligned_truncations_give_their_force"]
fn water_axis_aligned_truncations_give_their_force() {
    let spec = r#"{"orbitals": 6, "frozen": "auto"}"#;
    let ctx = Context::new(Some(3), 1 << 30).unwrap();
    {
        let (base, reference) = water_at(
            &ctx,
            &[[0., 0., 0.12], [1.43, 0., -0.97], [-1.43, 0., -0.97]],
        );
        let mut refused = Vec::new();
        for truncation in TRUNCATIONS {
            let df = reference
                .active_model_with(&base, spec, Representation::DoubleFactorized { truncation })
                .unwrap();
            let problem = df
                .problem(&ctx, "jordan_wigner", true, false, true)
                .unwrap();
            let prepared = problem.prepare_state(&[], &[], true).unwrap();
            let outcome = response::gradient(
                &base,
                &reference,
                &df,
                &problem,
                prepared.complex128().unwrap(),
                &response::Options {
                    internal: true,
                    ..Default::default()
                },
            );
            let measured = df.factorized.as_ref().unwrap().crossing();
            match outcome {
                Ok(force) => println!(
                    "[G-F4e] axis-aligned water {truncation:.0e} Ha: force computed (largest component {:.3e} Ha/Bohr), \
                     minimum relative gap {:.2e}, crossing {measured:?}",
                    force.gradient.as_slice().iter().fold(0f64, |a, b| a.max(b.abs())),
                    minimum_gap(&base, &reference, &df)
                ),
                Err(error) => {
                    println!("[G-F4e] axis-aligned water {truncation:.0e} Ha: refused: {error}");
                    refused.push(format!("{truncation:.0e} Ha: {error}"));
                }
            }
        }
        assert!(refused.is_empty(), "{refused:#?}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Numbers for a log line.
fn list(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{v:.3e}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The signed gap measurement of a cut `(leaf, keep)` of the untruncated 6-orbital water model of
/// `reference` on `base`: the relative magnitude gap of the leaf's `keep`-th eigenvalue and the first dropped.
fn cut_gap(base: &MolecularIntegrals, reference: &MeanField, leaf: usize, keep: usize) -> f64 {
    let zero = reference
        .active_model_with(
            base,
            r#"{"orbitals": 6, "frozen": "auto"}"#,
            Representation::DoubleFactorized { truncation: 0. },
        )
        .unwrap();
    relative_gap(&spectra(&zero)[leaf], keep)
}

/// Water displaced by `x` Bohr along `direction` (the Cartesian 9-vector of the FF-4b scan, from
/// `base`) and the relative gap that the cut (leaf 64, keep 1) has there. Along this direction the
/// gap of that cut closes at 0.34 to 0.36 per Bohr from 1.5e-3 at the base geometry and crosses
/// zero at 4.2208e-3 Bohr (the gap is V-shaped through the crossing, so the displacements stay
/// below it).
fn moved_cut(
    base: &MolecularIntegrals,
    reference: &MeanField,
    direction: &[f64],
    x: f64,
) -> (MolecularIntegrals, MeanField, f64) {
    let (rebuilt, scf) = displaced(base, reference, direction, x);
    let gap = cut_gap(&rebuilt, &scf, 64, 1);
    (rebuilt, scf, gap)
}

/// FF-4e, one cut of one Cholesky leaf of water (the Hartree-Fock determinant, internal
/// directions) at the oracle steps `steps`: the analytic force against the replay oracle, the
/// untruncated model's force against the same oracle (option A: the cut must move the force), and
/// the uncut model against its own oracle (`control`). Two errors per step, in eV/A: the raw
/// analytic-minus-replay one, which carries the oracle's own noise (the uncut model's is printed),
/// and the shift error, `(F_cut - F_uncut)` analytic against replay, in which the noise the two
/// share through the displaced SCFs cancels. Returns both per step, or the refusal.
fn cut_row(
    label: &str,
    base: &MolecularIntegrals,
    reference: &MeanField,
    (leaf, keep): (usize, usize),
    steps: &[f64],
    control: &Control,
) -> Result<Vec<(f64, f64)>, String> {
    let to_ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
    let spec = r#"{"orbitals": 6, "frozen": "auto"}"#;
    let ctx = &base.context;
    let zero = reference
        .active_model_with(
            base,
            spec,
            Representation::DoubleFactorized { truncation: 0. },
        )
        .unwrap();
    let spectrum = spectra(&zero)[leaf].clone();
    let gap = relative_gap(&spectrum, keep);
    let mut plan = zero.factorized.as_ref().unwrap().replay();
    plan.kept[leaf] = keep;
    let cut = reference.active_model_replaying(base, spec, &plan).unwrap();
    let problem = cut
        .problem(ctx, "jordan_wigner", true, false, true)
        .unwrap();
    let prepared = problem.prepare_state(&[], &[], true).unwrap();
    let psi = prepared.complex128().unwrap();
    let options = response::Options {
        internal: true,
        ..Default::default()
    };
    let header = format!(
        "[G-F4e] {label}: leaf {leaf} keeps {keep} of {}, kept {:+.3e} dropped {:+.3e} Ha^(1/2), gap {gap:.3e}",
        spectrum.len(),
        spectrum[keep - 1],
        spectrum[keep]
    );
    let analytic = match response::gradient(base, reference, &cut, &problem, psi, &options) {
        Ok(analytic) => analytic,
        Err(refusal) => {
            println!("{header}: REFUSED: {refusal}");
            return Err(refusal.to_string());
        }
    };
    let crossing = cut.factorized.as_ref().unwrap().crossing().unwrap();
    println!(
        "{header}; crossing of leaf {} gap {:.3e} rate {:.3e} per Bohr distance {:.3e} Bohr",
        crossing.leaf, crossing.gap, crossing.rate, crossing.distance
    );
    let dense = reference.active_model(base, spec).unwrap();
    let dense_problem = dense
        .problem(ctx, "jordan_wigner", true, false, true)
        .unwrap();
    let untruncated =
        response::gradient(base, reference, &dense, &dense_problem, psi, &options).unwrap();
    let worst = worst_ev;
    let mut errors = Vec::new();
    for (k, &step) in steps.iter().enumerate() {
        let oracle = oracle::gradient(
            base,
            reference,
            &cut,
            &problem,
            psi,
            &oracle::Options {
                active_spec: Some(spec),
                internal: true,
                replay: Some(&plan),
                step,
                ..Default::default()
            },
        )
        .unwrap();
        let error = worst(analytic.gradient.as_slice(), oracle.gradient.as_slice());
        let floor = worst(&control.analytic, &control.oracle[k]);
        let shift_analytic: Vec<f64> = analytic
            .gradient
            .as_slice()
            .iter()
            .zip(&control.analytic)
            .map(|(c, u)| c - u)
            .collect();
        let shift_oracle: Vec<f64> = oracle
            .gradient
            .as_slice()
            .iter()
            .zip(&control.oracle[k])
            .map(|(c, u)| c - u)
            .collect();
        let shift = worst(&shift_analytic, &shift_oracle);
        println!(
            "[G-F4e] {label}: oracle step {step:.1e} Bohr ({:.2} of the crossing distance): analytic - replay {error:.3e} \
             eV/A (oracle estimate {:.2e}), uncut control {floor:.3e} eV/A, shift error {shift:.3e} eV/A, \
             shift of the force {:.3e} eV/A (option A - replay {:.3e})",
            step / crossing.distance,
            oracle.estimate.unwrap() * to_ev,
            worst(&shift_analytic, &vec![0.; shift_analytic.len()]),
            worst(untruncated.gradient.as_slice(), oracle.gradient.as_slice())
        );
        errors.push((error, shift));
    }
    Ok(errors)
}

/// The uncut model at one geometry: its analytic force and its replay oracle's at each step
/// (Ha/Bohr). The same displaced SCFs serve the cut's oracle, so what the oracle's noise adds to
/// the two models is common, and the difference of the two forces is resolved far below it.
struct Control {
    analytic: Vec<f64>,
    oracle: Vec<Vec<f64>>,
}

fn control_row(base: &MolecularIntegrals, reference: &MeanField, steps: &[f64]) -> Control {
    let spec = r#"{"orbitals": 6, "frozen": "auto"}"#;
    let zero = reference
        .active_model_with(
            base,
            spec,
            Representation::DoubleFactorized { truncation: 0. },
        )
        .unwrap();
    let plan = zero.factorized.as_ref().unwrap().replay();
    let problem = zero
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let prepared = problem.prepare_state(&[], &[], true).unwrap();
    let psi = prepared.complex128().unwrap();
    let analytic = response::gradient(
        base,
        reference,
        &zero,
        &problem,
        psi,
        &response::Options {
            internal: true,
            ..Default::default()
        },
    )
    .unwrap();
    let oracle = steps
        .iter()
        .map(|&step| {
            oracle::gradient(
                base,
                reference,
                &zero,
                &problem,
                psi,
                &oracle::Options {
                    active_spec: Some(spec),
                    internal: true,
                    replay: Some(&plan),
                    step,
                    ..Default::default()
                },
            )
            .unwrap()
            .gradient
            .as_slice()
            .to_vec()
        })
        .collect();
    Control {
        analytic: analytic.gradient.as_slice().to_vec(),
        oracle,
    }
}

/// `max |a - b|` in eV/A of two forces in Ha/Bohr.
fn worst_ev(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f64, f64::max)
        * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM
}

/// FF-4e: the error of the analytic force of a cut against its replay oracle as the relative gap
/// closes (`FACTORIZED_FORCES_PLAN.md` 15). The four cuts of FF-4b (leaves 43, 64, 12, 120 keep 1
/// of 6, gaps 1.5e-3 to 1.9e-2) at oracle steps of 3e-4 and 1e-4 Bohr, then cuts of leaf 64 moved
/// by a displacement along the scan's direction to smaller gaps, at oracle steps inside their
/// crossing distance. A cut within `MIN_TRUNCATION_GAP` is refused by name. The raw error of a
/// tiny-gap row is the oracle's own noise (the uncut row at the same steps); the shift error
/// subtracts what the two models share.
#[test]
#[ignore = "measurement: 368 s (2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact --nocapture water_force_error_against_the_gap"]
fn water_force_error_against_the_gap() {
    let ctx = Context::new(Some(3), 1 << 30).unwrap();
    {
        let (base, reference) = water(&ctx);
        let mut direction: Vec<f64> = (0..9).map(|i| ((i + 1) as f64).sin()).collect();
        let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
        direction.iter_mut().for_each(|v| *v /= norm);
        let mut failures = Vec::new();
        let steps = [3e-4, 1e-4];
        let control = control_row(&base, &reference, &steps);
        println!(
            "[G-F4e] uncut water, oracle steps {} Bohr: analytic - replay {} eV/A",
            list(&steps),
            list(
                &(0..steps.len())
                    .map(|k| worst_ev(&control.analytic, &control.oracle[k]))
                    .collect::<Vec<_>>()
            )
        );
        for (leaf, keep) in [(43, 1), (64, 1), (12, 1), (120, 1)] {
            let label = format!("water leaf {leaf}");
            match cut_row(&label, &base, &reference, (leaf, keep), &steps, &control) {
                Ok(errors) => {
                    // The raw error of the larger step, and the shift error of both.
                    if errors[0].0 >= GATE_F4C || errors.iter().any(|&(_, shift)| shift >= GATE_F4C)
                    {
                        failures.push(format!("{label}: (raw, shift) {errors:?} eV/A"));
                    }
                }
                Err(refusal) => failures.push(format!("{label}: {refusal}")),
            }
        }
        for x in MOVES {
            let (rebuilt, scf, gap) = moved_cut(&base, &reference, &direction, x);
            println!(
                "[G-F4e] leaf 64 keep 1 moved {x:+.5e} Bohr along the scan direction: gap {gap:.3e}"
            );
            let steps = [gap / 5., gap / 15.];
            let control = control_row(&rebuilt, &scf, &steps);
            println!(
                "[G-F4e] uncut water at that geometry, oracle steps {} Bohr: {} eV/A",
                list(&steps),
                list(
                    &(0..steps.len())
                        .map(|k| worst_ev(&control.analytic, &control.oracle[k]))
                        .collect::<Vec<_>>()
                )
            );
            let label = format!("water leaf 64 at gap {gap:.1e}");
            match cut_row(&label, &rebuilt, &scf, (64, 1), &steps, &control) {
                // The oracle's own noise at these steps is above the gate (the control row):
                // what resolves the force is the shift error.
                Ok(errors) if gap >= MIN_TRUNCATION_GAP => {
                    if errors.iter().any(|&(_, shift)| shift >= GATE_F4C) {
                        failures.push(format!("{label}: (raw, shift) {errors:?} eV/A"));
                    }
                }
                Ok(_) => failures.push(format!(
                    "{label} is below {MIN_TRUNCATION_GAP:.0e} and was not refused"
                )),
                Err(refusal) if gap < MIN_TRUNCATION_GAP => {
                    if !(refusal.contains("crossing") && refusal.contains("Cholesky leaf 64 ")) {
                        failures.push(format!("{label}: the refusal does not name the leaf and the crossing: {refusal}"));
                    }
                }
                Err(refusal) => {
                    failures.push(format!("{label}: refused above the tolerance: {refusal}"))
                }
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The displacements (Bohr) along the scan direction at which the cut of leaf 64 has a relative gap
/// of 9.6e-5 (a row that must pass) and 5.4e-6 (below `MIN_TRUNCATION_GAP`, a row that must be
/// refused). The measurement with the tolerance lowered to 1e-12 went on to 1.7e-6, 6.7e-7, 2.0e-7
/// and 1.4e-7 (`FACTORIZED_FORCES_PLAN.md` 15.2).
const MOVES: [f64; 2] = [3.9549e-3, 4.2047e-3];

/// At a Cholesky tolerance of 1e-4 Ha the factors are far from complete and the force of the
/// non-factorized pieces keeps the exact-Coulomb derivative of the dense route (FF-3b is not
/// triggered): the truncated model's force then misses the replay oracle by the dense route's
/// own residual (G-F3a: 3.5e-3 eV/A on this H4). Measurement: prints the rows.
#[test]
#[ignore = "measurement: 42 s (2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_force -- --ignored --exact --nocapture h4_truncated_force_at_a_loose_cholesky_tolerance"]
fn h4_truncated_force_at_a_loose_cholesky_tolerance() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let template = integrals(&ctx, &BENT_H4, "lda");
        let setup = template.paw_setup.as_ref().unwrap();
        let base = setup
            .at_geometry(
                &ctx,
                template.geometry.clone(),
                template.grid.clone(),
                &template.kinetic_method,
                1e-4,
                template.precision(),
            )
            .unwrap();
        let reference = solve(&base, Method::Hf("rhf"), [2, 2]);
        println!(
            "[G-F4c] H4 at a Cholesky tolerance of 1e-4 Ha: {:?}",
            base.eri().unwrap().report().cholesky
        );
        for truncation in [1e-3, 1e-2] {
            truncated_row(
                &base,
                &reference,
                "H4 (Cholesky 1e-4 Ha)",
                r#"{"orbitals": 6, "method": "mp2"}"#,
                truncation,
                true,
            )
            .unwrap();
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
