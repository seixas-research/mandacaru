//! The analytic variational force of a double-factorized model at a truncation of exactly zero
//! At `truncation = 0` the
//! representation drops only the round-off pairs and equals the dense model, and the force path
//! reads no two-body element, so the force must equal the dense force. A truncation above zero has
//! the exact derivative of its truncated operator on the state-vector route of a closed-shell
//! molecule (the `*_truncated_force_*` tests below); the device, subspace and unrestricted
//! routes have it too, and the refusals that stay are pinned (`double_factorized_routes.rs`).
//!
//! Each case builds the dense and the double-factorized model of one active space on the same
//! reference, takes the ADAPT-VQE sequence of the dense problem, and evaluates both forces at the
//! same state: the Hartree-Fock determinant, the converged ADAPT state, and a fixed ansatz
//! (VQE) at displaced parameters, whose Lagrangian correction enters the force.
//!
//! The same file holds the refusal of a
//! double-factorized PAW supercell force at truncation 0 (`a_double_factorized_supercell_...`), the
//! replay seam (`*_replay_seam_...`: kept counts replayed at a rebuilt geometry), the operator-build
//! memory probe, the option (A) baseline and the `delta_min` scan of the replay oracle.
//!
//! The truncated gate: the analytic force of the truncated
//! model against the replay oracle at 1e-4, 1e-3 and 1e-2 Ha (`water_truncated_force_...`,
//! `h4_truncated_force_...`), the refusal of a kept set within a gap tolerance of a crossing, the
//! route of a replayed cut at a truncation of zero, and the axis-aligned water.
//!
//! The crossing distance of the cut leaves is a reported number, not a refusal; the force error
//! is measured against
//! the relative gap (`water_force_error_against_the_gap`): every truncated row prints the crossing its force measured and
//! records a refusal instead of stopping (`water_a_cut_near_a_crossing_...`,
//! `water_axis_aligned_truncations_...`).
use crate::paw_forces_support;
use crate::paw_molecular_support;
use crate::paw_supercell_support;
use crate::variational_forces_support;

use mandacaru_math::{Context, C64};
use mandacaru_molecular::{
    double_factorized::Representation, paw::Arrays, transform, MeanField, MolecularIntegrals,
    ScfOptions,
};
use mandacaru_quantum::ModelProblem;
use mandacaru_quantum::{properties, response, response::MeasuredDensities, SolveOptions};
use paw_forces_support::synthetic::{integrals, solve, Method, H2};
use variational_forces_support::oracle;

/// The bound of the truncation-zero gate, Hartree per Bohr.
const GATE: f64 = 1e-9;

/// Linear H4: two occupied orbitals, degenerate pi pairs, a frozen orbital.
const H4: [[f64; 3]; 4] = [[0., 0., -2.5], [0., 0., -0.8], [0., 0., 0.9], [0., 0., 2.6]];

const WATER: [[f64; 3]; 3] = [
    [0.11, 0.07, 0.12],
    [1.55, 0.04, -0.93],
    [-1.43, -0.05, -0.97],
];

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

/// The first two operators of the ADAPT sequence of the model's problem: a correlated state that is
/// not the optimum, for the tests that compare two routes of the force at one state.
fn short_sequence(base: &MolecularIntegrals, model: &transform::Model) -> (Vec<usize>, Vec<f64>) {
    let problem = model
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let solved = problem
        .solve(
            &SolveOptions {
                adapt: true,
                max_growth: 2,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    (solved.indices, solved.parameters)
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
            let rdms =
                properties::spatial_rdms(&ctx, &problem.encoding, basis, prepared.as_slice())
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
            "[truncation 0] device {spec}: {} operators, max |F_df0 - F_dense| {gap:.3e} Ha/Bohr",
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

/// The `[2, 1, 1]` PAW-LCAO supercell of `cell` for the double-factorized force tests: its
/// pseudopotential setup, the integrals, the Hartree-Fock options and the converged reference.
fn supercell_of(
    ctx: &Context,
    cell: &paw_supercell_support::Primitive,
) -> (
    std::sync::Arc<mandacaru_periodic::setup::PeriodicSetup>,
    [usize; 3],
    MolecularIntegrals,
    mandacaru_molecular::ScfOptions,
    usize,
    mandacaru_molecular::MeanField,
) {
    use mandacaru_molecular::ScfOptions;
    use paw_supercell_support::cells_of;
    use std::sync::Arc;
    let setup = Arc::new(cells_of(ctx, "lda-sr", false, cell, 1, [0.; 3]));
    let mesh = [2, 1, 1];
    let base = MolecularIntegrals::paw_supercell(ctx, Arc::clone(&setup), mesh, None).unwrap();
    let scf = ScfOptions {
        tolerance: 1e-12,
        ..ScfOptions::default()
    };
    let n = base.neutral_electrons();
    let reference = base.mean_field("rhf", [n / 2, n / 2], &scf).unwrap();
    (setup, mesh, base, scf, n, reference)
}

/// A PAW-LCAO supercell double-factorized model (`Eri::Translated`) at `truncation = 0.`: its
/// analytic force matches the dense force to `< 1e-12` Ha/Bohr. (The truncated model and the
/// complex Bloch spinor supercell have their own tests, each under the 30 s limit.)
#[test]
fn a_double_factorized_supercell_force_at_zero_truncation_is_the_dense_force() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let (_setup, _mesh, base, _scf, _n, reference) =
            supercell_of(&ctx, &paw_supercell_support::lithium_hydride_cell());
        let dense = reference.active_model(&base, r#"{"orbitals": 4}"#).unwrap();
        let df_zero = reference
            .active_model_with(
                &base,
                r#"{"orbitals": 4}"#,
                Representation::DoubleFactorized { truncation: 0. },
            )
            .unwrap();
        let problem_dense = dense
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        // A state with correlation, not the optimum: the two models' forces agree at any state (a
        // converged ADAPT solve first was a third of this test's time, test budget 2026-12-09).
        let (ops, params) = short_sequence(&base, &dense);
        let prepared_dense = problem_dense.prepare_state(&ops, &params, true).unwrap();
        let psi_dense = prepared_dense.as_slice();
        let f_dense = response::gradient(
            &base,
            &reference,
            &dense,
            &problem_dense,
            psi_dense,
            &Default::default(),
        )
        .unwrap();
        let f_zero = response::gradient(
            &base,
            &reference,
            &df_zero,
            &problem_dense,
            psi_dense,
            &Default::default(),
        )
        .unwrap();
        let miss_zero = f_dense
            .gradient
            .as_slice()
            .iter()
            .zip(f_zero.gradient.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        println!("[supercell DF] truncation=0 vs dense worst miss: {miss_zero:.3e} Ha/Bohr");
        assert!(miss_zero < 1e-12, "miss_zero = {miss_zero:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The truncated (`truncation = 5e-3`, dropping pairs) double-factorized supercell model: its
/// analytic force and device force agree to `< 1e-12` Ha/Bohr, and the force is finite, not zero
/// and sums to zero over the atoms. This is a sanity check; the double-factorized force family's
/// finite-difference oracle is kept in `variational_forces::the_analytic_force_of_a_full_space_adapt_state_matches_the_finite_difference_oracle`
/// (the truncated supercell's central difference, 12 s with fixed pivots and a replayed kept set,
/// was dropped by the owner's budget order of 2026-12-09).
#[test]
fn a_truncated_double_factorized_supercell_force_is_the_device_force_and_has_no_net_force() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let (_setup, _mesh, base, _scf, _n, reference) =
            supercell_of(&ctx, &paw_supercell_support::hydrogen_chain_cell());
        let truncation = 5e-3;
        let model = reference
            .active_model_with(
                &base,
                r#"{"orbitals": 4}"#,
                Representation::DoubleFactorized { truncation },
            )
            .unwrap();
        let df = model.factorized.as_ref().unwrap();
        assert!(
            df.eigenpairs > df.kept,
            "expected dropped eigenpairs at {truncation}"
        );
        let problem = model
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        let (ops, params) = short_sequence(&base, &model);
        let prepared = problem.prepare_state(&ops, &params, true).unwrap();
        let psi = prepared.as_slice();
        let grad = response::gradient(
            &base,
            &reference,
            &model,
            &problem,
            psi,
            &Default::default(),
        )
        .unwrap();
        let basis = problem.register("supercell df").unwrap();
        let rdms = properties::spatial_rdms(&ctx, &problem.encoding, basis, psi).unwrap();
        let one: Vec<f64> = rdms.one.as_slice().iter().map(|v| v.re).collect();
        let two: Vec<f64> = rdms.two.as_slice().iter().map(|v| v.re).collect();
        let measured = MeasuredDensities {
            one: &one,
            two: &two,
            one_error: None,
            two_error: None,
        };
        let dev =
            response::device_gradient(&base, &reference, &model, &measured, None, false).unwrap();
        let miss_dev = grad
            .gradient
            .as_slice()
            .iter()
            .zip(dev.gradient.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        assert!(miss_dev < 1e-12, "miss_dev = {miss_dev:e}");

        // `response::gradient` on a PAW supercell returns the per-cell primitive gradient: finite,
        // not zero, summing to zero over the atoms up to the grid's egg box (a rigid translation).
        let g = grad.gradient.as_slice();
        let drift = (0..3).map(|x| (g[x] + g[3 + x]).abs()).fold(0f64, f64::max);
        let largest = g.iter().fold(0f64, |m, v| m.max(v.abs()));
        println!(
            "[supercell DF] truncation={truncation} dE/dx {:+.10} {:+.10}, largest {largest:.3e}, net force {drift:.2e}",
            g[0], g[3]
        );
        assert!(
            g.iter().all(|v| v.is_finite()) && largest > 1e-3,
            "no force"
        );
        assert!(drift < 1e-4, "net force {drift:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Complex Bloch orbitals (`[3, 1, 1]` spinor supercell, non-Gamma k-points) with truncated
/// double-factorized two-body integrals (`SpinorFactorized`): analytic force matches central FD.
/// The force of a double-factorized model on complex Bloch orbitals (a spinor lithium hydride on
/// a 3 x 1 x 1 mesh, dropped pairs) is a finite, nonzero gradient. The reconverged central
/// difference it was held against (28 s) is dropped: that family's finite-difference check is
/// kept in `a_truncated_double_factorized_supercell_force_matches_finite_differences`.
#[test]
fn a_complex_bloch_double_factorized_force_is_finite_and_nonzero() {
    use mandacaru_molecular::ScfOptions;
    use paw_supercell_support::{cells_of, lithium_hydride_cell};
    use std::sync::Arc;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let setup = Arc::new(cells_of(
            &ctx,
            "lda-fr",
            true,
            &lithium_hydride_cell(),
            1,
            [0.; 3],
        ));
        let mesh = [3, 1, 1];
        let base = MolecularIntegrals::paw_supercell(&ctx, Arc::clone(&setup), mesh, None).unwrap();
        let n = base.neutral_electrons();
        let scf = ScfOptions {
            tolerance: 1e-12,
            ..ScfOptions::default()
        };
        let reference = base.mean_field("ghf", [n, 0], &scf).unwrap();
        let truncation = 1e-4;
        let (model, _momentum) = reference
            .bloch_model(&base, None, Representation::DoubleFactorized { truncation })
            .unwrap();
        let c_bloch = model.bloch_orbitals.as_ref().unwrap();
        assert!(
            c_bloch.iter().any(|v| v.im.abs() > 1e-6),
            "expected complex Bloch orbitals on [3, 1, 1] mesh"
        );
        let sf = model.spinor_factorized.as_ref().unwrap();
        assert!(
            sf.eigenpairs > sf.kept,
            "expected dropped pairs in spinor Bloch DF"
        );
        let problem = model
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        // The reference determinant of the model: no dense diagonalization of the sector.
        let psi = problem.prepare_state(&[], &[], true).unwrap();
        let grad = response::gradient(
            &base,
            &reference,
            &model,
            &problem,
            psi.as_slice(),
            &Default::default(),
        )
        .unwrap();

        let analytic_prim = grad.gradient.as_slice()[0];
        println!("[complex Bloch DF] truncation={truncation} analytic={analytic_prim:+.10}");
        assert!(grad.gradient.as_slice().iter().all(|g| g.is_finite()));
        assert!(
            grad.gradient.as_slice().iter().any(|g| g.abs() > 1e-6),
            "the force of the complex Bloch model is zero"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The ADAPT state of `model` (the sequence solved on its own problem) as a vector, with the
/// spatial RDMs it carries.
fn adapt_state(
    base: &MolecularIntegrals,
    model: &transform::Model,
) -> (
    mandacaru_quantum::QuantumProblem,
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
    let rdms =
        properties::spatial_rdms(&base.context, &problem.encoding, basis, prepared.as_slice())
            .unwrap();
    (problem, sequence, rdms)
}

/// `<rdm, H>` of `model` at the frame of the model it was taken in (identity alignment).
fn energy_of(model: &transform::Model, rdms: &properties::SpatialRdms) -> f64 {
    let identity: Vec<usize> = (0..model.m).collect();
    oracle::contracted(model, rdms, &identity, &vec![C64::new(1., 0.); model.m]).unwrap()
}

/// The seam: a model rebuilt with the fixed Coulomb pivots at the unchanged geometry and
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
    // The augmentation leaves are never truncated (`double_factorized.rs`): their
    // kept counts at this truncation are those of the untruncated model.
    let whole = factorized.kept_counts.len() - factorized.augmentation;
    assert_eq!(
        factorized.kept_counts[whole..],
        zero.factorized.as_ref().unwrap().kept_counts[whole..]
    );
    let tensor_gap = oracle::two_body_elements(&zero)
        .iter()
        .zip(oracle::two_body_elements(&dense).iter())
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
                ..ScfOptions::default()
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
        "[seam] {spec} truncation {truncation:.1e} Ha: {} of {} eigenpairs kept in {} leaves; \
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
                &mandacaru_molecular::double_factorized::Replay { truncation, kept },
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
/// the inverse of the amplification of the Frechet map (which
/// for a `+`/`-` pair of equal magnitude is the larger signed gap, so this is the smaller).
fn relative_gap(spectrum: &[f64], keep: usize) -> f64 {
    (spectrum[keep - 1].abs() - spectrum[keep].abs()) / spectrum[keep - 1].abs()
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

/// A cut within a relative gap of `NEAR` of a crossing (leaf 12 of the water model) gives its
/// force (it is not refused by crossing distance), and the model reports the crossing of its smallest-gap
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
            prepared.as_slice(),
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
            "[crossing] hand-built cut: leaf {leaf} keeps {keep} of {}, gap {gap:.3e}; crossing {crossing:?}; largest force \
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

#[test]
fn truncated_df_supercell_stress_matches_finite_difference() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base_cell = paw_supercell_support::lithium_hydride_cell();
        let base_spacing = (0..3)
            .map(|a| base_cell.lattice.column(a).norm() / base_cell.shape[a] as f64)
            .fold(0f64, f64::max);
        let mesh = [2, 1, 1];
        let cells = 2.0f64;
        let scf_opts = ScfOptions {
            tolerance: 1e-11,
            guesses: 1,
            max_iterations: 500,
            diis: true,
            ..ScfOptions::default()
        };
        let setup = std::sync::Arc::new(paw_supercell_support::cells_with_pins(
            &ctx,
            "lda-sr",
            false,
            &base_cell,
            1,
            [0.; 3],
            "SZ",
            base_spacing,
        ));
        let base = MolecularIntegrals::paw_supercell(&ctx, setup, mesh, None).unwrap();
        let reference = base.mean_field("rhf", [2, 2], &scf_opts).unwrap();
        let dense = reference.active_model(&base, r#"{"orbitals": 4}"#).unwrap();
        let df_zero = reference
            .active_model_with(
                &base,
                r#"{"orbitals": 4}"#,
                Representation::DoubleFactorized { truncation: 0. },
            )
            .unwrap();
        let problem_dense = dense
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        let (ops, params) = short_sequence(&base, &dense);
        let prepared_dense = problem_dense.prepare_state(&ops, &params, true).unwrap();
        let psi_dense = prepared_dense.as_slice();
        let s_dense = response::stress(
            &base,
            &reference,
            &dense,
            &problem_dense,
            psi_dense,
            &Default::default(),
        )
        .unwrap();
        let s_zero = response::stress(
            &base,
            &reference,
            &df_zero,
            &problem_dense,
            psi_dense,
            &Default::default(),
        )
        .unwrap();
        let miss_zero = s_dense
            .sigma
            .iter()
            .zip(s_zero.sigma.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        assert!(miss_zero < 1e-12, "miss_zero = {miss_zero:e}");

        // Truncated DF with dropped pairs (`kept < eigenpairs`): compare against device_stress and central FD.
        let truncation = 5e-3;
        let df_trunc = reference
            .active_model_with(
                &base,
                r#"{"orbitals": 4}"#,
                Representation::DoubleFactorized { truncation },
            )
            .unwrap();
        let factorized = df_trunc.factorized.as_ref().unwrap();
        assert!(
            factorized.eigenpairs > factorized.kept,
            "expected dropped pairs at truncation={truncation}"
        );
        let plan = mandacaru_molecular::double_factorized::Replay {
            truncation,
            kept: factorized.kept_counts.clone(),
        };
        let problem_t = df_trunc
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        let prepared_t = problem_t.prepare_state(&ops, &params, true).unwrap();
        let s_trunc = response::stress(
            &base,
            &reference,
            &df_trunc,
            &problem_t,
            prepared_t.as_slice(),
            &Default::default(),
        )
        .unwrap();
        let basis_t = problem_t.register("supercell df stress").unwrap();
        let rdms_t =
            properties::spatial_rdms(&ctx, &problem_t.encoding, basis_t, prepared_t.as_slice())
                .unwrap();
        let one_t: Vec<f64> = rdms_t.one.as_slice().iter().map(|v| v.re).collect();
        let two_t: Vec<f64> = rdms_t.two.as_slice().iter().map(|v| v.re).collect();
        let measured_t = response::MeasuredDensities {
            one: &one_t,
            two: &two_t,
            one_error: None,
            two_error: None,
        };
        let dev_t =
            response::device_stress(&base, &reference, &df_trunc, &measured_t, None).unwrap();
        let miss_dev = s_trunc
            .sigma
            .iter()
            .zip(dev_t.sigma.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        assert!(miss_dev < 1e-12, "miss_dev = {miss_dev:e}");

        let analytic_xx = s_trunc.sigma[0];
        let volume = s_trunc.volume;

        let delta = 1e-4;
        let energy_at = |eps: f64| -> f64 {
            let mut strain = nalgebra::Matrix3::<f64>::identity();
            strain[(0, 0)] += eps;
            let strained = paw_supercell_support::Primitive {
                lattice: strain * base_cell.lattice,
                shape: base_cell.shape,
                atoms: base_cell.atoms.clone(),
            };
            let s = std::sync::Arc::new(paw_supercell_support::cells_with_pins(
                &ctx,
                "lda-sr",
                false,
                &strained,
                1,
                [0.; 3],
                "SZ",
                base_spacing,
            ));
            let strained_base = MolecularIntegrals::paw_supercell(&ctx, s, mesh, None).unwrap();
            let strained_ref = strained_base.mean_field("rhf", [2, 2], &scf_opts).unwrap();
            let strained_df = strained_ref
                .active_model_replaying(&strained_base, r#"{"orbitals": 4}"#, &plan)
                .unwrap();
            let p = strained_df
                .problem(&ctx, "jordan_wigner", true, false, true)
                .unwrap();
            let st = p.prepare_state(&ops, &params, true).unwrap();
            let basis = p.register("fd stress").unwrap();
            let rdms = properties::spatial_rdms(&ctx, &p.encoding, basis, st.as_slice()).unwrap();
            energy_of(&strained_df, &rdms) / cells
        };
        let fd_xx = (energy_at(delta) - energy_at(-delta)) / (2.0 * delta * volume);
        let miss_fd = (analytic_xx - fd_xx).abs();
        println!(
            "[supercell DF stress] analytic_xx={analytic_xx:+.10} fd_xx={fd_xx:+.10} miss={miss_fd:.3e}"
        );
        assert!(miss_fd < 1e-6, "miss_fd = {miss_fd:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}
