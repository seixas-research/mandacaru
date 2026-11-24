//! The analytic variational force of a double-factorized model on every route that has it
//! (`dev_plan/FACTORIZED_FORCES_PLAN.md`, FF-5, gates G-F5 and the route gates of section 14).
//!
//! FF-4a and FF-4c gave the state-vector force of a closed-shell molecule: equal to the dense force at
//! a truncation of exactly 0, and the exact derivative of the truncated leaves (at a fixed kept set,
//! `cholesky_force`) above it. FF-5 lifts the routes that kept their refusal by name:
//!
//! * the device force (`response::device_gradient`, measured RDMs): the force is affine in the
//!   densities, so the truncated correction is contracted once per call of its closure;
//! * the subspace force (`response::subspace_gradient`, ground and excited roots);
//! * an unrestricted reference (`variational_gradient::relaxed_densities`);
//! * a PAW-LCAO supercell at a truncation of exactly 0 (the dense route; a model that drops pairs
//!   stores its Cholesky factors per translation orbit and is refused by name).
//!
//! Each route is gated the way its FF-4 predecessor was: the truncation-0 force against the dense
//! force at the same state to `GATE_ZERO` Ha/Bohr, and the truncated force against the replay oracle
//! (`variational_forces_support::oracle`: the fixed Coulomb pivots and the fixed kept set of the model,
//! replayed at every displaced geometry) to `GATE_ORACLE` eV/A, with the dense force of the same state
//! (option A of FF-4b) printed against the same reference and the kept set asserted to drop pairs.
//! The refusals that stay (G-F5) are pinned at the end of the file, each by the words it names.
mod paw_forces_support;
mod paw_supercell_support;
mod setup_shells_support;
mod variational_forces_support;

use mandacaru_core::{
    molecular::{
        double_factorized::{DoubleFactorized, Representation},
        integrals::Eri,
        response::{self, MeasuredDensities, SubspaceOptions},
        transform, MeanField, MolecularIntegrals, ScfOptions,
    },
    quantum::{lagrangian::Ansatz, optimizer, properties, QuantumProblem, SolveOptions, C64},
    Context, Error,
};
use paw_forces_support::synthetic::{integrals, solve, Method, H2};
use variational_forces_support::oracle;

/// The truncation-0 gate against the dense force, Hartree per Bohr.
const GATE_ZERO: f64 = 1e-9;
/// The truncated force against the replay oracle, eV per Angstrom (the gate of FF-4c).
const GATE_ORACLE: f64 = 1e-6;
const HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: f64 = 27.211386245988 / 0.529177210903;

/// Linear H4: two occupied orbitals, degenerate pi pairs, a frozen orbital.
const H4: [[f64; 3]; 4] = [[0., 0., -2.5], [0., 0., -0.8], [0., 0., 0.9], [0., 0., 2.6]];

/// The linear H4 bent so that no orbital pair is degenerate (the truncated rows of FF-4c).
const BENT_H4: [[f64; 3]; 4] = [
    [0., 0., -2.5],
    [0.35, 0.1, -0.8],
    [-0.2, 0.3, 0.9],
    [0.1, -0.15, 2.6],
];

/// A doublet H3, the unrestricted fixture of `variational_forces.rs`.
const H3: [[f64; 3]; 3] = [[0., 0., -1.7], [0.3, 0., 0.1], [0., 0.2, 1.6]];

fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f64, f64::max)
}

/// The dense model of `spec` and its double-factorized model at `truncation`.
fn pair(
    base: &MolecularIntegrals,
    reference: &MeanField,
    spec: &str,
    truncation: f64,
) -> (transform::Model, transform::Model) {
    let dense = reference.active_model(base, spec).unwrap();
    let df = reference
        .active_model_with(base, spec, Representation::DoubleFactorized { truncation })
        .unwrap();
    assert_eq!(dense.representation(), "dense");
    assert_eq!(df.representation(), "double-factorized");
    (dense, df)
}

fn factorized(model: &transform::Model) -> &DoubleFactorized {
    model.factorized.as_ref().unwrap()
}

fn problem_of(base: &MolecularIntegrals, model: &transform::Model) -> QuantumProblem {
    model
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap()
}

/// The ADAPT sequence of the problem of `model`.
fn sequence(base: &MolecularIntegrals, model: &transform::Model) -> (Vec<usize>, Vec<f64>) {
    let solved = problem_of(base, model)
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

/// The state of `sequence` on the problem of `model`, as a vector.
fn state_of(
    problem: &QuantumProblem,
    sequence: &(Vec<usize>, Vec<f64>),
) -> mandacaru_core::quantum::State {
    problem
        .prepare_state(&sequence.0, &sequence.1, true)
        .unwrap()
}

/// The real spin-summed RDMs `(gamma, Gamma)` of `psi` over the active orbitals of `problem`.
fn real_rdms(
    base: &MolecularIntegrals,
    problem: &QuantumProblem,
    psi: &[C64],
) -> (Vec<f64>, Vec<f64>) {
    let basis = problem.register("a double-factorized route test").unwrap();
    let rdms = properties::spatial_rdms(&base.context, &problem.encoding, basis, psi).unwrap();
    (
        rdms.one.as_slice().iter().map(|v| v.re).collect(),
        rdms.two.as_slice().iter().map(|v| v.re).collect(),
    )
}

/// The device force of the measured densities `(one, two)` of the model; `two_error` gives the
/// standard error of every element of `Gamma`.
fn device(
    base: &MolecularIntegrals,
    reference: &MeanField,
    model: &transform::Model,
    densities: &(Vec<f64>, Vec<f64>),
    two_error: Option<&[f64]>,
    internal: bool,
) -> response::DeviceGradient {
    response::device_gradient(
        base,
        reference,
        model,
        &MeasuredDensities {
            one: &densities.0,
            two: &densities.1,
            one_error: None,
            two_error,
        },
        None,
        internal,
    )
    .unwrap()
}

/// G-F5 device, truncation 0: the device force of the double-factorized model equals the dense
/// device force of the same state (H2 with an MP2 active space, H4 with a frozen orbital), and on a
/// Cholesky factorization of the integrals (the base of every fixture here) the dense device force
/// is the force of the state-vector route at the same densities.
#[test]
#[ignore = "slow: 14.3 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_routes -- --ignored --exact --nocapture device_force_at_truncation_zero_equals_the_dense_device_force"]
fn device_force_at_truncation_zero_equals_the_dense_device_force() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let cases: [(&str, &[[f64; 3]], [usize; 2], &str); 2] = [
            ("H2", &H2, [1, 1], r#"{"orbitals": 4, "method": "mp2"}"#),
            (
                "H4",
                &H4,
                [2, 2],
                r#"{"orbitals": 5, "method": "mp2", "frozen": [0]}"#,
            ),
        ];
        for (label, positions, particles, spec) in cases {
            let base = integrals(&ctx, positions, "lda");
            let reference = solve(&base, Method::Hf("rhf"), particles);
            let (dense, zero) = pair(&base, &reference, spec, 0.);
            let sequence = sequence(&base, &dense);
            let at = |model: &transform::Model| {
                let problem = problem_of(&base, model);
                let prepared = state_of(&problem, &sequence);
                let psi = prepared.complex128().unwrap();
                let densities = real_rdms(&base, &problem, psi);
                let device = device(&base, &reference, model, &densities, None, false);
                let vector = response::gradient(
                    &base,
                    &reference,
                    model,
                    &problem,
                    psi,
                    &response::Options::default(),
                )
                .unwrap();
                (device, vector)
            };
            let ((dense_device, dense_vector), (zero_device, _)) = (at(&dense), at(&zero));
            let gap = worst(
                dense_device.gradient.as_slice(),
                zero_device.gradient.as_slice(),
            );
            let cholesky = worst(
                dense_device.gradient.as_slice(),
                dense_vector.gradient.as_slice(),
            );
            println!(
                "[G-F5 device] {label} {spec}: {} operators, max |F_df0 - F_dense| {gap:.3e} Ha/Bohr, \
                 dense device vs state-vector force on the Cholesky integrals {cholesky:.3e} Ha/Bohr",
                sequence.0.len()
            );
            assert!(gap < GATE_ZERO, "{label}: {gap:.3e} Ha/Bohr");
            assert!(cholesky < 1e-10, "{label}: {cholesky:.3e} Ha/Bohr");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// G-F5 device, truncation above 0: the device force of the bent H4 (6 active orbitals, MP2) at a
/// truncation of 1e-3 Ha from the exact RDMs of its ADAPT state equals the replay oracle to
/// `GATE_ORACLE` eV/A (and the state-vector force of the same densities to 1e-10 Ha/Bohr). The
/// error propagation runs on one element of `Gamma` with an error: the force is affine in the
/// densities, so the propagated error must equal the change of the force when that element moves
/// by its error.
#[test]
#[ignore = "slow: 60 s (50 s in the first run, measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_routes -- --ignored --exact --nocapture h4_device_force_at_a_truncation_of_one_millihartree_equals_the_replay_oracle"]
fn h4_device_force_at_a_truncation_of_one_millihartree_equals_the_replay_oracle() {
    let to_ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
    let spec = r#"{"orbitals": 6, "method": "mp2"}"#;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &BENT_H4, "lda");
        let reference = solve(&base, Method::Hf("rhf"), [2, 2]);
        let (dense, df) = pair(&base, &reference, spec, 1e-3);
        let kept = factorized(&df);
        assert!(kept.cut && kept.kept < kept.eigenpairs, "no pair dropped");
        let sequence = sequence(&base, &df);
        let problem = problem_of(&base, &df);
        let prepared = state_of(&problem, &sequence);
        let psi = prepared.complex128().unwrap();
        let densities = real_rdms(&base, &problem, psi);

        let started = std::time::Instant::now();
        let measured = device(&base, &reference, &df, &densities, None, true);
        let call = started.elapsed().as_secs_f64();
        let vector = response::gradient(
            &base,
            &reference,
            &df,
            &problem,
            psi,
            &response::Options {
                internal: true,
                ..Default::default()
            },
        )
        .unwrap();
        let replay = kept.replay();
        let reference_force = oracle::gradient(
            &base,
            &reference,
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
        let dense_measured = device(&base, &reference, &dense, &densities, None, true);
        let to_oracle = worst(
            measured.gradient.as_slice(),
            reference_force.gradient.as_slice(),
        ) * to_ev;
        let option_a = worst(
            dense_measured.gradient.as_slice(),
            reference_force.gradient.as_slice(),
        ) * to_ev;
        let to_vector = worst(measured.gradient.as_slice(), vector.gradient.as_slice());
        println!(
            "[G-F5 device] bent H4 {spec} truncation 1e-3 Ha: kept {} of {} eigenpairs, minimum gap \
             {:?}; device - replay oracle {to_oracle:.3e} eV/A (oracle estimate {:.2e}), dense device \
             force (option A) - replay oracle {option_a:.3e} eV/A, device - state-vector force \
             {to_vector:.3e} Ha/Bohr; one device call {call:.1} s",
            kept.kept,
            kept.eigenpairs,
            kept.truncation_gap.as_ref().map(|gap| gap.relative),
            reference_force.estimate.unwrap() * to_ev
        );
        assert!(to_oracle < GATE_ORACLE, "{to_oracle:.3e} eV/A");
        assert!(
            option_a > 1e3 * GATE_ORACLE,
            "the gate does not discriminate"
        );
        assert!(to_vector < 1e-10, "{to_vector:.3e} Ha/Bohr");

        // Where one call goes: the relaxation (the leaves' eigenproblems, the pivot-side pieces
        // `Z` and `C`, the response of the orbitals) against the contraction with the grid, which
        // a prepared contraction splits into what the model and the geometry fix (the crossing
        // report) and what one `(Z, C)` costs (`r` Poisson solutions).
        let started = std::time::Instant::now();
        let mut relaxed = mandacaru_core::molecular::variational_gradient::relaxed_densities(
            &base,
            &reference,
            &df,
            &densities.0,
            &densities.1,
        )
        .unwrap();
        let relaxation = started.elapsed().as_secs_f64();
        let action = relaxed.factorized.take().unwrap();
        let rank = action.plan.rank();
        let started = std::time::Instant::now();
        let prepared = base.prepare_pair_action(&action).unwrap();
        let prepare = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let applied = base
            .pair_action_gradient_prepared(&prepared, &action)
            .unwrap();
        let apply = started.elapsed().as_secs_f64();
        let unprepared = base.pair_action_gradient(&action).unwrap();
        let held = prepared.bytes();
        let factors = 8 * rank * base.m() * base.m();
        println!(
            "[G-F5 device] one device call: relaxation {relaxation:.2} s, pair-side contraction \
             ({rank} pivots) prepare {prepare:.2} s then apply {apply:.2} s; the prepared object \
             holds {held} B against the factors' 8 r m^2 = {factors} B; a call with a zero \
             two-body density skips the truncation"
        );
        assert_eq!(
            applied.0, unprepared.0,
            "a prepared contraction changes the force"
        );
        assert_eq!(
            applied.1, unprepared.1,
            "a prepared contraction changes the frame term"
        );
        assert!(
            held <= factors,
            "the prepared object exceeds the size of the factors"
        );
        assert!(
            prepared.crossing().is_some(),
            "the preparation lost the crossing"
        );
        // The grid and PAW part of the fixed-density gradient: what the model and the geometry
        // fix (the projections, the derivative samples, the pair integrals of the local spheres,
        // of the electrostatic and ionic sums and of the compensation fields) is prepared once
        // and applied per density. The prepared force is the one-shot force, bit for bit.
        let started = std::time::Instant::now();
        let one_shot = base.fixed_density_gradient(&relaxed.densities).unwrap();
        let one_shot_time = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let grid = base.prepare_fixed_density().unwrap();
        let grid_prepare = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let first = base
            .fixed_density_gradient_prepared(&grid, &relaxed.densities)
            .unwrap();
        let first_time = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let warm = base
            .fixed_density_gradient_prepared(&grid, &relaxed.densities)
            .unwrap();
        let warm_time = started.elapsed().as_secs_f64();
        let grid_held = grid.bytes();
        println!(
            "[FF-P] fixed-density gradient: one-shot {one_shot_time:.2} s; prepared: prepare \
             {grid_prepare:.2} s, first application {first_time:.2} s (builds the pair integrals), \
             later applications {warm_time:.2} s; the prepared object holds {grid_held} B against \
             the factors' 8 r m^2 = {factors} B"
        );
        for (name, prepared_force) in [("first", &first), ("later", &warm)] {
            assert_eq!(
                prepared_force.total.as_slice(),
                one_shot.total.as_slice(),
                "the {name} prepared application changes the force"
            );
            for ((n, a), (_, b)) in prepared_force.terms.iter().zip(&one_shot.terms) {
                assert_eq!(a.as_slice(), b.as_slice(), "the prepared term {n} changed");
            }
        }
        assert!(
            grid_held <= factors,
            "the prepared fixed-density object exceeds the size of the factors"
        );
        assert!(
            warm_time < one_shot_time,
            "a prepared application is not faster than the one-shot gradient"
        );
        // A geometry the object was not prepared for is refused, not applied.
        let mut displaced = BENT_H4;
        displaced[1][0] += 1e-3;
        let elsewhere = integrals(&ctx, &displaced, "lda");
        let Err(refused) = elsewhere.fixed_density_gradient_prepared(&grid, &relaxed.densities)
        else {
            panic!("a prepared fixed-density gradient of another geometry must be refused");
        };
        println!("[FF-P refusal] {refused}");
        assert!(
            refused.to_string().contains("another model or geometry"),
            "{refused}"
        );
        // A differential of another model (the same state at another truncation cuts other
        // eigenpairs) is refused, not applied.
        let (_, other) = pair(&base, &reference, spec, 1e-2);
        let mut other_relaxed = mandacaru_core::molecular::variational_gradient::relaxed_densities(
            &base,
            &reference,
            &other,
            &densities.0,
            &densities.1,
        )
        .unwrap();
        let other_action = other_relaxed.factorized.take().unwrap();
        let mismatch = base
            .pair_action_gradient_prepared(&prepared, &other_action)
            .expect_err("a prepared contraction of another model must be refused");
        println!("[G-F5 refusal] {mismatch}");
        assert!(mismatch.to_string().contains("another model"), "{mismatch}");
        // The error propagation: one element of Gamma with an error sigma.
        let sigma = 1e-3;
        let mut error = vec![0.; densities.1.len()];
        error[0] = sigma;
        let started = std::time::Instant::now();
        let with_error = device(&base, &reference, &df, &densities, Some(&error), true);
        let propagation = started.elapsed().as_secs_f64();
        let mut moved = densities.clone();
        moved.1[0] += sigma;
        let started = std::time::Instant::now();
        let shifted = device(&base, &reference, &df, &moved, None, true);
        let single = started.elapsed().as_secs_f64();
        println!(
            "[G-F5 device] a device force with one error element (the base force, the zero baseline \
             and one unit force: two truncated contractions and one dense) {propagation:.1} s; a \
             single truncated device force {single:.1} s"
        );
        let change: Vec<f64> = shifted
            .gradient
            .as_slice()
            .iter()
            .zip(measured.gradient.as_slice())
            .map(|(a, b)| (a - b).abs())
            .collect();
        let propagated = worst(with_error.error.as_slice(), &change);
        println!(
            "[G-F5 device] error propagation over {} unique element(s): |error - |F(x + sigma) - F(x)|| \
             {propagated:.3e} Ha/Bohr (largest error {:.3e})",
            with_error.elements,
            with_error.error.as_slice().iter().fold(0f64, |a, b| a.max(*b))
        );
        assert_eq!(with_error.elements, 1);
        assert!(change.iter().any(|v| *v > 1e-9), "the element has no force");
        assert!(propagated < 1e-10, "{propagated:.3e} Ha/Bohr");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A row of a truncated gate may be refused by the crossing rule of the force (a kept set within
/// the trust length of a crossing, `cholesky_force`): that is recorded and the row skipped. Any
/// other error is a failure of the route.
fn crossing_or_panic(error: &Error) {
    assert!(
        matches!(error, Error::Unsupported(message) if message.contains("crossing")),
        "the route failed for a reason other than the crossing refusal: {error}"
    );
}

/// The Rayleigh-Ritz states of `problem` at the fixed ansatz `sequence`, weights `weights`: the
/// `k x d` stacked eigenstates.
fn subspace_states(
    problem: &QuantumProblem,
    sequence: &(Vec<usize>, Vec<f64>),
    weights: &[f64],
) -> mandacaru_core::quantum::State {
    problem
        .solve_subspace_sequence(
            &SolveOptions {
                adapt: true,
                max_growth: sequence.0.len(),
                optimizer: optimizer::Options {
                    max_iterations: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
            weights,
            Some(&sequence.1),
            Some(&sequence.0),
        )
        .unwrap()
        .states
}

/// The subspace ansatz of `problem` (weights `weights`) optimized from the identity of nothing: the
/// operators and parameters of its Rayleigh-Ritz states.
fn subspace_sequence(problem: &QuantumProblem, weights: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let solved = problem
        .solve_subspace(
            &SolveOptions {
                adapt: true,
                max_growth: 2,
                ..Default::default()
            },
            weights,
            None,
        )
        .unwrap();
    (solved.indices, solved.parameters)
}

/// G-F5 subspace, truncation 0: the ground and the excited root of a weighted subspace ansatz of
/// H2 (four active orbitals), the force with the Lagrangian correction of a fixed ansatz moved off its
/// optimum, equals the dense force to `GATE_ZERO` Ha/Bohr. Measured 2026-11-23: 6.7 s.
#[test]
fn subspace_forces_at_truncation_zero_equal_the_dense_forces() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let reference = solve(&base, Method::Hf("rhf"), [1, 1]);
        let spec = r#"{"orbitals": 4}"#;
        let (dense, zero) = pair(&base, &reference, spec, 0.);
        let weights = [0.6, 0.4];
        let dense_problem = problem_of(&base, &dense);
        let optimum = subspace_sequence(&dense_problem, &weights);
        // The same ansatz moved off its optimum: the Lagrangian correction enters both forces.
        let moved: Vec<f64> = optimum
            .1
            .iter()
            .enumerate()
            .map(|(k, t)| t + 0.02 * ((k + 1) as f64).cos())
            .collect();
        for (label, parameters) in [("optimum", &optimum.1), ("moved", &moved)] {
            let sequence = (optimum.0.clone(), parameters.clone());
            let force = |model: &transform::Model, root: usize| {
                let problem = problem_of(&base, model);
                let states = subspace_states(&problem, &sequence, &weights);
                let all = states.complex128().unwrap();
                let d = all.len() / weights.len();
                response::subspace_gradient(
                    &base,
                    &reference,
                    model,
                    &problem,
                    &all[root * d..(root + 1) * d],
                    &SubspaceOptions {
                        weights: &weights,
                        ansatz: Some(Ansatz {
                            indices: &sequence.0,
                            parameters: &sequence.1,
                            product_form: true,
                        }),
                        lagrangian: Default::default(),
                        internal: false,
                    },
                )
                .unwrap()
            };
            for root in 0..weights.len() {
                let (a, b) = (force(&dense, root), force(&zero, root));
                let gap = worst(a.gradient.as_slice(), b.gradient.as_slice());
                println!(
                    "[G-F5 subspace] H2 {label} root {root}: |dE| {:.2e} Ha, max |F_df0 - F_dense| \
                     {gap:.3e} Ha/Bohr ({} operators)",
                    (a.energy - b.energy).abs(),
                    sequence.0.len()
                );
                assert!((a.energy - b.energy).abs() < 1e-10);
                assert!(gap < GATE_ZERO, "{label} root {root}: {gap:.3e} Ha/Bohr");
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// G-F5 subspace, truncation above 0: the ground and the excited root of the subspace ansatz of
/// H2 (four active orbitals) at the truncations that drop pairs equal the replay oracle to
/// `GATE_ORACLE` eV/A. The oracle has no subspace Lagrangian, so the state is differentiated as a
/// fixed set of RDMs (`ansatz: None` on both sides); the Lagrangian path of the route is gated by
/// the truncation-0 test above.
#[test]
#[ignore = "slow: 33.2 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_routes -- --ignored --exact --nocapture subspace_forces_of_a_truncated_model_equal_the_replay_oracle"]
fn subspace_forces_of_a_truncated_model_equal_the_replay_oracle() {
    let to_ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let reference = solve(&base, Method::Hf("rhf"), [1, 1]);
        let spec = r#"{"orbitals": 4}"#;
        let weights = [0.6, 0.4];
        let mut gated = 0;
        for truncation in [1e-4, 1e-3, 1e-2] {
            let (dense, df) = pair(&base, &reference, spec, truncation);
            let kept = factorized(&df);
            if !kept.cut {
                println!(
                    "[G-F5 subspace] truncation {truncation:.0e} Ha drops no pair that weighs"
                );
                continue;
            }
            let problem = problem_of(&base, &df);
            let sequence = subspace_sequence(&problem, &weights);
            let states = subspace_states(&problem, &sequence, &weights);
            let all = states.complex128().unwrap();
            let d = all.len() / weights.len();
            let replay = kept.replay();
            let dense_problem = problem_of(&base, &dense);
            for root in 0..weights.len() {
                let psi = &all[root * d..(root + 1) * d];
                let options = SubspaceOptions {
                    weights: &weights,
                    ansatz: None,
                    lagrangian: Default::default(),
                    internal: true,
                };
                let analytic =
                    response::subspace_gradient(&base, &reference, &df, &problem, psi, &options);
                let analytic = match analytic {
                    Ok(analytic) => analytic,
                    Err(error) => {
                        println!(
                            "[G-F5 subspace] truncation {truncation:.0e} Ha root {root} refused: {error}"
                        );
                        crossing_or_panic(&error);
                        continue;
                    }
                };
                let untruncated = response::subspace_gradient(
                    &base,
                    &reference,
                    &dense,
                    &dense_problem,
                    psi,
                    &options,
                )
                .unwrap();
                let truth = oracle::gradient(
                    &base,
                    &reference,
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
                let error = worst(analytic.gradient.as_slice(), truth.gradient.as_slice()) * to_ev;
                let option_a =
                    worst(untruncated.gradient.as_slice(), truth.gradient.as_slice()) * to_ev;
                println!(
                    "[G-F5 subspace] H2 {spec} truncation {truncation:.0e} Ha: kept {} of {}, root {root}: \
                     analytic - replay oracle {error:.3e} eV/A (oracle estimate {:.2e}), dense force \
                     (option A) - replay oracle {option_a:.3e} eV/A, |dE| {:.1e} Ha",
                    kept.kept,
                    kept.eigenpairs,
                    truth.estimate.unwrap() * to_ev,
                    (analytic.energy - truth.energy).abs()
                );
                assert!(error < GATE_ORACLE, "{error:.3e} eV/A");
                assert!(
                    option_a > 1e2 * GATE_ORACLE,
                    "the gate does not discriminate: option A misses by {option_a:.3e} eV/A"
                );
                gated += 1;
            }
        }
        assert!(gated > 0, "no truncation both dropped pairs and was gated");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The unrestricted fixture: the doublet H3 with three active orbitals.
fn doublet() -> (Context, [[f64; 3]; 3]) {
    (Context::new(Some(2), 1 << 30).unwrap(), H3)
}

/// G-F5 unrestricted, truncation 0: the doublet H3 on an unrestricted reference, the converged ADAPT
/// state and a fixed ansatz moved off its optimum, equals the dense force to `GATE_ZERO` Ha/Bohr.
#[test]
#[ignore = "slow: 12.9 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_routes -- --ignored --exact --nocapture an_unrestricted_doublet_at_truncation_zero_equals_the_dense_force"]
fn an_unrestricted_doublet_at_truncation_zero_equals_the_dense_force() {
    let (ctx, positions) = doublet();
    {
        let base = integrals(&ctx, &positions, "lda");
        let reference = solve(&base, Method::Hf("uhf"), [2, 1]);
        for spec in [r#"{"orbitals": 3}"#, r#"{"orbitals": 3, "method": "mp2"}"#] {
            let (dense, zero) = pair(&base, &reference, spec, 0.);
            let optimum = sequence(&base, &dense);
            for shift in [0., 0.01] {
                let parameters: Vec<f64> = optimum
                    .1
                    .iter()
                    .enumerate()
                    .map(|(k, t)| t + shift * ((k + 1) as f64).cos())
                    .collect();
                let force = |model: &transform::Model| {
                    let problem = problem_of(&base, model);
                    let prepared = problem
                        .prepare_state(&optimum.0, &parameters, true)
                        .unwrap();
                    response::gradient(
                        &base,
                        &reference,
                        model,
                        &problem,
                        prepared.complex128().unwrap(),
                        &response::Options {
                            ansatz: Some(Ansatz {
                                indices: &optimum.0,
                                parameters: &parameters,
                                product_form: true,
                            }),
                            ..Default::default()
                        },
                    )
                    .unwrap()
                };
                let (a, b) = (force(&dense), force(&zero));
                let gap = worst(a.gradient.as_slice(), b.gradient.as_slice());
                println!(
                    "[G-F5 unrestricted] H3 doublet {spec} shift {shift}: |dE| {:.2e} Ha, max \
                     |F_df0 - F_dense| {gap:.3e} Ha/Bohr",
                    (a.energy - b.energy).abs()
                );
                assert!((a.energy - b.energy).abs() < 1e-10);
                assert!(gap < GATE_ZERO, "{spec} shift {shift}: {gap:.3e} Ha/Bohr");
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// G-F5 unrestricted, truncation above 0: the doublet H3 on an unrestricted reference at the
/// truncations that drop pairs, against the replay oracle to `GATE_ORACLE` eV/A, with the dense
/// force of the same state (option A) printed against the same reference; the state is the ADAPT
/// state of the truncated model and a fixed ansatz moved off its optimum (the Lagrangian
/// correction), differentiated by the oracle with the same ansatz.
#[test]
#[ignore = "slow: 470 s (361 s in the first run, measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_routes -- --ignored --exact --nocapture an_unrestricted_doublet_at_a_truncation_equals_the_replay_oracle"]
fn an_unrestricted_doublet_at_a_truncation_equals_the_replay_oracle() {
    let to_ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
    let (ctx, positions) = doublet();
    {
        let base = integrals(&ctx, &positions, "lda");
        let reference = solve(&base, Method::Hf("uhf"), [2, 1]);
        let mut gated = 0;
        for spec in [r#"{"orbitals": 3}"#, r#"{"orbitals": 3, "method": "mp2"}"#] {
            for truncation in [1e-4, 1e-3, 1e-2] {
                let (dense, df) = pair(&base, &reference, spec, truncation);
                let kept = factorized(&df);
                if !kept.cut {
                    println!(
                        "[G-F5 unrestricted] {spec} truncation {truncation:.0e} Ha drops no pair that weighs"
                    );
                    continue;
                }
                let problem = problem_of(&base, &df);
                let optimum = sequence(&base, &df);
                let replay = kept.replay();
                for shift in [0., 0.01] {
                    let parameters: Vec<f64> = optimum
                        .1
                        .iter()
                        .enumerate()
                        .map(|(k, t)| t + shift * ((k + 1) as f64).cos())
                        .collect();
                    let ansatz = Ansatz {
                        indices: &optimum.0,
                        parameters: &parameters,
                        product_form: true,
                    };
                    let prepared = problem
                        .prepare_state(&optimum.0, &parameters, true)
                        .unwrap();
                    let psi = prepared.complex128().unwrap();
                    let options = response::Options {
                        ansatz: Some(ansatz),
                        ..Default::default()
                    };
                    let analytic =
                        match response::gradient(&base, &reference, &df, &problem, psi, &options) {
                            Ok(analytic) => analytic,
                            Err(error) => {
                                println!(
                                    "[G-F5 unrestricted] {spec} truncation {truncation:.0e} Ha \
                                     shift {shift} refused: {error}"
                                );
                                crossing_or_panic(&error);
                                continue;
                            }
                        };
                    let untruncated = response::gradient(
                        &base,
                        &reference,
                        &dense,
                        &problem_of(&base, &dense),
                        psi,
                        &options,
                    )
                    .unwrap();
                    let truth = oracle::gradient(
                        &base,
                        &reference,
                        &df,
                        &problem,
                        psi,
                        &oracle::Options {
                            ansatz: Some(ansatz),
                            active_spec: Some(spec),
                            replay: Some(&replay),
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    let error =
                        worst(analytic.gradient.as_slice(), truth.gradient.as_slice()) * to_ev;
                    let option_a =
                        worst(untruncated.gradient.as_slice(), truth.gradient.as_slice()) * to_ev;
                    println!(
                        "[G-F5 unrestricted] H3 doublet {spec} truncation {truncation:.0e} Ha shift \
                         {shift}: kept {} of {}; analytic - replay oracle {error:.3e} eV/A (oracle \
                         estimate {:.2e}), dense force (option A) - replay oracle {option_a:.3e} eV/A, \
                         |dE| {:.1e} Ha",
                        kept.kept,
                        kept.eigenpairs,
                        truth.estimate.unwrap() * to_ev,
                        (analytic.energy - truth.energy).abs()
                    );
                    assert!(error < GATE_ORACLE, "{error:.3e} eV/A");
                    assert!(
                        option_a > 1e2 * GATE_ORACLE,
                        "the gate does not discriminate: option A misses by {option_a:.3e} eV/A"
                    );
                    gated += 1;
                }
            }
        }
        assert!(gated > 0, "no truncation both dropped pairs and was gated");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The H2 chain on two cells of the PAW-LCAO supercell (the fixture of the supercell pins of
/// `molecular_paw_supercell.rs`, the smallest), its closed-shell reference and the four-orbital
/// models: the dense one and the double-factorized one at `truncation`.
fn supercell(
    ctx: &Context,
    truncations: &[f64],
) -> (
    MolecularIntegrals,
    MeanField,
    transform::Model,
    Vec<transform::Model>,
) {
    use paw_supercell_support::{cells_of, hydrogen_chain_cell};
    use std::sync::Arc;
    let setup = cells_of(ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
    let base = MolecularIntegrals::paw_supercell(ctx, Arc::new(setup), [2, 1, 1], None).unwrap();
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
    let spec = r#"{"orbitals": 4}"#;
    let dense = reference.active_model(&base, spec).unwrap();
    let models = truncations
        .iter()
        .map(|&truncation| {
            reference
                .active_model_with(&base, spec, Representation::DoubleFactorized { truncation })
                .unwrap()
        })
        .collect();
    (base, reference, dense, models)
}

/// G-F5 supercell, truncation 0: the analytic force of the PAW-LCAO supercell (per cell, Cartesian) of
/// a double-factorized model at a truncation of exactly 0 equals the dense force, on the
/// state-vector route (the Hartree-Fock determinant and the ADAPT state) and on the device route, to
/// `GATE_ZERO` Ha/Bohr. The process peak is read from the test binary (`/usr/bin/time -l`), and the
/// reserved peak of the context is printed.
#[test]
#[ignore = "slow: 123 s (104 s in the first run, measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test double_factorized_routes -- --ignored --exact --nocapture a_supercell_force_at_truncation_zero_equals_the_dense_force"]
fn a_supercell_force_at_truncation_zero_equals_the_dense_force() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let (base, reference, dense, zero) = supercell(&ctx, &[0.]);
        let zero = &zero[0];
        let dense_problem = problem_of(&base, &dense);
        let zero_problem = problem_of(&base, zero);
        let optimum = sequence(&base, &dense);
        for (label, sequence) in [
            ("determinant", (vec![], vec![])),
            ("ADAPT state", optimum.clone()),
        ] {
            let force = |model: &transform::Model, problem: &QuantumProblem| {
                let prepared = state_of(problem, &sequence);
                let psi = prepared.complex128().unwrap();
                let vector = response::gradient(
                    &base,
                    &reference,
                    model,
                    problem,
                    psi,
                    &response::Options::default(),
                )
                .unwrap();
                let measured = device(
                    &base,
                    &reference,
                    model,
                    &real_rdms(&base, problem, psi),
                    None,
                    false,
                );
                (vector, measured)
            };
            let ((dense_vector, dense_device), (zero_vector, zero_device)) =
                (force(&dense, &dense_problem), force(zero, &zero_problem));
            let vector = worst(
                dense_vector.gradient.as_slice(),
                zero_vector.gradient.as_slice(),
            );
            let measured = worst(
                dense_device.gradient.as_slice(),
                zero_device.gradient.as_slice(),
            );
            println!(
                "[G-F5 supercell] H2 chain (2,1,1) {label}: {} rows per cell, max |F_df0 - F_dense| \
                 state-vector {vector:.3e}, device {measured:.3e} Ha/Bohr; reserved peak {} bytes",
                dense_vector.gradient.as_slice().len(),
                ctx.memory_peak()
            );
            assert!(vector < GATE_ZERO, "{label}: {vector:.3e} Ha/Bohr");
            assert!(measured < GATE_ZERO, "{label}: {measured:.3e} Ha/Bohr");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The error of `result` as an `Unsupported` one whose message holds every word of `wording`.
fn refused(what: &str, result: Result<impl Sized, Error>, wording: &[&str]) -> String {
    let error = match result {
        Ok(_) => panic!("{what} must be refused"),
        Err(error) => error,
    };
    let message = error.to_string();
    println!("[G-F5 refusal] {what}: {error}");
    assert!(matches!(error, Error::Unsupported(_)), "{what}: {message}");
    for word in wording {
        assert!(message.contains(word), "{what} lacks {word:?}: {message}");
    }
    message
}

/// G-F5, `Eri::Translated`: a double-factorized model of a PAW-LCAO supercell that drops pairs
/// stores its Cholesky factors per translation orbit, whose derivative is not implemented. Every
/// force route refuses it by name (the state-vector, subspace and device routes), at a truncation
/// above 0 and at a replayed kept set that cuts, and so does the derivative's own entry point
/// (`Eri::fixed_pivot_plan`). A model over complex Bloch orbitals is refused at every truncation.
#[test]
fn a_double_factorized_supercell_that_drops_pairs_is_refused_by_name_on_every_route() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let (base, reference, _dense, models) = supercell(&ctx, &[1e-3]);
        let df = &models[0];
        let translated = base.eri().unwrap();
        refused(
            "Eri::fixed_pivot_plan of a supercell",
            translated.fixed_pivot_plan(),
            &["translation orbit", "supercell"],
        );
        let problem = problem_of(&base, df);
        let prepared = problem.prepare_state(&[], &[], true).unwrap();
        let psi = prepared.complex128().unwrap();
        let wording = ["double-factorized", "truncation", "Eri::Translated"];
        refused(
            "gradient",
            response::gradient(&base, &reference, df, &problem, psi, &Default::default()),
            &wording,
        );
        refused(
            "subspace_gradient",
            response::subspace_gradient(
                &base,
                &reference,
                df,
                &problem,
                psi,
                &SubspaceOptions {
                    weights: &[1.],
                    ansatz: None,
                    lagrangian: Default::default(),
                    internal: false,
                },
            ),
            &wording,
        );
        let densities = real_rdms(&base, &problem, psi);
        refused(
            "device_gradient",
            response::device_gradient(
                &base,
                &reference,
                df,
                &MeasuredDensities {
                    one: &densities.0,
                    two: &densities.1,
                    one_error: None,
                    two_error: None,
                },
                None,
                false,
            ),
            &wording,
        );
        // A replayed kept set that cuts, at a requested truncation of zero, is the same model.
        let replayed = reference
            .active_model_replaying(&base, r#"{"orbitals": 4}"#, &factorized(df).replay())
            .unwrap();
        refused(
            "gradient of a replayed cut",
            response::gradient(
                &base,
                &reference,
                &replayed,
                &problem,
                psi,
                &Default::default(),
            ),
            &wording,
        );
        // Complex Bloch orbitals: the Bloch model of a double-factorized representation.
        let (bloch, _momentum) = reference
            .bloch_model(
                &base,
                Some(r#"{"orbitals": 4}"#),
                Representation::DoubleFactorized { truncation: 0. },
            )
            .unwrap();
        let bloch_problem = bloch
            .problem(&ctx, "parity_reduced", true, false, true)
            .unwrap();
        let prepared = bloch_problem.prepare_state(&[], &[], true).unwrap();
        refused(
            "gradient of a Bloch model",
            response::gradient(
                &base,
                &reference,
                &bloch,
                &bloch_problem,
                prepared.complex128().unwrap(),
                &Default::default(),
            ),
            &["double-factorized", "complex Bloch orbitals"],
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// G-F5, a packed tensor: the Coulomb table of the all-pairs `Eri::Packed` has no Cholesky factors
/// to factorize twice and no pivots to differentiate; both refuse it by name.
#[test]
fn a_packed_coulomb_table_has_no_double_factorization_and_no_pivots() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    {
        // Two orbitals: three pairs, six distinct pair-pair integrals of a positive matrix.
        let values = ctx.copy_slice(&[1., 0.2, 0.1, 0.8, 0.05, 0.6]).unwrap();
        let packed = Eri::Packed { m: 2, values };
        let orbitals = nalgebra::DMatrix::<C64>::identity(2, 2);
        refused(
            "DoubleFactorized::from_eri of a packed table",
            DoubleFactorized::from_eri(&ctx, &packed, &orbitals, 1e-3, None),
            &["packed", "double-factorized"],
        );
        refused(
            "Eri::fixed_pivot_plan of a packed table",
            packed.fixed_pivot_plan(),
            &["packed"],
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// G-F5, a spinor reference: a spatial active space, hence a double-factorized model, does not
/// exist for a generalized (spinor) Hartree-Fock reference; the request is refused by name before
/// any force is asked, and so a force on a double-factorized spinor model cannot be reached.
#[test]
fn a_spinor_reference_has_no_double_factorized_model() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let reference = solve(&base, Method::Hf("ghf"), [1, 1]);
        let error = reference
            .active_model_with(
                &base,
                r#"{"orbitals": 4}"#,
                Representation::DoubleFactorized { truncation: 1e-3 },
            )
            .err()
            .expect("a spinor reference has no spatial active space");
        println!("[G-F5 refusal] double-factorized model on a spinor reference: {error}");
        assert!(error.to_string().contains("GHF spinors"), "{error}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// G-F5, a Z2-tapered register: the force reads the state through the untapered density matrices,
/// so a tapered problem of a double-factorized model is refused by name (an `Invalid` error naming
/// the tapered register) on the state-vector and the subspace route; the device route reads
/// measured densities and has no register.
#[test]
fn a_z2_tapered_register_is_refused_for_a_double_factorized_force() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let reference = solve(&base, Method::Hf("rhf"), [1, 1]);
        let (_, df) = pair(&base, &reference, r#"{"orbitals": 2}"#, 1e-3);
        let mut problem = problem_of(&base, &df);
        problem.taper().unwrap();
        assert!(problem.taper.is_some());
        let prepared = problem.prepare_state(&[], &[], true).unwrap();
        let psi = prepared.complex128().unwrap();
        let invalid = |what: &str, result: Result<response::Gradient, Error>| {
            let error = result
                .err()
                .unwrap_or_else(|| panic!("{what} must be refused"));
            println!("[G-F5 refusal] {what}: {error}");
            assert!(matches!(error, Error::Invalid(_)), "{what}: {error}");
            assert!(error.to_string().contains("Z2-tapered"), "{what}: {error}");
        };
        invalid(
            "gradient",
            response::gradient(&base, &reference, &df, &problem, psi, &Default::default()),
        );
        invalid(
            "subspace_gradient",
            response::subspace_gradient(
                &base,
                &reference,
                &df,
                &problem,
                psi,
                &SubspaceOptions {
                    weights: &[1.],
                    ansatz: None,
                    lagrangian: Default::default(),
                    internal: false,
                },
            ),
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
