//! The analytic variational force of a double-factorized model on every route that has it
//! (FF-5, gates G-F5 and the route gates).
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

/// The unrestricted fixture: the doublet H3 with three active orbitals.
fn doublet() -> (Context, [[f64; 3]; 3]) {
    (Context::new(Some(2), 1 << 30).unwrap(), H3)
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
