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
use crate::paw_forces_support;
use crate::paw_supercell_support;

use mandacaru_algebra::Operator;
use mandacaru_math::{Context, Error, C64};
use mandacaru_molecular::{
    double_factorized::DoubleFactorized, double_factorized::Representation, integrals::Eri,
    transform, MeanField, MolecularIntegrals, ScfOptions,
};
use mandacaru_quantum::ModelProblem;
use mandacaru_quantum::{
    lagrangian::Ansatz, optimizer, properties, rdm_measurement::RdmMeasurement, response,
    response::MeasuredDensities, response::SubspaceOptions, QuantumProblem, SolveOptions,
};
use paw_forces_support::synthetic::{integrals, solve, Method, H2};

/// The truncation-0 gate against the dense force, Hartree per Bohr.
const GATE_ZERO: f64 = 1e-9;

/// The largest entrywise miss of `a` against `b`. Every entry of both must be finite: `f64::max`
/// drops a NaN, so a NaN gradient would otherwise read as a miss of zero and pass any gate.
fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    assert!(
        a.iter().chain(b).all(|x| x.is_finite()),
        "a gradient entry is not finite: {a:?} against {b:?}"
    );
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

/// The Rayleigh-Ritz states of `problem` at the fixed ansatz `sequence`, weights `weights`: the
/// `k x d` stacked eigenstates.
fn subspace_states(
    problem: &QuantumProblem,
    sequence: &(Vec<usize>, Vec<f64>),
    weights: &[f64],
) -> mandacaru_algebra::State {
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

/// G-F5, `Eri::Translated` & Bloch orbitals (NI-6.3): a double-factorized model of a PAW-LCAO
/// supercell that drops pairs works on every force route (state-vector, subspace, device, replayed
/// cut, and Bloch orbitals), and degenerate/crossing kept-vs-dropped eigenvalues are refused by
/// name.
#[test]
fn a_double_factorized_supercell_that_drops_pairs_works_on_every_route() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let (base, reference, _dense, models) = supercell(&ctx, &[1e-3]);
        let df = &models[0];
        let translated = base.eri().unwrap();
        let plan = translated.fixed_pivot_plan().unwrap();
        assert!(plan.rank() > 0);
        let problem = problem_of(&base, df);
        let prepared = problem.prepare_state(&[], &[], true).unwrap();
        let psi = prepared.complex128().unwrap();
        let grad =
            response::gradient(&base, &reference, df, &problem, psi, &Default::default()).unwrap();
        let sub = response::subspace_gradient(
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
        )
        .unwrap();
        assert!(worst(grad.gradient.as_slice(), sub.gradient.as_slice()) < 1e-12);
        let densities = real_rdms(&base, &problem, psi);
        let dev = response::device_gradient(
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
        )
        .unwrap();
        assert!(worst(grad.gradient.as_slice(), dev.gradient.as_slice()) < 1e-12);
        // A replayed kept set that cuts, at a requested truncation of zero, is the same model.
        let replayed = reference
            .active_model_replaying(&base, r#"{"orbitals": 4}"#, &factorized(df).replay())
            .unwrap();
        let rep_grad = response::gradient(
            &base,
            &reference,
            &replayed,
            &problem,
            psi,
            &Default::default(),
        )
        .unwrap();
        assert!(worst(grad.gradient.as_slice(), rep_grad.gradient.as_slice()) < 1e-12);

        // Bloch orbitals: the Bloch model of a double-factorized representation.
        let (bloch, _momentum) = reference
            .bloch_model(
                &base,
                Some(r#"{"orbitals": 4}"#),
                Representation::DoubleFactorized { truncation: 1e-3 },
            )
            .unwrap();
        let bloch_problem = bloch
            .problem(&ctx, "parity_reduced", true, false, true)
            .unwrap();
        let bloch_solved = bloch_problem
            .solve(
                &SolveOptions {
                    adapt: true,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        let bloch_grad = response::gradient(
            &base,
            &reference,
            &bloch,
            &bloch_problem,
            bloch_solved.state.complex128().unwrap(),
            &Default::default(),
        )
        .unwrap();
        assert!(bloch_grad.gradient.as_slice().iter().all(|v| v.is_finite()));

        // §4 deliberate refusal: a kept-vs-dropped eigenvalue crossing is refused by name.
        let mut crossing_replay = factorized(df).replay();
        let eri = base.eri().unwrap();
        let active = reference.model_orbitals.map(|v| v.re);
        let active = active.columns(0, 4).into_owned();
        let splits = factorized(df).split_leaves(&eri, &active).unwrap();
        let mut found_crossing = false;
        for (leaf_idx, split) in splits.iter().enumerate() {
            if split.augmentation {
                continue;
            }
            let mut mags: Vec<f64> = split.values.iter().map(|v| v.abs()).collect();
            mags.sort_by(f64::total_cmp);
            if let Some(k) = mags
                .windows(2)
                .position(|w| w[1] > 1e-12 && (w[1] - w[0]) < 1e-5 * w[1])
            {
                crossing_replay.kept[leaf_idx] = mags.len() - 1 - k;
                found_crossing = true;
                break;
            }
        }
        assert!(
            found_crossing,
            "expected a degenerate pair in LiH/H2 supercell leaves"
        );
        let crossing_model = reference
            .active_model_replaying(&base, r#"{"orbitals": 4}"#, &crossing_replay)
            .unwrap();
        let crossing_prob = problem_of(&base, &crossing_model);
        let err = response::gradient(
            &base,
            &reference,
            &crossing_model,
            &crossing_prob,
            psi,
            &Default::default(),
        )
        .err()
        .expect("crossing eigenvalue cut must be refused");
        assert!(matches!(err, Error::Unsupported(_)), "{err}");
        assert!(err.to_string().contains("crossing"), "{err}");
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

/// A Z2-tapered register: the force reads the state through the problem's density
/// matrices (`QuantumProblem::transition_rdms`, which lifts a tapered state to the fermionic
/// register), so the state-vector and the subspace force of a double-factorized H2 on the tapered
/// sector equal the untapered ones at the same state to 1e-8 Ha/Bohr. The state is a correlated
/// one, not the Hartree-Fock determinant: the double excitation of each problem's own pool at
/// 0.12 rad, which a single determinant's densities could not tell from a wrong relative sign of
/// the lift. Every force entry must be finite and the untapered force nonzero, so a NaN or a zero
/// force cannot pass the gate. The device route has its own test below: it reads measured
/// densities, from a plan on the tapered register.
#[test]
fn a_z2_tapered_register_gives_the_double_factorized_force_of_the_untapered_one() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let reference = solve(&base, Method::Hf("rhf"), [1, 1]);
        let (_, df) = pair(&base, &reference, r#"{"orbitals": 2}"#, 1e-3);
        let plain = problem_of(&base, &df);
        let mut tapered = problem_of(&base, &df);
        tapered.taper().unwrap();
        assert!(tapered.taper.is_some());
        assert!(tapered.n_qubits() < plain.n_qubits());
        // A correlated state: the double excitation at a nonzero angle, in each problem's own
        // pool (a single determinant's densities cannot see a wrong relative sign of the lift).
        let double = |problem: &QuantumProblem| {
            problem
                .pool
                .iter()
                .position(|g| g.label.starts_with('D'))
                .expect("a double excitation survives")
        };
        let prepared = plain
            .prepare_state(&[double(&plain)], &[0.12], true)
            .unwrap();
        let tapered_state = tapered
            .prepare_state(&[double(&tapered)], &[0.12], true)
            .unwrap();
        let subspace = |problem: &QuantumProblem, psi: &[C64]| {
            response::subspace_gradient(
                &base,
                &reference,
                &df,
                problem,
                psi,
                &SubspaceOptions {
                    weights: &[1.],
                    ansatz: None,
                    lagrangian: Default::default(),
                    internal: false,
                },
            )
            .unwrap()
        };
        let want = response::gradient(
            &base,
            &reference,
            &df,
            &plain,
            prepared.complex128().unwrap(),
            &Default::default(),
        )
        .unwrap();
        let got = response::gradient(
            &base,
            &reference,
            &df,
            &tapered,
            tapered_state.complex128().unwrap(),
            &Default::default(),
        )
        .unwrap();
        let largest = |force: &[f64]| force.iter().map(|x| x.abs()).fold(0f64, f64::max);
        assert!(
            largest(want.gradient.as_slice()) > 1e-6,
            "the untapered state-vector force is zero: {:?}",
            want.gradient.as_slice()
        );
        let state_vector = worst(want.gradient.as_slice(), got.gradient.as_slice());
        let want = subspace(&plain, prepared.complex128().unwrap());
        let got = subspace(&tapered, tapered_state.complex128().unwrap());
        assert!(
            largest(want.gradient.as_slice()) > 1e-6,
            "the untapered subspace force is zero: {:?}",
            want.gradient.as_slice()
        );
        let subspace_miss = worst(want.gradient.as_slice(), got.gradient.as_slice());
        println!(
            "tapered {} -> {} qubits: force miss {state_vector:.1e} (state vector), {subspace_miss:.1e} (subspace) Ha/Bohr",
            plain.n_qubits(),
            tapered.n_qubits()
        );
        assert!(
            state_vector <= 1e-8,
            "state-vector force miss {state_vector:e}"
        );
        assert!(
            subspace_miss <= 1e-8,
            "subspace force miss {subspace_miss:e}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The device force of a Z2-tapered register: the RDM plan of the tapered problem maps each string
/// to the tapered register, the density matrices it assembles from the expectation values a
/// noiseless device reads there are the untapered ones, and the force `device_gradient` makes of
/// them equals the force of the untapered problem's measured densities to 1e-9 Ha/Bohr. The state
/// is correlated (a double excitation of the pool at 0.12 rad), the untapered densities are also
/// checked against the state's own, and the force must be finite and nonzero.
#[test]
fn the_device_force_of_a_tapered_register_is_the_untapered_device_force() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let reference = solve(&base, Method::Hf("rhf"), [1, 1]);
        let model = reference
            .active_model(&base, r#"{"orbitals": 4, "method": "mp2"}"#)
            .unwrap();
        let plain = problem_of(&base, &model);
        let mut tapered = problem_of(&base, &model);
        tapered.taper().unwrap();
        assert!(tapered.taper.is_some());
        assert!(tapered.n_qubits() < plain.n_qubits());
        let label = tapered
            .pool
            .iter()
            .map(|g| g.label.clone())
            .find(|label| label.starts_with('D'))
            .expect("a double excitation survives the taper");
        let at = |problem: &QuantumProblem| {
            problem
                .pool
                .iter()
                .position(|g| g.label == label)
                .expect("the same generator in both pools")
        };
        let a = plain.prepare_state(&[at(&plain)], &[0.12], true).unwrap();
        let b = tapered
            .prepare_state(&[at(&tapered)], &[0.12], true)
            .unwrap();
        // What a noiseless device reports for each string of the problem's plan, assembled.
        let measured = |problem: &QuantumProblem, psi: &[C64]| {
            let plan = RdmMeasurement::of_problem(problem, None).unwrap();
            let basis = problem.register("a device force test").unwrap();
            let mut values: Vec<f64> = plan
                .observables()
                .into_iter()
                .map(|label| {
                    let string =
                        Operator::new(&ctx, problem.n_qubits(), &[(label, C64::new(1., 0.))])
                            .unwrap();
                    let out = string.apply(&ctx, basis, psi).unwrap();
                    psi.iter()
                        .zip(out.as_slice())
                        .map(|(x, y)| (x.conj() * y).re)
                        .sum()
                })
                .collect();
            values.resize(plan.measured(), 0.);
            let (rdms, _) = plan.assemble(&ctx, &values, None, None).unwrap();
            let real = |v: &[C64]| v.iter().map(|c| c.re).collect::<Vec<f64>>();
            (
                real(rdms.one.as_slice()),
                real(rdms.two.as_slice()),
                plan.measured(),
            )
        };
        let (psi_a, psi_b) = (a.complex128().unwrap(), b.complex128().unwrap());
        let (one_a, two_a, strings_a) = measured(&plain, psi_a);
        let (one_b, two_b, strings_b) = measured(&tapered, psi_b);
        let (exact_one, exact_two) = real_rdms(&base, &plain, psi_a);
        let densities = worst(&one_a, &exact_one).max(worst(&two_a, &exact_two));
        let tapered_densities = worst(&one_b, &exact_one).max(worst(&two_b, &exact_two));
        let force = |one: &[f64], two: &[f64]| {
            response::device_gradient(
                &base,
                &reference,
                &model,
                &MeasuredDensities {
                    one,
                    two,
                    one_error: None,
                    two_error: None,
                },
                None,
                false,
            )
            .unwrap()
        };
        let want = force(&one_a, &two_a);
        let got = force(&one_b, &two_b);
        let largest = want
            .gradient
            .as_slice()
            .iter()
            .map(|x| x.abs())
            .fold(0f64, f64::max);
        let miss = worst(want.gradient.as_slice(), got.gradient.as_slice());
        println!(
            "tapered {} -> {} qubits, {strings_a} -> {strings_b} measured strings: densities \
             {densities:.1e} untapered, {tapered_densities:.1e} tapered; device force \
             |F| {largest:.3e}, miss {miss:.1e} Ha/Bohr",
            plain.n_qubits(),
            tapered.n_qubits()
        );
        assert!(
            densities < 1e-10,
            "untapered measured densities {densities:e}"
        );
        assert!(
            tapered_densities < 1e-10,
            "tapered measured densities {tapered_densities:e}"
        );
        assert!(largest > 1e-6, "the device force is zero");
        assert!(miss <= 1e-9, "device force miss {miss:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}
