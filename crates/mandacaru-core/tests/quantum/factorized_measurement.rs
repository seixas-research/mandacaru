//! The factorized (`O(M)` basis-rotation) measurement on H2 and LiH models built here from their
//! real-space integrals (minimal numerical orbitals; LiH with a frozen core and the other two
//! orbitals active).
//!
//! The Givens rotations of every basis pin the generator order and phase, through the energy of
//! the measured circuits against the commuting-group measurement of the same Hamiltonian.
use mandacaru_algebra::{Basis, Operator};
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid, C64};
use mandacaru_molecular::{transform::Model, MolecularIntegrals};
use mandacaru_quantum::ModelProblem;
use mandacaru_quantum::{
    execution::CircuitExecution, execution::Request, execution::Response,
    factorized_measurement::basis_rotation, factorized_measurement::diagonal_observable,
    factorized_measurement::givens_decomposition, factorized_measurement::givens_generator,
    factorized_measurement::FactorizedMeasurement, solver::Execution, QuantumProblem, Space,
};
use std::collections::BTreeMap;

/// The angles of the first three pool generators of the state the energies are measured on.
const THETAS: [f64; 3] = [0.2, -0.15, 0.1];

fn context() -> Context {
    Context::new(Some(1), 256 << 20).unwrap()
}
/// `"H2"` (0.74 Angstrom, two orbitals) or `"LiH"` (1.595 Angstrom, frozen 1s core, the other
/// orbitals active, one electron pair active), real integrals on the grid.
fn model(ctx: &Context, name: &str) -> Model {
    let centre = 4.2;
    let half = if name == "H2" { 0.37 } else { 0.7975 };
    let geometry = Geometry::new(
        vec![if name == "H2" { 1 } else { 3 }, 1],
        vec![
            [centre, centre, centre - half],
            [centre, centre, centre + half],
        ],
        [[8.4, 0., 0.], [0., 8.4, 0.], [0., 0., 8.4]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.35 / 0.529177210903; 3], false, false).unwrap();
    let integrals = MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        crate::basis_specs::NAO_SZ,
        "spectral",
        None,
    )
    .unwrap();
    let electrons = if name == "H2" { 1 } else { 2 };
    let reference = integrals
        .mean_field("rhf", [electrons, electrons], &Default::default())
        .unwrap();
    let model = reference.model(&integrals).unwrap();
    drop(reference);
    if name == "H2" {
        std::sync::Arc::try_unwrap(model).unwrap_or_else(|_| panic!("the model is shared"))
    } else {
        let active: Vec<usize> = (1..model.m.min(5)).collect();
        model.reduce(ctx, &[0], &active).unwrap()
    }
}
fn operator_terms(operator: &Operator) -> BTreeMap<String, (f64, f64)> {
    operator
        .labels()
        .into_iter()
        .map(|(label, c)| (label, (c.re, c.im)))
        .collect()
}

#[test]
fn givens_generators_are_the_pair_of_commuting_strings_of_two_neighbor_modes() {
    for n in [2usize, 4, 8] {
        for p in 0..n - 1 {
            let label = |first: char, second: char| {
                (0..n)
                    .map(|k| match k {
                        k if k == p => first,
                        k if k == p + 1 => second,
                        _ => 'I',
                    })
                    .collect::<String>()
            };
            // a^dag_p a_{p+1} - a^dag_{p+1} a_p = (i/2) (X_p Y_{p+1} - Y_p X_{p+1}) under
            // Jordan-Wigner; the two strings anticommute at both sites, so they commute.
            assert_eq!(
                givens_generator(n, p).unwrap(),
                [(label('X', 'Y'), 0.5), (label('Y', 'X'), -0.5)]
            );
        }
    }
    assert!(givens_generator::<f64>(4, 3).is_err());
}

#[test]
fn rotations_and_signs_rebuild_each_orthogonal_orbital_rotation() {
    for n in [2usize, 4, 6] {
        // A deterministic orthogonal matrix (the Q of a QR factorization), one of each handedness.
        let q = nalgebra::DMatrix::from_fn(n, n, |i, j| ((3 * i + 5 * j + i * j + 1) as f64).sin())
            .qr()
            .q();
        for flip in [1., -1.] {
            let mut orthogonal = q.clone();
            orthogonal.row_mut(0).scale_mut(flip);
            let orbitals: Vec<f64> = orthogonal.transpose().iter().copied().collect();
            let (rotations, signs) = givens_decomposition(&orbitals, n, 1e-12).unwrap();
            assert!(rotations.len() <= n * (n - 1) / 2);
            assert!(signs.iter().all(|s| (s.abs() - 1.).abs() < 1e-10));
            // U = G_1(-theta_1) ... G_K(-theta_K) D, with G_p(theta) = [[cos, sin], [-sin, cos]]
            // on rows (p, p + 1).
            let mut rebuilt = nalgebra::DMatrix::<f64>::identity(n, n);
            for &(p, theta) in &rotations {
                let mut g = nalgebra::DMatrix::<f64>::identity(n, n);
                let (s, c) = (-theta).sin_cos();
                g[(p, p)] = c;
                g[(p, p + 1)] = s;
                g[(p + 1, p)] = -s;
                g[(p + 1, p + 1)] = c;
                rebuilt *= g;
            }
            rebuilt *= nalgebra::DMatrix::from_diagonal(&nalgebra::DVector::from_vec(signs));
            assert!(
                (rebuilt - &orthogonal).abs().max() < 1e-10,
                "n = {n}, flip = {flip}"
            );
            // The circuit is the elimination order as it comes: the angles, twice each (the two
            // strings of a generator carry +-theta / 2).
            let (rotations, _) = givens_decomposition(&orbitals, n, 1e-12).unwrap();
            let circuit = basis_rotation(&orbitals, n).unwrap();
            assert_eq!(circuit.len(), 2 * rotations.len());
            for (k, (_p, theta)) in rotations.iter().enumerate() {
                assert!((circuit[2 * k].1 - 0.5 * theta).abs() < 1e-12);
                assert!((circuit[2 * k + 1].1 + 0.5 * theta).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn the_decomposition_refuses_a_matrix_that_is_not_orthogonal() {
    assert!(givens_decomposition(&[1., 1., 0., 1.], 2, 1e-12).is_err());
    assert!(givens_decomposition(&[1., 0., 0.], 2, 1e-12).is_err());
}

#[test]
fn diagonal_observables_are_the_squared_occupation_sums() {
    // (c . n)^2 on every occupation pattern, against the Z-string expansion.
    let c = [0.7, -0.4, 0.25];
    for (square, weight) in [(false, 1.3), (true, -0.6)] {
        let terms = diagonal_observable(&c, weight, square);
        for pattern in 0..8usize {
            let occupied: Vec<f64> = (0..3)
                .map(|k| f64::from(((pattern >> (2 - k)) & 1) as u8))
                .collect();
            let sum: f64 = c.iter().zip(&occupied).map(|(c, n)| c * n).sum();
            let want = weight * if square { sum * sum } else { sum };
            let got: f64 = terms
                .iter()
                .map(|(label, v)| {
                    v * label
                        .chars()
                        .zip(&occupied)
                        .map(|(ch, n)| if ch == 'Z' { 1. - 2. * n } else { 1. })
                        .product::<f64>()
                })
                .sum();
            assert!(
                (got - want).abs() < 1e-13,
                "{pattern} {square}: {got} against {want}"
            );
        }
        assert!(terms
            .iter()
            .all(|(label, _)| label.chars().all(|c| c == 'I' || c == 'Z')));
    }
}

#[test]
fn the_plan_of_a_model_is_one_diagonal_measurement_per_leaf_and_one_for_the_one_body_term() {
    for name in ["H2", "LiH"] {
        let ctx = context();
        let plan = model(&ctx, name)
            .factorized_measurement::<f64>(&ctx)
            .unwrap();
        assert_eq!(plan.measurement_bases(), plan.bases.len());
        assert!(plan.bases.len() >= 2, "{name}: a one-body basis and a leaf");
        assert!(plan.truncation_error < 1e-8, "{name}");
        for basis in &plan.bases {
            // Each basis is diagonal after its rotation, and every rotation is a pair of
            // opposite half angles (the two strings of one Givens generator).
            assert!(basis
                .observable
                .labels()
                .iter()
                .all(|(label, _)| label.chars().all(|c| c == 'I' || c == 'Z')));
            assert_eq!(basis.rotation.len() % 2, 0);
            for pair in basis.rotation.chunks(2) {
                assert!((pair[0].1 + pair[1].1).abs() < 1e-12, "{name}");
            }
        }
    }
}

#[test]
fn complex_spin_free_integrals_and_a_tensor_without_pair_symmetry_are_refused() {
    let ctx = context();
    let mut complex = model(&ctx, "H2");
    complex.one.as_mut_slice()[0].im = 0.1;
    // The same kind as the spin-free plan's own refusal of a complex part (`ValueError` in Python).
    let refusal = complex.factorized_measurement::<f64>(&ctx).err().unwrap();
    assert!(
        matches!(refusal, mandacaru_math::Error::Invalid(_)),
        "{refusal}"
    );
    // A tensor of the model's own values with one element moved, kept dense as given.
    let base = model(&ctx, "H2");
    let mut two = base.dense_two(&ctx, "the copy").unwrap().to_vec();
    two[1].re += 0.3;
    let asymmetric = Model::new(
        &ctx,
        base.m,
        base.particles,
        ctx.copy_slice(base.one.as_slice()).unwrap(),
        ctx.copy_slice(&two).unwrap(),
        base.constant,
        false,
    )
    .unwrap();
    assert!(asymmetric.factorized_measurement::<f64>(&ctx).is_err());
}

/// What a device was asked: executor calls (one per measurement) and circuits (one per request).
#[derive(Default)]
struct Asked {
    calls: std::cell::Cell<usize>,
    circuits: std::cell::Cell<usize>,
}

/// A state-vector device: prepares `|reference>` and applies `exp(i angle P)` for each rotation,
/// once per request of a batch.
fn device<'a>(
    ctx: &'a Context,
    problem: &'a QuantumProblem,
    asked: &'a Asked,
) -> impl FnMut(&[Request]) -> mandacaru_math::Result<Response> + 'a {
    let n = problem.hamiltonian.n;
    move |requests: &[Request]| {
        asked.calls.set(asked.calls.get() + 1);
        asked.circuits.set(asked.circuits.get() + requests.len());
        let basis = Basis::register(ctx, n)?;
        let mut states = Vec::new();
        for request in requests {
            let mut state = ctx.allocate::<C64>(basis.len())?;
            state.as_mut_slice()[problem.register_reference() as usize] = C64::new(1., 0.);
            for (label, angle) in request.labels.iter().zip(&request.angles) {
                let pauli = Operator::new(ctx, n, &[(label.clone(), C64::new(1., 0.))])?;
                let acted = pauli.apply(ctx, &basis, state.as_slice())?;
                let (cos, sin) = (angle.cos(), angle.sin());
                for (s, a) in state.as_mut_slice().iter_mut().zip(acted.as_slice()) {
                    *s = *s * cos + C64::new(0., sin) * a;
                }
            }
            states.push(state);
        }
        Ok(Response::States(states))
    }
}

/// `<observable_b>` of each basis on the state of the first three pool generators at `THETAS`,
/// measured on the state-vector device.
fn basis_values(ctx: &Context, problem: &QuantumProblem) -> Vec<f64> {
    let mut labels = Vec::new();
    let mut angles = Vec::new();
    for (k, theta) in THETAS.iter().enumerate() {
        for (label, (_re, im)) in operator_terms(&problem.pool[k].operator) {
            labels.push(label);
            angles.push(theta * im);
        }
    }
    let asked = Asked::default();
    let mut call = device(ctx, problem, &asked);
    let basis = Basis::register(ctx, problem.hamiltonian.n).unwrap();
    problem
        .factorized
        .as_ref()
        .unwrap()
        .bases
        .iter()
        .map(|b| {
            let (mut labels, mut angles) = (labels.clone(), angles.clone());
            for (label, angle) in &b.rotation {
                labels.push(label.clone());
                angles.push(*angle);
            }
            let request = Request {
                labels,
                angles,
                observables: Vec::new(),
                priced: 0,
            };
            let Response::States(mut states) = call(&[request]).unwrap() else {
                panic!()
            };
            let state = states.remove(0);
            let acted = b.observable.apply(ctx, &basis, state.as_slice()).unwrap();
            state
                .as_slice()
                .iter()
                .zip(acted.as_slice())
                .map(|(s, a)| (s.conj() * a).re)
                .sum()
        })
        .collect()
}

fn problem_of(ctx: &Context, model: &Model, factorized: bool) -> QuantumProblem {
    let mut problem = model
        .problem(ctx, "jordan_wigner", false, false, true)
        .unwrap();
    if factorized {
        problem
            .factorize(model.factorized_measurement(ctx).unwrap())
            .unwrap();
    }
    problem
}

#[test]
fn factorized_energy_equals_the_exact_energy_and_the_commuting_path() {
    // Leaf truncation of the energy.
    for (name, truncation) in [("H2", 1e-12), ("LiH", 1e-10)] {
        let ctx = context();
        let model = model(&ctx, name);
        let thetas = THETAS.to_vec();
        let qwc = problem_of(&ctx, &model, false);
        let plan = problem_of(&ctx, &model, true);
        // The state is the first three pool generators, the same in both problems.
        for k in 0..THETAS.len() {
            assert_eq!(
                operator_terms(&plan.pool[k].operator),
                operator_terms(&qwc.pool[k].operator),
                "{name}: generator {k}"
            );
        }
        let indices = [0usize, 1, 2];
        // The device applies the ansatz as one Pauli rotation after another.
        let exact = qwc.evaluate(&indices, &thetas, true).unwrap().energy;

        let qwc_asked = Asked::default();
        let mut call = device(&ctx, &qwc, &qwc_asked);
        let mut execution = CircuitExecution::new(&mut call);
        let commuting = execution.evaluate(&qwc, &indices, &thetas, true).unwrap();
        assert!((commuting.energy - exact).abs() < 1e-10, "{name}");

        let plan_asked = Asked::default();
        let mut call = device(&ctx, &plan, &plan_asked);
        let mut execution = CircuitExecution::new(&mut call);
        let one_energy = execution
            .evaluate(&plan, &indices, &thetas, false)
            .unwrap()
            .energy;
        // One energy is one executor call carrying a circuit per basis.
        assert_eq!(plan_asked.calls.get(), 1);
        assert_eq!(
            plan_asked.circuits.get(),
            plan.factorized.as_ref().unwrap().measurement_bases()
        );
        // The plan keeps every small term of every leaf: the measured basis values add up to the
        // energy of the one-energy call.
        let per_basis = basis_values(&ctx, &plan);
        assert_eq!(
            per_basis.len(),
            plan.factorized.as_ref().unwrap().bases.len()
        );
        assert!(
            (one_energy
                - per_basis.iter().sum::<f64>()
                - plan.factorized.as_ref().unwrap().constant)
                .abs()
                < 1e-12
        );
        assert!(
            (one_energy - exact).abs() < truncation,
            "{name}: {one_energy} against {exact}"
        );
        assert!((one_energy - commuting.energy).abs() < truncation, "{name}");

        // The parameter-shift gradient shifts the ansatz angles only, in the same measurement.
        let derived = execution.evaluate(&plan, &indices, &thetas, true).unwrap();
        for (a, b) in derived.gradient.iter().zip(&commuting.gradient) {
            assert!((a - b).abs() < 1e-6, "{name}: {a} against {b}");
        }
        assert!((derived.energy - one_energy).abs() < 1e-12);
    }
}

#[test]
fn a_register_free_problem_gets_expectations_per_basis_and_no_state() {
    let ctx = context();
    let model = model(&ctx, "LiH");
    let mut plan = model
        .problem_in(
            &ctx,
            "jordan_wigner",
            Space::Pauli {
                number_conserving: true,
            },
            false,
            true,
        )
        .unwrap();
    plan.factorize(model.factorized_measurement(&ctx).unwrap())
        .unwrap();
    assert!(plan.is_register_free());
    let measured = plan.factorized.as_ref().unwrap();
    // Every basis observable is diagonal: the executor is asked for Z strings only.
    let mut asked = Vec::new();
    let mut calls = 0;
    let mut call = |requests: &[Request]| {
        calls += 1;
        for request in requests {
            asked.push((request.labels.len(), request.observables.clone()));
        }
        Ok(Response::Expectations(
            requests
                .iter()
                .map(|r| vec![0.25; r.observables.len()])
                .collect(),
        ))
    };
    let mut execution = CircuitExecution::new(&mut call);
    let energy = execution
        .evaluate(&plan, &[0], &[0.1], false)
        .unwrap()
        .energy;
    assert_eq!(asked.len(), measured.measurement_bases());
    assert_eq!(calls, 1, "the bases of one energy ride in one call");
    for ((rotation_and_ansatz, observables), basis) in asked.iter().zip(&measured.bases) {
        assert!(*rotation_and_ansatz >= basis.rotation.len());
        assert!(observables
            .iter()
            .all(|l| l.chars().all(|c| c == 'Z' || c == 'I')));
    }
    // A flat <Z...> = 0.25 landscape: the energy is the constant plus the weighted sums.
    let by_hand: f64 = measured.constant
        + measured
            .bases
            .iter()
            .map(|b| {
                b.observable
                    .labels()
                    .iter()
                    .map(|(label, c)| {
                        c.re * if label.chars().all(|c| c == 'I') {
                            1.
                        } else {
                            0.25
                        }
                    })
                    .sum::<f64>()
            })
            .sum::<f64>();
    assert!((energy - by_hand).abs() < 1e-12);
}

#[test]
fn factorizing_maps_across_encodings_taper_and_hva_and_refuses_wrong_width() {
    let ctx = context();
    let model = model(&ctx, "H2");
    let plan = || model.factorized_measurement(&ctx).unwrap();
    for mapping in ["jordan_wigner", "parity", "parity_reduced", "bravyi_kitaev"] {
        let mut prob = model.problem(&ctx, mapping, false, false, true).unwrap();
        prob.factorize(plan()).unwrap();
    }
    let mut tapered = model
        .problem(&ctx, "jordan_wigner", false, false, true)
        .unwrap();
    tapered.taper().unwrap();
    tapered.factorize(plan()).unwrap();
    let mut factorized = model
        .problem(&ctx, "jordan_wigner", false, false, true)
        .unwrap();
    factorized.factorize(plan()).unwrap();
    factorized.taper().unwrap();
    // A plan of another register width is still refused.
    let two_orbitals = FactorizedMeasurement::from_integrals(&ctx, 1, &[0.3], &[0.1], 0.).unwrap();
    let mut wide = model
        .problem(&ctx, "jordan_wigner", false, false, true)
        .unwrap();
    assert!(wide.factorize(two_orbitals).is_err());
}

#[test]
fn factorized_energy_matches_exact_across_encodings_taper_and_hva() {
    for (name, truncation) in [("H2", 1e-12), ("LiH", 1e-10)] {
        let ctx = context();
        let model = model(&ctx, name);
        let thetas = THETAS.to_vec();
        let indices = [0usize, 1, 2];

        for mapping in ["jordan_wigner", "parity", "parity_reduced", "bravyi_kitaev"] {
            let mut prob = model.problem(&ctx, mapping, false, false, true).unwrap();
            prob.factorize(model.factorized_measurement(&ctx).unwrap())
                .unwrap();
            let exact = prob.evaluate(&indices, &thetas, true).unwrap().energy;
            let asked = Asked::default();
            let mut call = device(&ctx, &prob, &asked);
            let mut execution = CircuitExecution::new(&mut call);
            let measured = execution.evaluate(&prob, &indices, &thetas, false).unwrap();
            assert!(
                (measured.energy - exact).abs() < truncation,
                "{name} {mapping}: measured {} vs exact {}",
                measured.energy,
                exact
            );
        }

        // Tapered (factorize before taper, and factorize after taper).
        for factorize_first in [true, false] {
            let mut prob = model
                .problem(&ctx, "jordan_wigner", false, false, true)
                .unwrap();
            if factorize_first {
                prob.factorize(model.factorized_measurement(&ctx).unwrap())
                    .unwrap();
                prob.taper().unwrap();
            } else {
                prob.taper().unwrap();
                prob.factorize(model.factorized_measurement(&ctx).unwrap())
                    .unwrap();
            }
            let tap_indices: Vec<usize> = (0..prob.pool.len().min(3)).collect();
            let tap_thetas: Vec<f64> = THETAS.iter().copied().take(tap_indices.len()).collect();
            let exact = prob
                .evaluate(&tap_indices, &tap_thetas, true)
                .unwrap()
                .energy;
            let asked = Asked::default();
            let mut call = device(&ctx, &prob, &asked);
            let mut execution = CircuitExecution::new(&mut call);
            let measured = execution
                .evaluate(&prob, &tap_indices, &tap_thetas, false)
                .unwrap();
            assert!(
                (measured.energy - exact).abs() < truncation,
                "{name} taper (factorize_first={factorize_first}): measured {} vs exact {}",
                measured.energy,
                exact
            );
        }

        // HVA (trotter), both untapered and tapered.
        let hva_opts = mandacaru_quantum::hva::HvaOptions {
            layers: 1,
            evolution: "trotter".into(),
            order: 1,
            steps: 1,
            seed_angle: 0.1,
        };
        for taper in [false, true] {
            let mut base = model
                .problem(&ctx, "jordan_wigner", false, false, true)
                .unwrap();
            base.factorize(model.factorized_measurement(&ctx).unwrap())
                .unwrap();
            if taper {
                base.taper().unwrap();
            }
            let prob = base.with_hva(&hva_opts).unwrap();
            let n_params = prob.pool.len();
            let hva_indices: Vec<usize> = (0..n_params).collect();
            let hva_thetas: Vec<f64> = (0..n_params).map(|k| 0.07 * (k as f64 + 1.0)).collect();
            let exact = prob
                .evaluate(&hva_indices, &hva_thetas, true)
                .unwrap()
                .energy;
            let asked = Asked::default();
            let mut call = device(&ctx, &prob, &asked);
            let mut execution = CircuitExecution::new(&mut call);
            let measured = execution
                .evaluate(&prob, &hva_indices, &hva_thetas, false)
                .unwrap();
            assert!(
                (measured.energy - exact).abs() < truncation,
                "{name} hva (taper={taper}): measured {} vs exact {}",
                measured.energy,
                exact
            );
        }
    }
}

/// A symmetric matrix of widely spread entries (a Cholesky vector of a model): the
/// factorization's checked solver decomposes it to rounding, and the double factorization of the
/// vector rebuilds the tensor `<pq|rs> = L_pr L_qs`, so the measured leaf is the leaf of the
/// Hamiltonian.
#[test]
fn a_cholesky_vector_is_decomposed_and_double_factorized_to_rounding() {
    let n = 8;
    let matrix = nalgebra::DMatrix::from_fn(n, n, |i, j| {
        let (a, b) = (i.min(j), i.max(j));
        10f64.powi(-(a as i32)) * ((7 * a + 3 * b + 1) as f64).sin() / (1 + b - a) as f64
    });
    let residual = |values: &nalgebra::DVector<f64>, vectors: &nalgebra::DMatrix<f64>| {
        (vectors * nalgebra::DMatrix::from_diagonal(values) * vectors.transpose() - &matrix)
            .abs()
            .max()
    };
    let (values, vectors) = mandacaru_math::linalg::checked_symmetric(matrix.clone()).unwrap();
    let error = residual(&values, &vectors);
    assert!(error < 1e-15, "{error:.3e}");
    // And the factorization itself: this leaf as the one Cholesky vector of a model, whose
    // double factorization must rebuild the tensor <pq|rs> = L_pr L_qs.
    let factors: Vec<f64> = (0..n * n).map(|k| matrix[(k / n, k % n)]).collect();
    let h = vec![0.; n * n];
    let data = mandacaru_quantum::factorization::spatial_double_factorization(
        &h,
        n,
        None,
        None,
        Some((&factors, 1, n)),
        None,
        0.,
        0.,
        None,
        0.,
    )
    .unwrap();
    let mut worst = 0f64;
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    let rebuilt: f64 = data
                        .leaves
                        .iter()
                        .map(|leaf| {
                            let m = |a: usize, b: usize| {
                                (0..n)
                                    .map(|k| {
                                        leaf.orbitals[(a, k)]
                                            * leaf.coefficients[k]
                                            * leaf.orbitals[(b, k)]
                                    })
                                    .sum::<f64>()
                            };
                            leaf.weight * m(p, r) * m(q, s)
                        })
                        .sum();
                    worst = worst.max((rebuilt - matrix[(p, r)] * matrix[(q, s)]).abs());
                }
            }
        }
    }
    assert!(worst < 1e-14, "{worst:.3e}");
}

/// On the two-cell H2 chain in momentum space the measured operator and the classical ones are one
/// operator: the plan of the dense Bloch model (which factorizes the model's own momentum-conserving
/// tensor), the dense model's energy and the double-factorized model's energy (zero truncation,
/// its leaves paired by momentum transfer) agree on one state, and so does the plan of the
/// double-factorized model, which is read from that model's own leaves (not factorized again).
#[test]
fn the_measured_energy_of_a_bloch_chain_is_its_classical_energy() {
    use mandacaru_molecular::{double_factorized::Representation, ScfOptions};
    const BOHR: f64 = 0.529177210903;
    let ctx = context();
    let primitive = Geometry::new(
        vec![1, 1],
        vec![[0., 0., 0.], [0.74, 0., 0.]],
        [[2.4, 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        [true, false, false],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let integrals = MolecularIntegrals::supercell(
        &ctx,
        &primitive,
        [2, 1, 1],
        crate::basis_specs::GTO_MINIMAL,
        0.45 / BOHR,
        None,
    )
    .unwrap();
    let rhf = integrals
        .mean_field(
            "rhf",
            [2, 2],
            &ScfOptions {
                tolerance: 1e-10,
                ..Default::default()
            },
        )
        .unwrap();
    let (dense, _) = rhf
        .bloch_model(&integrals, None, Representation::Dense)
        .unwrap();
    let (factorized, _) = rhf
        .bloch_model(
            &integrals,
            None,
            Representation::DoubleFactorized { truncation: 0. },
        )
        .unwrap();
    let qwc = problem_of(&ctx, &dense, false);
    let plan = problem_of(&ctx, &dense, true);
    let classical = problem_of(&ctx, &factorized, false);
    let labels =
        |p: &QuantumProblem| -> Vec<String> { p.pool.iter().map(|g| g.label.clone()).collect() };
    assert_eq!(labels(&qwc), labels(&classical));
    let (indices, thetas) = ([0usize, 1, 2], THETAS.to_vec());
    let exact = qwc.evaluate(&indices, &thetas, true).unwrap().energy;
    let df = classical.evaluate(&indices, &thetas, true).unwrap().energy;

    let asked = Asked::default();
    let mut call = device(&ctx, &plan, &asked);
    let mut execution = CircuitExecution::new(&mut call);
    let measured = execution
        .evaluate(&plan, &indices, &thetas, false)
        .unwrap()
        .energy;
    eprintln!(
        "2-cell chain, state of three generators: dense {exact:.12} Ha, measured plan \
         {measured:.12} Ha ({} bases), double-factorized {df:.12} Ha; |measured - dense| \
         {:.2e}, |double-factorized - dense| {:.2e}",
        plan.factorized.as_ref().unwrap().measurement_bases(),
        (measured - exact).abs(),
        (df - exact).abs(),
    );
    assert!((measured - exact).abs() < 1e-8);
    assert!((df - exact).abs() < 1e-9);

    // The plan of the factorized model is its own leaves' (momentum-split parts), and its measured
    // energy on the same state is the model's classical energy.
    let own = problem_of(&ctx, &factorized, true);
    let asked = Asked::default();
    let mut call = device(&ctx, &own, &asked);
    let mut execution = CircuitExecution::new(&mut call);
    let from_leaves = execution
        .evaluate(&own, &indices, &thetas, false)
        .unwrap()
        .energy;
    eprintln!(
        "2-cell chain: plan of the model's own leaves {from_leaves:.12} Ha ({} bases), \
         double-factorized {df:.12} Ha; difference {:.2e}",
        own.factorized.as_ref().unwrap().measurement_bases(),
        (from_leaves - df).abs()
    );
    assert!((from_leaves - df).abs() < 1e-10);
}

#[test]
fn the_shift_rule_pool_gradients_equal_the_commutator_gradients_through_the_leaf_bases() {
    // The gradient of the energy at the end of the circuit with respect to a pool generator's
    // angle is `<[H, A_k]>`: measured by the shift rule of the leaf-basis energy it needs no Pauli
    // expansion of the commutators, and it agrees with them on a state-vector device.
    let ctx = context();
    let model = model(&ctx, "H2");
    let qwc = problem_of(&ctx, &model, false);
    let plan = problem_of(&ctx, &model, true);
    let (indices, thetas) = ([0usize, 1], [0.21, -0.13]);
    let commutators_asked = Asked::default();
    let mut call = device(&ctx, &qwc, &commutators_asked);
    let mut execution = CircuitExecution::new(&mut call);
    let expected = execution.pool_gradients(&qwc, &indices, &thetas).unwrap();
    assert!(expected.iter().any(|g| g.abs() > 1e-4));

    let shifted_asked = Asked::default();
    let mut call = device(&ctx, &plan, &shifted_asked);
    let mut execution = CircuitExecution::new(&mut call).with_shifted_pool_gradients(true);
    let shifted = execution.pool_gradients(&plan, &indices, &thetas).unwrap();
    assert_eq!(shifted.len(), expected.len());
    for (k, (a, b)) in shifted.iter().zip(expected.iter()).enumerate() {
        assert!((a - b).abs() < 1e-8, "generator {k}: {a} against {b}");
    }
    // Two energies per Pauli rotation, one call each, a circuit per basis: no commutator string
    // is asked for.
    let rotations: usize = plan
        .pool
        .iter()
        .map(|g| {
            g.operator
                .labels()
                .iter()
                .filter(|(l, _)| l.chars().any(|c| c != 'I'))
                .count()
        })
        .sum();
    assert_eq!(shifted_asked.calls.get(), 2 * rotations);
    assert_eq!(
        shifted_asked.circuits.get(),
        2 * rotations * plan.factorized.as_ref().unwrap().measurement_bases()
    );
}
