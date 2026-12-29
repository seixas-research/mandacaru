//! What a float32 run forms from a circuit device's readings, against float64: the state
//! expectations of an exact device, the standard error of a sampled energy, the parameter
//! gradient and Hessian of the shift rule with their Z vector and its covariance, the weights of
//! the shifted circuits and the measured density matrices. The device answers in float64; the
//! tolerances are those of float32 rounding on energies of a few units.
use crate::energy_error::prepared;
use mandacaru_algebra::{Basis, Encoding, Operator, Scalar};
use mandacaru_math::Context;
use mandacaru_quantum::{
    execution::{shifted_circuits, CircuitExecution, Request, Response},
    lagrangian::{measured_z, Options},
    measurement::state_expectations,
    rdm_measurement::RdmMeasurement,
    solver::Execution,
    QuantumProblem, Space,
};
use num_complex::Complex;

/// A two-site Hubbard model (t = 1, U = 2) with the second site raised by 3, so the reference
/// (both electrons on the first site) lies close to the ground state.
fn dimer<T: Scalar>(ctx: &Context) -> QuantumProblem<T> {
    let encoding = Encoding::new("jordan_wigner", 4, [1, 1]).unwrap();
    let mut h = Operator::<T>::new(ctx, 4, &[]).unwrap();
    let mut add = |ladders: &[(usize, bool)], value: f64| {
        let term = encoding.monomial::<T>(ctx, ladders).unwrap();
        let value = Complex::new(T::constant(value), T::ZERO);
        h = h.add(ctx, &term, value).unwrap();
    };
    for offset in [0, 2] {
        add(&[(offset, true), (offset + 1, false)], -1.);
        add(&[(offset + 1, true), (offset, false)], -1.);
        add(&[(offset + 1, true), (offset + 1, false)], 3.);
    }
    for i in 0..2 {
        add(&[(i, true), (i, false), (i + 2, true), (i + 2, false)], 2.);
    }
    // Register-free, as a shot run builds its problem.
    let space = Space::Pauli {
        number_conserving: true,
    };
    QuantumProblem::new_in(ctx, encoding, h, space, false, true).unwrap()
}

/// The exact value of every string of every request, as a device reports it.
fn answer<T: Scalar>(
    ctx: &Context,
    problem: &QuantumProblem<T>,
    requests: &[Request],
) -> mandacaru_math::Result<Response> {
    let n = problem.hamiltonian.n;
    let basis = Basis::register(ctx, n)?;
    let values = requests
        .iter()
        .map(|request| {
            let psi = prepared(ctx, &basis, n, problem.register_reference(), request);
            state_expectations(ctx, &request.observables, &psi)
        })
        .collect::<mandacaru_math::Result<Vec<_>>>()?;
    Ok(Response::Expectations(values))
}

/// Every number the run forms, widened for the comparison.
struct Formed {
    energy_sigma: f64,
    hessian: Vec<f64>,
    z: Vec<f64>,
    covariance: Vec<f64>,
    weights: Vec<f64>,
    density: Vec<f64>,
    density_error: Vec<f64>,
}

fn formed<T: Scalar>() -> Formed {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let problem = dimer::<T>(&ctx);
    let indices: Vec<usize> = (0..problem.pool.len().min(3)).collect();
    let parameters: Vec<T> = [0.05, -0.03, 0.02]
        .iter()
        .take(indices.len())
        .map(|&v| T::constant(v))
        .collect();
    let mut call = |requests: &[Request]| answer(&ctx, &problem, requests);
    let mut execution = CircuitExecution::new(&mut call).with_shots(1000);
    let energy = execution
        .evaluate(&problem, &indices, &parameters, false)
        .unwrap()
        .energy;
    let energy_sigma = execution.energy_error(energy).unwrap();
    let measured = execution
        .gradient_and_hessian(&problem, &indices, &parameters)
        .unwrap();
    assert!(measured.energies.iter().all(|e| e.error > T::ZERO));
    let options = Options {
        floor: 0.,
        ..Default::default()
    };
    let solved = measured_z(
        &measured.gradient,
        &measured.hessian,
        &measured.energies,
        &options,
    )
    .unwrap();
    let z = solved.solution.unwrap().x;
    let shifted = shifted_circuits(&problem, &indices, &parameters, &z).unwrap();
    let weights = shifted.iter().map(|&(_, _, _, c)| c.report()).collect();
    // The density matrices are read on one shifted circuit, a state with no special values.
    let (ansatz, ansatz_angles) = (&shifted[0].0, &shifted[0].1);

    let plan = RdmMeasurement::of_problem(&problem, None).unwrap();
    let n = problem.hamiltonian.n;
    let basis = Basis::register(&ctx, n).unwrap();
    let requests: Vec<Request> = plan
        .requests()
        .into_iter()
        .map(|(tail, observables)| {
            let (mut labels, mut angles) = (ansatz.clone(), ansatz_angles.clone());
            for (label, angle) in tail {
                labels.push(label);
                angles.push(angle);
            }
            Request {
                labels,
                angles,
                priced: observables.len(),
                observables: observables.into_iter().map(|(label, _)| label).collect(),
            }
        })
        .collect();
    let at: Vec<usize> = plan
        .requests()
        .into_iter()
        .flat_map(|(_, observables)| observables.into_iter().map(|(_, at)| at as usize))
        .collect();
    let mut values = vec![0.; plan.measured()];
    let read = requests.iter().flat_map(|request| {
        let psi = prepared(&ctx, &basis, n, problem.register_reference(), request);
        state_expectations(&ctx, &request.observables, &psi).unwrap()
    });
    for (&at, value) in at.iter().zip(read) {
        values[at] = value;
    }
    let errors = vec![0.01; plan.measured()];
    let (rdms, spread) = plan
        .assemble(&ctx, &values, Some(&errors), Some(1000))
        .unwrap();
    let (one_error, two_error) = spread.unwrap();
    let reals = |v: &[Complex<T>]| v.iter().map(|c| c.re.report()).collect::<Vec<_>>();
    let widen = |v: &[T]| v.iter().map(|x| x.report()).collect::<Vec<_>>();
    Formed {
        energy_sigma,
        hessian: widen(measured.hessian.as_slice()),
        z: widen(&z),
        covariance: widen(solved.z_covariance.unwrap().as_slice()),
        weights,
        density: [reals(rdms.one.as_slice()), reals(rdms.two.as_slice())].concat(),
        density_error: [widen(&one_error), widen(&two_error)].concat(),
    }
}

/// The largest difference, relative to the largest float64 magnitude.
fn apart(narrow: &[f64], wide: &[f64]) -> f64 {
    assert_eq!(narrow.len(), wide.len());
    let scale = wide.iter().fold(1e-30, |m: f64, v| m.max(v.abs()));
    narrow
        .iter()
        .zip(wide)
        .fold(0f64, |m, (a, b)| m.max((a - b).abs()))
        / scale
}

#[test]
fn a_float32_run_forms_the_float64_numbers_from_a_device_to_rounding() {
    let (narrow, wide) = (formed::<f32>(), formed::<f64>());
    let checks = [
        (
            "energy sigma",
            apart(&[narrow.energy_sigma], &[wide.energy_sigma]),
            1e-4,
        ),
        ("hessian", apart(&narrow.hessian, &wide.hessian), 1e-4),
        ("z", apart(&narrow.z, &wide.z), 1e-3),
        (
            "z covariance",
            apart(&narrow.covariance, &wide.covariance),
            1e-3,
        ),
        ("weights", apart(&narrow.weights, &wide.weights), 1e-6),
        ("density", apart(&narrow.density, &wide.density), 1e-5),
        (
            "density error",
            apart(&narrow.density_error, &wide.density_error),
            1e-4,
        ),
    ];
    for (name, distance, tolerance) in checks {
        println!("{name}: {distance:.2e}");
        assert!(distance <= tolerance, "{name}: {distance:e}");
    }
    // The float32 numbers are float32 numbers.
    assert!(narrow.hessian.iter().all(|&v| v == f64::from(v as f32)));
    assert!(narrow.density.iter().all(|&v| v == f64::from(v as f32)));
    let exact = state_expectations(
        &Context::new(Some(1), 1 << 20).unwrap(),
        &["ZI".into(), "XX".into()],
        &[
            Complex::new(0.6f32, 0.),
            Complex::new(0., 0.),
            Complex::new(0., 0.),
            Complex::new(0.8, 0.),
        ],
    )
    .unwrap();
    assert!((exact[0] + 0.28f32).abs() <= 4. * f32::EPSILON);
    assert!((exact[1] - 0.96f32).abs() <= 4. * f32::EPSILON);
}
