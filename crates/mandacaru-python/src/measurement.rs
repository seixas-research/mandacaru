//! Bindings of the provider-independent measurement arithmetic (`mandacaru_quantum::measurement`):
//! the shot-noise bound, twirled-instance shot sharing, the run-budget check, the Estimator
//! precision and the matrix-product-state job memory. Python formats what these return.
use crate::arrays::error;
use mandacaru_quantum::measurement;
use pyo3::{prelude::*, types::PyDict};

/// `sum |c_j| / sqrt(shots)` over the non-identity strings above `atol` (`measurement::shot_noise`).
#[pyfunction]
#[pyo3(signature=(terms, shots, atol=1e-12))]
pub fn shot_noise(terms: Vec<(String, f64, f64)>, shots: u64, atol: f64) -> PyResult<f64> {
    measurement::shot_noise(&terms, shots, atol).map_err(error)
}

/// `(randomizations, shots per randomization)` of twirled instances sharing `shots`; `None`
/// is the estimator's automatic choice (`measurement::twirled_instances`).
#[pyfunction]
#[pyo3(signature=(shots, randomizations=None, shots_per_randomization=None))]
pub fn twirled_instances(
    shots: u64,
    randomizations: Option<u64>,
    shots_per_randomization: Option<u64>,
) -> PyResult<(u64, u64)> {
    measurement::twirled_instances(shots, randomizations, shots_per_randomization).map_err(error)
}

/// `((jobs, total_shots) after, [(name, total, limit), ...] exceeded)` of `times` submissions
/// of `per = (jobs, shots)` after `used` (`measurement::budget_check`). Nothing is recorded.
type BudgetCheckOut = ((u64, u64), Vec<(String, u64, u64)>);

#[pyfunction]
#[pyo3(signature=(used, per, times=1, job_limit=None, shot_limit=None))]
pub fn budget_check(
    used: (u64, u64),
    per: (u64, u64),
    times: u64,
    job_limit: Option<u64>,
    shot_limit: Option<u64>,
) -> PyResult<BudgetCheckOut> {
    let (after, exceeded) =
        measurement::budget_check(used, per, times, (job_limit, shot_limit)).map_err(error)?;
    Ok((
        after,
        exceeded
            .into_iter()
            .map(|(name, total, limit)| (name.to_owned(), total, limit))
            .collect(),
    ))
}

/// `(jobs, shots)` a run of `jobs = [(pubs, bases or None), ...]` charges the run ledger
/// (`measurement::run_cost`); a negative `shots` is no shots.
#[pyfunction]
#[pyo3(signature = (jobs, shots = 0, noise_factors = 1, randomizations = 1, shots_per_randomization = 0))]
pub fn run_cost(
    jobs: Vec<(u64, Option<u64>)>,
    shots: i64,
    noise_factors: u64,
    randomizations: u64,
    shots_per_randomization: u64,
) -> PyResult<(u64, u64)> {
    measurement::run_cost(
        &jobs,
        shots.max(0) as u64,
        noise_factors,
        randomizations,
        shots_per_randomization,
    )
    .map_err(error)
}

/// The message of a refused `measurement_budget` ceiling (`measurement::budget_refusal`).
#[pyfunction]
pub fn budget_refusal(key: &str, count: u64, limit: u64) -> String {
    measurement::budget_refusal(key, count, limit)
}

/// The message of an ADAPT pool refused for its gradient step (`measurement::pool_refusal`).
#[pyfunction]
pub fn pool_refusal(pool: &str, size: u64, generators: u64, strings: u64, limit: u64) -> String {
    measurement::pool_refusal(pool, size, generators, strings, limit)
}

/// Whether a shot-based ADAPT run measures the pool's gradients on the device, from its growth
/// cap and its `convergence` dict (`measurement::pool_gradients_measured`).
#[pyfunction]
pub fn pool_gradients_measured(
    max_growth: usize,
    convergence: std::collections::HashMap<String, Option<f64>>,
) -> bool {
    measurement::pool_gradients_measured(max_growth, convergence.get("gradient").copied().flatten())
}

/// `1 / sqrt(shots)`, zero without shots (`measurement::estimator_precision`).
#[pyfunction]
pub fn estimator_precision(shots: u64) -> f64 {
    measurement::estimator_precision(shots)
}

/// GB a matrix-product-state simulator holds for one job of `bases` bases
/// (`measurement::mps_job_gigabytes`).
#[pyfunction]
pub fn mps_job_gigabytes(bases: u64) -> f64 {
    measurement::mps_job_gigabytes(bases)
}

/// `(rdm_circuits, instances, total_shots)` of a device force (`measurement::device_force_cost`).
#[pyfunction]
fn device_force_cost(
    rotations: u64,
    circuits: u64,
    bases: u64,
    shots: u64,
) -> PyResult<(u64, u64, u64)> {
    measurement::device_force_cost(rotations, circuits, bases, shots).map_err(error)
}

/// The jobs of a submission, `(request indices, bases)` each (`measurement::pack_jobs`).
#[pyfunction]
#[pyo3(signature = (loads, limit = None))]
fn pack_jobs(loads: Vec<u64>, limit: Option<u64>) -> Vec<(Vec<usize>, u64)> {
    measurement::pack_jobs(&loads, limit)
}

/// The identity of a submission to a device, 64 hex digits (`measurement::submission_key`):
/// its circuit (register, reference, angles, each generator's `(label, real, imaginary)`
/// terms), Pauli strings, job limit and the device settings as written.
#[pyfunction]
#[pyo3(signature = (n_qubits, occupied, angles, generators, labels, limit, settings))]
fn submission_key(
    n_qubits: usize,
    occupied: Vec<usize>,
    angles: Vec<f64>,
    generators: Vec<Vec<(String, f64, f64)>>,
    labels: Vec<String>,
    limit: Option<u64>,
    settings: Vec<String>,
) -> String {
    let circuit = measurement::SubmittedCircuit {
        n_qubits,
        occupied: &occupied,
        angles: &angles,
        generators: &generators,
    };
    measurement::submission_key(&circuit, &labels, limit, &settings)
}

/// `(entangling, single, total)` gate counts of `(name, qubits, count)` gates
/// (`measurement::gate_tally`).
#[pyfunction]
#[pyo3(signature = (gates, skipped, entanglers = None))]
fn gate_tally(
    gates: Vec<(String, usize, u64)>,
    skipped: Vec<String>,
    entanglers: Option<Vec<String>>,
) -> (u64, u64, u64) {
    measurement::gate_tally(&gates, &skipped, entanglers.as_deref())
}

/// The wire of qubit `k` in an SDK that numbers its wires from the other end
/// (`measurement::reversed_wire`).
#[pyfunction]
fn reversed_wire(n_qubits: usize, k: usize) -> PyResult<usize> {
    measurement::reversed_wire(n_qubits, k).map_err(error)
}

/// The `[start, end)` bounds of `parts` equal consecutive chunks of `total` items
/// (`measurement::equal_chunks`).
#[pyfunction]
fn equal_chunks(total: usize, parts: usize) -> Vec<(usize, usize)> {
    measurement::equal_chunks(total, parts)
}

/// The gate stream `(gate, qubit)` that rotates each qubit into the eigenbasis of its letter in
/// `basis` (`measurement::readout_rotation`).
#[pyfunction]
fn readout_rotation(basis: &str) -> Vec<(String, usize)> {
    measurement::readout_rotation(basis)
        .into_iter()
        .map(|(gate, qubit)| (gate.to_owned(), qubit))
        .collect()
}

/// The refusal of a submission past the run budget (`measurement::budget_overrun`).
#[pyfunction]
fn budget_overrun(owner: &str, used: (u64, u64), over: Vec<(String, u64, u64)>) -> String {
    measurement::budget_overrun(owner, used, &over)
}

/// One step of a circuit as it is compared: the terms of its generator (label, real and imaginary
/// parts as bits) and its angle as bits.
type Step = (Vec<(String, u64, u64)>, u64);

/// How many leading generators, with their angles, every circuit `(generators, angles)` of a
/// batch shares; zero when sharing saves nothing (`measurement::shared_prefix`). A generator is
/// anything with a `terms` mapping of label to coefficient.
#[pyfunction]
fn shared_prefix(circuits: Vec<(Vec<Bound<'_, PyAny>>, Bound<'_, PyAny>)>) -> PyResult<usize> {
    let mut keyed: Vec<Vec<Step>> = Vec::with_capacity(circuits.len());
    for (generators, angles) in &circuits {
        let angles: Vec<f64> = if angles.hasattr("tolist")? {
            angles.call_method0("tolist")?.extract()?
        } else {
            angles.extract()?
        };
        let mut steps = Vec::with_capacity(generators.len());
        for (generator, angle) in generators.iter().zip(angles) {
            let terms = generator.getattr("terms")?.cast_into::<PyDict>()?;
            let mut key: Vec<(String, u64, u64)> = Vec::with_capacity(terms.len());
            for (label, coefficient) in terms.iter() {
                let real: f64 = coefficient.getattr("real")?.extract()?;
                let imaginary: f64 = coefficient.getattr("imag")?.extract()?;
                key.push((label.extract()?, real.to_bits(), imaginary.to_bits()));
            }
            key.sort();
            steps.push((key, angle.to_bits()));
        }
        keyed.push(steps);
    }
    Ok(measurement::shared_prefix(&keyed))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(shared_prefix, m)?)?;
    m.add_function(wrap_pyfunction!(readout_rotation, m)?)?;
    m.add_function(wrap_pyfunction!(budget_overrun, m)?)?;
    m.add_function(wrap_pyfunction!(reversed_wire, m)?)?;
    m.add_function(wrap_pyfunction!(equal_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(device_force_cost, m)?)?;
    m.add_function(wrap_pyfunction!(pack_jobs, m)?)?;
    m.add_function(wrap_pyfunction!(submission_key, m)?)?;
    m.add_function(wrap_pyfunction!(gate_tally, m)?)?;
    Ok(())
}
