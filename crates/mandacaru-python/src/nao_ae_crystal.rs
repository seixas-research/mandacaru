//! Binding of the all-electron numerical-orbital crystal (`mandacaru_molecular::atom_centered::
//! periodic`): the request's arrays in, the converged energy, levels and derivatives out. No
//! numerics here.
use super::{error, PyContext};
use mandacaru_molecular::atom_centered::periodic::{
    driver::{embedded_model, quantum_model, run, solve_bands, solve_density, Problem},
    Options,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

/// The SCF of an all-electron crystal on the atom-centered grid. Positions and cell (one lattice
/// vector per row) are in Bohr; `spec_json` is the `NAO-AE` recipe. `forces` and `stress` ask for
/// the derivatives (Hartree/Bohr and Hartree/Bohr^3, tensile positive).
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, *, functional = "lda", mesh = [1, 1, 1], smearing_ha = None, tolerance = 1e-8, max_iterations = 60, charge = 0.0, moments = None, ghosts = Vec::new(), forces = false, stress = false, precision = "float64", unrestricted = false, gamma = true, project_translation = false, symmetry = false, free_moment = false, path_kpoints = None, field_shape = None))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    functional: &str,
    mesh: [usize; 3],
    smearing_ha: Option<f64>,
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    moments: Option<Vec<f64>>,
    ghosts: Vec<usize>,
    forces: bool,
    stress: bool,
    precision: &str,
    unrestricted: bool,
    gamma: bool,
    project_translation: bool,
    symmetry: bool,
    free_moment: bool,
    path_kpoints: Option<Vec<[f64; 3]>>,
    field_shape: Option<[usize; 3]>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = &context.inner;
    let mut flags = vec![false; numbers.len()];
    for &atom in &ghosts {
        *flags.get_mut(atom).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "ghost atom {atom} is not an atom of the cell"
            ))
        })? = true;
    }
    let (spins, moment) = match &moments {
        _ if free_moment => (2, 0.),
        Some(m) if m.iter().any(|v| *v != 0.) => (2, m.iter().sum()),
        _ => (if unrestricted || free_moment { 2 } else { 1 }, 0.),
    };
    let problem = Problem {
        ghosts: if ghosts.is_empty() { vec![] } else { flags },
        numbers,
        positions,
        cell,
        spec: spec_json.to_string(),
        options: Options {
            functional: functional.to_string(),
            mesh,
            // Fermi-Dirac at 0.1 eV unless given, as the other crystals; a hybrid fills whole bands
            // (every occupied band costs a pair of Poisson solves).
            smearing: match smearing_ha {
                Some(width) => width,
                None if mandacaru_models::functional(functional)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?
                    .screened_exchange
                    .is_some() =>
                {
                    0.
                }
                None => 0.003_674_932_217_565_499,
            },
            tolerance,
            max_iterations,
            charge,
            moment: match &moments {
                _ if free_moment => None,
                Some(m) if m.iter().any(|v| *v != 0.) => Some(m.iter().sum()),
                _ => unrestricted.then_some(0.),
            },
            // The grid is made invariant under the space group of the crystal and the density is
            // averaged over it: a spin-polarized state is the symmetric one (the start moments
            // that differ inside an orbit run on the full grid).
            symmetry,
            starts: moments.unwrap_or_default(),
            free_moment,
            shifted: mesh.map(|n| !gamma && n % 2 == 0),
            ..Options::default()
        },
    };
    let mut bands = None;
    let mut fields = None;
    let points: Vec<[f64; 3]> = field_shape.map_or_else(Vec::new, |shape| {
        let n = shape.map(|v| v.max(1));
        let mut points = Vec::with_capacity(n[0] * n[1] * n[2]);
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    let f = [
                        i as f64 / n[0] as f64,
                        j as f64 / n[1] as f64,
                        k as f64 / n[2] as f64,
                    ];
                    points.push(std::array::from_fn(|x| {
                        (0..3).map(|a| f[a] * cell[a][x]).sum::<f64>()
                    }));
                }
            }
        }
        points
    });
    let (output, derivatives) = match (precision, &path_kpoints) {
        _ if field_shape.is_some() && (forces || stress || path_kpoints.is_some()) => {
            return Err(PyValueError::new_err(
                "the density on a grid and the derivatives or bands are separate requests",
            ))
        }
        ("float64", None) if field_shape.is_some() => {
            let (o, d) = py
                .detach(|| solve_density::<f64>(ctx, &problem, &points))
                .map_err(error)?;
            fields = Some(d);
            (o, None)
        }
        ("float32", None) if field_shape.is_some() => {
            let (o, d) = py
                .detach(|| solve_density::<f32>(ctx, &problem, &points))
                .map_err(error)?;
            fields = Some(d);
            (o, None)
        }
        (_, Some(_)) if forces || stress => {
            return Err(PyValueError::new_err(
                "the bands along a path and the derivatives are separate requests",
            ))
        }
        ("float64", Some(path)) => {
            let (o, b) = py
                .detach(|| solve_bands::<f64>(ctx, &problem, path))
                .map_err(error)?;
            bands = Some(b);
            (o, None)
        }
        ("float32", Some(path)) => {
            let (o, b) = py
                .detach(|| solve_bands::<f32>(ctx, &problem, path))
                .map_err(error)?;
            bands = Some(b);
            (o, None)
        }
        ("float64", None) => py
            .detach(|| run::<f64>(ctx, &problem, forces, stress))
            .map_err(error)?,
        ("float32", None) => py
            .detach(|| run::<f32>(ctx, &problem, forces, stress))
            .map_err(error)?,
        (other, _) => {
            return Err(PyValueError::new_err(format!(
                "precision must be \"float32\" or \"float64\", not {other:?}"
            )))
        }
    };
    let out = PyDict::new(py);
    out.set_item("energy_hartree", output.energy)?;
    out.set_item(
        "magnetic_moment",
        if free_moment {
            output.magnetic_moment
        } else {
            moment
        },
    )?;
    out.set_item("spins", spins)?;
    out.set_item("converged", output.converged)?;
    out.set_item("iterations", output.iterations)?;
    out.set_item("kinetic_hartree", output.kinetic)?;
    out.set_item("electron_nuclear_hartree", output.electron_nuclear)?;
    out.set_item("hartree_hartree", output.hartree)?;
    out.set_item("exchange_correlation_hartree", output.exchange_correlation)?;
    out.set_item("nuclear_repulsion_hartree", output.nuclear_repulsion)?;
    out.set_item("entropy_term_hartree", output.entropy_term)?;
    out.set_item("exact_exchange_hartree", output.exact_exchange)?;
    out.set_item("grid_electrons", output.grid_electrons)?;
    out.set_item("atomic_charges", output.atomic_charges.clone())?;
    out.set_item("mulliken_charges", output.mulliken_charges.clone())?;
    out.set_item("mulliken_spin", output.mulliken_spin.clone())?;
    out.set_item("fermi_hartree", output.fermi)?;
    out.set_item("eigenvalues_hartree", output.eigenvalues)?;
    if let Some(bands) = bands {
        out.set_item("bands_hartree", bands)?;
    }
    if let Some(fields) = fields {
        // The spin-summed density and (two channels) the up-minus-down density, C order.
        let total: Vec<f64> = (0..points.len())
            .map(|g| fields.iter().map(|c| c[g]).sum())
            .collect();
        out.set_item("field_density", total)?;
        if fields.len() == 2 {
            let spin: Vec<f64> = (0..points.len())
                .map(|g| fields[0][g] - fields[1][g])
                .collect();
            out.set_item("field_spin_density", spin)?;
        }
    }
    if let Some(scaled) = &output.scaled_zora {
        let z = PyDict::new(py);
        z.set_item("eigenvalues_hartree", scaled.eigenvalues.clone())?;
        z.set_item("energy_correction_hartree", scaled.correction)?;
        out.set_item("scaled_zora", z)?;
    }
    out.set_item(
        "kpoints_fractional",
        output.kpoints.iter().map(|k| k.0).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "weights",
        output.kpoints.iter().map(|k| k.1).collect::<Vec<_>>(),
    )?;
    if let Some(mut d) = derivatives {
        if forces {
            if project_translation && !d.forces.is_empty() {
                let n = d.forces.len() as f64;
                let mean: [f64; 3] =
                    std::array::from_fn(|x| d.forces.iter().map(|f| f[x]).sum::<f64>() / n);
                for f in &mut d.forces {
                    for x in 0..3 {
                        f[x] -= mean[x];
                    }
                }
            }
            out.set_item("forces_hartree_bohr", d.forces)?;
        }
        if stress {
            out.set_item("stress_hartree_bohr3", d.stress)?;
        }
    }
    Ok(out)
}

/// The Hartree-Fock problem of the crystal a quantum method runs on (a k mesh folds into a
/// supercell at Gamma).
#[allow(clippy::too_many_arguments)]
fn hf_problem(
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    mesh: [usize; 3],
    (tolerance, max_iterations, charge): (f64, usize, f64),
    ghosts: &[usize],
    gamma: bool,
) -> PyResult<Problem> {
    let mut flags = vec![false; numbers.len()];
    for &atom in ghosts {
        *flags.get_mut(atom).ok_or_else(|| {
            PyValueError::new_err(format!("ghost atom {atom} is not an atom of the cell"))
        })? = true;
    }
    Ok(Problem {
        ghosts: if ghosts.is_empty() { vec![] } else { flags },
        numbers,
        positions,
        cell,
        spec: spec_json.to_string(),
        options: Options {
            functional: "hf".to_string(),
            mesh,
            shifted: mesh.map(|n| !gamma && n % 2 == 0),
            tolerance,
            max_iterations,
            charge,
            ..Options::default()
        },
    })
}

/// The analytic force on the atoms of the cell (Hartree/Bohr) of a variational state of the
/// crystal's Hartree-Fock model at Gamma: the densities of `state` relaxed for the response of the
/// orbitals and differentiated on the atom-centered grid.
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, model, problem, state, *, mesh = [1, 1, 1], tolerance = 1e-8, max_iterations = 60, charge = 0.0, ghosts = Vec::new(), gamma = true, indices = None, parameters = None, product_form = false, gradient_floor = None))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_quantum_gradient<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    model: &crate::molecular::PyModel,
    problem: &crate::quantum::PyQuantumProblem,
    state: Bound<'py, PyAny>,
    mesh: [usize; 3],
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    ghosts: Vec<usize>,
    gamma: bool,
    indices: Option<Vec<usize>>,
    parameters: Option<numpy::PyReadonlyArray1<'py, f64>>,
    product_form: bool,
    gradient_floor: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::molecular::{prepare_variational_inputs, write_stationarity, Native};
    use crate::quantum::Problem as Quantum;
    let ctx = &context.inner;
    let crystal = hf_problem(
        numbers,
        positions,
        cell,
        spec_json,
        mesh,
        (tolerance, max_iterations, charge),
        &ghosts,
        gamma,
    )?;
    macro_rules! run {
        ($r:ty, $p:expr) => {{
            let (values, _memory, ansatz_inputs, lagrangian) =
                prepare_variational_inputs(ctx, $p, &state, &indices, &parameters, gradient_floor)?;
            let ansatz = ansatz_inputs.as_ref().map(|(idx, theta, _)| {
                mandacaru_quantum::lagrangian::Ansatz {
                    indices: idx,
                    parameters: theta.as_slice(),
                    product_form,
                }
            });
            let held = <$r as Native>::model_at(&model.source, ctx)?;
            let response = py
                .detach(|| {
                    mandacaru_quantum::response::crystal_gradient::<$r>(
                        ctx,
                        &crystal,
                        &held,
                        $p,
                        values.as_slice(),
                        &mandacaru_quantum::response::Options {
                            ansatz,
                            lagrangian,
                            internal: false,
                        },
                    )
                })
                .map_err(error)?;
            (
                response.forces,
                response.energy,
                response.stationarity,
                response.reference_stationarity,
            )
        }};
    }
    let (forces, energy, stationarity, reference) = match &problem.inner {
        Quantum::Float64(p) => run!(f64, p),
        Quantum::Float32(p) => run!(f32, p),
    };
    let out = PyDict::new(py);
    out.set_item("forces_hartree_bohr", forces)?;
    out.set_item("energy_ha", energy)?;
    out.set_item("reference_stationarity", reference)?;
    out.set_item("scheme", "analytic")?;
    write_stationarity(&out, &stationarity)?;
    Ok(out)
}

/// The second-quantized model of the crystal's Hartree-Fock orbitals at Gamma (a k mesh is folded
/// into its supercell), for `native_model=` of a quantum method, with the Hartree-Fock energy of
/// that supercell (Hartree).
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, *, mesh = [1, 1, 1], tolerance = 1e-8, max_iterations = 60, charge = 0.0, ghosts = Vec::new(), precision = "float64", gamma = true))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_model(
    context: PyRef<'_, PyContext>,
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    mesh: [usize; 3],
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    ghosts: Vec<usize>,
    precision: &str,
    gamma: bool,
) -> PyResult<(crate::molecular::PyModel, f64, usize)> {
    let ctx = &context.inner;
    let problem = hf_problem(
        numbers,
        positions,
        cell,
        spec_json,
        mesh,
        (tolerance, max_iterations, charge),
        &ghosts,
        gamma,
    )?;
    let copies: usize = mesh.iter().product();
    match precision {
        "float64" => {
            let (model, energy) = py
                .detach(|| quantum_model::<f64>(ctx, &problem))
                .map_err(error)?;
            Ok((
                crate::molecular::PyModel::from_native(ctx.clone(), model),
                energy,
                copies,
            ))
        }
        "float32" => {
            let (model, energy) = py
                .detach(|| quantum_model::<f32>(ctx, &problem))
                .map_err(error)?;
            Ok((
                crate::molecular::PyModel::from_native(ctx.clone(), model),
                energy,
                copies,
            ))
        }
        other => Err(PyValueError::new_err(format!(
            "precision must be \"float32\" or \"float64\", not {other:?}"
        ))),
    }
}

/// The active subsystem of a projection-based embedding in the Kohn-Sham crystal at Gamma (a k
/// mesh is folded into its supercell): the model of the atoms `active` (every copy of them), the
/// Kohn-Sham energy of that supercell (Hartree), the number of copies and the partition report.
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, embedding, *, mesh = [1, 1, 1], tolerance = 1e-8, max_iterations = 60, charge = 0.0, ghosts = Vec::new(), precision = "float64", gamma = true))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_embedded_model<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    embedding: &Bound<'py, PyAny>,
    mesh: [usize; 3],
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    ghosts: Vec<usize>,
    precision: &str,
    gamma: bool,
) -> PyResult<(crate::molecular::PyModel, f64, usize, Bound<'py, PyDict>)> {
    use mandacaru_molecular::embedding::{EmbeddingSpec, ReferenceKind, Region, Selection};
    let ctx = &context.inner;
    let spec = EmbeddingSpec::parse(&crate::request::json_text(embedding)?).map_err(error)?;
    let active = match &spec.options.region {
        Region::Atoms(atoms) => atoms.clone(),
        Region::BasisFunctions(_) => {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "embedding active_basis_functions on a NAO-AE crystal is not built: name the active_atoms",
            ))
        }
    };
    let unbuilt = [
        ("localization", spec.options.localizer != "pipek-mezey"),
        ("population", spec.options.population.name() != "lowdin"),
        (
            "reference",
            !matches!(spec.reference, ReferenceKind::Auto | ReferenceKind::Rks),
        ),
        (
            "spade_orbitals/spade_electrons",
            !matches!(spec.options.selection, Selection::Auto),
        ),
        ("wannier", spec.wannier.is_some()),
        (
            "frozen/active_orbitals",
            spec.active.frozen != 0 || spec.active.active_orbitals.is_some(),
        ),
        ("buffer", spec.active.buffer.is_some()),
    ];
    if let Some((name, _)) = unbuilt.iter().find(|(_, unbuilt)| *unbuilt) {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "the embedding option {name} is not built for a NAO-AE crystal (it embeds restricted closed-shell Kohn-Sham states with Pipek-Mezey localization and Lowdin populations)"
        )));
    }
    let threshold = spec.options.threshold;
    let mut flags = vec![false; numbers.len()];
    for &atom in &ghosts {
        *flags.get_mut(atom).ok_or_else(|| {
            PyValueError::new_err(format!("ghost atom {atom} is not an atom of the cell"))
        })? = true;
    }
    let problem = Problem {
        ghosts: if ghosts.is_empty() { vec![] } else { flags },
        numbers,
        positions,
        cell,
        spec: spec_json.to_string(),
        options: Options {
            functional: spec.xc.clone(),
            mesh,
            shifted: mesh.map(|n| !gamma && n % 2 == 0),
            tolerance,
            max_iterations,
            charge,
            ..Options::default()
        },
    };
    let copies: usize = mesh.iter().product();
    let ((model, energy), report) = match precision {
        "float64" => {
            let ((model, energy), report) = py
                .detach(|| embedded_model::<f64>(ctx, &problem, &active, threshold))
                .map_err(error)?;
            (
                (
                    crate::molecular::PyModel::from_native(ctx.clone(), model),
                    energy,
                ),
                report,
            )
        }
        "float32" => {
            let ((model, energy), report) = py
                .detach(|| embedded_model::<f32>(ctx, &problem, &active, threshold))
                .map_err(error)?;
            (
                (
                    crate::molecular::PyModel::from_native(ctx.clone(), model),
                    energy,
                ),
                report,
            )
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "precision must be \"float32\" or \"float64\", not {other:?}"
            )))
        }
    };
    let out = PyDict::new(py);
    out.set_item("active_orbitals", report.active_orbitals)?;
    out.set_item("environment_orbitals", report.environment_orbitals)?;
    out.set_item("energy_total_hartree", report.energy_total)?;
    out.set_item("energy_active_hartree", report.energy_active)?;
    out.set_item("constant_hartree", report.constant)?;
    out.set_item("weights", report.weights)?;
    Ok((model, energy, copies, out))
}

/// The options of the calculator a `NAO-AE` crystal does not build: given (not their default)
/// they raise `NotImplementedError`, each named, never ignored. `options` is the constructor's
/// option dict, `smearing` the resolved smearing kind.
#[pyfunction]
#[pyo3(signature = (options, method, smearing, pbc, moments))]
fn nao_ae_crystal_refusals(
    options: &Bound<'_, PyDict>,
    method: &str,
    smearing: &str,
    pbc: [bool; 3],
    moments: Vec<f64>,
) -> PyResult<()> {
    const REFUSED: [&str; 28] = [
        "vdw",
        "load_crystal",
        "save_crystal",
        "save_state",
        "load_state",
        "checkpoint",
        "checkpoint_every",
        "resume",
        "save_hamiltonian",
        "load_hamiltonian",
        "hamiltonian",
        "exxdiv_treatment",
        "gygi_baldereschi",
        "excited_state",
        "hubbard_u",
        "solvent",
        "electric_field",
        "dipole_correction",
        "sawtooth_center",
        "n_electrons",
        "eigensolver",
        "kinetic",
        "scf_options",
        "mbd_kpts",
        "mbd_params",
        "mbd_expansion",
        "mbd_volume_ratios",
        "mbd_r_sr_cut",
    ];
    let mut refused: Vec<String> = vec![];
    for key in REFUSED {
        if let Some(value) = options.get_item(key)? {
            let same = match key {
                "eigensolver" => value.eq("davidson")?,
                "kinetic" => value.eq("spectral")?,
                _ => value.is_none() || value.eq(false)?,
            };
            if !same {
                refused.push(key.to_string());
            }
        }
    }
    if let Some(scf) = options.get_item("periodic_scf_options")? {
        if let Ok(scf) = scf.cast::<PyDict>() {
            for key in scf.keys() {
                let key: String = key.extract()?;
                if ![
                    "tolerance",
                    "max_iterations",
                    "smearing",
                    "width_ha",
                    "free_moment",
                ]
                .contains(&key.as_str())
                {
                    refused.push(format!("periodic_scf_options[{key:?}]"));
                }
            }
        }
    }
    if pbc.contains(&false) {
        refused.push(
            "a boundary periodic along some axes only (the 1D/2D Coulomb truncation is not built)"
                .to_string(),
        );
    }
    if method == "ghf" {
        refused.push("method='ghf' (spinor orbitals on a crystal)".to_string());
    }
    if !["dft", "rhf", "uhf"].contains(&method) && moments.iter().any(|m| *m != 0.) {
        refused.push("initial magnetic moments on a quantum method (its model is the closed-shell Hartree-Fock one)".to_string());
    }
    if smearing != "fermi-dirac" {
        refused.push(format!(
            "smearing={smearing:?} (the engine fills with Fermi-Dirac)"
        ));
    }
    if method == "dft"
        && options
            .get_item("active_space")?
            .is_some_and(|a| !a.is_none())
    {
        refused.push("active_space (a quantum method's option)".to_string());
    }
    if refused.is_empty() {
        return Ok(());
    }
    Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
        "a NAO-AE crystal does not build: {}; remove the option(s)",
        refused.join(", ")
    )))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nao_ae_crystal_refusals, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_model, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_embedded_model, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_quantum_gradient, m)?)?;
    Ok(())
}
