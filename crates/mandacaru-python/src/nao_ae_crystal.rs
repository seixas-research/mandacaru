//! Binding of the all-electron numerical-orbital crystal (`mandacaru_molecular::atom_centered::
//! periodic`): the request's arrays in, the converged energy, levels and derivatives out. No
//! numerics here.
use super::{error, PyContext};
use mandacaru_molecular::atom_centered::periodic::{
    driver::{
        embedded_model, hubbard_response, quantum_model, run, solve_bands, solve_density,
        solve_kept, Held, Problem,
    },
    Options,
};

/// The problem of a crystal request: the geometry, the basis recipe and the state options (spin,
/// smearing, spin-orbit, `+U` shells), shared by the SCF and the linear response of `U`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn problem_of(
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    functional: &str,
    mesh: [usize; 3],
    smearing_ha: Option<f64>,
    smearing: &str,
    exxdiv_treatment: &str,
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    moments: Option<Vec<f64>>,
    ghosts: Vec<usize>,
    unrestricted: bool,
    gamma: bool,
    symmetry: bool,
    free_moment: bool,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    hubbard_u: Option<String>,
    ghf: bool,
) -> PyResult<(Problem, usize, f64, bool)> {
    // A collinear start of a spin-orbit crystal is along z: its moments become the start vectors.
    let moment_vectors = match moment_vectors {
        None if (spin_orbit || ghf) && moments.iter().flatten().any(|v| *v != 0.) => {
            Some(moments.iter().flatten().map(|m| [0., 0., *m]).collect())
        }
        other => other,
    };
    // Start vectors replace the collinear start moments.
    let moments = if moment_vectors.is_some() {
        Some(Vec::new())
    } else {
        moments
    };
    // The spin-orbit term of the scalar-relativistic basis, or a start moment turned in space,
    // asks for the spinor (noncollinear) crystal: always a free moment, semilocal functional.
    let spinor = spin_orbit || ghf || moment_vectors.is_some();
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
                Some(width) if width < 0. => {
                    return Err(PyValueError::new_err(format!(
                        "the smearing width must not be negative, got {width}"
                    )))
                }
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
            scheme: match smearing {
                "fermi-dirac" | "gaussian" | "methfessel-paxton" => {
                    mandacaru_math::smearing::Smearing::parse(smearing)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?
                }
                other => {
                    return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                        "a NAO-AE crystal fills with smearing 'fermi-dirac', 'gaussian' or 'methfessel-paxton', not {other:?} (no tetrahedron weights on the atom-centered grid)"
                    )))
                }
            },
            gygi_baldereschi: match exxdiv_treatment {
                "none" => false,
                "gygi-baldereschi"
                    if mandacaru_models::functional(functional)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?
                        .screened_exchange
                        .is_some_and(|(range, _)| range > 0.) =>
                {
                    true
                }
                "gygi-baldereschi" => {
                    return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                        "exxdiv_treatment='gygi-baldereschi' of a NAO-AE crystal is built for the screened hybrid (hse06): the full-range exchange of pbe0, b3lyp and Hartree-Fock keeps the isolated-hole Madelung term",
                    ))
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unknown exxdiv_treatment {other}; use 'none' or 'gygi-baldereschi'"
                    )))
                }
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
            spinor,
            spinor_starts: moment_vectors.unwrap_or_default(),
            hubbard: hubbard_u
                .as_deref()
                .map(mandacaru_models::hubbard_request::Request::parse)
                .transpose()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            free_moment,
            shifted: mesh.map(|n| !gamma && n % 2 == 0),
            ..Options::default()
        },
    };
    Ok((problem, spins, moment, spinor))
}
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

/// The converged state of a crystal solved for its energy only, at either precision.
enum Kept {
    F64(Held<f64>),
    F32(Held<f32>),
}

/// The state of an energy-only crystal solve, kept so its forces and stress are a gradient sweep
/// of that state and not another SCF.
#[pyclass(name = "CrystalState", module = "mandacaru._native", frozen)]
pub struct PyCrystalState {
    kept: Kept,
    project_translation: bool,
}

#[pymethods]
impl PyCrystalState {
    /// The forces (Hartree/Bohr, `forces_hartree_bohr`) and, when `stress` is asked, the stress
    /// (Hartree/Bohr^3, `stress_hartree_bohr3`) of the kept state.
    #[pyo3(signature = (*, stress = false))]
    fn derivatives<'py>(&self, py: Python<'py>, stress: bool) -> PyResult<Bound<'py, PyDict>> {
        let mut d = py
            .detach(|| match &self.kept {
                Kept::F64(held) => held.derivatives(stress),
                Kept::F32(held) => held.derivatives(stress),
            })
            .map_err(error)?;
        if self.project_translation && !d.forces.is_empty() {
            let n = d.forces.len() as f64;
            let mean: [f64; 3] =
                std::array::from_fn(|x| d.forces.iter().map(|f| f[x]).sum::<f64>() / n);
            for f in &mut d.forces {
                for x in 0..3 {
                    f[x] -= mean[x];
                }
            }
        }
        let out = PyDict::new(py);
        out.set_item("forces_hartree_bohr", d.forces)?;
        if stress {
            out.set_item("stress_hartree_bohr3", d.stress)?;
        }
        Ok(out)
    }
}

/// The SCF of an all-electron crystal on the atom-centered grid. Positions and cell (one lattice
/// vector per row) are in Bohr; `spec_json` is the `NAO-AE` recipe. `forces` and `stress` ask for
/// the derivatives (Hartree/Bohr and Hartree/Bohr^3, tensile positive).
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, *, functional = "lda", mesh = [1, 1, 1], smearing_ha = None, smearing = "fermi-dirac", exxdiv_treatment = "none", tolerance = 1e-8, max_iterations = 60, charge = 0.0, moments = None, ghosts = Vec::new(), forces = false, stress = false, precision = "float64", unrestricted = false, gamma = true, project_translation = false, symmetry = false, free_moment = false, path_kpoints = None, field_shape = None, spin_orbit = false, moment_vectors = None, hubbard_u = None, ghf = false, save_state = None, load_state = None, atomic_units = true))]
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
    smearing: &str,
    exxdiv_treatment: &str,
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
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    hubbard_u: Option<String>,
    ghf: bool,
    save_state: Option<std::path::PathBuf>,
    load_state: Option<std::path::PathBuf>,
    atomic_units: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = &context.inner;
    let (mut problem, spins, moment, spinor) = problem_of(
        numbers,
        positions,
        cell,
        spec_json,
        functional,
        mesh,
        smearing_ha,
        smearing,
        exxdiv_treatment,
        tolerance,
        max_iterations,
        charge,
        moments,
        ghosts,
        unrestricted,
        gamma,
        symmetry,
        free_moment,
        spin_orbit,
        moment_vectors,
        hubbard_u,
        ghf,
    )?;
    problem.options.save_state = save_state;
    problem.options.load_state = load_state;
    let mut bands = None;
    let mut fields = None;
    let mut kept = None;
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
        ("float64", None) if !forces && !stress => {
            let (o, held) = py
                .detach(|| solve_kept::<f64>(ctx, &problem))
                .map_err(error)?;
            kept = Some(Kept::F64(held));
            (o, None)
        }
        ("float32", None) if !forces && !stress => {
            let (o, held) = py
                .detach(|| solve_kept::<f32>(ctx, &problem))
                .map_err(error)?;
            kept = Some(Kept::F32(held));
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
        if free_moment || spinor {
            output.magnetic_moment
        } else {
            moment
        },
    )?;
    out.set_item("spins", spins)?;
    out.set_item("converged", output.converged)?;
    out.set_item("iterations", output.iterations)?;
    out.set_item("n_points", output.grid_points)?;
    out.set_item("m_orbitals", output.orbitals)?;
    out.set_item("symmetry_operations", output.symmetry_operations)?;
    out.set_item("bloch_memory_mib", output.bloch_memory_mib)?;
    let unit = if atomic_units { "Ha" } else { "eV" };
    let scf_rows = pyo3::types::PyList::empty(py);
    for row in &output.scf_iterations {
        let item = PyDict::new(py);
        item.set_item("iter", row.iteration)?;
        item.set_item(
            "energy",
            mandacaru_engine::run_log::from_hartree(row.energy, unit).map_err(error)?,
        )?;
        item.set_item(
            "dE",
            row.delta
                .map(|d| mandacaru_engine::run_log::from_hartree(d, unit))
                .transpose()
                .map_err(error)?,
        )?;
        item.set_item("residual", row.residual)?;
        if let Some(m) = row.moment {
            item.set_item("moment", m)?;
        }
        scf_rows.append(item)?;
    }
    out.set_item("scf_iterations", scf_rows)?;
    out.set_item("kinetic_hartree", output.kinetic)?;
    out.set_item("electron_nuclear_hartree", output.electron_nuclear)?;
    out.set_item("hartree_hartree", output.hartree)?;
    out.set_item("exchange_correlation_hartree", output.exchange_correlation)?;
    out.set_item("nuclear_repulsion_hartree", output.nuclear_repulsion)?;
    out.set_item("entropy_term_hartree", output.entropy_term)?;
    out.set_item("second_order_hartree", output.second_order)?;
    out.set_item("exact_exchange_hartree", output.exact_exchange)?;
    out.set_item("hubbard_energy_hartree", output.hubbard_energy)?;
    if !output.hubbard.is_empty() {
        // The occupation matrices of the correlated shells (real harmonics, row-major, one per
        // spin channel).
        let shells = pyo3::types::PyList::empty(py);
        for shell in &output.hubbard {
            let item = PyDict::new(py);
            item.set_item("atom", shell.atom)?;
            item.set_item("symbol", shell.symbol.clone())?;
            item.set_item("l", shell.l)?;
            item.set_item("u_hartree", shell.u)?;
            item.set_item("j_hartree", shell.j)?;
            item.set_item("occupations", shell.occupations.clone())?;
            shells.append(item)?;
        }
        out.set_item("hubbard", shells)?;
    }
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
    // The k-points the orbitals were solved at (the space group's irreducible ones) with the
    // weight of their stars; the levels above are those of the whole list.
    out.set_item(
        "ibz_kpoints_fractional",
        output
            .irreducible_kpoints
            .iter()
            .map(|k| k.0)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "ibz_weights",
        output
            .irreducible_kpoints
            .iter()
            .map(|k| k.1)
            .collect::<Vec<_>>(),
    )?;
    if let Some(kept) = kept {
        // The converged state, for the forces and stress asked after the energy.
        let state = PyCrystalState {
            kept,
            project_translation,
        };
        out.set_item("crystal_state", Py::new(py, state)?)?;
    }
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
#[pyo3(signature = (context, numbers, positions, cell, spec_json, model, problem, state, *, mesh = [1, 1, 1], tolerance = 1e-8, max_iterations = 60, charge = 0.0, ghosts = Vec::new(), gamma = true, indices = None, parameters = None, product_form = false, gradient_floor = None, stress = false))]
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
    stress: bool,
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
                        stress,
                    )
                })
                .map_err(error)?;
            (
                response.forces,
                response.stress,
                response.energy,
                response.stationarity,
                response.reference_stationarity,
            )
        }};
    }
    let (forces, sigma, energy, stationarity, reference) = match &problem.inner {
        Quantum::Float64(p) => run!(f64, p),
        Quantum::Float32(p) => run!(f32, p),
    };
    let out = PyDict::new(py);
    out.set_item("forces_hartree_bohr", forces)?;
    if let Some(sigma) = sigma {
        out.set_item("stress_hartree_bohr3", sigma)?;
    }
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

/// The linear-response `U` (Cococcioni) of the shells of the `hubbard_u` request of an
/// all-electron crystal: per element `symbol`, `l`, `shells`, the bare and screened responses
/// (`chi0`, `chi`, 1/Hartree per shell), `u_hartree` and `analytic`. `alpha_hartree` is the uniform
/// shift of the element's shells (used by the difference of two shifted runs only). The state is
/// the one `nao_ae_crystal` solves with the same options (smearing, spin, spin-orbit); a
/// restricted or collinear semilocal state takes the coupled-perturbed response (`analytic`
/// true), a hybrid or a spinor state the central difference. A smeared state carries the
/// Fermi-surface term (a metal).
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, hubbard_u, alpha_hartree, *, functional = "lda", mesh = [1, 1, 1], smearing_ha = None, smearing = "fermi-dirac", exxdiv_treatment = "none", tolerance = 1e-8, max_iterations = 60, charge = 0.0, moments = None, unrestricted = false, free_moment = false, spin_orbit = false, moment_vectors = None, precision = "float64", gamma = true, symmetry = false, energy_scale = 1.0, unit = "Ha", self_consistent = false))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_hubbard_response<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    hubbard_u: &str,
    alpha_hartree: f64,
    functional: &str,
    mesh: [usize; 3],
    smearing_ha: Option<f64>,
    smearing: &str,
    exxdiv_treatment: &str,
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    moments: Option<Vec<f64>>,
    unrestricted: bool,
    free_moment: bool,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    precision: &str,
    gamma: bool,
    symmetry: bool,
    energy_scale: f64,
    unit: &str,
    self_consistent: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    if self_consistent {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "self_consistent hubbard_response is only implemented for PAW-LCAO crystals",
        ));
    }
    if smearing != "fermi-dirac" {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "the linear response of U of a NAO-AE crystal is built for Fermi-Dirac smearing (its Fermi-surface term is the Fermi-Dirac slope)",
        ));
    }
    let ctx = &context.inner;
    let (mut problem, ..) = problem_of(
        numbers,
        positions,
        cell,
        spec_json,
        functional,
        mesh,
        smearing_ha,
        smearing,
        exxdiv_treatment,
        tolerance,
        max_iterations,
        charge,
        moments,
        Vec::new(),
        unrestricted,
        gamma,
        symmetry,
        free_moment,
        spin_orbit,
        moment_vectors,
        Some(hubbard_u.to_string()),
        false,
    )?;
    if precision == "float32" {
        // the unperturbed state must converge: 1e-8 is below what float32 reaches, so the floor is set per type
        problem.options.tolerance = problem.options.tolerance.max(1e-5);
    }
    let rows = match precision {
        "float64" => py
            .detach(|| hubbard_response::<f64>(ctx, &problem, alpha_hartree))
            .map_err(error)?,
        "float32" => py
            .detach(|| hubbard_response::<f32>(ctx, &problem, alpha_hartree))
            .map_err(error)?,
        other => {
            return Err(PyValueError::new_err(format!(
                "precision must be \"float32\" or \"float64\", not {other:?}"
            )))
        }
    };
    rows.into_iter()
        .map(|row| {
            let out = PyDict::new(py);
            out.set_item("symbol", row.symbol)?;
            out.set_item("l", row.l)?;
            out.set_item("shells", row.shells)?;
            out.set_item("chi0", row.bare)?;
            out.set_item("chi", row.screened)?;
            out.set_item("u_hartree", row.u)?;
            out.set_item("analytic", row.analytic)?;
            out.set_item("u", row.u * energy_scale)?;
            out.set_item("unit", unit)?;
            Ok(out)
        })
        .collect()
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
    const REFUSED: [&str; 22] = [
        "load_crystal",
        "save_crystal",
        "checkpoint",
        "checkpoint_every",
        "resume",
        "save_hamiltonian",
        "load_hamiltonian",
        "hamiltonian",
        "excited_state",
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
    // The Tkatchenko-Scheffler correction depends on the geometry and the functional only; the
    // many-body one needs the Hirshfeld volumes of the state, which the atom-centered grid does
    // not give.
    if let Some(vdw) = options.get_item("vdw")? {
        if !vdw.is_none() && !vdw.eq(false)? && !vdw.eq("ts")? {
            refused.push(format!(
                "vdw={vdw} (a NAO-AE crystal takes vdw='ts', which needs the geometry and the functional only)"
            ));
        }
    }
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
    if method != "dft" && options.get_item("hubbard_u")?.is_some_and(|u| !u.is_none()) {
        refused.push("hubbard_u on a quantum or Hartree-Fock method (a method='dft' correction of the Kohn-Sham shells)".to_string());
    }
    if !["dft", "rhf", "uhf"].contains(&method) && moments.iter().any(|m| *m != 0.) {
        refused.push("initial magnetic moments on a quantum method (its model is the closed-shell Hartree-Fock one)".to_string());
    }
    if smearing == "tetrahedron" {
        refused.push(
            "smearing=\"tetrahedron\" (no tetrahedron weights on the atom-centered grid)"
                .to_string(),
        );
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

/// The `NAO-AE` recipe `spec_json` with `reference_functional` filled in from the functional `xc`
/// (`mandacaru_basis::nao_ae::with_reference_functional`), as JSON text.
#[pyfunction]
fn nao_ae_reference_functional(spec_json: &str, xc: &str) -> PyResult<String> {
    let spec: serde_json::Value =
        serde_json::from_str(spec_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(mandacaru_basis::nao_ae::with_reference_functional(&spec, xc).to_string())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCrystalState>()?;
    m.add_function(wrap_pyfunction!(nao_ae_reference_functional, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_refusals, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_hubbard_response, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_model, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_embedded_model, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_quantum_gradient, m)?)?;
    Ok(())
}
