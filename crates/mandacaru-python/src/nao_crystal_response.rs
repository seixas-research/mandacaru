//! Binding of the linear response of a NAO crystal at `q = 0` (`atom_centered::periodic::
//! response`): the excitation roots and the dielectric function of the converged insulator. The
//! request's arrays in, the views' dictionaries out. No numerics here.
use super::nao_crystal::problem_of;
use super::{array, error, PyContext};
use mandacaru_math::propagator::Scheme;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{excitations, real_time},
    response::{Kernel, Request, Response},
    solid::realtime::Request as Kick,
};
use numpy::Complex64;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

fn direction_of(direction: Option<&Bound<'_, PyAny>>) -> PyResult<Option<[f64; 3]>> {
    let Some(d) = direction else {
        return Ok(None);
    };
    if let Ok(name) = d.extract::<String>() {
        return match name.as_str() {
            "x" => Ok(Some([1., 0., 0.])),
            "y" => Ok(Some([0., 1., 0.])),
            "z" => Ok(Some([0., 0., 1.])),
            _ => Err(PyValueError::new_err(format!(
                "direction must be 'x', 'y', 'z' or a 3-vector, not {name:?}"
            ))),
        };
    }
    match d.extract::<[f64; 3]>() {
        Ok(v) if v.iter().any(|c| *c != 0.) => Ok(Some(v)),
        _ => Err(PyValueError::new_err(
            "direction is 'x', 'y', 'z' or three components, not all zero",
        )),
    }
}

/// The options of the PAW-LCAO response that this solver does not take: refused by name.
fn refuse_unsupported(
    scissor: f64,
    cutoff: Option<f64>,
    alpha: Option<f64>,
    drude_damping: Option<f64>,
    solvent_optical_mode: Option<&str>,
    kpts: Option<[usize; 3]>,
    mesh: [usize; 3],
) -> PyResult<()> {
    let named = [
        (scissor != 0., "scissor"),
        (cutoff.is_some(), "cutoff"),
        (alpha.is_some(), "alpha"),
        (drude_damping.is_some(), "drude_damping"),
        (solvent_optical_mode.is_some(), "solvent_optical_mode"),
        (
            kpts.is_some_and(|k| k != mesh),
            "kpts other than the SCF's mesh",
        ),
    ];
    match named.iter().find(|(set, _)| *set) {
        Some((_, name)) => Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "the response of a NAO crystal takes no {name}"
        ))),
        None => Ok(()),
    }
}

/// The excitation roots and (when `energies` is given) the dielectric function of a NAO
/// insulator at `q = 0`. Energies come back in `unit` (`energy_scale` per Hartree). The state
/// options are those of `nao_crystal`.
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, *, functional = "lda", mesh = [1, 1, 1], smearing_ha = None, smearing = "fermi-dirac", exxdiv_treatment = "none", tolerance = 1e-8, max_iterations = 60, charge = 0.0, moments = None, ghosts = Vec::new(), precision = "float64", unrestricted = false, gamma = true, project_translation = false, symmetry = false, free_moment = false, spin_orbit = false, moment_vectors = None, hubbard_u = None, ghf = false, num_states = 5, approximation = "tda", spin = None, kernel = "adiabatic", bands = None, dielectric = false, energies = None, damping = 0.1, direction = None, energy_scale = 1.0, unit = "Ha", scissor = 0.0, cutoff = None, kpts = None, alpha = None, solvent_optical_mode = None, drude_damping = None, pbc = [true; 3]))]
#[allow(clippy::too_many_arguments)]
fn nao_crystal_excitations<'py>(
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
    precision: &str,
    unrestricted: bool,
    gamma: bool,
    project_translation: bool,
    symmetry: bool,
    free_moment: bool,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    hubbard_u: Option<String>,
    ghf: bool,
    num_states: usize,
    approximation: &str,
    spin: Option<&str>,
    kernel: &str,
    bands: Option<(usize, usize)>,
    dielectric: bool,
    energies: Option<Vec<f64>>,
    damping: f64,
    direction: Option<&Bound<'py, PyAny>>,
    energy_scale: f64,
    unit: &str,
    scissor: f64,
    cutoff: Option<f64>,
    kpts: Option<[usize; 3]>,
    alpha: Option<f64>,
    solvent_optical_mode: Option<&str>,
    drude_damping: Option<f64>,
    pbc: [bool; 3],
) -> PyResult<Bound<'py, PyDict>> {
    let _ = project_translation;
    if dielectric && pbc.contains(&false) && precision == "float32" {
        return Err(PyValueError::new_err(
            "the dielectric function of a NAO chain or layer runs at precision=\"float64\" only",
        ));
    }
    refuse_unsupported(
        scissor,
        cutoff,
        alpha,
        drude_damping,
        solvent_optical_mode,
        kpts,
        mesh,
    )?;
    // The window keeps that many empty bands per spin channel above the gap.
    let bands = bands.map_or(0, |(_, conduction)| conduction);
    let ctx = &context.inner;
    let tda = match approximation {
        "tda" => true,
        "casida" => false,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown approximation {other:?}: use 'tda' or 'casida'"
            )))
        }
    };
    let kernel_kind = match kernel {
        "adiabatic" => Kernel::Adiabatic,
        "hartree" => Kernel::Hartree,
        "independent" => Kernel::Independent,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown kernel {other:?}: use 'adiabatic', 'hartree' or 'independent'"
            )))
        }
    };
    let (mut problem, spins, _, _) = problem_of(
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
    problem.options.isolated = pbc.map(|p| !p);
    if problem.options.spinor && spin.is_some() {
        return Err(PyValueError::new_err(
            "a spinor crystal has no spin-adapted singlet or triplet classes: its roots are those of the two-component response (spin=None)",
        ));
    }
    let triplet = match (spin, spins) {
        (None | Some("singlet"), _) => false,
        (Some("triplet"), 1) => true,
        (Some("triplet"), _) => {
            return Err(PyValueError::new_err(
                "a spin-polarized crystal has no spin-adapted triplet: its roots are spin-conserving (spin=None)",
            ))
        }
        (Some(other), _) => {
            return Err(PyValueError::new_err(format!(
                "unknown spin {other:?}: use 'singlet' or 'triplet'"
            )))
        }
    };
    let request = Request {
        tda,
        kernel: kernel_kind,
        triplet,
        roots: num_states,
        bands,
        mesh_points: 1,
    };
    let (output, response): (_, Response) = match precision {
        "float64" => py
            .detach(crate::cancel::pooled(ctx, || {
                excitations::<f64>(ctx, &problem, &request)
            }))
            .map_err(error)?,
        "float32" => py
            .detach(crate::cancel::pooled(ctx, || {
                excitations::<f32>(ctx, &problem, &request)
            }))
            .map_err(error)?,
        other => {
            return Err(PyValueError::new_err(format!(
                "precision must be \"float32\" or \"float64\", not {other:?}"
            )))
        }
    };
    let direction = direction_of(direction)?;
    let shown = response.roots.len().min(num_states.max(1));
    let roots = &response.roots[..shown];
    let user = |v: f64| v * energy_scale;
    let out = PyDict::new(py);
    let view = PyDict::new(py);
    let n = roots.len();
    view.set_item(
        "energies",
        array(py, &[n], roots.iter().map(|r| user(r.energy)).collect())?,
    )?;
    view.set_item(
        "binding",
        array(
            py,
            &[n],
            roots
                .iter()
                .map(|r| user(response.onset - r.energy))
                .collect(),
        )?,
    )?;
    view.set_item("onset", user(response.onset))?;
    // The area of each root's line in Im epsilon along x, y and z: 4 pi^2 |T|^2 / (V w^2) * w.
    let weights: Vec<f64> = roots
        .iter()
        .flat_map(|r| {
            (0..3).map(move |a| {
                user(
                    4. * std::f64::consts::PI.powi(2) * r.moment[a].norm_sqr()
                        / (response.volume * r.energy * r.energy),
                )
            })
        })
        .collect();
    view.set_item("weights", array(py, &[n, 3], weights)?)?;
    view.set_item(
        "participation",
        array(py, &[n], roots.iter().map(|r| r.participation).collect())?,
    )?;
    let blocks = response.blocks * if spins == 2 { 2 } else { 1 };
    view.set_item(
        "kpoint_weights",
        array(
            py,
            &[n, blocks],
            roots
                .iter()
                .flat_map(|r| r.k_weights.iter().copied())
                .collect(),
        )?,
    )?;
    view.set_item(
        "dominant",
        roots
            .iter()
            .map(|r| {
                (
                    r.dominant.0 % response.blocks,
                    r.dominant.1,
                    r.dominant.2,
                    r.dominant.3,
                )
            })
            .collect::<Vec<_>>(),
    )?;
    view.set_item(
        "dominant_channels",
        roots.iter().map(|r| r.channel).collect::<Vec<_>>(),
    )?;
    view.set_item("spin", if triplet { "triplet" } else { "singlet" })?;
    view.set_item("kernel", kernel)?;
    view.set_item("approximation", approximation)?;
    view.set_item(
        "static_tensor",
        array(
            py,
            &[3, 3],
            response.static_tensor().iter().flatten().copied().collect(),
        )?,
    )?;
    view.set_item("mesh", (mesh[0], mesh[1], mesh[2]))?;
    view.set_item("kpoints", response.kpoints)?;
    view.set_item("bands", response.bands.to_vec())?;
    view.set_item("transitions", response.transitions)?;
    view.set_item("hermiticity", response.hermiticity)?;
    view.set_item("residuals", vec![0.0f64; n])?;
    view.set_item("converged", output.converged)?;
    view.set_item("solver", "dense")?;
    view.set_item("f_sum", response.f_sum().to_vec())?;
    view.set_item("electrons", response.electrons)?;
    view.set_item("energy_unit", unit)?;
    view.set_item(
        "record",
        vec![
            ("approximation".to_string(), approximation.to_string()),
            ("kernel".to_string(), kernel.to_string()),
            (
                "spin".to_string(),
                if triplet { "triplet" } else { "singlet" }.to_string(),
            ),
            ("transitions".to_string(), response.transitions.to_string()),
            ("kpoints".to_string(), response.kpoints.to_string()),
            (
                format!("onset_{unit}"),
                format!("{:.6}", user(response.onset)),
            ),
            (
                format!("first_root_{unit}"),
                roots
                    .first()
                    .map_or("none".to_string(), |r| format!("{:.6}", user(r.energy))),
            ),
            (
                "hermiticity".to_string(),
                format!("{:.3e}", response.hermiticity),
            ),
        ],
    )?;
    out.set_item("excitations", view)?;
    let grid = match (dielectric, energies) {
        (_, Some(grid)) => Some(grid),
        // The default window: 0 to 20 eV in 0.05 eV steps (user units of the energy scale).
        (true, None) => Some(
            mandacaru_periodic::optics::dielectric::default_frequencies()
                .iter()
                .map(|e| e * energy_scale)
                .collect(),
        ),
        (false, None) => None,
    };
    if let Some(grid) = grid {
        let dict = PyDict::new(py);
        let hartree = |v: f64| v / energy_scale;
        let m = grid.len();
        let frequencies: Vec<f64> = grid.iter().map(|e| hartree(*e)).collect();
        let tensors: Vec<_> = frequencies
            .iter()
            .map(|e| response.tensor(*e, hartree(damping)))
            .collect();
        let along: Vec<_> = tensors
            .iter()
            .map(|t| Response::along(t, direction))
            .collect();
        let flat: Vec<Complex64> = tensors
            .iter()
            .flat_map(|t| t.iter().flatten().map(|v| Complex64::new(v.re, v.im)))
            .collect();
        dict.set_item("energies", array(py, &[m], grid.clone())?)?;
        dict.set_item("tensor", array(py, &[m, 3, 3], flat)?)?;
        dict.set_item(
            "epsilon",
            array(
                py,
                &[m],
                along.iter().map(|v| Complex64::new(v.re, v.im)).collect(),
            )?,
        )?;
        dict.set_item(
            "loss",
            array(
                py,
                &[m],
                along
                    .iter()
                    .map(|e| -(Complex64::new(1., 0.) / Complex64::new(e.re, e.im)).im)
                    .collect(),
            )?,
        )?;
        // `2 omega Im sqrt(epsilon) / c`: 1/Bohr in Hartree, 1/Angstrom otherwise.
        let epsilon: Vec<mandacaru_math::C64> = along
            .iter()
            .map(|v| mandacaru_math::C64::new(v.re, v.im))
            .collect();
        dict.set_item(
            "absorption",
            array(
                py,
                &[m],
                mandacaru_math::units::to_user(
                    &mandacaru_periodic::optics::dielectric::absorption(&frequencies, &epsilon),
                    mandacaru_math::units::Quantity::Wavenumber,
                    unit == "Ha",
                    1,
                )
                .map_err(error)?,
            )?,
        )?;
        dict.set_item(
            "static_tensor",
            array(
                py,
                &[3, 3],
                response.static_tensor().iter().flatten().copied().collect(),
            )?,
        )?;
        let f = response.f_sum();
        dict.set_item("sum_rule", f.to_vec())?;
        dict.set_item("damping", damping)?;
        dict.set_item("onset", user(response.onset))?;
        dict.set_item("kernel", kernel)?;
        dict.set_item("direction", direction.map(|d| d.to_vec()))?;
        dict.set_item("mesh", (mesh[0], mesh[1], mesh[2]))?;
        dict.set_item("kpoints", response.kpoints)?;
        dict.set_item("kpoints_diagonalized", response.kpoints)?;
        dict.set_item("momentum_residual", response.hermiticity)?;
        dict.set_item("scissor", 0.0)?;
        dict.set_item("cutoff", py.None())?;
        dict.set_item("bands", response.bands.to_vec())?;
        dict.set_item("transitions", response.transitions)?;
        dict.set_item("electrons", response.electrons)?;
        dict.set_item("functional", functional)?;
        dict.set_item("energy_unit", unit)?;
        dict.set_item(
            "record",
            vec![
                ("kernel".to_string(), kernel.to_string()),
                ("approximation".to_string(), approximation.to_string()),
                (format!("damping_{unit}"), format!("{damping:.6}")),
                (
                    format!("onset_{unit}"),
                    format!("{:.6}", user(response.onset)),
                ),
                ("frequencies".to_string(), m.to_string()),
                ("transitions".to_string(), response.transitions.to_string()),
                (
                    "electrons".to_string(),
                    format!("{:.6}", response.electrons),
                ),
                ("static_dielectric_diagonal".to_string(), {
                    let t = response.static_tensor();
                    format!("{:.6} {:.6} {:.6}", t[0][0], t[1][1], t[2][2])
                }),
            ],
        )?;
        out.set_item("dielectric", dict)?;
    }
    Ok(out)
}

/// The real-time propagation of a NAO insulator under a step of the vector potential
/// (velocity gauge) on the whole k mesh. The dictionary is the one of a crystal's native
/// real-time record (`times_au`, `current_au`, `corrected_au`, ...), so the same view reads it.
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, *, direction = None, strength = 0.002, time_step = 0.005, duration = 40.0, atomic_units = false, kernel = "adiabatic", functional = "lda", mesh = [1, 1, 1], smearing_ha = None, smearing = "fermi-dirac", exxdiv_treatment = "none", tolerance = 1e-8, max_iterations = 60, charge = 0.0, moments = None, ghosts = Vec::new(), precision = "float64", unrestricted = false, gamma = true, project_translation = false, symmetry = false, free_moment = false, spin_orbit = false, moment_vectors = None, hubbard_u = None, ghf = false, kick = "density", gauge = None, propagator = "etrs", corrector_tolerance = 1e-6, max_energy_drift = Some(0.05), kpts = None, pbc = [true; 3]))]
#[allow(clippy::too_many_arguments)]
fn nao_crystal_real_time<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    direction: Option<&Bound<'py, PyAny>>,
    strength: f64,
    time_step: f64,
    duration: f64,
    atomic_units: bool,
    kernel: &str,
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
    precision: &str,
    unrestricted: bool,
    gamma: bool,
    project_translation: bool,
    symmetry: bool,
    free_moment: bool,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    hubbard_u: Option<String>,
    ghf: bool,
    kick: &str,
    gauge: Option<&str>,
    propagator: &str,
    corrector_tolerance: f64,
    max_energy_drift: Option<f64>,
    kpts: Option<[usize; 3]>,
    pbc: [bool; 3],
) -> PyResult<Bound<'py, PyDict>> {
    let _ = (project_translation, corrector_tolerance, max_energy_drift);
    if pbc.contains(&false) && precision == "float32" {
        return Err(PyValueError::new_err(
            "the real-time propagation of a NAO chain or layer runs at precision=\"float64\" only",
        ));
    }
    let unsupported = |what: &str| {
        pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "the real-time propagation of a NAO crystal runs {what} only"
        ))
    };
    if kick != "density" {
        return Err(unsupported("the vector-potential kick (kick='density')"));
    }
    if gauge.is_some_and(|g| g != "velocity") {
        return Err(unsupported("the velocity gauge"));
    }
    if propagator != "etrs" {
        return Err(unsupported("the etrs propagator"));
    }
    if kpts.is_some_and(|k| k != mesh) {
        return Err(unsupported("the mesh of the SCF (kpts is the SCF's mesh)"));
    }
    let ctx = &context.inner;
    let (mut problem, _, _, _) = problem_of(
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
    problem.options.isolated = pbc.map(|p| !p);
    use mandacaru_math::units::{from_user, Quantity};
    if kernel != "adiabatic" {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "the real-time propagation of a NAO crystal runs the functional's own Hamiltonian: kernel='adiabatic'",
        ));
    }
    let direction = match direction {
        None => [0., 0., 1.],
        Some(d) => {
            if let Ok(name) = d.extract::<String>() {
                match name.as_str() {
                    "x" => [1., 0., 0.],
                    "y" => [0., 1., 0.],
                    "z" => [0., 0., 1.],
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "direction must be 'x', 'y', 'z' or a 3-vector, not {name:?} (one run per axis)"
                        )))
                    }
                }
            } else {
                d.extract::<[f64; 3]>().map_err(|_| {
                    PyValueError::new_err("direction must be 'x', 'y', 'z' or a 3-vector")
                })?
            }
        }
    };
    let (strength, time_step, duration) = (
        from_user(strength, Quantity::Wavenumber, atomic_units),
        from_user(time_step, Quantity::Time, atomic_units),
        from_user(duration, Quantity::Time, atomic_units),
    );
    if !(time_step > 0.) || !(duration > 0.) {
        return Err(PyValueError::new_err(
            "the time step and the duration are positive",
        ));
    }
    let request = Kick {
        direction,
        strength,
        time_step,
        steps: (duration / time_step).round().max(1.) as usize,
    };
    let (_, run) = match precision {
        "float64" => py
            .detach(crate::cancel::pooled(ctx, || {
                real_time::<f64>(ctx, &problem, &request)
            }))
            .map_err(error)?,
        "float32" => py
            .detach(crate::cancel::pooled(ctx, || {
                real_time::<f32>(ctx, &problem, &request)
            }))
            .map_err(error)?,
        other => {
            return Err(PyValueError::new_err(format!(
                "precision must be \"float32\" or \"float64\", not {other:?}"
            )))
        }
    };
    let nt = run.times.len();
    let out = PyDict::new(py);
    out.set_item("times_au", array(py, &[nt], run.times.clone())?)?;
    out.set_item(
        "current_au",
        array(
            py,
            &[nt, 3],
            run.current.iter().flatten().copied().collect(),
        )?,
    )?;
    let along: Vec<f64> = run
        .current
        .iter()
        .map(|j| (0..3).map(|a| j[a] * run.direction[a]).sum())
        .collect();
    out.set_item("along_au", array(py, &[nt], along)?)?;
    out.set_item("corrected_au", array(py, &[nt], run.corrected())?)?;
    out.set_item("norm_error", array(py, &[nt], run.norm_errors.clone())?)?;
    out.set_item("worst_norm_error", run.norm_error)?;
    out.set_item("builds", run.passes)?;
    out.set_item("electrons", run.electrons)?;
    out.set_item("diamagnetic", vec![run.diamagnetic])?;
    out.set_item("deficit", vec![run.electrons - run.diamagnetic])?;
    out.set_item("diamagnetic_source", "band sum")?;
    out.set_item("volume_bohr3", run.volume)?;
    out.set_item("mesh", (mesh[0], mesh[1], mesh[2]))?;
    out.set_item("functional", functional)?;
    out.set_item("propagator", "etrs")?;
    out.set_item("kernel", "adiabatic")?;
    out.set_item("kick", "density")?;
    out.set_item("gauge", "velocity")?;
    out.set_item("strength_au", strength)?;
    out.set_item("direction", run.direction.to_vec())?;
    out.set_item("time_step_au", time_step)?;
    out.set_item("steps", request.steps)?;
    // The crystal propagation takes the ETRS step with one predictor: no corrector and no
    // energy of the state, so the record has none of their entries.
    let scheme = Scheme::Etrs;
    out.set_item("width_ha", run.width)?;
    out.set_item("step_width", time_step * run.width)?;
    out.set_item("step_width_bound", scheme.step_width_bound())?;
    let warning = scheme.step_warning(time_step, run.width);
    out.set_item("warning", &warning)?;
    if let Some(message) = warning {
        // Level 4 is the caller of `get_real_time`.
        let category = py.get_type::<pyo3::exceptions::PyRuntimeWarning>();
        PyErr::warn(py, &category, &std::ffi::CString::new(message)?, 4)?;
    }
    out.set_item("kpoints", run.kpoints)?;
    out.set_item(
        "symmetry",
        if run.operations > 1 {
            format!(
                "little group of the field, {} operations: irreducible k-points",
                run.operations
            )
        } else {
            "none: the whole mesh".to_string()
        },
    )?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nao_crystal_excitations, m)?)?;
    m.add_function(wrap_pyfunction!(nao_crystal_real_time, m)?)?;
    Ok(())
}
