//! PyO3 bindings for Born effective charges (DFT & variational quantum), crystal elastic
//! constants ($C_{ij}$), IR/Raman spectroscopy with Non-Analytical Correction (NAC), and
//! real-space LDOS / Tersoff–Hamann STM simulation. All numerics live in Rust.

use super::nao_ae_crystal::problem_of;
use super::{array, error, Array, PyContext};
use mandacaru_molecular::atom_centered::periodic::driver::Problem;
use mandacaru_molecular::atom_centered::periodic::{
    berry::{
        born_effective_charges as periodic_born_charges, polarization as periodic_polarization,
        PeriodicBornRequest,
    },
    dr_raman::{
        double_resonance_raman, DefectModel, DoubleResonanceRequest, DoubleResonanceResult,
    },
    elastic::{elastic_constants, ElasticMethod, ElasticRequest, ElasticResult},
    phonon_dispersion::{phonon_dispersion_and_epc, PhononDispersionRequest},
    phonons::{periodic_ir_raman, PeriodicSpectroscopyRequest, PeriodicSpectroscopyResult},
    response::Kernel as ResponseKernel,
};
use mandacaru_molecular::born_charges::AcousticSumRule;
use mandacaru_molecular::ldos::{LdosGrid, StmResult, WindowSmearing};
use mandacaru_molecular::real::MolecularReal;
use mandacaru_molecular::spectroscopy::{
    broaden_spectrum, ir_intensities, raman_activities, solve_normal_modes, Broadening, IrMode,
    NacParams, RamanMode, VibrationalModes,
};
use mandacaru_periodic::elastic::StrainConvention;
use nalgebra::DMatrix;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pub(crate) fn parse_smearing(smearing: &str, width_ha: f64) -> PyResult<WindowSmearing> {
    match smearing.to_ascii_lowercase().as_str() {
        "step" | "none" => Ok(WindowSmearing::Step),
        "gaussian" => Ok(WindowSmearing::Gaussian { sigma_ha: width_ha }),
        "fermi-dirac" | "fermi" => Ok(WindowSmearing::FermiDirac { width_ha }),
        other => Err(PyValueError::new_err(format!(
            "unknown LDOS smearing {other:?}; use 'step', 'gaussian', or 'fermi-dirac'"
        ))),
    }
}

pub(crate) fn parse_broadening(name: &str) -> PyResult<Broadening> {
    match name.to_ascii_lowercase().as_str() {
        "lorentzian" => Ok(Broadening::Lorentzian),
        "gaussian" => Ok(Broadening::Gaussian),
        other => Err(PyValueError::new_err(format!(
            "unknown spectral broadening {other:?}; use 'lorentzian' or 'gaussian'"
        ))),
    }
}

pub(crate) fn asr_dict<'py>(
    py: Python<'py>,
    asr: &AcousticSumRule,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("residual", asr.residual)?;
    d.set_item(
        "mean",
        array(py, &[3, 3], asr.mean.iter().flatten().copied().collect())?,
    )?;
    d.set_item("warning", asr.warning.as_deref())?;
    Ok(d)
}

pub(crate) fn born_tensors_array<'py>(
    py: Python<'py>,
    tensors: &[[[f64; 3]; 3]],
) -> PyResult<Array<'py, f64>> {
    let flat: Vec<f64> = tensors
        .iter()
        .flat_map(|t| t.iter().flat_map(|r| r.iter().copied()))
        .collect();
    array(py, &[tensors.len(), 3, 3], flat)
}

pub(crate) fn modes_dict<'py>(
    py: Python<'py>,
    modes: &VibrationalModes,
) -> PyResult<Bound<'py, PyDict>> {
    let n = modes.frequencies_cm1.len();
    let d = PyDict::new(py);
    d.set_item(
        "frequencies_ha",
        array(py, &[n], modes.frequencies_ha.clone())?,
    )?;
    d.set_item(
        "frequencies_cm1",
        array(py, &[n], modes.frequencies_cm1.clone())?,
    )?;
    d.set_item(
        "frequencies_thz",
        array(py, &[n], modes.frequencies_thz.clone())?,
    )?;
    let eigs_flat: Vec<f64> = modes.eigenvectors.iter().flatten().copied().collect();
    d.set_item("eigenvectors", array(py, &[n, n], eigs_flat)?)?;
    d.set_item(
        "masses_amu",
        array(py, &[modes.masses_amu.len()], modes.masses_amu.clone())?,
    )?;
    d.set_item("nac_applied", modes.nac_applied)?;
    d.set_item("q_direction", modes.q_direction.map(|q| q.to_vec()))?;
    Ok(d)
}

pub(crate) fn ir_list<'py>(py: Python<'py>, ir: &[IrMode]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for m in ir {
        let d = PyDict::new(py);
        d.set_item("mode", m.mode)?;
        d.set_item("frequency_cm1", m.frequency_cm1)?;
        d.set_item("frequency_thz", m.frequency_thz)?;
        d.set_item("mode_dipole", array(py, &[3], m.mode_dipole.to_vec())?)?;
        d.set_item("intensity_e2_amu", m.intensity_e2_amu)?;
        d.set_item("intensity_debye2_ang2_amu", m.intensity_debye2_ang2_amu)?;
        d.set_item("intensity_km_mol", m.intensity_km_mol)?;
        list.append(d)?;
    }
    Ok(list)
}

pub(crate) fn raman_list<'py>(
    py: Python<'py>,
    raman: &[RamanMode],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for m in raman {
        let d = PyDict::new(py);
        d.set_item("mode", m.mode)?;
        d.set_item("frequency_cm1", m.frequency_cm1)?;
        d.set_item("frequency_thz", m.frequency_thz)?;
        d.set_item(
            "tensor_au",
            array(py, &[3, 3], m.tensor_au.iter().flatten().copied().collect())?,
        )?;
        d.set_item("alpha_iso_au", m.alpha_iso_au)?;
        d.set_item("gamma_sq_au", m.gamma_sq_au)?;
        d.set_item("activity_au", m.activity_au)?;
        d.set_item("activity_ang4_amu", m.activity_ang4_amu)?;
        d.set_item("intensity_parallel_ang4_amu", m.intensity_parallel_ang4_amu)?;
        d.set_item(
            "intensity_perpendicular_ang4_amu",
            m.intensity_perpendicular_ang4_amu,
        )?;
        d.set_item("depolarization_polarized", m.depolarization_polarized)?;
        d.set_item("depolarization_natural", m.depolarization_natural)?;
        list.append(d)?;
    }
    Ok(list)
}

pub(crate) fn ldos_dict<'py>(py: Python<'py>, ldos: &LdosGrid) -> PyResult<Bound<'py, PyDict>> {
    let [nx, ny, nz] = ldos.shape;
    let d = PyDict::new(py);
    d.set_item("shape", vec![nx, ny, nz])?;
    d.set_item("origin_bohr", array(py, &[3], ldos.origin_bohr.to_vec())?)?;
    d.set_item(
        "step_bohr",
        array(
            py,
            &[3, 3],
            ldos.step_bohr.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item(
        "cell_bohr",
        match ldos.cell_bohr {
            Some(c) => Some(array(py, &[3, 3], c.iter().flatten().copied().collect())?),
            None => None,
        },
    )?;
    d.set_item("periodic", ldos.periodic)?;
    d.set_item("numbers", ldos.numbers.clone())?;
    d.set_item(
        "positions_bohr",
        array(
            py,
            &[ldos.positions_bohr.len(), 3],
            ldos.positions_bohr.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item("total", array(py, &[nx, ny, nz], ldos.total.clone())?)?;
    let ch_list = PyList::empty(py);
    for ch in &ldos.channels {
        ch_list.append(array(py, &[nx, ny, nz], ch.clone())?)?;
    }
    d.set_item("channels", ch_list)?;
    d.set_item("window_ha", ldos.window_ha.to_vec())?;
    d.set_item("fermi_ha", ldos.fermi_ha)?;
    d.set_item("integrated_states", ldos.integrated_states)?;
    Ok(d)
}

pub(crate) fn stm_dict<'py>(py: Python<'py>, stm: &StmResult) -> PyResult<Bound<'py, PyDict>> {
    let [nx, ny] = stm.shape;
    let d = PyDict::new(py);
    d.set_item("mode", stm.mode)?;
    d.set_item("bias_v", stm.bias_v)?;
    d.set_item("window_ha", stm.window_ha.to_vec())?;
    d.set_item("fermi_ha", stm.fermi_ha)?;
    d.set_item("shape", vec![nx, ny])?;
    d.set_item("x_ang", array(py, &[nx, ny], stm.x_ang.clone())?)?;
    d.set_item("y_ang", array(py, &[nx, ny], stm.y_ang.clone())?)?;
    d.set_item("image", array(py, &[nx, ny], stm.image.clone())?)?;
    d.set_item("image_units", stm.image_units)?;
    d.set_item("parameter", stm.parameter)?;
    d.set_item("clamped_pixels", stm.clamped_pixels)?;
    Ok(d)
}

fn elastic_dict<'py>(py: Python<'py>, res: &ElasticResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "stiffness_au",
        array(
            py,
            &[6, 6],
            res.stiffness_au.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item(
        "stiffness_gpa",
        array(
            py,
            &[6, 6],
            res.stiffness_gpa.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item(
        "compliance_inv_gpa",
        array(
            py,
            &[6, 6],
            res.compliance_inv_gpa.iter().flatten().copied().collect(),
        )?,
    )?;
    let mod_d = PyDict::new(py);
    let m = &res.moduli_gpa;
    mod_d.set_item("bulk_voigt", m.bulk_voigt)?;
    mod_d.set_item("bulk_reuss", m.bulk_reuss)?;
    mod_d.set_item("bulk_hill", m.bulk_hill)?;
    mod_d.set_item("shear_voigt", m.shear_voigt)?;
    mod_d.set_item("shear_reuss", m.shear_reuss)?;
    mod_d.set_item("shear_hill", m.shear_hill)?;
    mod_d.set_item("young_voigt", m.young_voigt)?;
    mod_d.set_item("young_reuss", m.young_reuss)?;
    mod_d.set_item("young_hill", m.young_hill)?;
    mod_d.set_item("poisson_voigt", m.poisson_voigt)?;
    mod_d.set_item("poisson_reuss", m.poisson_reuss)?;
    mod_d.set_item("poisson_hill", m.poisson_hill)?;
    mod_d.set_item("pugh_ratio", m.pugh_ratio)?;
    mod_d.set_item("universal_anisotropy", m.universal_anisotropy)?;
    d.set_item("moduli_gpa", mod_d)?;

    let stab_d = PyDict::new(py);
    stab_d.set_item("stable", res.stability.stable)?;
    stab_d.set_item(
        "eigenvalues",
        array(py, &[6], res.stability.eigenvalues.to_vec())?,
    )?;
    let crit_list = PyList::empty(py);
    for c in &res.stability.criteria {
        let cd = PyDict::new(py);
        cd.set_item("name", &c.name)?;
        cd.set_item("value", c.value)?;
        cd.set_item("satisfied", c.satisfied)?;
        crit_list.append(cd)?;
    }
    stab_d.set_item("criteria", crit_list)?;
    d.set_item("stability", stab_d)?;

    d.set_item(
        "equilibrium_stress_gpa",
        array(py, &[6], res.equilibrium_stress_gpa.to_vec())?,
    )?;
    d.set_item("volume_bohr3", res.volume_bohr3)?;
    d.set_item("space_group_number", res.space_group_number)?;
    d.set_item("space_group_symbol", &res.space_group_symbol)?;
    d.set_item("crystal_system", &res.crystal_system)?;
    d.set_item("point_group", &res.point_group)?;
    d.set_item("laue_class", &res.laue_class)?;
    d.set_item(
        "strain_directions",
        array(
            py,
            &[res.strain_directions.len(), 6],
            res.strain_directions.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item("deformed_runs", res.deformed_runs)?;
    d.set_item("fit_residual_gpa", res.fit_residual_gpa)?;
    d.set_item("method", res.method)?;
    d.set_item("convention", res.convention)?;
    d.set_item("relaxed_ions", res.relaxed_ions)?;
    Ok(d)
}

fn periodic_spec_dict<'py>(
    py: Python<'py>,
    res: &PeriodicSpectroscopyResult,
) -> PyResult<Bound<'py, PyDict>> {
    let n = res.force_constants.len();
    let d = PyDict::new(py);
    d.set_item(
        "force_constants",
        array(
            py,
            &[n, n],
            res.force_constants.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item("volume_bohr3", res.volume_bohr3)?;
    d.set_item(
        "masses_amu",
        array(py, &[res.masses_amu.len()], res.masses_amu.clone())?,
    )?;
    d.set_item("born_charges", born_tensors_array(py, &res.born_charges)?)?;
    d.set_item("sum_rule", asr_dict(py, &res.sum_rule)?)?;
    d.set_item(
        "dielectric_inf",
        array(
            py,
            &[3, 3],
            res.dielectric_inf.iter().flatten().copied().collect(),
        )?,
    )?;
    if let Some(da) = &res.dalpha_dr_au {
        let flat: Vec<f64> = da
            .iter()
            .flat_map(|a| {
                a.iter()
                    .flat_map(|b| b.iter().flat_map(|c| c.iter().copied()))
            })
            .collect();
        d.set_item("dalpha_dr_au", array(py, &[da.len(), 3, 3, 3], flat)?)?;
    } else {
        d.set_item("dalpha_dr_au", py.None())?;
    }
    d.set_item("modes", modes_dict(py, &res.modes)?)?;
    d.set_item("ir", ir_list(py, &res.ir)?)?;
    match &res.raman {
        Some(r) => d.set_item("raman", raman_list(py, r)?)?,
        None => d.set_item("raman", py.None())?,
    }
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, *, functional = "lda", mesh = [2, 2, 2], berry_mesh = None, smearing_ha = None, smearing = "fermi-dirac", exxdiv_treatment = "none", tolerance = 1e-9, max_iterations = 150, charge = 0.0, moments = None, ghosts = Vec::new(), precision = "float64", unrestricted = false, gamma = true, symmetry = true, free_moment = false, spin_orbit = false, moment_vectors = None, hubbard_u = None, ghf = false))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_polarization<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    functional: &str,
    mesh: [usize; 3],
    berry_mesh: Option<[usize; 3]>,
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
    symmetry: bool,
    free_moment: bool,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    hubbard_u: Option<String>,
    ghf: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (problem, ..) = problem_of(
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
    let size = berry_mesh.unwrap_or(mesh);
    let ctx = context.inner.clone();
    let pol = crate::cancel::detach_cancellable(py, &ctx, || match precision {
        "float64" => periodic_polarization::<f64>(&ctx, &problem, size),
        "float32" => periodic_polarization::<f32>(&ctx, &problem, size),
        other => Err(mandacaru_math::Error::Invalid(format!(
            "precision must be 'float64' or 'float32', got {other:?}"
        ))),
    })?;
    let d = PyDict::new(py);
    d.set_item("vector_au", array(py, &[3], pol.vector.to_vec())?)?;
    d.set_item("electronic", array(py, &[3], pol.electronic.to_vec())?)?;
    d.set_item("ionic", array(py, &[3], pol.ionic.to_vec())?)?;
    d.set_item("raw", array(py, &[3], pol.raw.to_vec())?)?;
    d.set_item("fractional", array(py, &[3], pol.fractional.to_vec())?)?;
    d.set_item(
        "quanta",
        array(py, &[3, 3], pol.quanta.iter().flatten().copied().collect())?,
    )?;
    d.set_item("volume_bohr3", pol.volume)?;
    d.set_item("size", pol.size.to_vec())?;
    d.set_item("warnings", pol.warnings)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, *, functional = "lda", mesh = [2, 2, 2], berry_mesh = None, displacement = 0.01, symmetry_reduce = true, impose_asr = false, smearing_ha = None, smearing = "fermi-dirac", exxdiv_treatment = "none", tolerance = 1e-9, max_iterations = 150, charge = 0.0, moments = None, ghosts = Vec::new(), precision = "float64", unrestricted = false, gamma = true, symmetry = true, free_moment = false, spin_orbit = false, moment_vectors = None, hubbard_u = None, ghf = false))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_born_charges<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    functional: &str,
    mesh: [usize; 3],
    berry_mesh: Option<[usize; 3]>,
    displacement: f64,
    symmetry_reduce: bool,
    impose_asr: bool,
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
    symmetry: bool,
    free_moment: bool,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    hubbard_u: Option<String>,
    ghf: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (problem, ..) = problem_of(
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
    let req = PeriodicBornRequest {
        berry_mesh,
        displacement,
        symmetry_reduce,
        impose_asr,
    };
    let ctx = context.inner.clone();
    let res = crate::cancel::detach_cancellable(py, &ctx, || match precision {
        "float64" => periodic_born_charges::<f64>(&ctx, &problem, &req),
        "float32" => periodic_born_charges::<f32>(&ctx, &problem, &req),
        other => Err(mandacaru_math::Error::Invalid(format!(
            "precision must be 'float64' or 'float32', got {other:?}"
        ))),
    })?;
    let d = PyDict::new(py);
    d.set_item("charges", born_tensors_array(py, &res.charges)?)?;
    match &res.corrected {
        Some(c) => d.set_item("corrected", born_tensors_array(py, c)?)?,
        None => d.set_item("corrected", py.None())?,
    }
    d.set_item("sum_rule", asr_dict(py, &res.sum_rule)?)?;
    d.set_item("displacement", res.displacement)?;
    d.set_item("berry_mesh", res.berry_mesh.to_vec())?;
    d.set_item("volume_bohr3", res.volume)?;
    d.set_item(
        "polarization_au",
        array(py, &[3], res.polarization.to_vec())?,
    )?;
    d.set_item("perturbed_runs", res.perturbed_runs)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, *, functional = "lda", mesh = [2, 2, 2], method = "stress_strain", convention = "lagrangian", strains = vec![0.005], use_symmetry = true, relax_ions = false, force_tolerance = 1e-4, max_relax_steps = 30, smearing_ha = None, smearing = "fermi-dirac", exxdiv_treatment = "none", tolerance = 1e-9, max_iterations = 150, charge = 0.0, moments = None, ghosts = Vec::new(), precision = "float64", unrestricted = false, gamma = true, symmetry = true, free_moment = false, spin_orbit = false, moment_vectors = None, hubbard_u = None, ghf = false))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_elastic<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    functional: &str,
    mesh: [usize; 3],
    method: &str,
    convention: &str,
    strains: Vec<f64>,
    use_symmetry: bool,
    relax_ions: bool,
    force_tolerance: f64,
    max_relax_steps: usize,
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
    symmetry: bool,
    free_moment: bool,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    hubbard_u: Option<String>,
    ghf: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let elastic_method = match method.to_ascii_lowercase().as_str() {
        "stress_strain" | "stress-strain" => ElasticMethod::StressStrain,
        "energy_strain" | "energy-strain" => ElasticMethod::EnergyStrain,
        other => {
            return Err(PyValueError::new_err(format!(
                "elastic method must be 'stress_strain' or 'energy_strain', got {other:?}"
            )))
        }
    };
    let strain_conv = match convention.to_ascii_lowercase().as_str() {
        "lagrangian" => StrainConvention::Lagrangian,
        "eulerian" => StrainConvention::Eulerian,
        other => {
            return Err(PyValueError::new_err(format!(
                "strain convention must be 'lagrangian' or 'eulerian', got {other:?}"
            )))
        }
    };
    let (problem, ..) = problem_of(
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
    let req = ElasticRequest {
        method: elastic_method,
        convention: strain_conv,
        strains,
        use_symmetry,
        relax_ions,
        force_tolerance,
        max_relax_steps,
        directions: None,
    };
    let ctx = context.inner.clone();
    let res = crate::cancel::detach_cancellable(py, &ctx, || match precision {
        "float64" => elastic_constants::<f64>(&ctx, &problem, &req),
        "float32" => elastic_constants::<f32>(&ctx, &problem, &req),
        other => Err(mandacaru_math::Error::Invalid(format!(
            "precision must be 'float64' or 'float32', got {other:?}"
        ))),
    })?;
    elastic_dict(py, &res)
}

#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, *, functional = "lda", mesh = [2, 2, 2], displacement = 0.01, berry_mesh = None, dielectric_kernel = "independent", dielectric_tda = false, compute_raman = true, nac = false, q_direction = [0.0, 0.0, 1.0], impose_asr = true, use_translational_invariance = true, masses_amu = None, smearing_ha = None, smearing = "fermi-dirac", exxdiv_treatment = "none", tolerance = 1e-9, max_iterations = 150, charge = 0.0, moments = None, ghosts = Vec::new(), precision = "float64", unrestricted = false, gamma = true, symmetry = false, free_moment = false, spin_orbit = false, moment_vectors = None, hubbard_u = None, ghf = false))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_ir_raman<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    functional: &str,
    mesh: [usize; 3],
    displacement: f64,
    berry_mesh: Option<[usize; 3]>,
    dielectric_kernel: &str,
    dielectric_tda: bool,
    compute_raman: bool,
    nac: bool,
    q_direction: [f64; 3],
    impose_asr: bool,
    use_translational_invariance: bool,
    masses_amu: Option<Vec<f64>>,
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
    symmetry: bool,
    free_moment: bool,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    hubbard_u: Option<String>,
    ghf: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let kernel = match dielectric_kernel.to_ascii_lowercase().as_str() {
        "independent" => ResponseKernel::Independent,
        "hartree" => ResponseKernel::Hartree,
        "adiabatic" => ResponseKernel::Adiabatic,
        other => {
            return Err(PyValueError::new_err(format!(
                "dielectric_kernel must be 'independent', 'hartree', or 'adiabatic', got {other:?}"
            )))
        }
    };
    let (problem, ..) = problem_of(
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
    let req = PeriodicSpectroscopyRequest {
        displacement,
        berry_mesh,
        dielectric_kernel: kernel,
        dielectric_tda,
        compute_raman,
        nac,
        q_direction,
        impose_asr,
        use_translational_invariance,
        masses_amu,
    };
    let ctx = context.inner.clone();
    let res = crate::cancel::detach_cancellable(py, &ctx, || match precision {
        "float64" => periodic_ir_raman::<f64>(&ctx, &problem, &req),
        "float32" => periodic_ir_raman::<f32>(&ctx, &problem, &req),
        other => Err(mandacaru_math::Error::Invalid(format!(
            "precision must be 'float64' or 'float32', got {other:?}"
        ))),
    })?;
    periodic_spec_dict(py, &res)
}

#[pyfunction]
#[pyo3(signature = (force_constants, masses_amu, born_charges, dielectric_inf, volume_bohr3, *, dalpha_dr_au = None, q_direction = None))]
fn apply_nac_spectroscopy<'py>(
    py: Python<'py>,
    force_constants: Vec<Vec<f64>>,
    masses_amu: Vec<f64>,
    born_charges: Vec<[[f64; 3]; 3]>,
    dielectric_inf: [[f64; 3]; 3],
    volume_bohr3: f64,
    dalpha_dr_au: Option<Vec<[[[f64; 3]; 3]; 3]>>,
    q_direction: Option<[f64; 3]>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = force_constants.len();
    if force_constants.iter().any(|r| r.len() != n) {
        return Err(PyValueError::new_err("force_constants must be square"));
    }
    let fc = DMatrix::from_fn(n, n, |r, c| force_constants[r][c]);
    let nac = q_direction.map(|q| NacParams {
        q_direction: q,
        volume_bohr3,
        born_charges: born_charges.clone(),
        dielectric_inf,
    });
    let modes = solve_normal_modes(&fc, &masses_amu, None, nac.as_ref()).map_err(error)?;
    let ir = ir_intensities(&modes, &born_charges).map_err(error)?;
    let raman = match &dalpha_dr_au {
        Some(da) => Some(raman_activities(&modes, da).map_err(error)?),
        None => None,
    };
    let d = PyDict::new(py);
    d.set_item("modes", modes_dict(py, &modes)?)?;
    d.set_item("ir", ir_list(py, &ir)?)?;
    match &raman {
        Some(r) => d.set_item("raman", raman_list(py, r)?)?,
        None => d.set_item("raman", py.None())?,
    }
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (positions_cm1, intensities, grid_cm1, *, width_cm1 = 15.0, broadening = "lorentzian", min_freq_cm1 = 1.0))]
fn broaden_vibrational_spectrum<'py>(
    py: Python<'py>,
    positions_cm1: Vec<f64>,
    intensities: Vec<f64>,
    grid_cm1: Vec<f64>,
    width_cm1: f64,
    broadening: &str,
    min_freq_cm1: f64,
) -> PyResult<Array<'py, f64>> {
    let profile = parse_broadening(broadening)?;
    let out = broaden_spectrum(
        &positions_cm1,
        &intensities,
        &grid_cm1,
        width_cm1,
        profile,
        min_freq_cm1,
    )
    .map_err(error)?;
    array(py, &[out.len()], out)
}

/// Finite-q supercell phonon dispersion for a periodic `NAO-AE` crystal.
#[pyfunction]
#[pyo3(signature = (
    context, numbers, positions, cell, spec_json,
    *,
    functional = "pbe",
    mesh = [1, 1, 1],
    smearing_ha = None,
    smearing = "fermi-dirac",
    exxdiv_treatment = "none",
    tolerance = 1e-8,
    max_iterations = 60,
    charge = 0.0,
    moments = None,
    ghosts = Vec::new(),
    unrestricted = false,
    gamma = true,
    symmetry = false,
    free_moment = false,
    spin_orbit = false,
    moment_vectors = None,
    hubbard_u = None,
    ghf = false,
    precision = "float64",
    supercell = [3, 3, 1],
    supercell_kmesh = [1, 1, 1],
    displacement = 0.02,
    impose_asr = true,
    q_points = Vec::new(),
    masses_amu = None,
))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_phonon_dispersion<'py>(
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
    unrestricted: bool,
    gamma: bool,
    symmetry: bool,
    free_moment: bool,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    hubbard_u: Option<String>,
    ghf: bool,
    precision: &str,
    supercell: [usize; 3],
    supercell_kmesh: [usize; 3],
    displacement: f64,
    impose_asr: bool,
    q_points: Vec<[f64; 3]>,
    masses_amu: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = &context.inner;
    let (problem, ..) = problem_of(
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
    let req = PhononDispersionRequest {
        supercell,
        displacement,
        supercell_kmesh,
        impose_asr,
        masses_amu,
        extract_epc: false,
        directions: None,
    };
    let q_list = if q_points.is_empty() {
        vec![[0.0, 0.0, 0.0]]
    } else {
        q_points
    };
    match precision {
        "float64" => phonon_dispersion_dict::<f64>(py, ctx, &problem, &req, &q_list),
        "float32" => phonon_dispersion_dict::<f32>(py, ctx, &problem, &req, &q_list),
        other => Err(PyValueError::new_err(format!(
            "precision must be 'float32' or 'float64', not {other:?}"
        ))),
    }
}

fn phonon_dispersion_dict<'py, R: MolecularReal + numpy::Element>(
    py: Python<'py>,
    ctx: &mandacaru_math::Context,
    problem: &Problem,
    req: &PhononDispersionRequest,
    q_list: &[[f64; 3]],
) -> PyResult<Bound<'py, PyDict>> {
    let (model, freqs) = crate::cancel::detach_cancellable(py, ctx, || {
        let (model, _) = phonon_dispersion_and_epc::<R>(ctx, problem, req)?;
        let freqs = model.dispersion_cm1(q_list)?;
        Ok((model, freqs))
    })?;
    let nq = q_list.len();
    let nmodes = freqs.first().map_or(0, Vec::len);
    let d = PyDict::new(py);
    d.set_item("supercell", model.supercell.to_vec())?;
    d.set_item(
        "q_points",
        array(py, &[nq, 3], q_list.iter().flatten().copied().collect())?,
    )?;
    d.set_item(
        "frequencies_cm1",
        array(py, &[nq, nmodes], freqs.into_iter().flatten().collect())?,
    )?;
    d.set_item(
        "masses_amu",
        array(py, &[model.masses_amu.len()], model.masses_amu)?,
    )?;
    Ok(d)
}

/// Double-Resonance (DR) Raman spectroscopy for periodic `NAO-AE` crystals (graphene D, G, D',
/// 2D/G' bands and laser-energy dispersion) using 4th-order KHD perturbation theory.
#[pyfunction]
#[pyo3(signature = (
    context, numbers, positions, cell, spec_json,
    *,
    functional = "pbe",
    mesh = [1, 1, 1],
    smearing_ha = None,
    smearing = "fermi-dirac",
    exxdiv_treatment = "none",
    tolerance = 1e-8,
    max_iterations = 60,
    charge = 0.0,
    moments = None,
    ghosts = Vec::new(),
    unrestricted = false,
    gamma = true,
    symmetry = false,
    free_moment = false,
    spin_orbit = false,
    moment_vectors = None,
    hubbard_u = None,
    ghf = false,
    precision = "float64",
    supercell = [3, 3, 1],
    supercell_kmesh = [1, 1, 1],
    displacement = 0.02,
    coarse_kmesh = [6, 6, 1],
    dense_kmesh = [24, 24, 1],
    q_mesh = [12, 12, 1],
    laser_energies_ev = vec![2.33],
    electronic_broadening_ev = 0.08,
    raman_fwhm_cm1 = 25.0,
    raman_min_cm1 = 800.0,
    raman_max_cm1 = 3200.0,
    raman_points = 600,
    temperature_k = 300.0,
    pol_in = [1.0, 0.0, 0.0],
    pol_out = [1.0, 0.0, 0.0],
    include_first_order = true,
    include_two_phonon = true,
    defect_model = "on_site",
    defect_strength_ev = 1.36,
    defect_atom = 0,
    defect_q_tf = 0.5,
    band_window_ev = 4.5,
    min_phonon_cm1 = 100.0,
    displacement_directions = None,
))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_double_resonance_raman<'py>(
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
    unrestricted: bool,
    gamma: bool,
    symmetry: bool,
    free_moment: bool,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    hubbard_u: Option<String>,
    ghf: bool,
    precision: &str,
    supercell: [usize; 3],
    supercell_kmesh: [usize; 3],
    displacement: f64,
    coarse_kmesh: [usize; 3],
    dense_kmesh: [usize; 3],
    q_mesh: [usize; 3],
    laser_energies_ev: Vec<f64>,
    electronic_broadening_ev: f64,
    raman_fwhm_cm1: f64,
    raman_min_cm1: f64,
    raman_max_cm1: f64,
    raman_points: usize,
    temperature_k: f64,
    pol_in: [f64; 3],
    pol_out: [f64; 3],
    include_first_order: bool,
    include_two_phonon: bool,
    defect_model: &str,
    defect_strength_ev: f64,
    defect_atom: usize,
    defect_q_tf: f64,
    band_window_ev: f64,
    min_phonon_cm1: f64,
    displacement_directions: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyDict>> {
    const EV_TO_HA: f64 = 1.0 / 27.211_386_245_988;
    let ctx = &context.inner;
    let (problem, ..) = problem_of(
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
    let defect = match defect_model.trim().to_ascii_lowercase().as_str() {
        "none" | "off" => DefectModel::None,
        "on_site" | "onsite" => DefectModel::OnSite {
            strength_ha: defect_strength_ev * EV_TO_HA,
            atom: defect_atom,
        },
        "screened_coulomb" | "coulomb" => DefectModel::ScreenedCoulomb {
            strength_ha: defect_strength_ev * EV_TO_HA,
            q_tf_bohr_inv: defect_q_tf,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown defect_model {other:?}; use 'none', 'on_site', or 'screened_coulomb'"
            )))
        }
    };
    let req = DoubleResonanceRequest {
        supercell,
        displacement,
        supercell_kmesh,
        coarse_kmesh,
        dense_kmesh,
        q_mesh,
        laser_energies_ev,
        electronic_broadening_ev,
        raman_fwhm_cm1,
        raman_grid: (raman_min_cm1, raman_max_cm1, raman_points),
        temperature_k,
        pol_in,
        pol_out,
        include_first_order,
        include_two_phonon,
        defect,
        band_window_ev,
        min_phonon_cm1,
        displacement_directions,
    };
    match precision {
        "float64" => double_resonance_dict(
            py,
            crate::cancel::detach_cancellable(py, ctx, || {
                double_resonance_raman::<f64>(ctx, &problem, &req)
            })?,
        ),
        "float32" => double_resonance_dict(
            py,
            crate::cancel::detach_cancellable(py, ctx, || {
                double_resonance_raman::<f32>(ctx, &problem, &req)
            })?,
        ),
        other => Err(PyValueError::new_err(format!(
            "precision must be 'float32' or 'float64', not {other:?}"
        ))),
    }
}

/// The result of one run as Python objects, arrays in the run's precision.
fn double_resonance_dict<R: MolecularReal + numpy::Element>(
    py: Python<'_>,
    out: DoubleResonanceResult<R>,
) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("fermi_ev", out.fermi_ev.report())?;
    d.set_item("supercell", out.supercell.to_vec())?;
    d.set_item("dense_kmesh", out.dense_kmesh.to_vec())?;
    d.set_item("q_mesh", out.q_mesh.to_vec())?;
    d.set_item(
        "gamma_phonons_cm1",
        array(
            py,
            &[out.gamma_phonons_cm1.len()],
            out.gamma_phonons_cm1.clone(),
        )?,
    )?;
    let list = PyList::empty(py);
    for sp in &out.spectra {
        let sd = PyDict::new(py);
        let n = sp.raman_shift_cm1.len();
        sd.set_item("laser_energy_ev", sp.laser_energy_ev)?;
        sd.set_item(
            "raman_shift_cm1",
            array(py, &[n], sp.raman_shift_cm1.clone())?,
        )?;
        sd.set_item(
            "intensity_first_order",
            array(py, &[n], sp.intensity_first_order.clone())?,
        )?;
        sd.set_item(
            "intensity_defect",
            array(py, &[n], sp.intensity_defect.clone())?,
        )?;
        sd.set_item(
            "intensity_two_phonon",
            array(py, &[n], sp.intensity_two_phonon.clone())?,
        )?;
        sd.set_item(
            "intensity_total",
            array(py, &[n], sp.intensity_total.clone())?,
        )?;
        list.append(sd)?;
    }
    d.set_item("spectra", list)?;
    d.set_item("txt", out.to_txt())?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nao_ae_crystal_polarization, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_born_charges, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_elastic, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_ir_raman, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_phonon_dispersion, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_double_resonance_raman, m)?)?;
    m.add_function(wrap_pyfunction!(apply_nac_spectroscopy, m)?)?;
    m.add_function(wrap_pyfunction!(broaden_vibrational_spectrum, m)?)?;
    Ok(())
}
