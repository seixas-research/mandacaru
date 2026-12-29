//! PyO3 bindings for all-electron `NAO-AE` DFPT phonons, Vibrational Density of States (VDOS),
//! normal-mode visualization (animation trajectories and static velocity/displacement vectors),
//! electron–phonon coupling (EPC), isotropic Migdal–Eliashberg superconductivity, and
//! first-principles BCS theory parameter approximation.
//!
//! All numerical computation, supercell tiling, Fourier interpolation, and spectral integration
//! live in Rust (`mandacaru-molecular`); the Python layer only performs thin I/O and ASE wrapping.

use super::nao_ae_crystal::problem_of;
use super::{array, PyContext};
use mandacaru_molecular::atom_centered::periodic::driver::Problem;
use mandacaru_molecular::atom_centered::periodic::{
    dfpt::{
        dfpt_epc_superconductivity, dfpt_phonons, fd_phonons_and_vdos, vdos_from_force_constants,
        DfptPhononResult, DfptRequest, DfptSuperconductivityRequest,
    },
    phonon_dispersion::{ForceConstantModel, PhononDispersionRequest, HA_TO_CM1},
};
use mandacaru_molecular::normal_modes::{
    build_normal_mode_static_vectors, build_normal_mode_trajectory, format_normal_mode_axsf,
    format_normal_mode_xsf, VdosMethod, VdosRequest, VdosResult, VectorScale, CM1_TO_THZ,
};
use mandacaru_molecular::real::MolecularReal;
use mandacaru_molecular::superconductivity::EliashbergReal;
use mandacaru_molecular::superconductivity::{
    approximate_bcs_parameters as bcs_approx_core, solve_isotropic_eliashberg, spectrum_from_a2f,
    BcsParameters, EliashbergOptions, EliashbergResult, EliashbergSpectrum,
};
use nalgebra::DMatrix;
use num_complex::Complex;
use numpy::{
    Element, PyArrayDescrMethods, PyReadonlyArray1, PyReadonlyArray3, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// The scalar of a run: its arrays leave in it, its Python floats report it.
trait Scalar: MolecularReal + EliashbergReal + Element {}
impl<T: MolecularReal + EliashbergReal + Element> Scalar for T {}

fn is_float32(precision: &str) -> PyResult<bool> {
    match precision {
        "float32" => Ok(true),
        "float64" => Ok(false),
        other => Err(PyValueError::new_err(format!(
            "precision must be \"float32\" or \"float64\", not {other:?}"
        ))),
    }
}

/// Whether a serialized `force_constants` dictionary holds a float32 model.
fn float32_model(d: &Bound<'_, PyDict>) -> PyResult<bool> {
    let phi = d
        .get_item("phi_r")?
        .ok_or_else(|| PyValueError::new_err("force_constants missing 'phi_r'"))?;
    Ok(phi
        .cast::<PyUntypedArray>()
        .is_ok_and(|a| a.dtype().is_equiv_to(&numpy::dtype::<f32>(phi.py()))))
}

fn narrowed<R: Scalar>(values: Vec<f64>) -> Vec<R> {
    values.into_iter().map(R::constant).collect()
}

fn reported<R: Scalar>(value: Option<R>) -> Option<f64> {
    value.map(|v| v.report())
}

fn parse_vdos_method(name: &str) -> PyResult<VdosMethod> {
    match name.trim().to_ascii_lowercase().as_str() {
        "gaussian" | "gauss" => Ok(VdosMethod::Gaussian),
        "lorentzian" | "lorentz" => Ok(VdosMethod::Lorentzian),
        "tetrahedron" | "blochl" | "linear-tetrahedron" => Ok(VdosMethod::Tetrahedron),
        other => Err(PyValueError::new_err(format!(
            "unknown VDOS method {other:?}; use 'gaussian', 'lorentzian', or 'tetrahedron'"
        ))),
    }
}

fn parse_vector_scale(name: &str) -> PyResult<VectorScale> {
    match name.trim().to_ascii_lowercase().as_str() {
        "displacement" | "displacement_angstrom" | "angstrom" => {
            Ok(VectorScale::DisplacementAngstrom)
        }
        "velocity_ang_fs" | "ang_fs" | "velocity" => Ok(VectorScale::VelocityAngPerFs),
        "velocity_ase" | "ase" => Ok(VectorScale::VelocityAse),
        other => Err(PyValueError::new_err(format!(
            "unknown vector_scale {other:?}; use 'displacement', 'velocity_ang_fs', or 'velocity_ase'"
        ))),
    }
}

fn vdos_dict<'py, R: Scalar>(py: Python<'py>, v: &VdosResult<R>) -> PyResult<Bound<'py, PyDict>> {
    let n = v.frequencies_cm1.len();
    let n_atoms = v.projected_dos.len();
    let d = PyDict::new(py);
    d.set_item("method", v.method.as_str())?;
    d.set_item("q_mesh", v.q_mesh.to_vec())?;
    d.set_item(
        "frequencies_cm1",
        array(py, &[n], v.frequencies_cm1.clone())?,
    )?;
    d.set_item(
        "frequencies_thz",
        array(py, &[n], v.frequencies_thz.clone())?,
    )?;
    d.set_item(
        "frequencies_mev",
        array(py, &[n], v.frequencies_mev.clone())?,
    )?;
    d.set_item("total_dos", array(py, &[n], v.total_dos.clone())?)?;
    d.set_item("integrated_dos", array(py, &[n], v.integrated_dos.clone())?)?;
    let proj_flat: Vec<R> = v.projected_dos.iter().flatten().copied().collect();
    d.set_item("projected_dos", array(py, &[n_atoms, n], proj_flat)?)?;
    d.set_item("debye_temperature_k", v.debye_temperature_k.report())?;
    d.set_item("max_frequency_cm1", v.max_frequency_cm1.report())?;
    d.set_item("omega2_cm1", v.omega2_cm1.report())?;
    d.set_item("omega_log_cm1", v.omega_log_cm1.report())?;
    d.set_item("imaginary_modes", v.imaginary_modes)?;
    let tlist = PyList::empty(py);
    for th in &v.thermodynamics {
        let td = PyDict::new(py);
        td.set_item("temperature_k", th.temperature_k.report())?;
        td.set_item("zero_point_energy_ev", th.zero_point_energy_ev.report())?;
        td.set_item("free_energy_ev", th.free_energy_ev.report())?;
        td.set_item("internal_energy_ev", th.internal_energy_ev.report())?;
        td.set_item("entropy_ev_per_k", th.entropy_ev_per_k.report())?;
        td.set_item("heat_capacity_ev_per_k", th.heat_capacity_ev_per_k.report())?;
        tlist.append(td)?;
    }
    d.set_item("thermodynamics", tlist)?;
    Ok(d)
}

fn ifc_model_to_dict<'py, R: Scalar>(
    py: Python<'py>,
    model: &ForceConstantModel<R>,
) -> PyResult<Bound<'py, PyDict>> {
    let n_r = model.ifc.len();
    let n_atoms = model.numbers.len();
    let dim = 3 * n_atoms;
    let mut phi_flat = Vec::with_capacity(n_r * dim * dim);
    for mat in &model.ifc {
        for r in 0..dim {
            for c in 0..dim {
                phi_flat.push(mat[(r, c)]);
            }
        }
    }
    let d = PyDict::new(py);
    d.set_item("supercell", model.supercell.to_vec())?;
    d.set_item(
        "cell_bohr",
        array(py, &[3, 3], model.cell.iter().flatten().copied().collect())?,
    )?;
    d.set_item("numbers", model.numbers.clone())?;
    d.set_item(
        "positions_bohr",
        array(
            py,
            &[n_atoms, 3],
            model.positions.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item(
        "masses_amu",
        array(py, &[n_atoms], model.masses_amu.clone())?,
    )?;
    d.set_item("phi_r", array(py, &[n_r, dim, dim], phi_flat)?)?;
    Ok(d)
}

fn ifc_model_from_dict<R: Scalar>(d: &Bound<'_, PyDict>) -> PyResult<ForceConstantModel<R>> {
    let sc_vec: Vec<usize> = d
        .get_item("supercell")?
        .ok_or_else(|| PyValueError::new_err("force_constants missing 'supercell'"))?
        .extract()?;
    if sc_vec.len() != 3 {
        return Err(PyValueError::new_err("supercell must have 3 entries"));
    }
    let supercell = [sc_vec[0], sc_vec[1], sc_vec[2]];
    let cell_vec: Vec<Vec<f64>> = d
        .get_item("cell_bohr")?
        .ok_or_else(|| PyValueError::new_err("force_constants missing 'cell_bohr'"))?
        .extract()?;
    let cell: [[f64; 3]; 3] = [
        [cell_vec[0][0], cell_vec[0][1], cell_vec[0][2]],
        [cell_vec[1][0], cell_vec[1][1], cell_vec[1][2]],
        [cell_vec[2][0], cell_vec[2][1], cell_vec[2][2]],
    ];
    let numbers: Vec<u8> = d
        .get_item("numbers")?
        .ok_or_else(|| PyValueError::new_err("force_constants missing 'numbers'"))?
        .extract()?;
    let positions: Vec<[f64; 3]> = d
        .get_item("positions_bohr")?
        .ok_or_else(|| PyValueError::new_err("force_constants missing 'positions_bohr'"))?
        .extract()?;
    let masses = d
        .get_item("masses_amu")?
        .ok_or_else(|| PyValueError::new_err("force_constants missing 'masses_amu'"))?;
    // Arrays of the run's dtype are copied as they are; lists are Python floats.
    let masses_amu: Vec<R> = match masses.extract::<PyReadonlyArray1<'_, R>>() {
        Ok(a) => a.as_array().iter().copied().collect(),
        Err(_) => narrowed(masses.extract()?),
    };
    let phi = d
        .get_item("phi_r")?
        .ok_or_else(|| PyValueError::new_err("force_constants missing 'phi_r'"))?;
    let dim = 3 * numbers.len();
    let ifc: Vec<DMatrix<R>> = match phi.extract::<PyReadonlyArray3<'_, R>>() {
        Ok(a) => {
            let a = a.as_array();
            if a.shape()[1] != dim || a.shape()[2] != dim {
                return Err(PyValueError::new_err("phi_r must be (cells, 3N, 3N)"));
            }
            (0..a.shape()[0])
                .map(|cell| DMatrix::from_fn(dim, dim, |r, c| a[[cell, r, c]]))
                .collect()
        }
        Err(_) => {
            let nested: Vec<Vec<Vec<f64>>> = phi.extract()?;
            let mut ifc = Vec::with_capacity(nested.len());
            for mat_rows in nested {
                let mut mat = DMatrix::<R>::zeros(dim, dim);
                for (r, row) in mat_rows.iter().enumerate() {
                    for (c, &val) in row.iter().enumerate() {
                        mat[(r, c)] = R::constant(val);
                    }
                }
                ifc.push(mat);
            }
            ifc
        }
    };
    ForceConstantModel::new(supercell, cell, numbers, positions, masses_amu, ifc, false)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

fn dfpt_phonons_dict<'py, R: Scalar>(
    py: Python<'py>,
    res: &DfptPhononResult<R>,
) -> PyResult<Bound<'py, PyDict>> {
    let n_atoms = res.numbers.len();
    let dim = 3 * n_atoms;
    let d = PyDict::new(py);
    d.set_item(
        "cell_bohr",
        array(
            py,
            &[3, 3],
            res.cell_bohr.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item("numbers", res.numbers.clone())?;
    d.set_item(
        "positions_bohr",
        array(
            py,
            &[n_atoms, 3],
            res.positions_bohr.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item("masses_amu", array(py, &[n_atoms], res.masses_amu.clone())?)?;
    d.set_item("q_mesh", res.q_mesh.to_vec())?;
    d.set_item("fermi_ha", res.fermi_ha.report())?;

    let q_list = PyList::empty(py);
    for qp in &res.q_points {
        let qd = PyDict::new(py);
        qd.set_item("q_frac", array(py, &[3], qp.q_frac.to_vec())?)?;
        qd.set_item("weight", qp.weight)?;
        qd.set_item(
            "frequencies_ha",
            array(py, &[dim], qp.frequencies_ha.clone())?,
        )?;
        qd.set_item(
            "frequencies_cm1",
            array(py, &[dim], qp.frequencies_cm1.clone())?,
        )?;
        qd.set_item(
            "frequencies_thz",
            array(py, &[dim], qp.frequencies_thz.clone())?,
        )?;
        // Eigenvectors stored as [row = 3*atom+alpha, col = mode]
        let mut re_flat = Vec::with_capacity(dim * dim);
        let mut im_flat = Vec::with_capacity(dim * dim);
        for r in 0..dim {
            for c in 0..dim {
                let z = qp.eigenvectors[(r, c)];
                re_flat.push(z.re);
                im_flat.push(z.im);
            }
        }
        qd.set_item("eigenvectors_re", array(py, &[dim, dim], re_flat)?)?;
        qd.set_item("eigenvectors_im", array(py, &[dim, dim], im_flat)?)?;
        qd.set_item("iterations", qp.iterations.clone())?;
        qd.set_item("max_residual", qp.max_residual.report())?;
        qd.set_item("all_converged", qp.all_converged)?;
        q_list.append(qd)?;
    }
    d.set_item("q_points", q_list)?;

    let n_disp = res.dispersion_q_points.len();
    d.set_item(
        "dispersion_q_points",
        array(
            py,
            &[n_disp, 3],
            res.dispersion_q_points.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item(
        "dispersion_cm1",
        array(
            py,
            &[n_disp, dim],
            res.dispersion_cm1.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item(
        "dispersion_thz",
        array(
            py,
            &[n_disp, dim],
            res.dispersion_thz.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item(
        "force_constants",
        ifc_model_to_dict(py, &res.force_constant_model)?,
    )?;
    match &res.vdos {
        Some(v) => d.set_item("vdos", vdos_dict(py, v)?)?,
        None => d.set_item("vdos", py.None())?,
    }
    Ok(d)
}

fn spectrum_dict<'py, R: Scalar>(
    py: Python<'py>,
    s: &EliashbergSpectrum<R>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = s.frequencies_mev.len();
    let d = PyDict::new(py);
    d.set_item(
        "frequencies_mev",
        array(py, &[n], s.frequencies_mev.clone())?,
    )?;
    d.set_item(
        "frequencies_cm1",
        array(py, &[n], s.frequencies_cm1.clone())?,
    )?;
    d.set_item("a2f", array(py, &[n], s.a2f.clone())?)?;
    d.set_item(
        "cumulative_lambda",
        array(py, &[n], s.cumulative_lambda.clone())?,
    )?;
    d.set_item("dos_ef_per_spin_ev", s.dos_ef_per_spin_ev.report())?;
    d.set_item("lambda", s.lambda.report())?;
    d.set_item("omega_log_mev", s.omega_log_mev.report())?;
    d.set_item("omega_log_k", s.omega_log_k.report())?;
    d.set_item("omega2_mev", s.omega2_mev.report())?;
    d.set_item("omega2_k", s.omega2_k.report())?;
    d.set_item("omega_max_mev", s.omega_max_mev.report())?;
    let qlist = PyList::empty(py);
    for qr in &s.q_resolved {
        let qd = PyDict::new(py);
        let nm = qr.frequencies_mev.len();
        qd.set_item("q_frac", array(py, &[3], qr.q_frac.to_vec())?)?;
        qd.set_item("weight", qr.weight.report())?;
        qd.set_item(
            "frequencies_mev",
            array(py, &[nm], qr.frequencies_mev.clone())?,
        )?;
        qd.set_item(
            "frequencies_cm1",
            array(py, &[nm], qr.frequencies_cm1.clone())?,
        )?;
        qd.set_item("lambda_qnu", array(py, &[nm], qr.lambda_qnu.clone())?)?;
        qd.set_item("linewidth_mev", array(py, &[nm], qr.linewidth_mev.clone())?)?;
        qlist.append(qd)?;
    }
    d.set_item("q_resolved", qlist)?;
    Ok(d)
}

fn eliashberg_dict<'py, R: Scalar>(
    py: Python<'py>,
    e: &EliashbergResult<R>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mu_star", e.mu_star.report())?;
    d.set_item("cutoff_mev", e.cutoff_mev.report())?;
    d.set_item("tc_eliashberg_k", e.tc_eliashberg_k.report())?;
    let ad = PyDict::new(py);
    ad.set_item("mu_star", e.allen_dynes.mu_star.report())?;
    ad.set_item("lambda", e.allen_dynes.lambda.report())?;
    ad.set_item("omega_log_k", e.allen_dynes.omega_log_k.report())?;
    ad.set_item("omega2_k", e.allen_dynes.omega2_k.report())?;
    ad.set_item("tc_mcmillan_k", e.allen_dynes.tc_mcmillan_k.report())?;
    ad.set_item("f1", e.allen_dynes.f1.report())?;
    ad.set_item("f2", e.allen_dynes.f2.report())?;
    ad.set_item("tc_allen_dynes_k", e.allen_dynes.tc_allen_dynes_k.report())?;
    d.set_item("allen_dynes", ad)?;
    d.set_item("delta_0_mev", e.delta_0_mev.report())?;
    d.set_item("gap_ratio_2delta_kbtc", e.gap_ratio_2delta_kbtc.report())?;
    d.set_item(
        "gap_vs_temp_k",
        array(py, &[e.gap_vs_temp_k.len()], e.gap_vs_temp_k.clone())?,
    )?;
    d.set_item(
        "gap_vs_temp_mev",
        array(py, &[e.gap_vs_temp_mev.len()], e.gap_vs_temp_mev.clone())?,
    )?;
    match &e.low_t_solution {
        Some(s) => {
            let sd = PyDict::new(py);
            let nm = s.omega_n_mev.len();
            sd.set_item("temperature_k", s.temperature_k.report())?;
            sd.set_item("omega_n_mev", array(py, &[nm], s.omega_n_mev.clone())?)?;
            sd.set_item("delta_mev", array(py, &[nm], s.delta_mev.clone())?)?;
            sd.set_item("z_n", array(py, &[nm], s.z_n.clone())?)?;
            sd.set_item("delta_0_mev", s.delta_0_mev.report())?;
            sd.set_item("z_0", s.z_0.report())?;
            sd.set_item("converged", s.converged)?;
            sd.set_item("iterations", s.iterations)?;
            d.set_item("low_t_solution", sd)?;
        }
        None => d.set_item("low_t_solution", py.None())?,
    }
    match &e.real_axis {
        Some(ra) => {
            let rd = PyDict::new(py);
            let nw = ra.energies_mev.len();
            rd.set_item("temperature_k", ra.temperature_k.report())?;
            rd.set_item("energies_mev", array(py, &[nw], ra.energies_mev.clone())?)?;
            rd.set_item("delta_re_mev", array(py, &[nw], ra.delta_re_mev.clone())?)?;
            rd.set_item("delta_im_mev", array(py, &[nw], ra.delta_im_mev.clone())?)?;
            rd.set_item("z_re", array(py, &[nw], ra.z_re.clone())?)?;
            rd.set_item("z_im", array(py, &[nw], ra.z_im.clone())?)?;
            rd.set_item("tunneling_dos", array(py, &[nw], ra.tunneling_dos.clone())?)?;
            rd.set_item("gap_edge_mev", ra.gap_edge_mev.report())?;
            d.set_item("real_axis", rd)?;
        }
        None => d.set_item("real_axis", py.None())?,
    }
    Ok(d)
}

fn bcs_dict<'py, R: Scalar>(py: Python<'py>, b: &BcsParameters<R>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (name, value) in [
        ("dos_ef_per_spin_ev", b.dos_ef_per_spin_ev),
        ("lambda", b.lambda),
        ("mu_star", b.mu_star),
        ("lambda_eff_bare", b.lambda_eff_bare),
        ("lambda_eff_renormalized", b.lambda_eff_renormalized),
        ("debye_temperature_k", b.debye_temperature_k),
        ("v_phonon_ev", b.v_phonon_ev),
        ("u_coulomb_ev", b.u_coulomb_ev),
        ("v_eff_ev", b.v_eff_ev),
        ("tc_bcs_bare_k", b.tc_bcs_bare_k),
        ("delta_0_bcs_bare_mev", b.delta_0_bcs_bare_mev),
        ("tc_bcs_renormalized_k", b.tc_bcs_renormalized_k),
        (
            "delta_0_bcs_renormalized_mev",
            b.delta_0_bcs_renormalized_mev,
        ),
        ("bcs_gap_ratio", b.bcs_gap_ratio),
        ("condensation_energy_mev", b.condensation_energy_mev),
        ("sommerfeld_mj_mol_k2", b.sommerfeld_mj_mol_k2),
        ("specific_heat_jump_ratio", b.specific_heat_jump_ratio),
    ] {
        d.set_item(name, value.report())?;
    }
    d.set_item("critical_field_tesla", reported(b.critical_field_tesla))?;
    d.set_item("coherence_length_nm", reported(b.coherence_length_nm))?;
    d.set_item("morel_anderson_mu_star", reported(b.morel_anderson_mu_star))?;
    Ok(d)
}

/// All-electron `NAO-AE` Density Functional Perturbation Theory (DFPT) phonons, real-space IFCs,
/// dispersion along an optional q-path, and optional VDOS + harmonic thermodynamics.
#[pyfunction]
#[pyo3(signature = (
    context, numbers, positions, cell, spec_json,
    *,
    functional = "lda",
    mesh = [2, 2, 2],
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
    q_mesh = [2, 2, 2],
    q_path = Vec::new(),
    dfpt_tolerance = 1e-7,
    dfpt_max_iterations = 80,
    impose_asr = true,
    masses_amu = None,
    compute_vdos = true,
    vdos_q_mesh = [8, 8, 8],
    vdos_method = "gaussian",
    vdos_width_cm1 = 10.0,
    vdos_n_points = 400,
    vdos_f_min_cm1 = f64::NAN,
    vdos_f_max_cm1 = f64::NAN,
    temperatures_k = vec![100.0, 300.0],
))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_dfpt_phonons<'py>(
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
    q_mesh: [usize; 3],
    q_path: Vec<[f64; 3]>,
    dfpt_tolerance: f64,
    dfpt_max_iterations: usize,
    impose_asr: bool,
    masses_amu: Option<Vec<f64>>,
    compute_vdos: bool,
    vdos_q_mesh: [usize; 3],
    vdos_method: &str,
    vdos_width_cm1: f64,
    vdos_n_points: usize,
    vdos_f_min_cm1: f64,
    vdos_f_max_cm1: f64,
    temperatures_k: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let single = is_float32(precision)?;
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
    let vdos = if compute_vdos {
        Some(VdosRequest {
            q_mesh: vdos_q_mesh,
            f_min_cm1: vdos_f_min_cm1,
            f_max_cm1: vdos_f_max_cm1,
            n_points: vdos_n_points,
            width_cm1: vdos_width_cm1,
            method: parse_vdos_method(vdos_method)?,
            temperatures_k,
        })
    } else {
        None
    };
    let req = DfptRequest {
        q_mesh,
        q_path,
        vdos,
        tolerance: dfpt_tolerance,
        max_iterations: dfpt_max_iterations,
        impose_asr,
        masses_amu,
        nac: None,
    };
    if single {
        run_dfpt::<f32>(py, ctx, &problem, &req)
    } else {
        run_dfpt::<f64>(py, ctx, &problem, &req)
    }
}

fn run_dfpt<'py, R: Scalar>(
    py: Python<'py>,
    ctx: &mandacaru_math::Context,
    problem: &Problem,
    req: &DfptRequest,
) -> PyResult<Bound<'py, PyDict>> {
    let out = crate::cancel::detach_cancellable(py, ctx, || dfpt_phonons::<R>(ctx, problem, req))?;
    dfpt_phonons_dict(py, &out)
}

/// Vibrational Density of States (VDOS) and harmonic thermodynamics for periodic `NAO-AE` crystals
/// via either DFPT (`source="dfpt"`) or supercell finite displacements (`source="fd"`).
#[pyfunction]
#[pyo3(signature = (
    context, numbers, positions, cell, spec_json,
    *,
    functional = "lda",
    mesh = [2, 2, 2],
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
    source = "dfpt",
    q_mesh = [2, 2, 2],
    supercell = [2, 2, 2],
    supercell_kmesh = [1, 1, 1],
    displacement = 0.02,
    vdos_q_mesh = [8, 8, 8],
    method = "gaussian",
    width_cm1 = 10.0,
    n_points = 400,
    f_min_cm1 = f64::NAN,
    f_max_cm1 = f64::NAN,
    temperatures_k = vec![100.0, 300.0],
    impose_asr = true,
    masses_amu = None,
    dfpt_tolerance = 1e-7,
    dfpt_max_iterations = 80,
))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_vdos<'py>(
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
    source: &str,
    q_mesh: [usize; 3],
    supercell: [usize; 3],
    supercell_kmesh: [usize; 3],
    displacement: f64,
    vdos_q_mesh: [usize; 3],
    method: &str,
    width_cm1: f64,
    n_points: usize,
    f_min_cm1: f64,
    f_max_cm1: f64,
    temperatures_k: Vec<f64>,
    impose_asr: bool,
    masses_amu: Option<Vec<f64>>,
    dfpt_tolerance: f64,
    dfpt_max_iterations: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let single = is_float32(precision)?;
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
    let vdos_req = VdosRequest {
        q_mesh: vdos_q_mesh,
        f_min_cm1,
        f_max_cm1,
        n_points,
        width_cm1,
        method: parse_vdos_method(method)?,
        temperatures_k,
    };
    let source = match source.trim().to_ascii_lowercase().as_str() {
        "dfpt" => VdosSource::Dfpt(DfptRequest {
            q_mesh,
            q_path: vec![],
            vdos: Some(vdos_req),
            tolerance: dfpt_tolerance,
            max_iterations: dfpt_max_iterations,
            impose_asr,
            masses_amu,
            nac: None,
        }),
        "fd" | "finite_difference" | "finite-difference" => VdosSource::Displacements(
            PhononDispersionRequest {
                supercell,
                displacement,
                supercell_kmesh,
                impose_asr,
                masses_amu,
                extract_epc: false,
                directions: None,
            },
            vdos_req,
        ),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown VDOS source {other:?}; use 'dfpt' or 'fd'"
            )))
        }
    };
    if single {
        run_vdos::<f32>(py, ctx, &problem, &source)
    } else {
        run_vdos::<f64>(py, ctx, &problem, &source)
    }
}

enum VdosSource {
    Dfpt(DfptRequest),
    Displacements(PhononDispersionRequest, VdosRequest),
}

fn run_vdos<'py, R: Scalar>(
    py: Python<'py>,
    ctx: &mandacaru_math::Context,
    problem: &Problem,
    source: &VdosSource,
) -> PyResult<Bound<'py, PyDict>> {
    let absent = || PyValueError::new_err("VDOS unexpectedly absent");
    let (model, vdos) = match source {
        VdosSource::Dfpt(req) => {
            let out = crate::cancel::detach_cancellable(py, ctx, || {
                dfpt_phonons::<R>(ctx, problem, req)
            })?;
            (out.force_constant_model, out.vdos.ok_or_else(absent)?)
        }
        VdosSource::Displacements(fd_req, vdos_req) => {
            let (model, _, vdos) = crate::cancel::detach_cancellable(py, ctx, || {
                fd_phonons_and_vdos::<R>(ctx, problem, fd_req, &[], Some(vdos_req))
            })?;
            (model, vdos.ok_or_else(absent)?)
        }
    };
    let d = vdos_dict(py, &vdos)?;
    d.set_item("force_constants", ifc_model_to_dict(py, &model)?)?;
    Ok(d)
}

/// Recompute VDOS and harmonic thermodynamics from a serialized `force_constants` dictionary
/// (from DFPT or FD phonons) on any uniform q-mesh without re-running DFT/DFPT.
#[pyfunction]
#[pyo3(signature = (
    force_constants,
    *,
    q_mesh = [8, 8, 8],
    method = "gaussian",
    width_cm1 = 10.0,
    n_points = 400,
    f_min_cm1 = f64::NAN,
    f_max_cm1 = f64::NAN,
    temperatures_k = vec![100.0, 300.0],
))]
#[allow(clippy::too_many_arguments)]
fn vdos_from_ifc<'py>(
    py: Python<'py>,
    force_constants: &Bound<'py, PyDict>,
    q_mesh: [usize; 3],
    method: &str,
    width_cm1: f64,
    n_points: usize,
    f_min_cm1: f64,
    f_max_cm1: f64,
    temperatures_k: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let req = VdosRequest {
        q_mesh,
        f_min_cm1,
        f_max_cm1,
        n_points,
        width_cm1,
        method: parse_vdos_method(method)?,
        temperatures_k,
    };
    if float32_model(force_constants)? {
        run_model_vdos::<f32>(py, force_constants, &req)
    } else {
        run_model_vdos::<f64>(py, force_constants, &req)
    }
}

fn run_model_vdos<'py, R: Scalar>(
    py: Python<'py>,
    force_constants: &Bound<'py, PyDict>,
    req: &VdosRequest,
) -> PyResult<Bound<'py, PyDict>> {
    let model = ifc_model_from_dict::<R>(force_constants)?;
    let res =
        vdos_from_force_constants(&model, req).map_err(|e| PyValueError::new_err(e.to_string()))?;
    vdos_dict(py, &res)
}

/// Evaluate phonon frequencies (cm^-1, THz) and complex mass-weighted eigenvectors at an arbitrary
/// fractional wavevector `q_frac` from a serialized `force_constants` dictionary.
#[pyfunction]
#[pyo3(signature = (force_constants, q_frac))]
fn ifc_dynamical_modes<'py>(
    py: Python<'py>,
    force_constants: &Bound<'py, PyDict>,
    q_frac: [f64; 3],
) -> PyResult<Bound<'py, PyDict>> {
    if float32_model(force_constants)? {
        run_modes::<f32>(py, force_constants, q_frac)
    } else {
        run_modes::<f64>(py, force_constants, q_frac)
    }
}

fn run_modes<'py, R: Scalar>(
    py: Python<'py>,
    force_constants: &Bound<'py, PyDict>,
    q_frac: [f64; 3],
) -> PyResult<Bound<'py, PyDict>> {
    let model = ifc_model_from_dict::<R>(force_constants)?;
    let (freqs_ha, evecs) = model
        .dynamical_matrix(q_frac)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dim = freqs_ha.len();
    let freqs_cm1: Vec<R> = freqs_ha
        .iter()
        .map(|&w| w * R::constant(HA_TO_CM1))
        .collect();
    let freqs_thz: Vec<R> = freqs_cm1
        .iter()
        .map(|&w| w * R::constant(CM1_TO_THZ))
        .collect();
    let mut re_flat = Vec::with_capacity(dim * dim);
    let mut im_flat = Vec::with_capacity(dim * dim);
    for r in 0..dim {
        for c in 0..dim {
            let z = evecs[(r, c)];
            re_flat.push(z.re);
            im_flat.push(z.im);
        }
    }
    let d = PyDict::new(py);
    d.set_item("q_frac", array(py, &[3], q_frac.to_vec())?)?;
    d.set_item("frequencies_ha", array(py, &[dim], freqs_ha)?)?;
    d.set_item("frequencies_cm1", array(py, &[dim], freqs_cm1)?)?;
    d.set_item("frequencies_thz", array(py, &[dim], freqs_thz)?)?;
    d.set_item("eigenvectors_re", array(py, &[dim, dim], re_flat)?)?;
    d.set_item("eigenvectors_im", array(py, &[dim, dim], im_flat)?)?;
    Ok(d)
}

/// Build an oscillating harmonic normal-mode animation trajectory (positions in Angstrom,
/// velocities in Angstrom/fs & ASE units, tiled supercell, and XCrySDen `.axsf` text).
#[pyfunction]
#[pyo3(signature = (
    periodic, cell_bohr, numbers, positions_bohr, mode_index, frequency_cm1,
    eigenvector_re,
    *,
    eigenvector_im = None,
    masses_amu = None,
    q_frac = [0.0, 0.0, 0.0],
    amplitude_angstrom = 0.2,
    n_frames = 24,
    supercell = [1, 1, 1],
    initial_phase_rad = 0.0,
    precision = "float64",
))]
#[allow(clippy::too_many_arguments)]
fn normal_mode_trajectory<'py>(
    py: Python<'py>,
    periodic: bool,
    cell_bohr: [[f64; 3]; 3],
    numbers: Vec<u8>,
    positions_bohr: Vec<[f64; 3]>,
    mode_index: usize,
    frequency_cm1: f64,
    eigenvector_re: Vec<f64>,
    eigenvector_im: Option<Vec<f64>>,
    masses_amu: Option<Vec<f64>>,
    q_frac: [f64; 3],
    amplitude_angstrom: f64,
    n_frames: usize,
    supercell: [usize; 3],
    initial_phase_rad: f64,
    precision: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = ModeInput {
        periodic,
        cell_bohr,
        numbers,
        positions_bohr,
        mode_index,
        frequency_cm1,
        eigenvector_re,
        eigenvector_im,
        masses_amu,
        q_frac,
        amplitude_angstrom,
        supercell,
    };
    if is_float32(precision)? {
        run_trajectory::<f32>(py, mode, n_frames, initial_phase_rad)
    } else {
        run_trajectory::<f64>(py, mode, n_frames, initial_phase_rad)
    }
}

/// One normal mode as Python passes it (positions, cell and vectors in Python floats).
struct ModeInput {
    periodic: bool,
    cell_bohr: [[f64; 3]; 3],
    numbers: Vec<u8>,
    positions_bohr: Vec<[f64; 3]>,
    mode_index: usize,
    frequency_cm1: f64,
    eigenvector_re: Vec<f64>,
    eigenvector_im: Option<Vec<f64>>,
    masses_amu: Option<Vec<f64>>,
    q_frac: [f64; 3],
    amplitude_angstrom: f64,
    supercell: [usize; 3],
}

impl ModeInput {
    fn eigenvector<R: Scalar>(&self) -> PyResult<Vec<Complex<R>>> {
        let n = self.eigenvector_re.len();
        if self.eigenvector_im.as_ref().is_some_and(|v| v.len() != n) {
            return Err(PyValueError::new_err(
                "eigenvector_im length must match eigenvector_re",
            ));
        }
        let im = |k: usize| self.eigenvector_im.as_ref().map_or(0.0, |v| v[k]);
        Ok((0..n)
            .map(|k| Complex::new(R::constant(self.eigenvector_re[k]), R::constant(im(k))))
            .collect())
    }
}

fn run_trajectory<'py, R: Scalar>(
    py: Python<'py>,
    mode: ModeInput,
    n_frames: usize,
    initial_phase_rad: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let evec = mode.eigenvector::<R>()?;
    let masses: Option<Vec<R>> = mode.masses_amu.clone().map(narrowed);
    let traj = build_normal_mode_trajectory(
        mode.periodic,
        mode.cell_bohr,
        &mode.numbers,
        &mode.positions_bohr,
        masses.as_deref(),
        mode.q_frac,
        mode.mode_index,
        R::constant(mode.frequency_cm1),
        &evec,
        mode.amplitude_angstrom,
        n_frames,
        mode.supercell,
        initial_phase_rad,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let nf = traj.frames_positions_ang.len();
    let na = traj.numbers.len();
    let pos_flat: Vec<R> = traj
        .frames_positions_ang
        .iter()
        .flat_map(|f| f.iter().flat_map(|p| p.iter().copied()))
        .collect();
    let vfs_flat: Vec<R> = traj
        .frames_velocities_ang_fs
        .iter()
        .flat_map(|f| f.iter().flat_map(|p| p.iter().copied()))
        .collect();
    let vase_flat: Vec<R> = traj
        .frames_velocities_ase
        .iter()
        .flat_map(|f| f.iter().flat_map(|p| p.iter().copied()))
        .collect();
    let axsf = format_normal_mode_axsf(&traj);

    let d = PyDict::new(py);
    d.set_item("periodic", traj.periodic)?;
    d.set_item("supercell", traj.supercell.to_vec())?;
    d.set_item("q_frac", array(py, &[3], traj.q_frac.to_vec())?)?;
    d.set_item("mode_index", traj.mode_index)?;
    d.set_item("frequency_cm1", traj.frequency_cm1.report())?;
    d.set_item("period_fs", traj.period_fs.report())?;
    d.set_item("amplitude_angstrom", traj.amplitude_angstrom.report())?;
    d.set_item(
        "cell_angstrom",
        array(
            py,
            &[3, 3],
            traj.cell_angstrom.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item("numbers", traj.numbers)?;
    d.set_item("phases_rad", array(py, &[nf], traj.phases_rad)?)?;
    d.set_item("frames_positions_ang", array(py, &[nf, na, 3], pos_flat)?)?;
    d.set_item(
        "frames_velocities_ang_fs",
        array(py, &[nf, na, 3], vfs_flat)?,
    )?;
    d.set_item("frames_velocities_ase", array(py, &[nf, na, 3], vase_flat)?)?;
    d.set_item("axsf", axsf)?;
    Ok(d)
}

/// Build a fixed equilibrium geometry with normal-mode displacement/velocity vectors attached
/// (for ASE velocities, OVITO, VESTA, or XCrySDen `.xsf` static arrow visualization).
#[pyfunction]
#[pyo3(signature = (
    periodic, cell_bohr, numbers, positions_bohr, mode_index, frequency_cm1,
    eigenvector_re,
    *,
    eigenvector_im = None,
    masses_amu = None,
    q_frac = [0.0, 0.0, 0.0],
    amplitude_angstrom = 0.2,
    supercell = [1, 1, 1],
    phase_rad = 0.0,
    vector_scale = "displacement",
    precision = "float64",
))]
#[allow(clippy::too_many_arguments)]
fn normal_mode_static_vectors<'py>(
    py: Python<'py>,
    periodic: bool,
    cell_bohr: [[f64; 3]; 3],
    numbers: Vec<u8>,
    positions_bohr: Vec<[f64; 3]>,
    mode_index: usize,
    frequency_cm1: f64,
    eigenvector_re: Vec<f64>,
    eigenvector_im: Option<Vec<f64>>,
    masses_amu: Option<Vec<f64>>,
    q_frac: [f64; 3],
    amplitude_angstrom: f64,
    supercell: [usize; 3],
    phase_rad: f64,
    vector_scale: &str,
    precision: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = ModeInput {
        periodic,
        cell_bohr,
        numbers,
        positions_bohr,
        mode_index,
        frequency_cm1,
        eigenvector_re,
        eigenvector_im,
        masses_amu,
        q_frac,
        amplitude_angstrom,
        supercell,
    };
    if is_float32(precision)? {
        run_static_vectors::<f32>(py, mode, phase_rad, vector_scale)
    } else {
        run_static_vectors::<f64>(py, mode, phase_rad, vector_scale)
    }
}

fn run_static_vectors<'py, R: Scalar>(
    py: Python<'py>,
    mode: ModeInput,
    phase_rad: f64,
    vector_scale: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let evec = mode.eigenvector::<R>()?;
    let masses: Option<Vec<R>> = mode.masses_amu.clone().map(narrowed);
    let scale = parse_vector_scale(vector_scale)?;
    let res = build_normal_mode_static_vectors(
        mode.periodic,
        mode.cell_bohr,
        &mode.numbers,
        &mode.positions_bohr,
        masses.as_deref(),
        mode.q_frac,
        mode.mode_index,
        R::constant(mode.frequency_cm1),
        &evec,
        mode.amplitude_angstrom,
        mode.supercell,
        phase_rad,
        scale,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let na = res.numbers.len();
    let xsf = format_normal_mode_xsf(&res);
    let d = PyDict::new(py);
    d.set_item("periodic", res.periodic)?;
    d.set_item("supercell", res.supercell.to_vec())?;
    d.set_item("q_frac", array(py, &[3], res.q_frac.to_vec())?)?;
    d.set_item("mode_index", res.mode_index)?;
    d.set_item("frequency_cm1", res.frequency_cm1.report())?;
    d.set_item("amplitude_angstrom", res.amplitude_angstrom.report())?;
    d.set_item("phase_rad", res.phase_rad.report())?;
    d.set_item("vector_scale", vector_scale)?;
    d.set_item(
        "cell_angstrom",
        array(
            py,
            &[3, 3],
            res.cell_angstrom.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item("numbers", res.numbers)?;
    d.set_item(
        "positions_ang",
        array(
            py,
            &[na, 3],
            res.positions_ang.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item(
        "vectors",
        array(
            py,
            &[na, 3],
            res.vectors.iter().flatten().copied().collect(),
        )?,
    )?;
    d.set_item("xsf", xsf)?;
    Ok(d)
}

/// First-principles `NAO-AE` DFPT electron–phonon coupling, Eliashberg spectral function
/// `alpha^2 F(omega)`, isotropic Migdal–Eliashberg equations (Matsubara & real-axis), and
/// BCS theory parameter approximation.
#[pyfunction]
#[pyo3(signature = (
    context, numbers, positions, cell, spec_json,
    *,
    functional = "lda",
    mesh = [4, 4, 4],
    smearing_ha = None,
    smearing = "fermi-dirac",
    exxdiv_treatment = "none",
    tolerance = 1e-8,
    max_iterations = 80,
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
    q_mesh = [2, 2, 2],
    q_path = Vec::new(),
    vdos_q_mesh = [8, 8, 8],
    vdos_method = "gaussian",
    vdos_width_cm1 = 10.0,
    dfpt_tolerance = 1e-6,
    dfpt_max_iterations = 80,
    impose_asr = true,
    masses_amu = None,
    elec_smearing_ev = 0.25,
    phonon_smearing_mev = 1.5,
    min_phonon_mev = 0.5,
    n_freq = 400,
    mu_star = 0.10,
    cutoff_factor = 10.0,
    max_matsubara = 512,
    eliashberg_tolerance = 1e-6,
    eliashberg_max_iterations = 300,
    n_temp_points = 12,
    compute_real_axis = true,
    real_axis_points = 200,
    real_axis_broadening_mev = 0.02,
    fermi_velocity_ang_fs = None,
    fermi_bandwidth_ev = None,
))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_crystal_superconductivity<'py>(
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
    q_mesh: [usize; 3],
    q_path: Vec<[f64; 3]>,
    vdos_q_mesh: [usize; 3],
    vdos_method: &str,
    vdos_width_cm1: f64,
    dfpt_tolerance: f64,
    dfpt_max_iterations: usize,
    impose_asr: bool,
    masses_amu: Option<Vec<f64>>,
    elec_smearing_ev: f64,
    phonon_smearing_mev: f64,
    min_phonon_mev: f64,
    n_freq: usize,
    mu_star: f64,
    cutoff_factor: f64,
    max_matsubara: usize,
    eliashberg_tolerance: f64,
    eliashberg_max_iterations: usize,
    n_temp_points: usize,
    compute_real_axis: bool,
    real_axis_points: usize,
    real_axis_broadening_mev: f64,
    fermi_velocity_ang_fs: Option<f64>,
    fermi_bandwidth_ev: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let single = is_float32(precision)?;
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
    let req = DfptSuperconductivityRequest {
        dfpt: DfptRequest {
            q_mesh,
            q_path,
            vdos: Some(VdosRequest {
                q_mesh: vdos_q_mesh,
                method: parse_vdos_method(vdos_method)?,
                width_cm1: vdos_width_cm1,
                ..Default::default()
            }),
            tolerance: dfpt_tolerance,
            max_iterations: dfpt_max_iterations,
            impose_asr,
            masses_amu,
            nac: None,
        },
        elec_smearing_ev,
        phonon_smearing_mev,
        min_phonon_mev,
        n_freq,
        eliashberg: EliashbergOptions {
            mu_star,
            cutoff_factor,
            max_matsubara,
            tolerance: eliashberg_tolerance,
            max_iterations: eliashberg_max_iterations,
            n_temp_points,
            compute_real_axis,
            real_axis_points,
            real_axis_broadening_mev,
        },
        fermi_velocity_ang_fs,
        fermi_bandwidth_ev,
    };
    if single {
        run_superconductivity::<f32>(py, ctx, &problem, &req)
    } else {
        run_superconductivity::<f64>(py, ctx, &problem, &req)
    }
}

fn run_superconductivity<'py, R: Scalar>(
    py: Python<'py>,
    ctx: &mandacaru_math::Context,
    problem: &Problem,
    req: &DfptSuperconductivityRequest,
) -> PyResult<Bound<'py, PyDict>> {
    let out = crate::cancel::detach_cancellable(py, ctx, || {
        dfpt_epc_superconductivity::<R>(ctx, problem, req)
    })?;
    let d = PyDict::new(py);
    d.set_item("phonons", dfpt_phonons_dict(py, &out.phonons)?)?;
    d.set_item("spectrum", spectrum_dict(py, &out.spectrum)?)?;
    d.set_item("eliashberg", eliashberg_dict(py, &out.eliashberg)?)?;
    d.set_item("bcs", bcs_dict(py, &out.bcs)?)?;
    Ok(d)
}

/// Solve the isotropic Migdal–Eliashberg equations (Matsubara + real-axis + McMillan/Allen–Dynes)
/// directly from a tabulated Eliashberg spectral function `alpha^2 F(omega)` (meV).
#[pyfunction]
#[pyo3(signature = (
    frequencies_mev, a2f,
    *,
    dos_ef_per_spin_ev = 1.0,
    mu_star = 0.10,
    cutoff_factor = 10.0,
    max_matsubara = 512,
    tolerance = 1e-6,
    max_iterations = 300,
    n_temp_points = 12,
    compute_real_axis = true,
    real_axis_points = 200,
    real_axis_broadening_mev = 0.02,
    debye_temperature_k = None,
    cell_volume_bohr3 = None,
    fermi_velocity_ang_fs = None,
    fermi_bandwidth_ev = None,
    precision = "float64",
))]
#[allow(clippy::too_many_arguments)]
fn solve_eliashberg_a2f<'py>(
    py: Python<'py>,
    frequencies_mev: Vec<f64>,
    a2f: Vec<f64>,
    dos_ef_per_spin_ev: f64,
    mu_star: f64,
    cutoff_factor: f64,
    max_matsubara: usize,
    tolerance: f64,
    max_iterations: usize,
    n_temp_points: usize,
    compute_real_axis: bool,
    real_axis_points: usize,
    real_axis_broadening_mev: f64,
    debye_temperature_k: Option<f64>,
    cell_volume_bohr3: Option<f64>,
    fermi_velocity_ang_fs: Option<f64>,
    fermi_bandwidth_ev: Option<f64>,
    precision: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let numbers = BcsNumbers {
        debye_temperature_k,
        cell_volume_bohr3,
        fermi_velocity_ang_fs,
        fermi_bandwidth_ev,
    };
    let opts = EliashbergOptions {
        mu_star,
        cutoff_factor,
        max_matsubara,
        tolerance,
        max_iterations,
        n_temp_points,
        compute_real_axis,
        real_axis_points,
        real_axis_broadening_mev,
    };
    // Python floats are float64: the interface. Each is rounded once to the run's scalar.
    if is_float32(precision)? {
        eliashberg_from_a2f::<f32>(
            py,
            narrowed(frequencies_mev),
            narrowed(a2f),
            dos_ef_per_spin_ev as f32,
            &numbers,
            &opts,
        )
    } else {
        eliashberg_from_a2f::<f64>(
            py,
            frequencies_mev,
            a2f,
            dos_ef_per_spin_ev,
            &numbers,
            &opts,
        )
    }
}

/// The optional numbers of the two standalone functions, as Python gave them.
struct BcsNumbers {
    debye_temperature_k: Option<f64>,
    cell_volume_bohr3: Option<f64>,
    fermi_velocity_ang_fs: Option<f64>,
    fermi_bandwidth_ev: Option<f64>,
}

impl BcsNumbers {
    fn parameters<R: Scalar>(
        &self,
        dos: R,
        lambda: R,
        mu_star: R,
        debye_temperature_k: R,
    ) -> PyResult<BcsParameters<R>> {
        bcs_approx_core(
            dos,
            lambda,
            mu_star,
            debye_temperature_k,
            self.cell_volume_bohr3.map(R::constant),
            self.fermi_velocity_ang_fs.map(R::constant),
            self.fermi_bandwidth_ev.map(R::constant),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

fn eliashberg_from_a2f<'py, R: Scalar>(
    py: Python<'py>,
    frequencies_mev: Vec<R>,
    a2f: Vec<R>,
    dos_ef_per_spin_ev: R,
    numbers: &BcsNumbers,
    opts: &EliashbergOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = spectrum_from_a2f(frequencies_mev, a2f, dos_ef_per_spin_ev)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let el = solve_isotropic_eliashberg(&spec, opts)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let td = numbers
        .debye_temperature_k
        .map(R::constant)
        .unwrap_or_else(|| {
            [spec.omega_log_k, R::ONE]
                .into_iter()
                .fold(spec.omega2_k, |a, b| if b > a { b } else { a })
        });
    let bcs = numbers.parameters(
        dos_ef_per_spin_ev,
        spec.lambda,
        R::constant(opts.mu_star),
        td,
    )?;

    let d = PyDict::new(py);
    d.set_item("spectrum", spectrum_dict(py, &spec)?)?;
    d.set_item("eliashberg", eliashberg_dict(py, &el)?)?;
    d.set_item("bcs", bcs_dict(py, &bcs)?)?;
    Ok(d)
}

/// Approximate all BCS superconductivity parameters from first-principles electronic/phonon
/// quantities (`dos_ef_per_spin_ev`, `lambda`, `mu_star`, `debye_temperature_k`).
#[pyfunction]
#[pyo3(signature = (
    dos_ef_per_spin_ev, lambda_, mu_star, debye_temperature_k,
    *,
    cell_volume_bohr3 = None,
    fermi_velocity_ang_fs = None,
    fermi_bandwidth_ev = None,
    precision = "float64",
))]
#[allow(clippy::too_many_arguments)]
fn approximate_bcs_parameters<'py>(
    py: Python<'py>,
    dos_ef_per_spin_ev: f64,
    lambda_: f64,
    mu_star: f64,
    debye_temperature_k: f64,
    cell_volume_bohr3: Option<f64>,
    fermi_velocity_ang_fs: Option<f64>,
    fermi_bandwidth_ev: Option<f64>,
    precision: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let numbers = BcsNumbers {
        debye_temperature_k: Some(debye_temperature_k),
        cell_volume_bohr3,
        fermi_velocity_ang_fs,
        fermi_bandwidth_ev,
    };
    if is_float32(precision)? {
        let bcs = numbers.parameters(
            dos_ef_per_spin_ev as f32,
            lambda_ as f32,
            mu_star as f32,
            debye_temperature_k as f32,
        )?;
        bcs_dict(py, &bcs)
    } else {
        let bcs = numbers.parameters(dos_ef_per_spin_ev, lambda_, mu_star, debye_temperature_k)?;
        bcs_dict(py, &bcs)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nao_ae_crystal_dfpt_phonons, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_vdos, m)?)?;
    m.add_function(wrap_pyfunction!(vdos_from_ifc, m)?)?;
    m.add_function(wrap_pyfunction!(ifc_dynamical_modes, m)?)?;
    m.add_function(wrap_pyfunction!(normal_mode_trajectory, m)?)?;
    m.add_function(wrap_pyfunction!(normal_mode_static_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(nao_ae_crystal_superconductivity, m)?)?;
    m.add_function(wrap_pyfunction!(solve_eliashberg_a2f, m)?)?;
    m.add_function(wrap_pyfunction!(approximate_bcs_parameters, m)?)?;
    Ok(())
}
