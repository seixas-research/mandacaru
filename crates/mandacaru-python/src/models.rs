//! Typed boundaries for scientific models shared by multiple solver families.
use super::{array, copy, error, layout, Array, PyContext};
use mandacaru_math::{Geometry, LengthUnit};
use mandacaru_models::mbd::{mbd_rsscs as run_mbd_rsscs, MbdKPoint, MbdOptions};
use mandacaru_models::method::{Method, VdwRequest};
use mandacaru_models::{
    relativity, relativity::PotentialTerms, relativity::Treatment, relativity::SPEED_OF_LIGHT,
    spherical,
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyString};

use mandacaru_models::capability::{self, System};
use mandacaru_models::method::{addends, Dispersion, Total};

/// Every refused cell of the census as `(feature, system, property, error class, message)`,
/// with the readable names the generated documentation prints.
#[pyfunction]
pub fn capability_table() -> Vec<(
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
)> {
    capability::REFUSALS
        .iter()
        .map(|r| {
            let class = match r.class {
                capability::Class::Invalid => "ValueError",
                capability::Class::Unsupported => "NotImplementedError",
            };
            (
                r.feature.name(),
                r.system.name(),
                r.property.name(),
                class,
                r.message,
            )
        })
        .collect()
}

/// The functional registry (`models::FUNCTIONALS`), one dict per functional: its name, the
/// semilocal point function, and what that function and the registry entry carry.
#[pyfunction]
pub fn functional_table(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    mandacaru_models::FUNCTIONALS
        .iter()
        .filter(|f| f.name != "hf")
        .map(|f| {
            let row = PyDict::new(py);
            row.set_item("name", f.name)?;
            row.set_item("semilocal", f.semilocal.name())?;
            row.set_item("gradient", f.semilocal.gradient())?;
            row.set_item("meta", f.semilocal.meta())?;
            row.set_item("noncollinear", f.semilocal.noncollinear())?;
            row.set_item("relativistic_exchange", f.semilocal.relativistic_exchange())?;
            row.set_item("screened_exchange", f.screened_exchange.is_some())?;
            row.set_item("nonlocal_b", f.nonlocal_b)?;
            row.set_item("ts_range", f.ts_range)?;
            row.set_item("mbd_beta", f.mbd_beta)?;
            row.set_item("mbd_nl_beta", f.mbd_nl_beta)?;
            row.set_item("double_hybrid", f.double_hybrid)?;
            Ok(row)
        })
        .collect()
}

/// A result's `total` (`"energy"`, `"free_energy"`) in Hartree: `parts`, then the
/// Tkatchenko-Scheffler energy where it adds a term (`models::method::addends`), summed in
/// order. One addend is returned as it is.
#[pyfunction]
#[pyo3(signature = (parts, total, ts_energy_ha=None, system="molecule"))]
pub fn dispersion_total(
    parts: Vec<f64>,
    total: &str,
    ts_energy_ha: Option<f64>,
    system: &str,
) -> PyResult<f64> {
    let terms = addends(
        &parts,
        ts_energy_ha.map(|e| (Dispersion::Ts, e)),
        Total::parse(total).map_err(error)?,
        System::parse(system).map_err(error)?,
    )
    .map_err(error)?;
    if terms.len() == 1 {
        return Ok(terms[0]);
    }
    mandacaru_math::units::to_user_total(&terms, mandacaru_math::units::Quantity::Energy, true, 1)
        .map_err(error)
}

/// The `xc` and `vdw` options parsed into a method (`models::method::Method`): the canonical
/// functional name (or `None`, the method's default) and the dispersion (`"rvv10"`, `"ts"`,
/// `"mbd"` or `None`).
#[pyfunction]
#[pyo3(signature = (xc=None, vdw=None))]
pub fn parse_method(
    xc: Option<&Bound<'_, PyAny>>,
    vdw: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Option<String>, Option<&'static str>)> {
    let xc: Option<String> = match xc {
        Some(value) if !value.is_none() => {
            if !value.is_instance_of::<PyString>() {
                return Err(PyTypeError::new_err(format!(
                    "xc must be a string or None, not {}",
                    value.get_type().name()?
                )));
            }
            Some(value.extract()?)
        }
        _ => None,
    };
    let named: String;
    let request = match vdw {
        Some(value) if !value.is_none() => {
            if value.is_instance_of::<PyBool>() {
                if value.extract::<bool>()? {
                    VdwRequest::Named("rvv10")
                } else {
                    VdwRequest::Off
                }
            } else if value.is_instance_of::<PyString>() {
                named = value.extract()?;
                VdwRequest::Named(&named)
            } else {
                return Err(PyTypeError::new_err(
                    "vdw must be a string, boolean, or None",
                ));
            }
        }
        _ => VdwRequest::Unset,
    };
    let method = Method::parse(xc.as_deref(), request).map_err(error)?;
    Ok((
        method.xc().map(str::to_string),
        method.dispersion.map(|d| d.name()),
    ))
}

pub fn radial_hartree<'py>(
    context: &PyContext,
    py: Python<'py>,
    r: PyReadonlyArray1<'py, f64>,
    density: PyReadonlyArray1<'py, f64>,
) -> PyResult<Array<'py, f64>> {
    let (r, _r) = copy(&context.inner, &r)?;
    let (density, _d) = copy(&context.inner, &density)?;
    let out = py
        .detach(|| spherical::hartree(&context.inner, &r, &density))
        .map_err(error)?;
    array(py, &[r.len()], out.as_slice().to_vec())
}

#[pyfunction]
#[pyo3(signature = (r, potential, atomic_number=0.0))]
pub fn relativity_potential_derivatives<'py>(
    py: Python<'py>,
    r: PyReadonlyArray1<'py, f64>,
    potential: PyReadonlyArray1<'py, f64>,
    atomic_number: f64,
) -> PyResult<(Array<'py, f64>, Array<'py, f64>)> {
    layout(&r)?;
    layout(&potential)?;
    let r = r.as_slice()?;
    let terms = PotentialTerms::new(r, potential.as_slice()?, atomic_number).map_err(error)?;
    let d2v = terms.second_derivative(r);
    Ok((
        array(py, &[r.len()], terms.dv)?,
        array(py, &[r.len()], d2v)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (r, potential, kappa, m, atomic_number=0.0, c=SPEED_OF_LIGHT))]
pub fn relativity_darwin_spin_orbit<'py>(
    py: Python<'py>,
    r: PyReadonlyArray1<'py, f64>,
    potential: PyReadonlyArray1<'py, f64>,
    kappa: i32,
    m: PyReadonlyArray1<'py, f64>,
    atomic_number: f64,
    c: f64,
) -> PyResult<Array<'py, f64>> {
    layout(&r)?;
    layout(&potential)?;
    layout(&m)?;
    let r = r.as_slice()?;
    let terms = PotentialTerms::new(r, potential.as_slice()?, atomic_number).map_err(error)?;
    array(
        py,
        &[r.len()],
        terms.darwin_spin_orbit_with(r, kappa, m.as_slice()?, c),
    )
}

#[pyfunction]
#[pyo3(signature = (atomic_number, n, kappa, c=SPEED_OF_LIGHT))]
pub fn relativity_hydrogenic_dirac_energy(
    atomic_number: f64,
    n: usize,
    kappa: i32,
    c: f64,
) -> PyResult<f64> {
    relativity::hydrogenic_dirac_energy(atomic_number, n, kappa, c).map_err(error)
}

#[pyfunction]
#[pyo3(signature = (r, potential, atomic_number=0.0, c=SPEED_OF_LIGHT, mass_corrected=true, energy=0.0))]
pub fn relativity_spin_orbit_radial<'py>(
    py: Python<'py>,
    r: PyReadonlyArray1<'py, f64>,
    potential: PyReadonlyArray1<'py, f64>,
    atomic_number: f64,
    c: f64,
    mass_corrected: bool,
    energy: f64,
) -> PyResult<Array<'py, f64>> {
    layout(&r)?;
    layout(&potential)?;
    let (r, potential) = (r.as_slice()?, potential.as_slice()?);
    let terms = PotentialTerms::new(r, potential, atomic_number).map_err(error)?;
    array(
        py,
        &[r.len()],
        relativity::spin_orbit_radial(r, potential, &terms, c, mass_corrected, energy),
    )
}

#[pyfunction]
#[pyo3(signature = (r, potential, energy, atomic_number=0.0, c=SPEED_OF_LIGHT))]
pub fn relativity_mass_factor<'py>(
    py: Python<'py>,
    r: PyReadonlyArray1<'py, f64>,
    potential: PyReadonlyArray1<'py, f64>,
    energy: f64,
    atomic_number: f64,
    c: f64,
) -> PyResult<(Array<'py, f64>, Array<'py, f64>, Array<'py, f64>)> {
    layout(&r)?;
    layout(&potential)?;
    let (r, potential) = (r.as_slice()?, potential.as_slice()?);
    let terms = PotentialTerms::new(r, potential, atomic_number).map_err(error)?;
    let (m, dm, d2m) = relativity::mass_terms(r, potential, energy, &terms, c);
    let n = r.len();
    Ok((
        array(py, &[n], m)?,
        array(py, &[n], dm)?,
        array(py, &[n], d2m)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (r, potential, l, kappa, energy, atomic_number=0.0, c=SPEED_OF_LIGHT, treatment="scalar"))]
pub fn relativity_f_evaluate<'py>(
    py: Python<'py>,
    r: PyReadonlyArray1<'py, f64>,
    potential: PyReadonlyArray1<'py, f64>,
    l: usize,
    kappa: i32,
    energy: f64,
    atomic_number: f64,
    c: f64,
    treatment: &str,
) -> PyResult<Array<'py, f64>> {
    layout(&r)?;
    layout(&potential)?;
    let (r, potential) = (r.as_slice()?, potential.as_slice()?);
    let treatment = Treatment::parse(treatment).map_err(error)?;
    // The nonrelativistic coefficient reads no derivative of the potential.
    let terms = if treatment == Treatment::None {
        PotentialTerms {
            z: atomic_number,
            dv: vec![],
            d_smooth: vec![],
            d2_smooth: vec![],
        }
    } else {
        PotentialTerms::new(r, potential, atomic_number).map_err(error)?
    };
    array(
        py,
        &[r.len()],
        relativity::relativistic_f_with(r, potential, l, kappa, energy, &terms, treatment, c),
    )
}

#[pyfunction]
#[pyo3(signature = (points, r_max))]
pub fn uniform_grid<'py>(py: Python<'py>, points: usize, r_max: f64) -> PyResult<Array<'py, f64>> {
    array(
        py,
        &[points],
        mandacaru_math::radial::uniform_grid(points, r_max),
    )
}

/// `kappa` of the `(l, j)` subshell (`models::relativity::kappa_of`).
#[pyfunction]
pub fn relativity_kappa_of(l: usize, j: f64) -> PyResult<i32> {
    relativity::kappa_of(l, j).map_err(error)
}

/// The orbital angular momentum of a Dirac `kappa`.
#[pyfunction]
pub fn relativity_l_of(kappa: i32) -> PyResult<usize> {
    relativity::l_of(kappa).map_err(error)
}

/// `j = |kappa| - 1/2`.
#[pyfunction]
pub fn relativity_j_of(kappa: i32) -> f64 {
    relativity::j_of(kappa)
}

/// `2j + 1`.
#[pyfunction]
pub fn relativity_degeneracy(kappa: i32) -> usize {
    relativity::degeneracy(kappa)
}

/// The `kappa` values of a subshell, by increasing `j`.
#[pyfunction]
pub fn relativity_kappa_values(l: usize) -> Vec<i32> {
    relativity::kappa_values(l)
}

/// `2 / (2l + 1) (eps_{l+1/2} - eps_{l-1/2})` of `{kappa: eps}`; zero for an s shell.
#[pyfunction]
pub fn relativity_spin_orbit_difference(values: &Bound<'_, PyDict>, l: usize) -> PyResult<f64> {
    if l == 0 {
        return Ok(0.);
    }
    let get = |kappa: i64| -> PyResult<f64> {
        values
            .get_item(kappa)?
            .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(kappa))?
            .extract::<f64>()
    };
    Ok(relativity::spin_orbit_difference(
        l,
        get(-(l as i64 + 1))?,
        get(l as i64)?,
    ))
}

#[pyfunction]
pub fn relativity_j_average(values: &Bound<'_, PyDict>, l: usize) -> PyResult<f64> {
    let mut found = Vec::new();
    for kappa in relativity::kappa_values(l) {
        let value = values.get_item(kappa as i64)?.ok_or_else(|| {
            pyo3::exceptions::PyKeyError::new_err(format!(
                "missing kappa={kappa} for l={l} in j_average"
            ))
        })?;
        found.push((kappa, value.extract::<f64>()?));
    }
    Ok(relativity::j_average(l, |kappa| {
        found
            .iter()
            .find(|(k, _)| *k == kappa)
            .map_or(f64::NAN, |(_, v)| *v)
    }))
}

#[pyfunction]
pub fn relativity_large_component<'py>(
    py: Python<'py>,
    w: PyReadonlyArray1<'py, f64>,
    m: PyReadonlyArray1<'py, f64>,
) -> PyResult<Array<'py, f64>> {
    layout(&w)?;
    layout(&m)?;
    let out = relativity::large_component(w.as_slice()?, m.as_slice()?).map_err(error)?;
    array(py, &[out.len()], out)
}

#[pyfunction]
#[pyo3(signature = (r, p, kappa, m, c=SPEED_OF_LIGHT))]
pub fn relativity_small_component<'py>(
    py: Python<'py>,
    r: PyReadonlyArray1<'py, f64>,
    p: PyReadonlyArray1<'py, f64>,
    kappa: i32,
    m: PyReadonlyArray1<'py, f64>,
    c: f64,
) -> PyResult<Array<'py, f64>> {
    layout(&r)?;
    layout(&p)?;
    layout(&m)?;
    let out = relativity::small_component(r.as_slice()?, p.as_slice()?, kappa, m.as_slice()?, c)
        .map_err(error)?;
    array(py, &[out.len()], out)
}

#[pyfunction]
#[pyo3(signature = (
    numbers,
    positions_bohr,
    *,
    functional = "pbe",
    volume_ratios = None,
    beta = None,
    lattice_bohr = None,
    kpoints = None,
    weights = None,
    kpts = None,
    gradients = true,
    expansion = None,
    eigenvalue_remapping = true,
    r_sr_cut_angstrom = None,
    n_freq = 15,
    params = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn mbd_rsscs<'py>(
    py: Python<'py>,
    numbers: Vec<i64>,
    positions_bohr: PyReadonlyArray2<'py, f64>,
    functional: &str,
    volume_ratios: Option<PyReadonlyArray1<'py, f64>>,
    beta: Option<f64>,
    lattice_bohr: Option<PyReadonlyArray2<'py, f64>>,
    kpoints: Option<PyReadonlyArray2<'py, f64>>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
    kpts: Option<[usize; 3]>,
    gradients: bool,
    expansion: Option<usize>,
    eigenvalue_remapping: bool,
    r_sr_cut_angstrom: Option<f64>,
    n_freq: usize,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let _ = params;
    let n = numbers.len();
    let numbers_u8: Vec<u8> = numbers
        .into_iter()
        .map(|z| u8::try_from(z).map_err(|_| PyValueError::new_err("atomic number out of range")))
        .collect::<PyResult<_>>()?;
    let pos_shape = positions_bohr.shape();
    if pos_shape != [n, 3] {
        return Err(PyValueError::new_err(format!(
            "positions_bohr must have shape ({n}, 3), got {pos_shape:?}"
        )));
    }
    let pos_slice = positions_bohr.as_slice()?;
    let positions: Vec<[f64; 3]> = (0..n)
        .map(|i| [pos_slice[3 * i], pos_slice[3 * i + 1], pos_slice[3 * i + 2]])
        .collect();
    let (cell, pbc) = match lattice_bohr {
        Some(lat) => {
            let shape = lat.shape();
            if shape != [3, 3] {
                return Err(PyValueError::new_err(format!(
                    "lattice_bohr must have shape (3, 3), got {shape:?}"
                )));
            }
            let s = lat.as_slice()?;
            (
                [[s[0], s[1], s[2]], [s[3], s[4], s[5]], [s[6], s[7], s[8]]],
                [true, true, true],
            )
        }
        None => ([[0.0; 3]; 3], [false, false, false]),
    };
    let geometry =
        Geometry::new(numbers_u8, positions, cell, pbc, LengthUnit::Bohr).map_err(error)?;
    let volume_ratios_vec = match volume_ratios {
        Some(vr) => {
            if vr.len() != n {
                return Err(PyValueError::new_err(format!(
                    "volume_ratios length {} does not match atom count {n}",
                    vr.len()
                )));
            }
            Some(vr.as_slice()?.to_vec())
        }
        None => None,
    };
    let k_points = match (kpoints, weights) {
        (Some(kp), Some(wt)) => {
            let kp_shape = kp.shape();
            let nk = wt.len();
            if kp_shape != [nk, 3] {
                return Err(PyValueError::new_err(format!(
                    "kpoints must have shape ({nk}, 3) matching weights, got {kp_shape:?}"
                )));
            }
            let kp_s = kp.as_slice()?;
            let wt_s = wt.as_slice()?;
            Some(
                (0..nk)
                    .map(|i| MbdKPoint {
                        k_cart: [kp_s[3 * i], kp_s[3 * i + 1], kp_s[3 * i + 2]],
                        weight: wt_s[i],
                    })
                    .collect(),
            )
        }
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "kpoints and weights must either both be provided or both be None",
            ))
        }
    };
    let options = MbdOptions {
        beta,
        volume_ratios: volume_ratios_vec,
        gradients,
        expansion,
        eigenvalue_remapping,
        n_freq,
        kpts,
        k_points,
        r_sr_cut_angstrom,
        aim_params: None,
    };
    let out = py
        .detach(|| run_mbd_rsscs(&geometry, functional, &options))
        .map_err(error)?;
    mbd_result_to_pydict(py, out, n, expansion, None, "mbd")
}

pub(crate) fn mbd_result_to_pydict<'py>(
    py: Python<'py>,
    out: mandacaru_models::mbd::MbdResult,
    n: usize,
    expansion: Option<usize>,
    volume_ratios: Option<&[f64]>,
    method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("method", method)?;
    dict.set_item("beta", out.beta)?;
    dict.set_item("energy_ha", out.energy_ha)?;
    dict.set_item("energy_ev", out.energy_ev)?;
    let mut forces_ha_flat = Vec::with_capacity(n * 3);
    let mut forces_ev_flat = Vec::with_capacity(n * 3);
    for i in 0..n {
        for a in 0..3 {
            forces_ha_flat.push(out.forces_ha_bohr[i][a]);
            forces_ev_flat.push(out.forces_ev_angstrom[i][a]);
        }
    }
    dict.set_item("forces_ha_bohr", array(py, &[n, 3], forces_ha_flat)?)?;
    dict.set_item("forces_ev_angstrom", array(py, &[n, 3], forces_ev_flat)?)?;
    let strain_flat: Vec<f64> = out.strain_ha.iter().flatten().copied().collect();
    dict.set_item("strain_ha", array(py, &[3, 3], strain_flat)?)?;
    match out.stress_ha_bohr3 {
        Some(stress) => {
            let flat: Vec<f64> = stress.iter().flatten().copied().collect();
            dict.set_item("stress_ha_bohr3", array(py, &[3, 3], flat)?)?;
        }
        None => dict.set_item("stress_ha_bohr3", py.None())?,
    }
    dict.set_item("screened_alpha_0", array(py, &[n], out.screened_alpha_0)?)?;
    dict.set_item("screened_c6", array(py, &[n], out.screened_c6)?)?;
    dict.set_item("min_eigenvalue", out.min_eigenvalue)?;
    dict.set_item("remapped_modes", out.remapped_modes)?;
    dict.set_item("expansion_order", expansion)?;
    let n_body = out.body_energies.len();
    dict.set_item("body_energies", array(py, &[n_body], out.body_energies)?)?;
    if let Some(vr) = volume_ratios {
        dict.set_item("volume_ratios", array(py, &[vr.len()], vr.to_vec())?)?;
    }
    Ok(dict)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(relativity_potential_derivatives, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_darwin_spin_orbit, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_hydrogenic_dirac_energy, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_spin_orbit_radial, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_mass_factor, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_f_evaluate, m)?)?;
    m.add_function(wrap_pyfunction!(uniform_grid, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_j_average, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_kappa_of, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_l_of, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_j_of, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_degeneracy, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_kappa_values, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_spin_orbit_difference, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_large_component, m)?)?;
    m.add_function(wrap_pyfunction!(relativity_small_component, m)?)?;
    m.add_function(wrap_pyfunction!(mbd_rsscs, m)?)?;
    Ok(())
}
