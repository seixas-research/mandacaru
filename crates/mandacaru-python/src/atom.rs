//! Typed reference-atom boundaries; the SCF, the radial equations and the configuration
//! selection all execute in `mandacaru_models`.
use super::{array, copy, error, Array, PyContext};
use mandacaru_models::{
    atom, atom::AtomModel, atom::AtomOptions, relativity, relativity::Treatment, selection, xc,
};
use numpy::PyReadonlyArray1;
use pyo3::{exceptions::PyTypeError, prelude::*, types::PyDict};

pub fn solve<'py>(
    context: &PyContext,
    py: Python<'py>,
    atomic_number: u8,
    options: AtomOptions,
    model: AtomModel,
    configuration: Option<Vec<(usize, usize, f64)>>,
    confinement: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let wall = confinement
        .as_ref()
        .map(|v| copy(&context.inner, v))
        .transpose()?;
    let atom = py
        .detach(|| {
            atom::solve_model(
                &context.inner,
                atomic_number,
                &options,
                &model,
                configuration.as_deref(),
                wall.as_ref().map(|v| v.0.as_slice()),
            )
        })
        .map_err(error)?;
    describe(py, atomic_number, &atom)
}

/// The solved atom as the dict the Python side reads (grid, potentials, orbitals, levels).
pub(crate) fn describe<'py>(
    py: Python<'py>,
    atomic_number: u8,
    atom: &atom::Atom,
) -> PyResult<Bound<'py, PyDict>> {
    let points = atom.r.as_slice().len();
    let out = PyDict::new(py);
    out.set_item("atomic_number", atomic_number)?;
    for (name, values) in [
        ("r", &atom.r),
        ("density", &atom.density),
        ("v_effective", &atom.effective),
        ("v_hartree", &atom.hartree),
        ("v_xc", &atom.xc),
    ] {
        out.set_item(name, array(py, &[points], values.as_slice().to_vec())?)?;
    }
    let orbitals = PyDict::new(py);
    let radials = PyDict::new(py);
    let eigenvalues = PyDict::new(py);
    let occupations = PyDict::new(py);
    let mut occ_values = Vec::with_capacity(atom.occupations.len());
    for (i, &(n, l, q)) in atom.occupations.iter().enumerate() {
        let u = atom.orbitals[i].as_slice();
        orbitals.set_item((n, l), array(py, &[points], u.to_vec())?)?;
        let radial = mandacaru_math::derived::quotients(u, atom.r.as_slice()).map_err(error)?;
        radials.set_item((n, l), array(py, &[points], radial)?)?;
        eigenvalues.set_item((n, l), atom.eigenvalues[i])?;
        occupations.set_item((n, l), q)?;
        occ_values.push(q);
    }
    let orbitals_j = PyDict::new(py);
    let eigenvalues_j = PyDict::new(py);
    let occupations_j = PyDict::new(py);
    for level in &atom.j_states {
        let key = (level.n, level.l, level.kappa);
        orbitals_j.set_item(
            key,
            array(py, &[points], level.orbital.as_slice().to_vec())?,
        )?;
        eigenvalues_j.set_item(key, level.eigenvalue)?;
        occupations_j.set_item(key, level.occupation)?;
    }
    out.set_item("orbitals", orbitals)?;
    out.set_item("radials", radials)?;
    out.set_item("eigenvalues", eigenvalues)?;
    out.set_item("occupations", occupations)?;
    out.set_item(
        "n_electrons",
        mandacaru_math::derived::rounded_total(&occ_values),
    )?;
    out.set_item("orbitals_j", orbitals_j)?;
    out.set_item("eigenvalues_j", eigenvalues_j)?;
    out.set_item("occupations_j", occupations_j)?;
    out.set_item("total_energy", atom.energy)?;
    out.set_item("converged", atom.converged)?;
    out.set_item("iterations", atom.iterations)?;
    out.set_item("functional", atom.functional.as_str())?;
    out.set_item("relativity", atom.relativity.name())?;
    Ok(out)
}

/// Reconstruct a Rust [`atom::Atom`] and its atomic number from a Python `AtomicResult` or `dict`.
pub(crate) fn from_py(
    ctx: &mandacaru_math::Context,
    obj: &Bound<'_, PyAny>,
) -> PyResult<(u8, atom::Atom)> {
    let field = |name: &str| -> PyResult<Bound<'_, PyAny>> {
        if let Ok(dict) = obj.cast::<PyDict>() {
            dict.get_item(name)?.ok_or_else(|| {
                PyTypeError::new_err(format!("atom object is missing required field {name:?}"))
            })
        } else {
            obj.getattr(name)
        }
    };
    let vec_f64 = |name: &str| -> PyResult<Vec<f64>> {
        let item = field(name)?;
        let arr = item.extract::<PyReadonlyArray1<'_, f64>>()?;
        Ok(arr.as_slice()?.to_vec())
    };
    let atomic_number: u8 = field("atomic_number")?.extract()?;
    let r = vec_f64("r")?;
    let density = vec_f64("density")?;
    let hartree = vec_f64("v_hartree")?;
    let xc = vec_f64("v_xc")?;
    let effective = vec_f64("v_effective")?;

    let orbitals_any = field("orbitals")?;
    let orbitals_dict = orbitals_any
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("atom.orbitals must be a dict {(n, l): array}"))?;
    let eigenvalues_any = field("eigenvalues")?;
    let eigenvalues_dict = eigenvalues_any
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("atom.eigenvalues must be a dict {(n, l): float}"))?;
    let occupations_any = field("occupations")?;
    let occupations_dict = occupations_any
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("atom.occupations must be a dict {(n, l): float}"))?;

    let mut occ_entries: Vec<(usize, usize, f64, Vec<f64>, f64)> =
        Vec::with_capacity(orbitals_dict.len());
    for (k, v) in orbitals_dict.iter() {
        let (n, l): (usize, usize) = k.extract()?;
        let u = v
            .extract::<PyReadonlyArray1<'_, f64>>()?
            .as_slice()?
            .to_vec();
        let eig: f64 = eigenvalues_dict
            .get_item((n, l))?
            .ok_or_else(|| PyTypeError::new_err(format!("atom.eigenvalues missing ({n}, {l})")))?
            .extract()?;
        let occ: f64 = occupations_dict
            .get_item((n, l))?
            .ok_or_else(|| PyTypeError::new_err(format!("atom.occupations missing ({n}, {l})")))?
            .extract()?;
        occ_entries.push((n, l, occ, u, eig));
    }
    occ_entries.sort_by_key(|&(n, l, ..)| (n, l));
    let mut occupations = Vec::with_capacity(occ_entries.len());
    let mut orbitals = Vec::with_capacity(occ_entries.len());
    let mut eigenvalues = Vec::with_capacity(occ_entries.len());
    for (n, l, occ, u, eig) in occ_entries {
        occupations.push((n, l, occ));
        orbitals.push(u);
        eigenvalues.push(eig);
    }

    let mut j_states_raw = Vec::new();
    if let (Ok(oj), Ok(ej), Ok(qj)) = (
        field("orbitals_j"),
        field("eigenvalues_j"),
        field("occupations_j"),
    ) {
        if let (Ok(oj_d), Ok(ej_d), Ok(qj_d)) = (
            oj.cast::<PyDict>(),
            ej.cast::<PyDict>(),
            qj.cast::<PyDict>(),
        ) {
            for (k, v) in oj_d.iter() {
                let (n, l, kappa): (usize, usize, i32) = k.extract()?;
                let u = v
                    .extract::<PyReadonlyArray1<'_, f64>>()?
                    .as_slice()?
                    .to_vec();
                let eig: f64 = ej_d
                    .get_item((n, l, kappa))?
                    .ok_or_else(|| {
                        PyTypeError::new_err(format!(
                            "atom.eigenvalues_j missing ({n}, {l}, {kappa})"
                        ))
                    })?
                    .extract()?;
                let occ: f64 = qj_d
                    .get_item((n, l, kappa))?
                    .ok_or_else(|| {
                        PyTypeError::new_err(format!(
                            "atom.occupations_j missing ({n}, {l}, {kappa})"
                        ))
                    })?
                    .extract()?;
                j_states_raw.push((n, l, kappa, occ, eig, u));
            }
            j_states_raw.sort_by_key(|&(n, l, kappa, ..)| (n, l, kappa));
        }
    }

    let functional: String = if let Ok(dict) = obj.cast::<PyDict>() {
        if let Some(f) = dict.get_item("functional")? {
            f.extract()?
        } else {
            field("xc")?.extract()?
        }
    } else {
        field("xc")?.extract()?
    };
    let relativity_str: String = field("relativity")?.extract()?;
    let relativity = Treatment::parse(&relativity_str).map_err(error)?;
    let energy: f64 = field("total_energy")?.extract()?;
    let converged: bool = field("converged")?.extract()?;
    let iterations: usize = field("iterations")?.extract()?;

    let built = atom::Atom::from_parts(
        ctx,
        &r,
        &density,
        &hartree,
        &xc,
        &effective,
        &orbitals,
        eigenvalues,
        occupations,
        j_states_raw,
        relativity,
        functional,
        energy,
        converged,
        iterations,
    )
    .map_err(error)?;
    Ok((atomic_number, built))
}

pub fn relaxed_configuration(
    context: &PyContext,
    py: Python<'_>,
    atomic_number: u8,
    functional: &str,
    relativity: &str,
    r_max: f64,
    points: Option<usize>,
) -> PyResult<Vec<(usize, usize, f64)>> {
    let treatment = Treatment::parse(relativity).map_err(error)?;
    py.detach(|| {
        selection::relaxed_configuration(
            &context.inner,
            atomic_number,
            functional,
            treatment,
            r_max,
            points,
        )
    })
    .map_err(error)
}

pub fn solve_radial<'py>(
    context: &PyContext,
    py: Python<'py>,
    r: PyReadonlyArray1<'py, f64>,
    potential: PyReadonlyArray1<'py, f64>,
    l: usize,
    n_nodes: usize,
    relativity: &str,
    kappa: Option<i32>,
    atomic_number: f64,
    energy_guess: Option<f64>,
) -> PyResult<(Array<'py, f64>, f64)> {
    let treatment = Treatment::parse(relativity).map_err(error)?;
    let (r, _r) = copy(&context.inner, &r)?;
    let (potential, _v) = copy(&context.inner, &potential)?;
    let (u, energy) = py
        .detach(|| {
            relativity::solve_radial(
                &context.inner,
                &r,
                &potential,
                l,
                n_nodes,
                treatment,
                kappa,
                atomic_number,
                energy_guess,
                None,
            )
        })
        .map_err(error)?;
    Ok((array(py, &[u.len()], u)?, energy))
}

pub fn lda_terms<'py>(
    context: &PyContext,
    py: Python<'py>,
    density: PyReadonlyArray1<'py, f64>,
) -> PyResult<Array<'py, f64>> {
    let (density, _d) = copy(&context.inner, &density)?;
    let n = density.len();
    let mut out = vec![0.; 4 * n];
    py.detach(|| {
        for (i, rho) in density.iter().enumerate() {
            let (ex, vx, ec, vc) = xc::lda_terms(*rho);
            out[i] = ex;
            out[n + i] = vx;
            out[2 * n + i] = ec;
            out[3 * n + i] = vc;
        }
    });
    array(py, &[4, n], out)
}
