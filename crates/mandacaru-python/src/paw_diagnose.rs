//! Bindings of the PAW dataset diagnostics. A record comes in the layout of a dataset file
//! ([`super::paw_record`]); every check runs in `mandacaru_paw::diagnose`. A check that
//! cannot be evaluated (a level or phase that is not finite) is returned as data
//! (`unevaluated`), never as a pass.
use super::{array, copy, error, paw_record, Array, PyContext};
use mandacaru_paw::{
    diagnose, diagnose::reconstruct::reconstruct_ae, diagnose::reference::AeLogs,
    diagnose::scattering::log_derivative, diagnose::spectrum::eigenvalues,
    diagnose::spectrum::extent, diagnose::spectrum::prepared, diagnose::view::Key,
    diagnose::view::Smooth, diagnose::Diagnosis,
};
use numpy::PyReadonlyArray1;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

fn label(key: &Key) -> String {
    match key.kappa {
        None => key.l.to_string(),
        Some(kappa) => format!("{}:{kappa}", key.l),
    }
}

/// `{l: {...}}` of the node diagnosis of the primary root of every `s` and `p` channel.
fn sp_roots_dict<'py>(
    py: Python<'py>,
    roots: &std::collections::BTreeMap<usize, diagnose::sp_roots::SpRootDiagnostic>,
) -> PyResult<Bound<'py, PyDict>> {
    let sp_roots = PyDict::new(py);
    for (l, root) in roots {
        let entry = PyDict::new(py);
        entry.set_item("l", root.l)?;
        entry.set_item("wave_index", root.wave_index)?;
        entry.set_item("r_cut", root.r_cut)?;
        entry.set_item("occupied", root.occupied)?;
        entry.set_item("smooth_nodes", root.smooth_nodes)?;
        entry.set_item("ae_nodes", root.ae_nodes)?;
        entry.set_item("kind", root.kind.as_str())?;
        entry.set_item("inner_peak_ratio", root.inner_peak_ratio)?;
        entry.set_item("tail_slope", root.tail_slope)?;
        entry.set_item("tail_slope_mismatch", root.tail_slope_mismatch)?;
        entry.set_item("inner_kinetic_proxy", root.inner_kinetic_proxy)?;
        entry.set_item("stable", root.stable)?;
        sp_roots.set_item(*l, entry)?;
    }
    Ok(sp_roots)
}

pub(crate) fn diagnosis_dict<'py>(py: Python<'py>, d: &Diagnosis) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("ghosts", d.ghosts.clone())?;
    let scalar = PyDict::new(py);
    let branch = PyDict::new(py);
    for (key, phase) in &d.phases {
        match key.kappa {
            None => scalar.set_item(key.l, phase.to_vec())?,
            Some(_) => branch.set_item(label(key), phase.to_vec())?,
        }
    }
    out.set_item("phases", scalar)?;
    out.set_item("branch_phases", branch)?;
    let second = PyDict::new(py);
    for (key, phase) in d.second_phases.iter().filter(|(k, _)| k.kappa.is_none()) {
        second.set_item(key.l, phase.to_vec())?;
    }
    out.set_item("second_phases", second)?;
    out.set_item("high_phases", d.high_phases.clone())?;
    out.set_item("unprojected", d.unprojected.clone())?;
    out.set_item("s_miss", d.s_miss)?;
    out.set_item("missing", d.missing.clone())?;
    let ghosts = PyDict::new(py);
    for (key, depth) in &d.branch_ghosts {
        ghosts.set_item(label(key), depth)?;
    }
    out.set_item("branch_ghosts", ghosts)?;
    let sp_roots = sp_roots_dict(py, &d.sp_roots)?;
    out.set_item("sp_roots", sp_roots)?;
    out.set_item(
        "wrong_phases",
        d.wrong_phases()
            .into_iter()
            .map(|(l, p)| (l, p.to_vec()))
            .collect::<std::collections::BTreeMap<_, _>>(),
    )?;
    let defects = d.defects();
    let record = PyDict::new(py);
    record.set_item("ghosts", defects.ghosts)?;
    record.set_item(
        "phases",
        defects
            .phases
            .into_iter()
            .map(|(l, p)| (l, p.to_vec()))
            .collect::<std::collections::BTreeMap<_, _>>(),
    )?;
    record.set_item("s_miss", defects.s_miss)?;
    record.set_item("unprojected", defects.unprojected)?;
    record.set_item("missing", defects.missing)?;
    record.set_item("branch_ghosts", defects.branch_ghosts)?;
    out.set_item("defects", record)?;
    Ok(out)
}

/// Every check of a dataset against the all-electron atom solved again from the record: ghosts,
/// scattering phases, unprojected channels, the intruding-1s miss, missing states, the
/// ghosts of the `j` branches and the bound levels a channel without projectors misses. With `levels`, the levels the ghost test reads for each channel.
#[pyfunction]
#[pyo3(signature = (context, payload, tables, *, levels = false))]
fn paw_diagnose<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    payload: &str,
    tables: &Bound<'py, PyDict>,
    levels: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = &context.inner;
    let dataset = paw_record::import(ctx, payload, tables)?;
    let found =
        py.detach(|| diagnose::diagnose_record_with_unprojected(ctx, &dataset, &mut AeLogs::new()));
    let out = match found {
        Ok((diagnosis, unprojected_missing)) => {
            let out = diagnosis_dict(py, &diagnosis)?;
            out.set_item("unprojected_missing", unprojected_missing)?;
            out
        }
        Err(diagnose::Error::Unevaluated(text)) => {
            let out = PyDict::new(py);
            out.set_item("unevaluated", text)?;
            return Ok(out);
        }
        Err(diagnose::Error::Failed(failure)) => return Err(error(failure)),
    };
    if levels {
        let (spectra, errors) = ghost_levels_and_errors(py, ctx, &dataset)?;
        out.set_item("levels", spectra)?;
        out.set_item("level_errors", errors)?;
    }
    Ok(out)
}

/// The node diagnosis of the primary root of every `s` and `p` channel of a record (`diagnose::sp_roots`):
/// the smooth waves only, no all-electron atom is solved.
#[pyfunction]
fn paw_sp_roots<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    payload: &str,
    tables: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = &context.inner;
    let dataset = paw_record::import(ctx, payload, tables)?;
    let roots = py
        .detach(|| -> mandacaru_math::Result<_> {
            diagnose::sp_roots::diagnose_sp_roots(&Smooth::scalar(ctx, &dataset)?)
        })
        .map_err(error)?;
    sp_roots_dict(py, &roots)
}

/// The levels the ghost test reads for each channel (two, three when a channel holds two occupied
/// references), `{l: [eps_0, eps_1, ...]}`.
fn ghost_levels<'py>(
    py: Python<'py>,
    ctx: &mandacaru_math::Context,
    dataset: &mandacaru_paw::record::PawDataset,
) -> PyResult<Bound<'py, PyDict>> {
    Ok(ghost_levels_and_errors(py, ctx, dataset)?.0)
}

/// `({l: levels}, {l: eps_0 - reference energy 0})`: the levels the ghost test reads and how far
/// the lowest one lies from the channel's first reference energy.
fn ghost_levels_and_errors<'py>(
    py: Python<'py>,
    ctx: &mandacaru_math::Context,
    dataset: &mandacaru_paw::record::PawDataset,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let all = py
        .detach(|| -> mandacaru_math::Result<Vec<(usize, Vec<f64>, f64)>> {
            let smooth = Smooth::scalar(ctx, dataset)?;
            smooth
                .angular_momenta()
                .into_iter()
                .map(|l| {
                    let channel = smooth.channel(l).ok_or_else(|| {
                        mandacaru_math::Error::Invalid("missing listed channel".into())
                    })?;
                    let levels = diagnose::spectrum::ghost_levels(ctx, &smooth, channel)?;
                    let error = levels[0] - channel.energies[0];
                    Ok((l, levels, error))
                })
                .collect()
        })
        .map_err(error)?;
    let (spectra, errors) = (PyDict::new(py), PyDict::new(py));
    for (l, values, difference) in all {
        spectra.set_item(l, values)?;
        errors.set_item(l, difference)?;
    }
    Ok((spectra, errors))
}

/// The radius beyond which each channel's projectors vanish and its smooth wave obeys the
/// all-electron equation again, `{l: radius}`: the channel's own cutoff or the local potential's
/// when that is larger (`view::Channel::projector_radius`).
#[pyfunction]
fn paw_projector_radii<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    payload: &str,
    tables: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let smooth = smooth_of(&context.inner, payload, tables)?;
    let radii = PyDict::new(py);
    for l in smooth.angular_momenta() {
        let channel = channel_of(&smooth, l)?;
        radii.set_item(l, channel.projector_radius(smooth.r_cut_local))?;
    }
    Ok(radii)
}

/// The ghost-test levels of every channel of a record (no all-electron atom needed).
#[pyfunction]
fn paw_ghost_levels<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    payload: &str,
    tables: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = &context.inner;
    ghost_levels(py, ctx, &paw_record::import(ctx, payload, tables)?)
}

fn smooth_of(
    ctx: &mandacaru_math::Context,
    payload: &str,
    tables: &Bound<'_, PyDict>,
) -> PyResult<Smooth> {
    let dataset = paw_record::import(ctx, payload, tables)?;
    Smooth::scalar(ctx, &dataset).map_err(error)
}

fn channel_of(smooth: &Smooth, l: usize) -> PyResult<&diagnose::view::Channel> {
    smooth
        .channel(l)
        .ok_or_else(|| PyValueError::new_err(format!("the dataset has no channel l={l}")))
}

/// The lowest `states` eigenvalues of the generalized radial problem of channel `l`
/// (Richardson-extrapolated), on the box the channel's occupied waves ask for or `r_max`.
#[pyfunction]
#[pyo3(signature = (context, payload, tables, l, states, *, r_max = None))]
fn paw_levels(
    context: PyRef<'_, PyContext>,
    py: Python<'_>,
    payload: &str,
    tables: &Bound<'_, PyDict>,
    l: usize,
    states: usize,
    r_max: Option<f64>,
) -> PyResult<Vec<f64>> {
    let ctx = &context.inner;
    let smooth = smooth_of(ctx, payload, tables)?;
    let channel = channel_of(&smooth, l)?;
    py.detach(|| {
        let operator = prepared(ctx, &smooth, channel)?;
        let r_max = match r_max {
            Some(r) => r,
            None => extent(&smooth, channel)?,
        };
        eigenvalues(ctx, &operator, r_max, states)
    })
    .map_err(error)
}

/// How much of a hydrogen 1s entering the sphere the s projectors miss (a fraction of its norm),
/// `None` for a record without an s channel; needs no all-electron atom.
#[pyfunction]
fn paw_intruding_s_miss(
    context: PyRef<'_, PyContext>,
    payload: &str,
    tables: &Bound<'_, PyDict>,
) -> PyResult<Option<f64>> {
    let smooth = smooth_of(&context.inner, payload, tables)?;
    Ok(diagnose::intruding::intruding_s_miss(&smooth))
}

/// The smooth logarithmic derivative of channel `l` at each of `energies`; a channel without
/// projectors sees the local potential alone and needs `r_cut`.
#[pyfunction]
#[pyo3(signature = (context, payload, tables, l, energies, *, r_cut = None))]
fn paw_log_derivatives<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    payload: &str,
    tables: &Bound<'py, PyDict>,
    l: usize,
    energies: Vec<f64>,
    r_cut: Option<f64>,
) -> PyResult<Array<'py, f64>> {
    let ctx = &context.inner;
    let smooth = smooth_of(ctx, payload, tables)?;
    let channel = smooth.channel(l);
    let values = py
        .detach(|| {
            energies
                .iter()
                .map(|&energy| log_derivative(ctx, &smooth, l, channel, energy, r_cut))
                .collect::<mandacaru_math::Result<Vec<f64>>>()
        })
        .map_err(error)?;
    array(py, &[values.len()], values)
}

/// Bloechl's transformation of the smooth radial function `u` on `r` back to all-electron.
#[pyfunction]
fn paw_reconstruct<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    payload: &str,
    tables: &Bound<'py, PyDict>,
    l: usize,
    r: PyReadonlyArray1<'py, f64>,
    u: PyReadonlyArray1<'py, f64>,
) -> PyResult<Array<'py, f64>> {
    let ctx = &context.inner;
    let (r, _r) = copy(ctx, &r)?;
    let (u, _u) = copy(ctx, &u)?;
    let smooth = smooth_of(ctx, payload, tables)?;
    let channel = channel_of(&smooth, l)?;
    let out = py
        .detach(|| reconstruct_ae(ctx, &smooth, channel, &r, &u))
        .map_err(error)?;
    array(py, &[out.len()], out)
}

/// The verification gates of `diagnose::quality` that need no all-electron atom: the residual
/// kinetic energy of each channel above `q_cut` and the hard channels, the grid residual at each
/// gate spacing and the working spacing, the widest sphere against `bond` (Bohr; by default the
/// element's shortest bond, `quality::bonds`), and the
/// partition against a `twin` record of the same element (its `(payload, tables)`).
#[pyfunction]
#[pyo3(signature = (context, payload, tables, *, bond = None, twin = None))]
fn paw_quality<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    payload: &str,
    tables: &Bound<'py, PyDict>,
    bond: Option<f64>,
    twin: Option<(String, Bound<'py, PyDict>)>,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_paw::diagnose::quality;
    let ctx = &context.inner;
    let dataset = paw_record::import(ctx, payload, tables)?;
    let other = match &twin {
        Some((p, t)) => Some(paw_record::import(ctx, p, t)?),
        None => None,
    };
    let (residuals, grids, working) = py
        .detach(|| -> mandacaru_math::Result<_> {
            let grids = quality::GATE_SPACINGS
                .iter()
                .map(|&h| Ok((h, quality::grid_residual(ctx, &dataset, h)?)))
                .collect::<mandacaru_math::Result<Vec<_>>>()?;
            Ok((
                quality::residual_kinetic(&dataset),
                grids,
                quality::working_spacing(ctx, &dataset)?,
            ))
        })
        .map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("residual_kinetic", residuals)?;
    out.set_item("hard", quality::hardness(&dataset))?;
    let grid = PyDict::new(py);
    for (h, values) in grids {
        grid.set_item(h, values)?;
    }
    out.set_item("grid_residual", grid)?;
    out.set_item("working_spacing", working)?;
    let sphere = match bond {
        Some(b) => quality::sphere_reach(&dataset, b),
        None => quality::sphere_against_bond(&dataset).map(|(widest, _)| widest),
    };
    out.set_item("sphere", sphere)?;
    out.set_item(
        "partition",
        other
            .as_ref()
            .and_then(|o| quality::partition_mismatch(&dataset, o)),
    )?;
    Ok(out)
}

fn reciprocal_entry<'py>(
    py: Python<'py>,
    entry: &diagnose::reciprocal::Entry,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_paw::reciprocal_tables::cutoff_energy_ev;
    let out = PyDict::new(py);
    out.set_item("l", entry.l)?;
    out.set_item("index", entry.index)?;
    out.set_item("support", entry.support)?;
    out.set_item("floor", entry.floor)?;
    let wavevectors: Vec<Option<f64>> = entry.cutoffs.iter().map(|c| c.wavevector()).collect();
    out.set_item("cutoffs", wavevectors.clone())?;
    out.set_item(
        "cutoff_energies",
        wavevectors
            .iter()
            .map(|q| q.map(cutoff_energy_ev))
            .collect::<Vec<_>>(),
    )?;
    Ok(out)
}

/// How hard a record is for a plane-wave basis (`diagnose::reciprocal`): for every projector (the
/// raw table of the crystal's default `projector_basis`, or the dual one) and for the short-range
/// local potential at each grid spacing (Bohr), the wave vector (1/Bohr) and the kinetic energy
/// (eV) above which the function keeps less than each tolerance of its norm (`None`: the
/// tolerance is below the Parseval defect `floor` of the table), and the weight and amplitude of
/// the local potential above the grid's Nyquist wave vector.
#[pyfunction]
#[pyo3(signature = (context, payload, tables, spacings, *, raw = true, tolerances = None, top = None))]
#[allow(clippy::too_many_arguments)]
fn paw_reciprocal<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    payload: &str,
    tables: &Bound<'py, PyDict>,
    spacings: Vec<f64>,
    raw: bool,
    tolerances: Option<Vec<f64>>,
    top: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_paw::reciprocal_tables::TableOptions;
    let ctx = &context.inner;
    let dataset = paw_record::import(ctx, payload, tables)?;
    let tolerances = tolerances.unwrap_or_else(|| diagnose::reciprocal::TOLERANCES.to_vec());
    let options = TableOptions {
        top: top.unwrap_or(TableOptions::default().top),
        ..TableOptions::default()
    };
    let report = py
        .detach(|| {
            diagnose::reciprocal::reciprocal_report(
                ctx,
                &dataset,
                raw,
                &spacings,
                &tolerances,
                &options,
            )
        })
        .map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("tolerances", report.tolerances.clone())?;
    for (key, entries) in [
        ("projectors", &report.projectors),
        ("spin_orbit", &report.spin_orbit),
    ] {
        let list = entries
            .iter()
            .map(|e| reciprocal_entry(py, e))
            .collect::<PyResult<Vec<_>>>()?;
        out.set_item(key, list)?;
    }
    let mut local = Vec::new();
    for item in &report.local {
        let entry = reciprocal_entry(py, &item.entry)?;
        entry.set_item("spacing", item.spacing)?;
        entry.set_item("sigma", item.sigma)?;
        entry.set_item("nyquist", item.nyquist)?;
        entry.set_item("weight_above_nyquist", item.weight_above_nyquist)?;
        entry.set_item("amplitude_above_nyquist", item.amplitude_above_nyquist)?;
        local.push(entry);
    }
    out.set_item("local", local)?;
    Ok(out)
}

/// The `j` splitting of every bound occupied reference of every spin-orbit channel of a Dirac
/// record through the engine's isolated-atom SCF (`paw::engine_spin_orbit`) next to the all-electron
/// Dirac one of the record: a list of `{"l", "state", "engine", "dirac", "width", "passes"}`
/// (Hartree; `width` (eV, optional) restricts the SCF to that one Fermi-Dirac width instead of the
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(paw_quality, m)?)?;
    m.add_function(wrap_pyfunction!(paw_reciprocal, m)?)?;
    m.add_function(wrap_pyfunction!(paw_diagnose, m)?)?;
    m.add_function(wrap_pyfunction!(paw_sp_roots, m)?)?;
    m.add_function(wrap_pyfunction!(paw_levels, m)?)?;
    m.add_function(wrap_pyfunction!(paw_ghost_levels, m)?)?;
    m.add_function(wrap_pyfunction!(paw_projector_radii, m)?)?;
    m.add_function(wrap_pyfunction!(paw_intruding_s_miss, m)?)?;
    m.add_function(wrap_pyfunction!(paw_log_derivatives, m)?)?;
    m.add_function(wrap_pyfunction!(paw_reconstruct, m)?)?;
    Ok(())
}
