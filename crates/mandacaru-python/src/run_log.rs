//! Bindings of what the run log states: the keyed lines of its blocks
//! (`mandacaru_engine::run_log`), and the small facts it reads about native
//! objects (how the two-body integrals are stored, what a checkpoint was
//! written by, what a pool generates). The block bindings read the native
//! results, integrals and problems they are given, take the options the
//! calculator validated as plain values, and return the engine's `(key, text)`
//! lines as an ordered `dict`; nothing is formatted or computed here.
use super::error;
use super::molecular::{with_molecule, with_source, PyIntegrals, PyModel};
use super::periodic_group::PeriodicResultView;
use super::persistence::PySnapshot;
use super::quantum::{with_problem, PyQuantumProblem};
use mandacaru_algebra::Encoding;
use mandacaru_engine::run_log::{self, Fields};
use mandacaru_math::derived;
use mandacaru_math::Real;
use mandacaru_molecular::real::MolecularReal;
use mandacaru_quantum::pools;
use pyo3::conversion::FromPyObjectOwned;
use pyo3::{
    prelude::*,
    types::{PyDict, PyList},
};

/// `dict[key]` as `T`, `None` when the key is missing or holds `None`.
fn get<'py, T: FromPyObjectOwned<'py>>(
    dict: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<T>> {
    match dict.get_item(key)? {
        Some(value) if !value.is_none() => Ok(Some(value.extract::<T>().map_err(Into::into)?)),
        _ => Ok(None),
    }
}

/// `dict[key]` as `T`; a missing key raises `KeyError` naming it.
fn require<'py, T: FromPyObjectOwned<'py>>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<T> {
    match dict.get_item(key)? {
        Some(value) => value.extract::<T>().map_err(Into::into),
        None => Err(pyo3::exceptions::PyKeyError::new_err(key.to_string())),
    }
}

/// The lines of a block as an ordered `dict`.
fn lines<'py>(py: Python<'py>, fields: Fields) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (key, value) in fields {
        out.set_item(key, value)?;
    }
    Ok(out)
}

/// The SCF table rows the run log writes (`Logger.write_scf_iterations`): `iter`, `energy` and
/// `dE` (the log's unit, `None` on the first row), `residual` and, spin-polarized, `moment`.
fn rows<'py>(py: Python<'py>, rows: Vec<run_log::ScfRow>) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for row in rows {
        let item = PyDict::new(py);
        item.set_item("iter", row.iteration)?;
        item.set_item("energy", row.energy)?;
        item.set_item("dE", row.delta)?;
        item.set_item("residual", row.residual)?;
        if let Some(moment) = row.moment {
            item.set_item("moment", moment)?;
        }
        out.append(item)?;
    }
    Ok(out)
}

/// The Cholesky line's facts of the integrals (`integrals_report`), read without building them.
fn cholesky(integrals: &PyIntegrals) -> PyResult<run_log::Cholesky> {
    with_molecule!(&integrals.inner, (R, inner) => {
    let factors = if inner.has_eri() {
        R::whole_eri(inner).map_err(error)?.report().cholesky
    } else {
        None
    };
    Ok(run_log::Cholesky {
        tolerance_ha: inner.cholesky_tolerance(),
        rank: factors.map(|(rank, _)| rank),
        residual_ha: factors.and_then(|(_, residual)| residual),
        basis_functions: inner.m(),
        fit: inner.fit_options(),
    })
    })
}

/// What the double-factorized tensor of `model` kept, `None` for a model without one.
fn factorized(model: &PyModel) -> Option<run_log::Factorized> {
    with_source!(&model.source, (R, model) => factorized_of(model))
}
/// [`factorized`] of a model at the scalar `R`.
fn factorized_of<R: mandacaru_molecular::real::MolecularReal>(
    model: &mandacaru_molecular::transform::Model<R>,
) -> Option<run_log::Factorized> {
    if let Some(f) = &model.factorized {
        Some(run_log::Factorized {
            kept: f.kept,
            eigenpairs: f.eigenpairs,
            leaves: f.leaves.len(),
            candidates: f.candidates,
            stored_numbers: f.stored_numbers(),
            error_bound_ha: f.error_bound.report(),
            gap: f
                .truncation_gap
                .as_ref()
                .map(|gap| (gap.relative.report(), gap.leaf)),
            crossing_distance_bohr: f.crossing().map(|crossing| crossing.distance.report()),
        })
    } else {
        model
            .spinor_factorized
            .as_ref()
            .map(|f| run_log::Factorized {
                kept: f.kept,
                eigenpairs: f.eigenpairs,
                leaves: f.leaves.len(),
                candidates: f.candidates,
                stored_numbers: f.stored_numbers(),
                error_bound_ha: f.error_bound.report(),
                gap: None,
                crossing_distance_bohr: None,
            })
    }
}

/// The `[ELECTRONS]` block. A crystal (`periodic`, its native result) states its grid, k mesh and
/// electrons per cell. Otherwise the run's `integrals` (`None` without a geometry) give the
/// discretization lines, `problem` (`None` for a classical run) the register, and `raw` (the
/// native result's record) the electrons of a classical run. `two_body` is the requested
/// `(representation, truncation_ev)` of a run that asked for `two_body=`, read with `model` (the
/// active-space model, `None` while not built); `loaded_two_body` is the record of a loaded
/// Hamiltonian file (`snapshot_two_body`).
#[pyfunction]
#[pyo3(signature = (problem, raw, periodic, integrals, *, model=None, unit, grid_spacing=None, kinetic=None, two_body=None, loaded_two_body=None, kpts, charge=None, taper, mapping))]
#[allow(clippy::too_many_arguments)]
fn run_log_electrons<'py>(
    py: Python<'py>,
    problem: Option<PyRef<'py, PyQuantumProblem>>,
    raw: &Bound<'py, PyDict>,
    periodic: Option<Bound<'py, PyAny>>,
    integrals: Option<PyRef<'py, PyIntegrals>>,
    model: Option<Bound<'py, PyAny>>,
    unit: &str,
    grid_spacing: Option<f64>,
    kinetic: Option<String>,
    two_body: Option<(String, Option<f64>)>,
    loaded_two_body: Option<Bound<'py, PyDict>>,
    kpts: [usize; 3],
    charge: Option<i64>,
    taper: bool,
    mapping: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let needed = |what: &str| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "the run log of a geometry needs its {what}"
        ))
    };
    let spacing = || grid_spacing.ok_or_else(|| needed("requested grid spacing"));
    let charge = || charge.ok_or_else(|| needed("charge"));
    if let Some(periodic) = periodic {
        let periodic = PeriodicResultView::of(&periodic)?;
        let crystal = periodic.crystal();
        let block = run_log::crystal_electrons(&run_log::CrystalElectrons {
            grid_spacing: spacing()?,
            grid: crystal.grid,
            kpoints: kpts,
            kpoints_used: crystal.points,
            charge: charge()?,
            spin_polarized: crystal.spins == 2,
            spinor: crystal.spinor,
            basis_functions: crystal.basis_functions,
            electrons: crystal.electrons,
        })
        .map_err(error)?;
        return lines(py, block);
    }
    let discretization = match &integrals {
        None => None,
        Some(integrals) => {
            let two_body = match two_body {
                None => None,
                Some((representation, truncation_ev)) => {
                    let factorized = if representation == "dense" {
                        None
                    } else {
                        match &model {
                            None => None,
                            Some(model) => factorized(&model.cast::<PyModel>()?.borrow()),
                        }
                    };
                    let request = run_log::TwoBodyRequest {
                        representation,
                        truncation_ev,
                    };
                    Some(
                        run_log::two_body_text(
                            &cholesky(integrals)?,
                            &request,
                            factorized.as_ref(),
                            unit,
                        )
                        .map_err(error)?,
                    )
                }
            };
            Some(run_log::Discretization {
                grid_spacing: spacing()?,
                grid: with_molecule!(&integrals.inner, (R, inner) => inner.output_grid()).into(),
                atomic_points: with_molecule!(&integrals.inner, (R, inner) => {
                    inner.atomic.as_ref().map(|_| inner.quadrature_points())
                }),
                kinetic,
                two_body,
                kpoints: kpts,
                charge: charge()?,
            })
        }
    };
    let loaded = match (&discretization, loaded_two_body) {
        (None, Some(record)) => Some(
            run_log::loaded_two_body_text(
                &run_log::LoadedTwoBody {
                    representation: require(&record, "representation")?,
                    truncation_ev: require(&record, "truncation_ev")?,
                    error_bound_ev: require(&record, "error_bound_ev")?,
                },
                unit,
            )
            .map_err(error)?,
        ),
        _ => None,
    };
    let (particles, spatial_orbitals, register) = match &problem {
        Some(problem) => with_problem!(&problem.inner, inner => {
            let tapering = match (taper, &inner.taper) {
                (false, _) => run_log::Tapering::Off,
                (true, None) => run_log::Tapering::NoneFound,
                (true, Some(found)) => run_log::Tapering::Removed {
                    removed: found.anchors.len(),
                    qubits_before: found.n,
                    signs: found.signs.clone(),
                    dropped: inner.dropped.len(),
                    cut_ha: found.report.tolerance.report(),
                    cut_terms: found.report.dropped,
                    cut_norm_ha: found.report.norm.report(),
                },
            };
            let [alpha, beta] = inner.encoding.particles;
            (
                [alpha as u64, beta as u64],
                inner.encoding.modes / 2,
                Some(run_log::Register {
                    tapering,
                    mapping: mapping.to_string(),
                    terms: inner.hamiltonian.terms.len(),
                    qubits: inner.n_qubits(),
                }),
            )
        }),
        None => {
            let orbitals = integrals.as_ref().map(|i| i.inner.m()).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "a classical run log needs the integrals it ran on",
                )
            })?;
            (require::<[u64; 2]>(raw, "num_particles")?, orbitals, None)
        }
    };
    let block = run_log::electrons(
        &run_log::Electrons {
            discretization,
            loaded_two_body: loaded,
            particles,
            spatial_orbitals,
            register,
        },
        unit,
    )
    .map_err(error)?;
    lines(py, block)
}

/// The `[SCF SETUP]` block of a molecule from its SCF `snapshot` (`functional`, `method`,
/// `projection_group`: the point group the density was projected onto, or `None`) and the
/// `scf_options` the user set (`max_iterations`, `tolerance`, `diis`; the engine's defaults
/// otherwise).
#[pyfunction]
#[pyo3(signature = (snapshot, options, default_initial_guess="hcore"))]
fn run_log_scf_setup<'py>(
    py: Python<'py>,
    snapshot: &Bound<'py, PyDict>,
    options: &Bound<'py, PyDict>,
    default_initial_guess: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let functional: Option<String> = get(snapshot, "functional")?;
    let method: String = require(snapshot, "method")?;
    let is_spinor = snapshot
        .get_item("spinor")?
        .map(|v| v.is_truthy())
        .transpose()?
        .unwrap_or(false)
        || method.eq_ignore_ascii_case("ghf");
    let given_guess: Option<String> = get(options, "initial_guess")?;
    let resolved_guess = if is_spinor {
        // Neither molecular GHF nor molecular spinor DFT uses the scalar SAP initial guess.
        Some("hcore".to_string())
    } else {
        match given_guess.as_deref() {
            Some(g) if !g.eq_ignore_ascii_case("auto") => Some(g.to_ascii_lowercase()),
            _ => Some(default_initial_guess.to_ascii_lowercase()),
        }
    };
    let overrides = run_log::ScfOverrides {
        max_iterations: get(options, "max_iterations")?,
        tolerance: get(options, "tolerance")?,
        diis: options
            .get_item("diis")?
            .map(|diis| diis.is_truthy())
            .transpose()?,
        initial_guess: resolved_guess,
    };
    let projection: Option<String> = get(snapshot, "projection_group")?;
    let wedge: Option<String> = get(snapshot, "grid_wedge")?;
    let symmetrization = projection
        .as_deref()
        .map(run_log::Symmetrization::Projected)
        .or(wedge.as_deref().map(run_log::Symmetrization::Wedge));
    let block = run_log::scf_setup(functional.as_deref(), &method, &overrides, symmetrization)
        .map_err(error)?;
    lines(py, block)
}

/// The `[SCF ITERATIONS]` rows of a molecule's SCF `snapshot` (its `history` of
/// `(iteration, energy, delta, residual)` in Hartree) in `unit`.
#[pyfunction]
fn run_log_scf_rows<'py>(
    py: Python<'py>,
    snapshot: &Bound<'py, PyDict>,
    unit: &str,
) -> PyResult<Bound<'py, PyList>> {
    let history: Vec<(usize, f64, Option<f64>, f64)> = require(snapshot, "history")?;
    let records: Vec<run_log::ScfRecord> = history
        .into_iter()
        .map(
            |(iteration, energy_ha, delta_ha, residual)| run_log::ScfRecord {
                iteration,
                energy_ha,
                delta_ha,
                residual,
                moment: None,
            },
        )
        .collect();
    rows(py, run_log::scf_rows(&records, unit).map_err(error)?)
}

/// The `[SCF SETUP]` block of a crystal: the options its SCF ran with, read from its result.
#[pyfunction]
fn run_log_crystal_scf_setup<'py>(
    py: Python<'py>,
    periodic: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let periodic = PeriodicResultView::of(&periodic)?;
    let options = periodic.options();
    let block = run_log::crystal_scf_setup(&run_log::CrystalScf {
        functional: periodic.crystal().functional,
        max_iterations: options.max_iterations,
        tolerance: options.tolerance,
        density_tolerance: options.density_tolerance,
        algorithm: options.algorithm.name().to_string(),
        mixing: options.mixing,
        history: options.history,
        smearing: options.smearing.name().to_string(),
        width_ha: options.width,
        eigensolver: options.eigensolver.name().to_string(),
    });
    lines(py, block)
}

/// The `[SCF ITERATIONS]` rows of a crystal: the free energy per cell in `unit`, its change, the
/// density residual and, spin-polarized, the magnetization per cell.
#[pyfunction]
fn run_log_crystal_scf_rows<'py>(
    py: Python<'py>,
    periodic: Bound<'py, PyAny>,
    unit: &str,
) -> PyResult<Bound<'py, PyList>> {
    let periodic = PeriodicResultView::of(&periodic)?;
    let spin = periodic.crystal().spins == 2;
    let records: Vec<run_log::ScfRecord> = periodic
        .history()
        .iter()
        .map(|it| run_log::ScfRecord {
            iteration: it.iteration,
            energy_ha: it.free_energy,
            delta_ha: it.delta,
            residual: it.residual,
            moment: spin.then_some(it.magnetization),
        })
        .collect();
    rows(py, run_log::scf_rows(&records, unit).map_err(error)?)
}

/// The DFT+U lines of `[SCF SUMMARY]` from the native result's record `raw` (`hubbard`, one
/// shell per atom in Hartree, and `hubbard_energy`), in `unit`; empty without the correction.
#[pyfunction]
fn run_log_hubbard<'py>(
    py: Python<'py>,
    raw: &Bound<'py, PyDict>,
    unit: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let shells = match get::<Vec<Bound<'py, PyDict>>>(raw, "hubbard")? {
        None => None,
        Some(records) => Some(
            records
                .iter()
                .map(|s| {
                    Ok(run_log::HubbardShell {
                        symbol: require(s, "symbol")?,
                        l: require(s, "shell")?,
                        u_ha: require(s, "u_ha")?,
                        j_ha: require(s, "j_ha")?,
                        u_eff_ha: require(s, "u_eff_ha")?,
                        source: get(s, "U_source")?,
                    })
                })
                .collect::<PyResult<Vec<_>>>()?,
        ),
    };
    let block =
        run_log::hubbard(get(raw, "hubbard_energy")?, shells.as_deref(), unit).map_err(error)?;
    lines(py, block)
}

/// The Self-Interaction Correction lines of `[SCF SUMMARY]` from `reference.sic_info()` in
/// `unit`; empty when no SIC was applied.
#[pyfunction]
#[pyo3(signature = (reference, unit))]
fn run_log_sic<'py>(
    py: Python<'py>,
    reference: &Bound<'py, PyAny>,
    unit: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let info: Option<Bound<'py, PyDict>> = if reference.hasattr("sic_info")? {
        reference.call_method0("sic_info")?.extract()?
    } else {
        None
    };
    let Some(dict) = info else {
        return lines(py, run_log::sic(None, unit).map_err(error)?);
    };
    let method: String = require(&dict, "method")?;
    let scale: f64 = require(&dict, "scale")?;
    let lsic: bool = require(&dict, "lsic")?;
    let lsic_mode: String = get(&dict, "lsic_mode")?.unwrap_or_else(|| "off".to_string());
    let lsic_mean_z: Option<f64> = get(&dict, "lsic_mean_z")?;
    let dft_energy_ha: f64 = require(&dict, "dft_energy_ha")?;
    let sic_energy_ha: f64 = require(&dict, "sic_energy_ha")?;
    let pederson_residual: f64 = require(&dict, "pederson_residual")?;
    let fod_gradient_norm: Option<f64> = get(&dict, "fod_gradient_norm")?;
    let homo_ha: Option<f64> = get(&dict, "homo_ha")?;
    let log = run_log::SicLog {
        method: &method,
        scale,
        lsic,
        lsic_mode: &lsic_mode,
        lsic_mean_z,
        dft_energy_ha,
        sic_energy_ha,
        pederson_residual,
        fod_gradient_norm,
        homo_ha,
    };
    lines(py, run_log::sic(Some(&log), unit).map_err(error)?)
}

/// The exact-exchange line of `[SCF SUMMARY]` in `unit`: the exact-exchange energy (Hartree) of
/// the molecular mean-field `reference` when it has one; empty for a reference without exact
/// exchange (a pure functional, a crystal, a quantum solver).
#[pyfunction]
fn run_log_exact_exchange<'py>(
    py: Python<'py>,
    reference: &Bound<'py, PyAny>,
    unit: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let energy_ha: Option<f64> = if reference.hasattr("exact_exchange_energy")? {
        reference.call_method0("exact_exchange_energy")?.extract()?
    } else {
        None
    };
    lines(py, run_log::exact_exchange(energy_ha, unit).map_err(error)?)
}

/// The dispersion correction lines of `[SCF SUMMARY]` from `result.dispersion` in `unit`;
/// empty when no dispersion correction was applied.
#[pyfunction]
#[pyo3(signature = (dispersion, unit))]
fn run_log_dispersion<'py>(
    py: Python<'py>,
    dispersion: Option<&Bound<'py, PyDict>>,
    unit: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let Some(disp) = dispersion else {
        return lines(py, run_log::dispersion(None, unit).map_err(error)?);
    };
    let method: String = get(disp, "method")?.unwrap_or_else(|| "ts".to_string());
    let energy_ha: f64 = require(disp, "energy_ha")?;
    let beta: Option<f64> = get(disp, "beta")?;
    let remapped_modes: Option<usize> = get(disp, "remapped_modes")?;
    let body_energies: Vec<f64> = match disp.get_item("body_energies")? {
        Some(item) if !item.is_none() => {
            if let Ok(arr) = item.extract::<numpy::PyReadonlyArray1<'_, f64>>() {
                arr.as_slice()?.to_vec()
            } else {
                item.extract::<Vec<f64>>()?
            }
        }
        _ => Vec::new(),
    };
    let log = run_log::DispersionLog {
        method: &method,
        energy_ha,
        beta,
        remapped_modes,
        body_energies_ha: &body_energies,
    };
    let block = run_log::dispersion(Some(&log), unit).map_err(error)?;
    lines(py, block)
}

/// `([ACTIVE SPACE] lines, {"orbitals": rows})` of the active-space `model`: the selector
/// `method`, the role of each of the `orbitals` source orbitals, and the warning of the exactly
/// degenerate groups the selection splits (`split`, from `MeanField.split_groups`).
#[pyfunction]
fn run_log_active_space<'py>(
    py: Python<'py>,
    model: PyRef<'py, PyModel>,
    split: Vec<Bound<'py, PyDict>>,
    method: &str,
    orbitals: usize,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let descriptions = split
        .iter()
        .map(|group| require::<String>(group, "description"))
        .collect::<PyResult<Vec<_>>>()?;
    let (fields, tables) = with_source!(&model.source, (R, source) => {
        let occs: Option<Vec<f64>> = source.orbital_rotation.as_ref().map(|rot| {
            rot.occupations.iter().map(|v| v.report()).collect()
        });
        let mp2_info = source
            .orbital_rotation
            .as_ref()
            .zip(occs.as_deref())
            .map(|(rot, o)| (rot.correlation_energy.report(), o));
        run_log::active_space(
            method,
            &source.frozen_indices,
            &source.orbital_indices,
            orbitals,
            &descriptions,
            source
                .orbital_irreps
                .as_ref()
                .map(|irreps| irreps.summary(&source.orbital_indices))
                .as_deref(),
            source
                .two_body_blocking
                .as_ref()
                .map(|blocking| blocking.summary())
                .as_deref(),
            Some(source.particles),
            mp2_info,
        )
    });
    let out = PyDict::new(py);
    for (name, rows) in tables {
        out.set_item(name, rows)?;
    }
    Ok((lines(py, fields)?, out))
}

/// `([EMBEDDING] lines, {table: rows})` of the embedding whose diagnostics (the JSON that
/// `result.embedding` holds) are `diagnostics`, with the energies in `unit`.
#[pyfunction]
fn run_log_embedding<'py>(
    py: Python<'py>,
    diagnostics: &Bound<'py, PyAny>,
    unit: &str,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let value: serde_json::Value =
        serde_json::from_str(&crate::request::json_text(diagnostics)?)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let (fields, tables) = run_log::embedding(&value, unit).map_err(error)?;
    let out = PyDict::new(py);
    for (name, rows) in tables {
        out.set_item(name, rows)?;
    }
    Ok((lines(py, fields)?, out))
}

/// `(lineage lines, start energy)` of a run that did not start from the reference. A resumed run
/// (`resumed`, from `snapshot_lineage`, restored from `path`) states what it was restored from,
/// and its first `dE` is measured from the restored energy. A search with `transfer=True`
/// (`search`, its native record, `None` for a run that is not a search) states where its chain
/// started, and its start energy is `None`. A fresh run has none.
#[pyfunction]
fn run_log_lineage<'py>(
    py: Python<'py>,
    resumed: Option<Bound<'py, PyDict>>,
    path: &str,
    search: Option<Bound<'py, PyDict>>,
    problem: Option<PyRef<'py, PyQuantumProblem>>,
    unit: &str,
) -> PyResult<(Bound<'py, PyDict>, Option<f64>)> {
    if let Some(record) = resumed {
        let (block, energy) = run_log::resumed(
            &run_log::Resumed {
                path: path.to_string(),
                operators: require(&record, "num_operators")?,
                parameters: require(&record, "num_parameters")?,
                energy_ha: require(&record, "energy_ha")?,
            },
            unit,
        )
        .map_err(error)?;
        return Ok((lines(py, block)?, Some(energy)));
    }
    let carried = match &search {
        Some(raw) => get::<Bound<'py, PyDict>>(raw, "transfer")?,
        None => None,
    };
    let (Some(raw), Some(carried)) = (search, carried.filter(|c| !c.is_empty())) else {
        return Ok((PyDict::new(py), None));
    };
    let transfer = run_log::Transfer {
        accepted: require::<Bound<'py, PyAny>>(&carried, "accepted")?.is_truthy()?,
        reason: match carried.get_item("reason")? {
            Some(reason) => reason.str()?.to_string(),
            None => "None".into(),
        },
        confidence: get(&carried, "confidence")?.unwrap_or(0.0),
        indices: get(&carried, "indices")?,
    };
    let relaxed = match get::<Bound<'py, PyDict>>(&raw, "seed_relaxation")? {
        Some(relaxation) => Some(require::<f64>(&relaxation, "energy_ha")?),
        None => None,
    };
    let labels: Vec<String> = match &problem {
        Some(problem) => {
            with_problem!(&problem.inner, p => p.pool.iter().map(|g| g.label.clone()).collect())
        }
        None => Vec::new(),
    };
    let block = run_log::transfer_start(&transfer, relaxed, &labels, unit).map_err(error)?;
    Ok((lines(py, block)?, None))
}

/// The driver's lines of `[OPTIMIZATION SETUP]` for `problem` (its pool and register) and the
/// native result's record `raw` (a learned search's proposal model). `search` is the validated
/// search options of a `vasqa`/`valsqa` run (`None` otherwise), with its `record` directory and
/// the `transfer` options `(threshold, steps)` of a run that asked for `transfer=True`; `growth`
/// is `(quenching, tetris, prune)` of every other method.
#[pyfunction]
#[pyo3(signature = (problem, raw, unit, pool, optimizer, search, *, method, precision, execute_circuits, record=None, transfer=None, growth, shots, sparse, sector, device=None, provider=None))]
#[allow(clippy::too_many_arguments)]
fn run_log_optimizer_setup<'py>(
    py: Python<'py>,
    problem: PyRef<'py, PyQuantumProblem>,
    raw: &Bound<'py, PyDict>,
    unit: &str,
    pool: String,
    optimizer: &Bound<'py, PyDict>,
    search: Option<Bound<'py, PyDict>>,
    method: &str,
    precision: String,
    execute_circuits: bool,
    record: Option<std::path::PathBuf>,
    transfer: Option<(f64, Option<u64>)>,
    growth: (bool, bool, bool),
    shots: u64,
    sparse: bool,
    sector: bool,
    device: Option<String>,
    provider: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    with_problem!(&problem.inner, inner => optimizer_setup_of(
        py, inner, raw, unit, pool, optimizer, search, method, precision, execute_circuits, record,
        transfer, growth, shots, sparse, sector, device, provider,
    ))
}
#[allow(clippy::too_many_arguments)]
fn optimizer_setup_of<'py, T: mandacaru_algebra::Scalar>(
    py: Python<'py>,
    inner: &mandacaru_quantum::QuantumProblem<T>,
    raw: &Bound<'py, PyDict>,
    unit: &str,
    pool: String,
    optimizer: &Bound<'py, PyDict>,
    search: Option<Bound<'py, PyDict>>,
    method: &str,
    precision: String,
    execute_circuits: bool,
    record: Option<std::path::PathBuf>,
    transfer: Option<(f64, Option<u64>)>,
    growth: (bool, bool, bool),
    shots: u64,
    sparse: bool,
    sector: bool,
    device: Option<String>,
    provider: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let fixed = mandacaru_engine::methods::resolve(method)
        .map_err(super::request::raise)?
        .solver
        == "vqe";
    let growth = match search {
        None if fixed => run_log::Growth::Fixed,
        None => {
            let (reoptimize_all, tetris, prune) = growth;
            run_log::Growth::Adapt {
                reoptimize_all,
                tetris,
                prune,
            }
        }
        Some(search) => {
            let learned = mandacaru_engine::methods::resolve(method)
                .map_err(super::request::raise)?
                .learned;
            let proposal_model = if learned {
                Some(run_log::ProposalModel {
                    ready: match raw.get_item("proposal_ready")? {
                        Some(ready) => ready.is_truthy()?,
                        None => false,
                    },
                    reason: match raw.get_item("proposal_reason")? {
                        Some(reason) if !reason.is_none() => Some(reason.str()?.to_string()),
                        _ => None,
                    },
                    update: get(raw, "model_update")?,
                })
            } else {
                None
            };
            run_log::Growth::Search(Box::new(run_log::SearchSetup {
                max_steps: require(&search, "max_steps")?,
                max_length: require(&search, "max_length")?,
                move_weights: require(&search, "move_weights")?,
                temperatures_ha: require(&search, "temperatures")?,
                schedule: require(&search, "schedule")?,
                length_penalty_ha: require(&search, "length_penalty")?,
                proposal: require(&search, "proposal")?,
                proposal_temperature: require(&search, "proposal_temperature")?,
                position_temperature: require(&search, "position_temperature")?,
                proposal_model,
                warm_start: require(&search, "warm_start")?,
                replace_start: require(&search, "replace_start")?,
                screen_insertions: require(&search, "screen_insertions")?,
                record_directory: record.map(|path| path.display().to_string()),
                seed: require(&search, "seed")?,
                replicas: require(&search, "replicas")?,
                replica_spacing: require(&search, "replica_spacing")?,
                transfer,
                transfer_annealing: get(&search, "transfer_annealing")?,
            }))
        }
    };
    // The problem owns whether its basis is restricted to a symmetry sector; the caller knows
    // only whether it asked for a number sector.
    let state_sector = match (&inner.symmetry_sector, sector) {
        (Some(restricted), _) => run_log::StateSector::Symmetry {
            number: restricted.number_dimension,
            cut: restricted.cut.map(|cut| run_log::NoiseCut {
                cut_ha: cut.tolerance.report(),
                terms: cut.dropped,
                norm_ha: cut.norm.report(),
            }),
        },
        (None, true) => run_log::StateSector::Number,
        (None, false) => run_log::StateSector::Register,
    };
    let backend =
        run_log::backend_text(shots, sparse, state_sector, inner.n_qubits(), unit, || {
            crate::group::state_dimension(inner, sector)
        })
        .map_err(error)?;
    let block = run_log::optimizer_setup(
        &run_log::OptimizerSetup {
            pool,
            pool_size: inner.pool.len(),
            pool_pruning: inner.pool_pruning.clone(),
            precision,
            tolerance: get(optimizer, "tol")?,
            circuit_execution: execute_circuits,
            growth,
            backend,
            device,
            provider,
            shots,
        },
        unit,
    )
    .map_err(error)?;
    lines(py, block)
}

/// The `[ANSATZ]` lines of a fixed-ansatz run (`vqe`, `subspace-vqe`): the template `ansatz`
/// (`"uccsd"` or `"hva"`, with the `hva` options `layers`, `evolution`, `order`, `steps`), the
/// generators `indices` of `problem`'s pool in circuit order, the reference it acts on and the
/// circuit's cost, `circuit = (depth, one-qubit gates, CNOT gates, all gates)` as compiled to
/// `{CNOT, U}`, or `unprofiled`, why none was compiled.
/// Qubits up to which the `[ANSATZ]` circuit is compiled for its gate counts when `profile=` is
/// unset (the rule of the ADAPT rows).
const PROFILED_QUBITS: usize = 12;

/// Why the `[ANSATZ]` circuit of an `n`-qubit `problem` is not compiled under `profile`, or
/// `None` when it is.
fn unprofiled_reason(
    profile: Option<bool>,
    n: usize,
    problem: &PyQuantumProblem,
) -> Option<String> {
    match profile {
        Some(false) => Some("profile=False".to_string()),
        None if n > PROFILED_QUBITS => Some(format!(
            "{n} qubits (circuits are compiled up to {PROFILED_QUBITS} qubits by default; \
             profile=True compiles this one)"
        )),
        _ => {
            with_problem!(&problem.inner, p => mandacaru_quantum::pools::circuit_refusal(&p.pool_name))
        }
    }
}

/// The `[ANSATZ]` cost of the circuit of `solver` (the run's `SolverView`): its own circuit, or,
/// for the exact exponential that has none, the product of the same generators a device runs
/// (`trotter=True`), compiled by the Qiskit profiler (`circuits.profiling.profile_ansatz`).
fn circuit_cost(
    py: Python<'_>,
    problem: &Bound<'_, PyAny>,
    solver: &Bound<'_, PyAny>,
) -> PyResult<run_log::CircuitCost> {
    let view = solver.getattr("ansatz")?;
    let metrics = if view.getattr("circuit_serializable")?.extract::<bool>()? {
        solver.getattr("metrics")?
    } else {
        let product = py
            .import("mandacaru.analysis.states")?
            .getattr("AnsatzView")?
            .call1((problem, view.getattr("indices")?, true))?;
        let operator = py.import("types")?.getattr("SimpleNamespace")?;
        let operators = product
            .getattr("pauli_generators")?
            .try_iter()?
            .map(|generator| {
                let fields = PyDict::new(py);
                fields.set_item("generator", generator?)?;
                operator.call((), Some(&fields))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let reference = pyo3::types::PyTuple::new(
            py,
            product
                .call_method0("reference_qubits")?
                .try_iter()?
                .collect::<PyResult<Vec<_>>>()?,
        )?;
        py.import("mandacaru.circuits.profiling")?
            .getattr("profile_ansatz")?
            .call1((product.getattr("n_qubits")?, reference, operators))?
    };
    let count = |name: &str| -> PyResult<Option<u64>> { metrics.getattr(name)?.extract() };
    Ok(match count("cnot_count")? {
        Some(cnot_gates) => run_log::CircuitCost::Profiled {
            depth: count("depth")?.unwrap_or(0),
            one_qubit_gates: count("num_1q_gates")?.unwrap_or(0),
            cnot_gates,
            total_gates: count("total_gates")?.unwrap_or(0),
        },
        None => run_log::CircuitCost::NotProfiled(
            metrics
                .getattr("reason")?
                .extract::<Option<String>>()?
                .unwrap_or_else(|| "Qiskit, which compiles the circuit, is not installed".into()),
        ),
    })
}

/// The `[ANSATZ]` block of a fixed-ansatz run (`solver`, its `SolverView`): the template (`hva`
/// with its options, or `uccsd`), its generators in circuit order, the reference and the cost of
/// the circuit. Whether the circuit is compiled is decided here (`profile`, the register size, a
/// pool with no gate circuit).
#[pyfunction]
#[pyo3(signature = (problem, solver, *, pool, include_singles, product_form, hva=None, profile=None))]
#[allow(clippy::too_many_arguments)]
fn run_log_ansatz<'py>(
    py: Python<'py>,
    problem: Bound<'py, PyQuantumProblem>,
    solver: Bound<'py, PyAny>,
    pool: String,
    include_singles: bool,
    product_form: bool,
    hva: Option<Bound<'py, PyDict>>,
    profile: Option<bool>,
) -> PyResult<Bound<'py, PyDict>> {
    let indices: Vec<usize> = solver.getattr("ansatz")?.getattr("indices")?.extract()?;
    let ansatz = if hva.is_some() { "hva" } else { "uccsd" }.to_string();
    let hva = match hva {
        Some(options) => Some(run_log::HvaSetup {
            layers: get(&options, "layers")?.unwrap_or(2),
            evolution: get(&options, "evolution")?.unwrap_or_else(|| "exact".to_string()),
            order: get(&options, "order")?.unwrap_or(2),
            steps: get(&options, "steps")?.unwrap_or(1),
        }),
        None => None,
    };
    let n = with_problem!(&problem.borrow().inner, p => p.n_qubits());
    let reason = unprofiled_reason(profile, n, &problem.borrow());
    let circuit = match reason {
        Some(reason) => run_log::CircuitCost::NotProfiled(reason),
        None => circuit_cost(py, problem.as_any(), &solver)?,
    };
    let problem = problem.borrow();
    let (generators, reference_qubits, pool_pruning) = with_problem!(&problem.inner, p => {
        let labels = indices
            .iter()
            .map(|&i| {
                p.pool
                    .get(i)
                    .map(|g| g.label.clone())
                    .ok_or_else(|| pyo3::exceptions::PyValueError::new_err(format!("no pool operator {i}")))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let n = p.n_qubits();
        let reference = p.register_reference();
        let occupied: Vec<usize> = (0..n)
            .filter(|&q| reference & (1u64 << (n - 1 - q)) != 0)
            .collect();
        (labels, occupied, p.pool_pruning.clone())
    });
    let block = run_log::ansatz_setup(&run_log::AnsatzSetup {
        name: ansatz,
        pool,
        include_singles,
        hva,
        product_form,
        pool_pruning,
        generators,
        reference_qubits,
        circuit,
    })
    .map_err(error)?;
    lines(py, block)
}

/// The `[SUMMARY]` line of a run that post-selected on the Z2 symmetries
/// (`symmetry_verification`, the text of `mandacaru_quantum::verification::Report`); empty for a
/// run that asked for no verification. The kept fraction is known only after the solve.
#[pyfunction]
fn run_log_verification<'py>(
    py: Python<'py>,
    raw: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let fields = PyDict::new(py);
    if let Some(text) = raw.get_item("symmetry_verification")? {
        fields.set_item("symmetry_verification", text)?;
    }
    Ok(fields)
}

/// The lines a search adds to the summary, from its native record `raw` (`acceptance_by_move`,
/// `num_architectures`, `swap_acceptance`) and the energy of the state the chain ended on
/// (`final_energy`, in `unit`).
#[pyfunction]
fn run_log_search_summary<'py>(
    py: Python<'py>,
    raw: &Bound<'py, PyDict>,
    final_energy: f64,
    unit: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let mut acceptance = Vec::new();
    if let Some(moves) = get::<Bound<'py, PyDict>>(raw, "acceptance_by_move")? {
        for (name, counts) in moves.iter() {
            // `[accepted, proposed]`, a list or a tuple.
            let [taken, tried]: [u64; 2] = counts.extract()?;
            acceptance.push((name.extract::<String>()?, taken, tried));
        }
    }
    let swaps: Option<[u64; 2]> = get(raw, "swap_acceptance")?;
    let architecture_changed = match get::<Bound<'py, PyDict>>(raw, "transfer")? {
        Some(carried) => get(&carried, "architecture_changed")?,
        None => None,
    };
    let block = run_log::search_summary(
        &run_log::SearchSummary {
            final_energy,
            acceptance,
            architectures: get(raw, "num_architectures")?.unwrap_or(0),
            replica_swaps: swaps.map(|[taken, tried]| (taken, tried)),
            architecture_changed,
        },
        unit,
    );
    lines(py, block)
}

/// How the integrals are stored. `representation`, `augmentation_rank`,
/// `cholesky_rank` and `cholesky_residual` are `None` while the two-body
/// integrals are not built (this call never builds them), and the rank and
/// residual are `None` for a representation without them. `cholesky_tolerance_ha`
/// is the tolerance the engine factors with. `atom_of_orbital` maps each basis
/// function to its atom. `overlap_min` is the smallest eigenvalue of the overlap
/// matrix the Lowdin frame inverts (`MolecularIntegrals::overlap_min`).
#[pyfunction]
fn integrals_report<'py>(
    py: Python<'py>,
    integrals: PyRef<'_, PyIntegrals>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    with_molecule!(&integrals.inner, (R, inner) => {
    let report = if inner.has_eri() {
        Some(R::whole_eri(inner).map_err(error)?.report())
    } else {
        None
    };
    out.set_item("representation", report.as_ref().map(|r| r.representation))?;
    out.set_item(
        "augmentation_rank",
        report.as_ref().and_then(|r| r.augmentation_rank),
    )?;
    let cholesky = report.as_ref().and_then(|r| r.cholesky);
    out.set_item("cholesky_rank", cholesky.map(|(rank, _)| rank))?;
    out.set_item("cholesky_residual", cholesky.and_then(|(_, r)| r))?;
    out.set_item("cholesky_tolerance_ha", inner.cholesky_tolerance())?;
    out.set_item("n_orbitals", inner.m())?;
    out.set_item("overlap_min", inner.overlap_min)?;
    out.set_item(
        "atom_of_orbital",
        inner.basis.orbitals.iter().map(|o| o.atom).collect::<Vec<_>>(),
    )?;
    Ok::<(), PyErr>(())
    })?;
    Ok(out)
}

/// What a checkpoint was written by: `method`, `energy_ha`, `num_operators`,
/// `num_parameters` and `status` (JSON text). Raises for a Hamiltonian snapshot.
#[pyfunction]
fn snapshot_lineage<'py>(
    py: Python<'py>,
    snapshot: PyRef<'_, PySnapshot>,
) -> PyResult<Bound<'py, PyDict>> {
    let lineage = snapshot.inner.lineage().map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("method", lineage.method)?;
    out.set_item("energy_ha", lineage.energy)?;
    out.set_item("num_operators", lineage.operators)?;
    out.set_item("num_parameters", lineage.parameters)?;
    out.set_item("status", lineage.status)?;
    Ok(out)
}

/// The two-body record of a qubit-Hamiltonian file, `None` for a dense one
/// (`persistence::Document::two_body`).
#[pyfunction]
fn snapshot_two_body<'py>(
    py: Python<'py>,
    snapshot: PyRef<'_, PySnapshot>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(record) = snapshot.inner.two_body().map_err(error)? else {
        return Ok(None);
    };
    let out = PyDict::new(py);
    out.set_item("representation", record.representation)?;
    out.set_item("truncation_ev", record.truncation_ev)?;
    out.set_item("error_bound_ev", record.error_bound_ev)?;
    Ok(Some(out))
}

/// What the ADAPT pool `name` generates. Raises for an unknown pool.
#[pyfunction]
fn pool_kind(name: &str) -> PyResult<&'static str> {
    pools::kind(name).map_err(error)
}

/// What the pool table says about the ADAPT pool `name`: `circuits` (a circuit can run every
/// generator), `excited` (it reaches excited levels), `spin_orbit` and `conserves_number`. Raises
/// for an unknown pool.
#[pyfunction]
fn pool_capabilities<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
    let flags = pools::capabilities(name).map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("circuits", flags.circuits)?;
    out.set_item("excited", flags.excited)?;
    out.set_item("spin_orbit", flags.spin_orbit)?;
    out.set_item("conserves_number", flags.conserves_number)?;
    Ok(out)
}

/// The bibliography keys of the papers that define the ADAPT pool `name`. Raises for an unknown
/// pool.
#[pyfunction]
fn pool_citations(name: &str) -> PyResult<Vec<&'static str>> {
    pools::citations(name).map(<[&str]>::to_vec).map_err(error)
}

/// The box diagnostic of a molecule's diffuse functions (`molecular::paw::Setup::diffuse_box`):
/// `cuts[atom]` are that atom's accepted `r_cut` values.
/// `{"ratios": [(function, atom, ratio)], "rows": [(atom, r_cut, face_distance, smallest_ratio)],
/// "short": n, "worst": (function, atom, ratio) | None}`, `None` when the basis has no diffuse
/// function or is not a PAW basis.
#[pyfunction]
fn paw_diffuse_box<'py>(
    py: Python<'py>,
    integrals: PyRef<'_, PyIntegrals>,
    cuts: Vec<Vec<f64>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let report = with_molecule!(&integrals.inner, (R, inner) => {
        let Some(setup) = inner
            .paw_setup
            .as_ref()
            .filter(|s| s.diffuse_functions() > 0)
        else {
            return Ok(None);
        };
        py.detach(|| setup.diffuse_box::<R>(&inner.grid, &cuts))
            .map_err(error)?
    });
    let out = PyDict::new(py);
    out.set_item("ratios", report.ratios)?;
    out.set_item("rows", report.rows)?;
    out.set_item("short", report.short)?;
    out.set_item("worst", report.worst)?;
    Ok(Some(out))
}

/// `a - b` (`derived::difference`).
#[pyfunction]
fn difference(a: f64, b: f64) -> f64 {
    derived::difference(a, b)
}

/// `100 fraction` (`derived::percent`).
#[pyfunction]
fn percent(fraction: f64) -> f64 {
    derived::percent(fraction)
}

/// Whether `value <= limit` (`derived::at_most`).
#[pyfunction]
fn at_most(value: f64, limit: f64) -> bool {
    derived::at_most(value, limit)
}

/// The sum of `values` rounded to `digits` decimals as Python's `round` does
/// (`derived::round_total`).
#[pyfunction]
fn round_total(values: Vec<f64>, digits: usize) -> f64 {
    derived::round_total(&values, digits)
}

/// The spin-orbitals of `n_spatial` spatial orbitals, `2 n_spatial`.
#[pyfunction]
fn spin_orbital_count(n_spatial: usize) -> PyResult<usize> {
    n_spatial
        .checked_mul(2)
        .ok_or_else(|| error(mandacaru_math::Error::Overflow))
}

/// The qubits `modes` spin-orbitals need under `mapping` (`Encoding::register_qubits`).
#[pyfunction]
fn register_qubits(mapping: &str, modes: usize) -> PyResult<usize> {
    Encoding::register_qubits(mapping, modes).map_err(error)
}

/// A byte count as `"512 B"`, `"1.50 GiB"` (`derived::human_bytes`).
#[pyfunction]
fn human_bytes(bytes: u128) -> String {
    derived::human_bytes(bytes)
}

/// `{"norms", "max", "rms", "net"}` of `(atoms, 3)` forces (`derived::force_summary`).
#[pyfunction]
fn force_summary<'py>(
    py: Python<'py>,
    forces: numpy::PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    use numpy::IntoPyArray;
    let array = forces.as_array();
    if array.ncols() != 3 {
        return Err(error(mandacaru_math::Error::Invalid(
            "forces must be (atoms, 3)".into(),
        )));
    }
    let rows: Vec<[f64; 3]> = array
        .rows()
        .into_iter()
        .map(|r| [r[0], r[1], r[2]])
        .collect();
    let summary = derived::force_summary(&rows).map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("norms", summary.norms.into_pyarray(py))?;
    out.set_item("max", summary.max)?;
    out.set_item("rms", summary.rms)?;
    out.set_item("net", summary.net)?;
    Ok(out)
}

/// `[FORCES]` stress lines (`stress_voigt_GPa`, `max_stress_GPa`, `pressure_GPa`) of an ASE
/// Voigt stress `(xx, yy, zz, yz, xz, xy)` in eV/Angstrom^3, so the reader can judge whether the
/// cell needs optimizing too. The pressure is minus the mean of the normal components.
#[pyfunction]
fn stress_log_fields(stress: Vec<f64>) -> PyResult<Vec<(String, String)>> {
    const EV_PER_A3_TO_GPA: f64 = 160.217_662_08;
    if stress.len() != 6 || stress.iter().any(|v| !v.is_finite()) {
        return Err(error(mandacaru_math::Error::Invalid(
            "stress must be six finite Voigt components".into(),
        )));
    }
    let gpa: Vec<f64> = stress.iter().map(|v| v * EV_PER_A3_TO_GPA).collect();
    let max = gpa.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let pressure = -(gpa[0] + gpa[1] + gpa[2]) / 3.0;
    let listed: Vec<String> = gpa.iter().map(|v| format!("{v:+.4}")).collect();
    Ok(vec![
        (
            "stress_voigt_GPa".into(),
            format!("[{}]", listed.join(", ")),
        ),
        ("max_stress_GPa".into(), format!("{max:.4}")),
        ("pressure_GPa".into(), format!("{pressure:+.4}")),
    ])
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(stress_log_fields, m)?)?;
    m.add_function(wrap_pyfunction!(difference, m)?)?;
    m.add_function(wrap_pyfunction!(percent, m)?)?;
    m.add_function(wrap_pyfunction!(at_most, m)?)?;
    m.add_function(wrap_pyfunction!(round_total, m)?)?;
    m.add_function(wrap_pyfunction!(spin_orbital_count, m)?)?;
    m.add_function(wrap_pyfunction!(register_qubits, m)?)?;
    m.add_function(wrap_pyfunction!(human_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(force_summary, m)?)?;
    m.add_function(wrap_pyfunction!(paw_diffuse_box, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_electrons, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_scf_setup, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_scf_rows, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_crystal_scf_setup, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_crystal_scf_rows, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_hubbard, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_sic, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_exact_exchange, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_dispersion, m)?)?;
    m.add_function(wrap_pyfunction!(
        crate::run_log_render::run_log_hubbard_response,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(crate::run_log_render::run_log_parse, m)?)?;
    m.add_class::<crate::run_log_render::PyRunLogRenderer>()?;
    m.add_function(wrap_pyfunction!(run_log_active_space, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_embedding, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_lineage, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_optimizer_setup, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_search_summary, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_verification, m)?)?;
    m.add_function(wrap_pyfunction!(run_log_ansatz, m)?)?;
    m.add_function(wrap_pyfunction!(integrals_report, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot_lineage, m)?)?;
    m.add_function(wrap_pyfunction!(snapshot_two_body, m)?)?;
    m.add_function(wrap_pyfunction!(pool_kind, m)?)?;
    m.add_function(wrap_pyfunction!(pool_capabilities, m)?)?;
    m.add_function(wrap_pyfunction!(pool_citations, m)?)?;
    Ok(())
}
