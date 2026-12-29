//! Real-time propagation of a converged molecular reference after a delta kick, and the
//! time-to-frequency transforms of its trace: the request is copied in, Python is detached for
//! the run, and owned arrays come back. No numerics here; `mandacaru_molecular::realtime`
//! and `mandacaru_models::time_spectrum` compute every value (atomic units).
use super::{
    array, error,
    molecular::{Held, PyMeanField},
    periodic::PyPeriodicResult,
    periodic_held::with_solved,
    Array,
};
use mandacaru_math::{propagator::Scheme, Context};
use mandacaru_models::{
    realtime::Gauge, realtime::Kick, realtime::Request, time_spectrum as spectra,
    time_spectrum::Kind, time_spectrum::Window,
};
use mandacaru_molecular::realtime;
use mandacaru_periodic::{bloch_mesh::Sampler, optics::realtime as crystal};
use numpy::{Complex64, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::{prelude::*, types::PyDict};

/// What a run used of the crystal's symmetry, in the one wording of every run log that records it
/// (the dielectric function, the excitations and the real-time run): the reason when the whole
/// mesh was visited, else the operations and the k-points `visited` (by `verb`) of the mesh.
fn symmetry_text(
    whole_because: Option<&str>,
    operations: usize,
    visited: usize,
    whole: usize,
    verb: &str,
) -> String {
    match whole_because {
        Some(why) => format!("whole mesh ({why})"),
        None => format!("operations: {operations}, k-points {verb}: {visited} of {whole}"),
    }
}

fn vectors<'py>(py: Python<'py>, rows: &[[f64; 3]]) -> PyResult<Array<'py, f64>> {
    array(
        py,
        &[rows.len(), 3],
        rows.iter().flatten().copied().collect(),
    )
}

/// Propagates `mean_field` after a kick of `strength` along `direction` for `duration` in steps
/// of `time_step`, in user units (1/Angstrom and femtoseconds; atomic with `atomic_units`).
/// Returns, in atomic units, `times_au`, `dipole_au` `(nt, 3)` (the
/// induced dipole, electrons only; the spin dipole for `kick="spin"`), `momentum_au` `(nt, 3)`
/// (the electrons' momentum `dE/dA`: the kinetic one plus a meta-GGA's exchange-correlation
/// current with a partial core), `energy_ha`, `norm_error` `(nt,)`, `ground_energy_ha`,
/// `kick_energy_ha`, `energy_drift` (kick energies), `width_ha` (the basis width `W` of the
/// reference Fock matrix), `largest_width_ha`, `step_width_bound` (the scheme's largest `dt W`),
/// `aliased_weight` (the bare weight above `pi / dt`), `builds`, `corrector_iterations`, and
/// the request. A periodic supercell, an unconverged, fractional-occupation or
/// non-aufbau reference are refused; a spinor (`ghf`) reference runs under the same checks, with
/// the density kick and an `lda`, `pbe`, `pbe+rvv10`, `r2scan`, `r2scan+rvv10` or `hse06`
/// functional (a spin kick is refused for it).
#[pyfunction]
#[pyo3(signature=(mean_field, *, direction, strength, time_step, duration, atomic_units=false,
                  kick="density", gauge=None, propagator="etrs", corrector_tolerance=1e-6,
                  max_corrector_iterations=8, max_energy_drift=Some(0.05),
                  kernel="adiabatic", kpts=None))]
#[allow(clippy::too_many_arguments)]
pub fn molecular_real_time<'py>(
    py: Python<'py>,
    mean_field: &PyMeanField,
    direction: &Bound<'py, PyAny>,
    strength: f64,
    time_step: f64,
    duration: f64,
    atomic_units: bool,
    kick: &str,
    gauge: Option<&str>,
    propagator: &str,
    corrector_tolerance: f64,
    max_corrector_iterations: usize,
    max_energy_drift: Option<f64>,
    kernel: &str,
    kpts: Option<[usize; 3]>,
) -> PyResult<Bound<'py, PyDict>> {
    realtime::check_molecular_options(kpts).map_err(error)?;
    let single = directions(direction)?;
    let gauge = gauge.unwrap_or("length");
    let mut request = Request::from_user_units(
        single.unwrap_or([1., 0., 0.]),
        strength,
        time_step,
        duration,
        atomic_units,
    )
    .map_err(error)?;
    request.kick = Kick::parse(kick).map_err(error)?;
    request.gauge = Gauge::parse(gauge).map_err(error)?;
    request.kernel = mandacaru_models::realtime::Kernel::parse(kernel).map_err(error)?;
    request.scheme = Scheme::parse(propagator).map_err(error)?;
    request.corrector_tolerance = corrector_tolerance;
    request.max_corrector_iterations = max_corrector_iterations;
    request.max_energy_drift = max_energy_drift;
    // A float32 molecule's reference (collinear or spinor) propagates in float32, on the float32
    // integrals its SCF ran on; a float64 one as it is.
    let runs = py
        .detach(crate::cancel::pooled(
            mean_field.held.context(),
            || match &mean_field.held {
                Held::Float32(integrals, reference) => {
                    runs_of(integrals, reference, &request, single)
                }
                Held::Float64(integrals, reference) => {
                    runs_of(integrals, reference, &request, single)
                }
            },
        ))
        .map_err(error)?;
    let runs = runs.as_slice();
    let run = &runs[0];
    let (nt, columns) = (run.times.len(), runs.len());
    let tensor = single.is_none();
    let table = |value: &dyn Fn(&realtime::RealTime, usize) -> f64| -> Vec<f64> {
        (0..nt)
            .flat_map(|t| runs.iter().map(move |r| value(r, t)))
            .collect()
    };
    let vectors_of = |value: &dyn Fn(&realtime::RealTime, usize) -> [f64; 3]| -> Vec<f64> {
        (0..nt)
            .flat_map(|t| (0..3).flat_map(move |a| runs.iter().map(move |r| value(r, t)[a])))
            .collect()
    };
    let shape = |inner: &[usize]| -> Vec<usize> {
        let mut out = vec![nt];
        out.extend_from_slice(inner);
        if tensor {
            out.push(columns);
        }
        out
    };
    let worst = |value: &dyn Fn(&realtime::RealTime) -> f64| {
        runs.iter().map(value).fold(f64::NEG_INFINITY, f64::max)
    };
    let out = PyDict::new(py);
    out.set_item("times_au", array(py, &[nt], run.times.clone())?)?;
    out.set_item(
        "dipole_au",
        if tensor {
            let arr = array(py, &shape(&[3]), vectors_of(&|r, t| r.dipole[t]))?;
            out.set_item("spectrum_au", &arr)?;
            arr
        } else {
            vectors(py, &run.dipole)?
        },
    )?;
    out.set_item(
        "momentum_au",
        if tensor {
            array(py, &shape(&[3]), vectors_of(&|r, t| r.momentum[t]))?
        } else {
            vectors(py, &run.momentum)?
        },
    )?;
    out.set_item(
        "along_au",
        array(py, &shape(&[]), table(&|r, t| r.along[t]))?,
    )?;
    out.set_item(
        "energy_ha",
        array(py, &shape(&[]), table(&|r, t| r.energy[t]))?,
    )?;
    out.set_item(
        "norm_error",
        array(py, &shape(&[]), table(&|r, t| r.norm_error[t]))?,
    )?;
    out.set_item("ground_energy_ha", run.ground_energy)?;
    out.set_item("kick_energy_ha", worst(&|r| r.kick_energy))?;
    out.set_item("energy_drift", worst(&|r| r.energy_drift))?;
    out.set_item("width_ha", worst(&|r| r.width))?;
    out.set_item("largest_width_ha", worst(&|r| r.largest_width))?;
    out.set_item("step_width", worst(&|r| r.step_width))?;
    out.set_item("worst_norm_error", worst(&|r| r.worst_norm_error))?;
    out.set_item("step_width_bound", request.scheme.step_width_bound())?;
    out.set_item("aliased_weight", worst(&|r| r.aliased_weight))?;
    out.set_item("builds", runs.iter().map(|r| r.builds).sum::<usize>())?;
    out.set_item(
        "corrector_iterations",
        runs.iter().map(|r| r.corrector_iterations).max(),
    )?;
    out.set_item(
        "functional",
        crate::molecular::with_held!(&mean_field.held, (R, integrals, state) => state.functional.clone()),
    )?;
    out.set_item("propagator", request.scheme.name())?;
    out.set_item("kick", request.kick.name())?;
    out.set_item("gauge", request.gauge.name())?;
    out.set_item("kernel", request.kernel.name())?;
    out.set_item("strength_au", request.strength)?;
    let direction: Vec<f64> = match single {
        Some(_) => request.direction.to_vec(),
        None => (0..9).map(|i| if i % 4 == 0 { 1. } else { 0. }).collect(),
    };
    out.set_item("direction", direction)?;
    out.set_item("time_step_au", request.time_step)?;
    out.set_item("steps", request.steps)?;
    out.set_item("corrector_tolerance", request.corrector_tolerance)?;
    out.set_item("effective_corrector_tolerance", run.corrector_tolerance)?;
    out.set_item("max_energy_drift", request.max_energy_drift)?;
    Ok(out)
}

/// The propagation of `request` from `reference` in its precision `R`: one run along the
/// request's direction (`single`), or one along each axis.
fn runs_of<R: mandacaru_molecular::real::MolecularReal>(
    integrals: &mandacaru_molecular::MolecularIntegrals<R>,
    reference: &mandacaru_molecular::MeanField<R>,
    request: &Request,
    single: Option<[f64; 3]>,
) -> mandacaru_math::Result<Vec<realtime::RealTime>> {
    match single {
        Some(_) => Ok(vec![realtime::propagate(integrals, reference, request)?]),
        None => [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
            .into_iter()
            .map(|axis| {
                let mut req = request.clone();
                req.direction = axis;
                realtime::propagate(integrals, reference, &req)
            })
            .collect(),
    }
}

/// The kick directions of a request: one 3-vector, or the three axes for `"all"`.
/// A direction as the calculator takes it: `"x"`, `"y"`, `"z"`, a 3-vector, or `"all"` (`None`:
/// the three axes).
fn directions(direction: &Bound<'_, PyAny>) -> PyResult<Option<[f64; 3]>> {
    if let Ok(name) = direction.extract::<String>() {
        return match name.as_str() {
            "x" => Ok(Some([1., 0., 0.])),
            "y" => Ok(Some([0., 1., 0.])),
            "z" => Ok(Some([0., 0., 1.])),
            "all" => Ok(None),
            _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "direction must be 'x', 'y', 'z', 'all' or a 3-vector, not {name:?}"
            ))),
        };
    }
    direction.extract::<[f64; 3]>().map(Some).map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(
            "direction must be 'x', 'y', 'z', 'all' or a 3-vector of numbers",
        )
    })
}

/// Propagates the converged crystal `result` after a vector-potential kick `A_0 = strength`
/// along `direction` (velocity gauge; `"all"`: one run along each axis) for `duration` in steps
/// of `time_step`, in user units (1/Angstrom and femtoseconds; atomic with `atomic_units`), on
/// the Gamma-anchored mesh `kpts` (`None`: the SCF's), kept to one point per star of the field's
/// little group when the SCF used symmetry (`kpoints` counts the points propagated, `mesh` the
/// whole mesh), the whole mesh otherwise (`symmetry` says which, and why). Returns, in atomic
/// units, `times_au`, `current_au` `(nt, 3)` (the macroscopic current density), `along_au` and
/// `corrected_au` (along the field; the second without the static deficit
/// `A (N - N_dia) / Omega`), `energy_ha`, `norm_error`; with `"all"` the run along axis `b` is
/// column `b`: `current_au` and `corrected_au` `(nt, 3, 3)` (`[t, a, b]`, the tensor),
/// `along_au`, `energy_ha` and `norm_error` `(nt, 3)`, and the scalar checks are the worst of
/// the three. Also `ground_energy_ha`, `kick_energy_ha`, `energy_drift`, `width_ha`,
/// `largest_width_ha`, `step_width`, `step_width_bound`, `aliased_weight`, `builds`,
/// `corrector_iterations`, `electrons`, `diamagnetic` and `deficit` (one entry per run),
/// `diamagnetic_source` (`"band sum"` or `"static field"`: DFT+U, a PAW-LCAO crystal with the
/// exact sphere terms and meta-GGAs with the adiabatic or Hartree kernel, by self-consistency
/// at a fixed field), `momentum_residual`,
/// `volume_bohr3`,
/// `mesh`, `kpoints`, `initial_density_change`, and the request. A hybrid crystal, a meta-GGA
/// with `kernel="hartree"` or `formulation="moved"`, a metal, a charged cell and a snapshot
/// without a setup raise `NotImplementedError`. DFT+U is not refused, with any kernel or
/// formulation. The mesh is reduced for a spinor crystal and for `formulation="moved"`, in every
/// combination the refusals above leave; it stays whole, with the reason in `symmetry`, when the
/// SCF used no symmetry, `kpts` is not the SCF's mesh, or the crystal is DFT+U, has the exact sphere
/// terms of a PAW-LCAO dataset (their projected matrices are not rotated) or is a meta-GGA
/// (its momentum is not gated on a reduced mesh); the
/// diamagnetic band sum is taken on the same points. A `"hartree"` run is the linear response of the
/// functional the SCF minimizes (the on-site remainder of the PAW pair densities absent), which
/// `get_dielectric_function(kernel="hartree")` agrees with only without that remainder; a
/// `"moved"` run's first moment is about 1.48 times the fixed one in a finite basis, whatever U.
#[pyfunction]
#[pyo3(signature=(result, *, direction, strength, time_step, duration, atomic_units=false,
                  kick="density", gauge=None, kernel="adiabatic", propagator="etrs",
                  corrector_tolerance=1e-6, max_corrector_iterations=8,
                  max_energy_drift=Some(0.05), kpts=None, formulation="fixed"))]
#[allow(clippy::too_many_arguments)]
pub fn crystal_real_time<'py>(
    py: Python<'py>,
    result: &PyPeriodicResult,
    direction: &Bound<'py, PyAny>,
    strength: f64,
    time_step: f64,
    duration: f64,
    atomic_units: bool,
    kick: &str,
    gauge: Option<&str>,
    kernel: &str,
    propagator: &str,
    corrector_tolerance: f64,
    max_corrector_iterations: usize,
    max_energy_drift: Option<f64>,
    kpts: Option<[usize; 3]>,
    formulation: &str,
) -> PyResult<Bound<'py, PyDict>> {
    crystal::check_options(kick, gauge).map_err(error)?;
    let single = directions(direction)?;
    let setup = result.resolve_setup(py)?;
    let mut request = crystal::Request::from_user_units(
        single.unwrap_or([1., 0., 0.]),
        strength,
        time_step,
        duration,
        atomic_units,
    )
    .map_err(error)?;
    request.kernel = mandacaru_models::realtime::Kernel::parse(kernel).map_err(error)?;
    request.scheme = Scheme::parse(propagator).map_err(error)?;
    request.corrector_tolerance = corrector_tolerance;
    request.max_corrector_iterations = max_corrector_iterations;
    request.max_energy_drift = max_energy_drift;
    request.mesh = kpts;
    request.formulation = crystal::Formulation::parse(formulation).map_err(error)?;
    let runs = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            with_solved!(&result.inner, (R, periodic, state) => {
            let sampler = Sampler::new(&**periodic, &**state, &setup)?;
                        match single {
                            Some(_) => Ok(vec![crystal::propagate(&sampler, &request)?]),
                            None => crystal::propagate_axes(&sampler, &request),
                        }
                    })
        }))
        .map_err(error)?;
    let runs = runs.as_slice();
    let run = &runs[0];
    let (nt, columns) = (run.times.len(), runs.len());
    let tensor = single.is_none();
    // Row-major `(nt, columns)` of one value per run, and `(nt, 3, columns)` of a vector.
    let table = |value: &dyn Fn(&crystal::CrystalRealTime, usize) -> f64| -> Vec<f64> {
        (0..nt)
            .flat_map(|t| runs.iter().map(move |r| value(r, t)))
            .collect()
    };
    let vectors_of = |value: &dyn Fn(&crystal::CrystalRealTime, usize) -> [f64; 3]| -> Vec<f64> {
        (0..nt)
            .flat_map(|t| (0..3).flat_map(move |a| runs.iter().map(move |r| value(r, t)[a])))
            .collect()
    };
    let shape = |inner: &[usize]| -> Vec<usize> {
        let mut out = vec![nt];
        out.extend_from_slice(inner);
        if tensor {
            out.push(columns);
        }
        out
    };
    let worst = |value: &dyn Fn(&crystal::CrystalRealTime) -> f64| {
        runs.iter().map(value).fold(f64::NEG_INFINITY, f64::max)
    };
    let out = PyDict::new(py);
    out.set_item("times_au", array(py, &[nt], run.times.clone())?)?;
    out.set_item(
        "current_au",
        array(py, &shape(&[3]), vectors_of(&|r, t| r.current[t]))?,
    )?;
    out.set_item(
        "along_au",
        array(py, &shape(&[]), table(&|r, t| r.along[t]))?,
    )?;
    let corrected = if tensor {
        array(py, &shape(&[3]), vectors_of(&|r, t| r.corrected_current[t]))?
    } else {
        array(py, &[nt], run.corrected.clone())?
    };
    out.set_item("corrected_au", corrected)?;
    out.set_item(
        "energy_ha",
        array(py, &shape(&[]), table(&|r, t| r.energy[t]))?,
    )?;
    out.set_item(
        "norm_error",
        array(py, &shape(&[]), table(&|r, t| r.norm_error[t]))?,
    )?;
    out.set_item("ground_energy_ha", run.ground_energy)?;
    out.set_item("kick_energy_ha", worst(&|r| r.kick_energy))?;
    out.set_item("energy_drift", worst(&|r| r.energy_drift))?;
    out.set_item("width_ha", worst(&|r| r.width))?;
    out.set_item("largest_width_ha", worst(&|r| r.largest_width))?;
    out.set_item("step_width", worst(&|r| r.step_width))?;
    out.set_item("worst_norm_error", worst(&|r| r.worst_norm_error))?;
    out.set_item("step_width_bound", request.scheme.step_width_bound())?;
    out.set_item("aliased_weight", worst(&|r| r.aliased_weight))?;
    out.set_item("builds", runs.iter().map(|r| r.builds).sum::<usize>())?;
    out.set_item(
        "corrector_iterations",
        runs.iter().map(|r| r.corrector_iterations).max(),
    )?;
    out.set_item("electrons", run.electrons)?;
    out.set_item(
        "diamagnetic",
        runs.iter().map(|r| r.diamagnetic).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "deficit",
        runs.iter().map(|r| r.deficit).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "diamagnetic_source",
        if run.self_consistent {
            "static field"
        } else {
            "band sum"
        },
    )?;
    out.set_item("momentum_residual", worst(&|r| r.momentum_residual))?;
    out.set_item("volume_bohr3", run.volume)?;
    out.set_item("mesh", (run.mesh[0], run.mesh[1], run.mesh[2]))?;
    out.set_item("kpoints", run.kpoints)?;
    // What each run used of the symmetry: one text, or one per axis when the axes' little groups
    // differ (`direction="all"` prepares each axis on its own mesh).
    let used: Vec<String> = runs
        .iter()
        .map(|r| {
            symmetry_text(
                r.whole_because,
                r.operations,
                r.kpoints,
                r.kpoints_whole,
                "propagated",
            )
        })
        .collect();
    let symmetry = if used.iter().all(|text| *text == used[0]) {
        used[0].clone()
    } else {
        ["x", "y", "z"]
            .iter()
            .zip(&used)
            .map(|(axis, text)| format!("{axis}: {text}"))
            .collect::<Vec<_>>()
            .join("; ")
    };
    out.set_item("symmetry", symmetry)?;
    out.set_item(
        "initial_density_change",
        worst(&|r| r.initial_density_change),
    )?;
    out.set_item("formulation", run.formulation.name())?;
    out.set_item(
        "static_current_au",
        runs.iter().map(|r| r.static_current).collect::<Vec<_>>(),
    )?;
    out.set_item("transfer_defect", worst(&|r| r.transfer_defect))?;
    out.set_item("functional", result.functional_name().clone())?;
    out.set_item("propagator", request.scheme.name())?;
    out.set_item("kernel", request.kernel.name())?;
    out.set_item("kick", "density")?;
    out.set_item("gauge", "velocity")?;
    out.set_item("strength_au", request.strength)?;
    let direction: Vec<f64> = match single {
        Some(_) => request.direction.to_vec(),
        None => (0..9).map(|i| if i % 4 == 0 { 1. } else { 0. }).collect(),
    };
    out.set_item("direction", direction)?;
    out.set_item("time_step_au", request.time_step)?;
    out.set_item("steps", request.steps)?;
    out.set_item("corrector_tolerance", request.corrector_tolerance)?;
    out.set_item("effective_corrector_tolerance", run.corrector_tolerance)?;
    out.set_item("max_energy_drift", request.max_energy_drift)?;
    Ok(out)
}

/// The response function `kind` (`"strength"`, `"polarizability"` or `"dielectric"`) of a trace
/// sampled in atomic units at `n time_step` after a kick of `strength` (atomic units), on
/// `frequencies` with `damping` in the user's energy unit (eV; Hartree with `atomic_units`),
/// in user units (`models::time_spectrum::spectrum_in_user_units`): the real `S` (1/eV), the
/// complex `alpha` (Angstrom^3) or `epsilon` (exponential window only); `current` says the
/// trace is a crystal's current (only `epsilon` takes it). Returns `(values, tail)`, `tail` the
/// window's weight on the last sample.
#[pyfunction]
#[pyo3(signature=(context, samples, frequencies, *, time_step, strength, damping,
                  window="exponential", kind="strength", atomic_units=false, current=false))]
#[allow(clippy::too_many_arguments)]
pub fn time_spectrum<'py>(
    py: Python<'py>,
    context: &super::PyContext,
    samples: PyReadonlyArrayDyn<'py, f64>,
    frequencies: PyReadonlyArray1<'py, f64>,
    time_step: f64,
    strength: f64,
    damping: f64,
    window: &str,
    kind: &str,
    atomic_units: bool,
    current: bool,
) -> PyResult<(Bound<'py, PyAny>, f64)> {
    let window = Window::parse(window).map_err(error)?;
    let kind = Kind::parse(kind).map_err(error)?;
    spectra::check_source(kind, current).map_err(error)?;
    let trailing: Vec<usize> = samples.shape().iter().skip(1).copied().collect();
    let columns = trailing.iter().product::<usize>();
    let (samples, frequencies) = (
        samples.as_array().iter().copied().collect::<Vec<f64>>(),
        frequencies.as_slice()?.to_vec(),
    );
    let ctx: Context = context.inner.clone();
    let mut shape = vec![frequencies.len()];
    shape.extend_from_slice(&trailing);
    let (values, tail) = py
        .detach(|| {
            spectra::columns_in_user_units(
                &ctx,
                kind,
                &samples,
                columns,
                spectra::UserSpectrumParams {
                    time_step,
                    strength,
                    frequencies: &frequencies,
                    damping,
                    window,
                    atomic: atomic_units,
                },
            )
        })
        .map_err(error)?;
    let out = if kind == Kind::Strength {
        array(py, &shape, values.iter().map(|v| v.re).collect())?.into_any()
    } else {
        array(
            py,
            &shape,
            values.iter().map(|v| Complex64::new(v.re, v.im)).collect(),
        )?
        .into_any()
    };
    Ok((out, tail))
}

/// The macroscopic dielectric function of the converged insulating crystal `result` at
/// `q -> 0` (`periodic::optics::dielectric`) at `energies + i damping`, every value in user
/// units (eV, 1/Angstrom; Hartree and 1/Bohr with `atomic_units`): `energies` (`None`: 0 to
/// 20 eV in 0.05 eV steps), `kernel` `"independent"`, `"hartree"` (the RPA with local fields
/// on `|G| <= cutoff`), `"bse"` (the Tamm-Dancoff Bethe-Salpeter equation of the singlets) or
/// `"long-range"` (the local fields with the model kernel `-alpha / |q + G|^2`; `alpha` given
/// or fitted; `"adiabatic"` raises `NotImplementedError`), `bands` `(valence, conduction)` per channel next to the gap (`None`:
/// the smallest window that holds every transition up to the highest energy and leaves out at
/// most `STATIC_TOLERANCE` of the independent-particle `eps(0) - 1`), `scissor` added to every
/// transition, `direction` a 3-vector (`None`: the
/// isotropic average), on the Gamma-anchored mesh `kpts` (`None`: the SCF's), diagonalized at
/// one point of each star of the operations the SCF kept and completed by the group average
/// (`kpoints_diagonalized` counts them, `kpoints` the whole mesh; the record's `symmetry` line
/// names the reason where the whole mesh is visited: the Bethe-Salpeter kernel, a spinor
/// crystal, DFT+U, a meta-GGA, an SCF that kept no operation). A `bands` window whose edge
/// falls inside a degenerate multiplet at some k-point raises `ValueError` naming the edge
/// bands, the k-point, the splitting and the nearest windows that keep whole multiplets; the
/// default window extends to whole multiplets. Returns
/// `energies`, `tensor` `(n, 3, 3)` complex, `epsilon` `(n,)` complex along the direction,
/// `loss` (`-Im 1 / epsilon`), `absorption` (`2 omega Im sqrt(epsilon) / c`, 1/Angstrom),
/// `static_tensor` `(3, 3)` (`eps(0)` without damping), `sum_rule` `(3, 3)` (`N^{ab}` of the
/// first moment, the diamagnetic band sum without a scissor), and the record. A spinor
/// crystal's momentum matrix carries the spin-orbit velocity `i [h_SO, r]`, and a DFT+U
/// crystal's the velocity `i [V_U, r]` of its +U operator (every kernel but `"independent"`
/// adds the adiabatic +U kernel; no test gates DFT+U here). A meta-GGA crystal's carries the exact
/// velocity `i [V_tau, r]` of its kinetic-density operator. Metals, fractional occupations,
/// hybrid crystals, a mesh not closed under `k -> -k`, a
/// window above the memory budget and a snapshot without a setup raise.
#[pyfunction]
#[pyo3(signature=(result, *, energies=None, damping=0.1, atomic_units=false, kernel="hartree",
                  bands=None, scissor=0.0, cutoff=None, direction=None, kpts=None, alpha=None,
                  solvent_optical_mode=None, drude_damping=None))]
#[allow(clippy::too_many_arguments)]
pub fn crystal_dielectric_function<'py>(
    py: Python<'py>,
    result: &PyPeriodicResult,
    energies: Option<Vec<f64>>,
    damping: f64,
    atomic_units: bool,
    kernel: &str,
    bands: Option<(usize, usize)>,
    scissor: f64,
    cutoff: Option<f64>,
    direction: Option<&Bound<'py, PyAny>>,
    kpts: Option<[usize; 3]>,
    alpha: Option<f64>,
    solvent_optical_mode: Option<&str>,
    drude_damping: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_math::{units::from_user, units::to_user, units::Quantity};
    use mandacaru_periodic::{bloch_mesh::MeshIndex, optics::dielectric as optics};
    let direction = match direction.map(directions).transpose()? {
        Some(None) => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "direction='all' is not an option of the dielectric function: the view always \
                 holds the whole tensor (direction=None gives the isotropic average)",
            ))
        }
        Some(single) => single,
        None => None,
    };
    let energy = |v: f64| from_user(v, Quantity::Energy, atomic_units);
    let frequencies = match energies {
        Some(values) => values.iter().map(|v| energy(*v)).collect(),
        None => optics::default_frequencies(),
    };
    let mut request = optics::Request::new(
        frequencies,
        energy(damping),
        optics::Kernel::parse(kernel).map_err(error)?,
    );
    request.window = bands;
    request.scissor = energy(scissor);
    request.alpha = alpha;
    request.drude_damping = drude_damping.map(energy);
    request.solvent_optical_mode = solvent_optical_mode
        .map(mandacaru_periodic::solvation::SolventOpticalMode::parse)
        .transpose()
        .map_err(error)?;
    if let Some(c) = cutoff {
        request.cutoff = from_user(c, Quantity::Wavenumber, atomic_units);
    }
    let setup = result.resolve_setup(py)?;
    let started = std::time::Instant::now();
    let out = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            let size = match kpts {
                Some(size) => size,
                None => crystal::scf_mesh(&setup)?,
            };
            with_solved!(&result.inner, (R, periodic, state) => {
            let sampler = Sampler::new(&**periodic, &**state, &setup)?;
                        let mesh = MeshIndex::new(size, [0.; 3])?;
                        // `bands=None`: the smallest window holding every transition up to the highest
                        // requested energy and the independent-particle `eps(0)` to `STATIC_TOLERANCE`.
                        optics::dielectric_in_default_window(&sampler, &mesh, &request)
                    })
        }))
        .map_err(error)?;
    let along = out.along(direction).map_err(error)?;
    let n = out.frequencies.len();
    let user = |values: &[f64], quantity| to_user(values, quantity, atomic_units, 1).map_err(error);
    let complex = |values: Vec<mandacaru_math::C64>| -> Vec<Complex64> {
        values.iter().map(|v| Complex64::new(v.re, v.im)).collect()
    };
    let flat = |rows: &[[f64; 3]; 3]| rows.iter().flatten().copied().collect::<Vec<f64>>();
    let dict = PyDict::new(py);
    dict.set_item(
        "energies",
        array(py, &[n], user(&out.frequencies, Quantity::Energy)?)?,
    )?;
    dict.set_item(
        "tensor",
        array(
            py,
            &[n, 3, 3],
            complex(out.tensor.iter().flatten().flatten().copied().collect()),
        )?,
    )?;
    dict.set_item("epsilon", array(py, &[n], complex(along.clone()))?)?;
    dict.set_item("loss", array(py, &[n], optics::loss(&along))?)?;
    dict.set_item(
        "absorption",
        array(
            py,
            &[n],
            user(
                &optics::absorption(&out.frequencies, &along),
                Quantity::Wavenumber,
            )?,
        )?,
    )?;
    dict.set_item(
        "static_tensor",
        array(py, &[3, 3], flat(&out.static_tensor))?,
    )?;
    dict.set_item("sum_rule", array(py, &[3, 3], flat(&out.sum_rule))?)?;
    let wp_scale = user(&[1.0], Quantity::Energy)?[0];
    let wp2_user: Vec<f64> = flat(&out.plasma_frequency)
        .into_iter()
        .map(|v| v * wp_scale * wp_scale)
        .collect();
    dict.set_item("plasma_frequency", array(py, &[3, 3], wp2_user)?)?;
    dict.set_item("damping", user(&[out.damping], Quantity::Energy)?[0])?;
    dict.set_item("scissor", user(&[out.scissor], Quantity::Energy)?[0])?;
    dict.set_item("onset", user(&[out.onset], Quantity::Energy)?[0])?;
    dict.set_item(
        "cutoff",
        (out.kernel != optics::Kernel::Independent)
            .then(|| user(&[out.cutoff], Quantity::Wavenumber).map(|v| v[0]))
            .transpose()?,
    )?;
    dict.set_item("kernel", out.kernel.name())?;
    dict.set_item("alpha", out.alpha)?;
    dict.set_item("direction", direction.map(|d| d.to_vec()))?;
    dict.set_item("mesh", (out.mesh[0], out.mesh[1], out.mesh[2]))?;
    dict.set_item("kpoints", out.mesh.iter().product::<usize>())?;
    dict.set_item("kpoints_diagonalized", out.kpoints)?;
    dict.set_item("bands", out.window.clone())?;
    dict.set_item("transitions", out.transitions)?;
    dict.set_item("vectors", out.vectors)?;
    dict.set_item("electrons", out.electrons)?;
    dict.set_item("momentum_residual", out.residual)?;
    dict.set_item("functional", result.functional_name().clone())?;
    let unit = if atomic_units { "Ha" } else { "eV" };
    dict.set_item("energy_unit", unit)?;
    let wavenumber = if atomic_units { "bohr" } else { "angstrom" };
    let diagonal = |t: &[[f64; 3]; 3]| format!("{:.6} {:.6} {:.6}", t[0][0], t[1][1], t[2][2]);
    let mut record: Vec<(String, String)> = vec![
        ("kernel".into(), out.kernel.name().into()),
        (
            "reference".into(),
            format!("kohn-sham {}", result.functional_name()),
        ),
        (
            "mesh".into(),
            format!("{} {} {}", out.mesh[0], out.mesh[1], out.mesh[2]),
        ),
        (
            "kpoints".into(),
            out.mesh.iter().product::<usize>().to_string(),
        ),
        (
            "symmetry".into(),
            symmetry_text(
                out.whole_because,
                out.operations,
                out.kpoints,
                out.mesh.iter().product(),
                "diagonalized",
            ),
        ),
        (
            "bands_valence_conduction".into(),
            out.window
                .iter()
                .map(|(v, c)| format!("{v},{c}"))
                .collect::<Vec<_>>()
                .join(" "),
        ),
        ("transitions".into(), out.transitions.to_string()),
        ("local_field_vectors".into(), out.vectors.to_string()),
    ];
    if let Some(alpha) = out.alpha {
        record.push(("long_range_alpha".into(), format!("{alpha:.6}")));
    }
    if out.kernel != optics::Kernel::Independent {
        let c = user(&[out.cutoff], Quantity::Wavenumber)?[0];
        record.push((
            format!("local_field_cutoff_per_{wavenumber}"),
            format!("{c:.6}"),
        ));
    }
    let scalar =
        |v: f64| -> PyResult<String> { Ok(format!("{:.6}", user(&[v], Quantity::Energy)?[0])) };
    record.extend([
        (format!("damping_{unit}"), scalar(out.damping)?),
        (format!("scissor_{unit}"), scalar(out.scissor)?),
        (format!("onset_{unit}"), scalar(out.onset)?),
        ("frequencies".into(), n.to_string()),
        (
            "static_dielectric_diagonal".into(),
            diagonal(&out.static_tensor),
        ),
        ("sum_rule_diagonal".into(), diagonal(&out.sum_rule)),
        ("electrons".into(), format!("{:.6}", out.electrons)),
        ("momentum_residual".into(), format!("{:.3e}", out.residual)),
    ]);
    record.push((
        "wall_time_s".into(),
        format!("{:.2}", started.elapsed().as_secs_f64()),
    ));
    dict.set_item("record", record)?;
    Ok(dict)
}

/// Finite-momentum-transfer (`q != 0`) TD-DFT dielectric function and EELS loss spectrum.
#[allow(clippy::too_many_arguments)]
pub fn crystal_eels_spectrum<'py>(
    py: Python<'py>,
    result: &PyPeriodicResult,
    q_fractional: [f64; 3],
    energies: Option<Vec<f64>>,
    damping: f64,
    cutoff: f64,
    atomic_units: bool,
    kernel: &str,
    local_fields: bool,
    use_symmetry: bool,
    kpts: Option<[usize; 3]>,
    long_range_alpha: f64,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_math::{units::from_user, units::to_user, units::Quantity};
    use mandacaru_periodic::{
        bloch_mesh::MeshIndex,
        optics::{dielectric::Kernel, eels},
    };
    let energy = |v: f64| from_user(v, Quantity::Energy, atomic_units);
    let frequencies = match energies {
        Some(values) => values.iter().map(|v| energy(*v)).collect(),
        None => mandacaru_periodic::optics::dielectric::default_frequencies(),
    };
    let mut request = eels::EelsRequest::new(q_fractional, frequencies, energy(damping), cutoff);
    request.kernel = Kernel::parse(kernel).map_err(error)?;
    request.local_fields = local_fields;
    request.use_symmetry = use_symmetry;
    request.long_range_alpha = long_range_alpha;

    let setup = result.resolve_setup(py)?;
    let out = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            let size = match kpts {
                Some(size) => size,
                None => crystal::scf_mesh(&setup)?,
            };
            with_solved!(&result.inner, (R, periodic, state) => {
            let sampler = Sampler::new(&**periodic, &**state, &setup)?;
                        let mesh = MeshIndex::new(size, [0.; 3])?;
                        eels::eels_spectrum(&sampler, &mesh, &request)
                    })
        }))
        .map_err(error)?;

    let n = out.energies.len();
    let user = |values: &[f64], quantity| to_user(values, quantity, atomic_units, 1).map_err(error);
    let complex = |values: &[mandacaru_math::C64]| -> Vec<Complex64> {
        values.iter().map(|v| Complex64::new(v.re, v.im)).collect()
    };
    let dict = PyDict::new(py);
    dict.set_item(
        "energies",
        array(py, &[n], user(&out.energies, Quantity::Energy)?)?,
    )?;
    dict.set_item("q_fractional", out.q_fractional.to_vec())?;
    dict.set_item("q_cartesian", out.q_cartesian.to_vec())?;
    dict.set_item("q_norm", out.q_norm)?;
    dict.set_item(
        "epsilon_macro",
        array(py, &[n], complex(&out.epsilon_macro))?,
    )?;
    dict.set_item("loss_function", array(py, &[n], out.loss_function.clone())?)?;
    dict.set_item(
        "epsilon_no_lf",
        array(py, &[n], complex(&out.epsilon_no_lf))?,
    )?;
    dict.set_item(
        "plasmon_peak_energy",
        user(&[out.plasmon_peak_energy], Quantity::Energy)?[0],
    )?;
    dict.set_item("plasmon_peak_loss", out.plasmon_peak_loss)?;
    dict.set_item("g_vectors", out.g_vectors)?;
    dict.set_item("ibz_k_points", out.ibz_k_points)?;
    Ok(dict)
}

/// What the exciton report reads of a Bethe-Salpeter operator, as the `f64` values a Python
/// dictionary holds.
struct OperatorReport {
    mesh: [usize; 3],
    onset: f64,
    static_tensor: [[f64; 3]; 3],
    head: f64,
    window: (usize, usize),
    energies: usize,
    hermiticity: f64,
    scissor: f64,
    cutoff: f64,
    symmetry: bool,
    ibz_qpoints: usize,
    wall_time_s: f64,
    vectors: usize,
    residual: f64,
}

impl OperatorReport {
    fn of<R: mandacaru_math::Real>(op: &mandacaru_periodic::optics::bse::Operator<R>) -> Self {
        Self {
            mesh: op.mesh,
            onset: op.onset,
            static_tensor: op.static_tensor,
            head: op.head,
            window: op.window,
            energies: op.energies.len(),
            hermiticity: op.hermiticity,
            scissor: op.scissor,
            cutoff: op.cutoff,
            symmetry: op.symmetry,
            ibz_qpoints: op.ibz_qpoints,
            wall_time_s: op.wall_time_s,
            vectors: op.vectors,
            residual: op.residual,
        }
    }
}

/// The roots of a Bethe-Salpeter operator as reported.
struct ExcitonsReport {
    energies: Vec<f64>,
    residuals: Vec<f64>,
    converged: bool,
    solver: &'static str,
}

impl ExcitonsReport {
    fn of<R: mandacaru_math::Real>(
        excitons: &mandacaru_periodic::optics::bse::Excitons<R>,
    ) -> Self {
        Self {
            energies: excitons.energies.iter().map(|e| e.report()).collect(),
            residuals: excitons.residuals.iter().map(|e| e.report()).collect(),
            converged: excitons.converged,
            solver: excitons.solver,
        }
    }
}

/// The `num_states` lowest Bethe-Salpeter excitons of the converged insulating crystal `result`
/// (`periodic::optics::bse`) in the Tamm-Dancoff approximation (`approximation="tda"`) or
/// the coupling form (`"casida"`, dense: the resonant amplitudes `X` and the antiresonant `Y`,
/// the line weights from both), on the whole Gamma-anchored mesh `kpts` (`None`: the SCF's): `kernel`
/// `None` or `"bse"` (exchange and the statically screened direct term), `"hartree"` (exchange
/// only) or `"independent"`; `spin` `None` or `"singlet"`, or `"triplet"` (no exchange); `bands`
/// `(valence, conduction)` next to the gap (`None`: every band), `scissor` added to every
/// transition and `cutoff` the largest `|q + G|` of the exchange and of `W` (user units; default
/// 3 / Bohr). Davidson runs above the dense limit with residuals below `tolerance` in at most
/// `max_iterations` steps. Returns the energies, bindings against the continuum's onset, line
/// weights in `Im epsilon` per axis, participation ratios, k-resolved weights and dominant
/// transitions of the excitons, with the operator's record.
#[pyfunction]
#[pyo3(signature=(result, *, num_states=5, approximation="tda", spin=None, kernel=None,
                  tolerance=1e-5, max_iterations=200, atomic_units=false, bands=None,
                  scissor=0.0, cutoff=None, symmetry=true, kpts=None, solvent_optical_mode=None))]
#[allow(clippy::too_many_arguments)]
pub fn crystal_excitations<'py>(
    py: Python<'py>,
    result: &PyPeriodicResult,
    num_states: usize,
    approximation: &str,
    spin: Option<&str>,
    kernel: Option<&str>,
    tolerance: f64,
    max_iterations: usize,
    atomic_units: bool,
    bands: Option<(usize, usize)>,
    scissor: f64,
    cutoff: Option<f64>,
    symmetry: bool,
    kpts: Option<[usize; 3]>,
    solvent_optical_mode: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_math::{units::from_user, units::to_user, units::Quantity};
    use mandacaru_periodic::{bloch_mesh::MeshIndex, optics::bse, optics::dielectric::Kernel};
    let coupling = match approximation {
        "tda" => false,
        "casida" => true,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown approximation {other:?}; expected 'tda' or 'casida'"
            )))
        }
    };
    let kernel = match kernel.unwrap_or("bse") {
        "adiabatic" => return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "kernel='adiabatic' on a crystal (the exchange-correlation kernel in the crystal's \
                 response) is not built: crystal excitons take kernel='bse' (the default), \
                 'hartree' or 'independent'",
        )),
        name => Kernel::parse(name).map_err(error)?,
    };
    let spin = bse::Spin::parse(spin.unwrap_or("singlet")).map_err(error)?;
    if !(tolerance.is_finite() && tolerance > 0.) || max_iterations == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "tolerance must be positive and max_iterations at least 1",
        ));
    }
    let energy = |v: f64| from_user(v, Quantity::Energy, atomic_units);
    let mut request = bse::Request::new(kernel, spin);
    request.coupling = coupling;
    request.window = bands;
    request.scissor = energy(scissor);
    request.symmetry = symmetry;
    request.solvent_optical_mode = solvent_optical_mode
        .map(mandacaru_periodic::solvation::SolventOpticalMode::parse)
        .transpose()
        .map_err(error)?;
    if let Some(c) = cutoff {
        request.cutoff = from_user(c, Quantity::Wavenumber, atomic_units);
    }
    let setup = result.resolve_setup(py)?;
    let started = std::time::Instant::now();
    let (op, excitons, summary, txt) = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            let size = match kpts {
                Some(size) => size,
                None => crystal::scf_mesh(&setup)?,
            };
            // The operator and its roots are solved in the scalar of the crystal's precision;
            // their report leaves it here, once.
            {
 with_solved!(&result.inner, (R, periodic, state) => {
let sampler = Sampler::new(&**periodic, &**state, &setup)?;
 {
                let op = bse::operator(&sampler, &MeshIndex::new(size, [0.; 3])?, &request)?;
                let excitons = op.lowest(num_states, tolerance, max_iterations)?;
                let summary = op.analyze(&excitons);
                let txt = op.to_txt(&excitons, &summary);
                Ok::<_, mandacaru_math::Error>((
                    OperatorReport::of(&op),
                    ExcitonsReport::of(&excitons),
                    summary,
                    txt,
                ))
            }
 })}
        }))
        .map_err(error)?;
    let roots = excitons.energies.len();
    let nk = op.mesh.iter().product::<usize>();
    let user = |values: &[f64]| to_user(values, Quantity::Energy, atomic_units, 1).map_err(error);
    let flat = |rows: &[[f64; 3]; 3]| rows.iter().flatten().copied().collect::<Vec<f64>>();
    let dict = PyDict::new(py);
    dict.set_item("energies", array(py, &[roots], user(&excitons.energies)?)?)?;
    dict.set_item("binding", array(py, &[roots], user(&summary.binding)?)?)?;
    dict.set_item("onset", user(&[op.onset])?[0])?;
    dict.set_item("weights", array(py, &[roots, 3], user(&summary.areas)?)?)?;
    dict.set_item("participation", array(py, &[roots], summary.participation)?)?;
    dict.set_item(
        "kpoint_weights",
        array(py, &[roots, nk], summary.kpoint_weights)?,
    )?;
    dict.set_item("dominant", summary.dominant)?;
    dict.set_item("dominant_channels", summary.dominant_channels)?;
    dict.set_item("spin", spin.name())?;
    dict.set_item("kernel", kernel.name())?;
    dict.set_item("approximation", approximation)?;
    dict.set_item(
        "static_tensor",
        array(py, &[3, 3], flat(&op.static_tensor))?,
    )?;
    dict.set_item("screened_head", op.head)?;
    dict.set_item("mesh", (op.mesh[0], op.mesh[1], op.mesh[2]))?;
    dict.set_item("kpoints", nk)?;
    dict.set_item("bands", op.window)?;
    dict.set_item("transitions", op.energies)?;
    dict.set_item("hermiticity", op.hermiticity)?;
    dict.set_item("residuals", excitons.residuals.clone())?;
    dict.set_item("converged", excitons.converged)?;
    dict.set_item("solver", excitons.solver)?;
    dict.set_item("scissor", user(&[op.scissor])?[0])?;
    dict.set_item(
        "cutoff",
        to_user(&[op.cutoff], Quantity::Wavenumber, atomic_units, 1).map_err(error)?[0],
    )?;
    dict.set_item("functional", result.functional_name().clone())?;
    dict.set_item("symmetry", op.symmetry)?;
    dict.set_item("ibz_qpoints", op.ibz_qpoints)?;
    dict.set_item("wall_time_s", op.wall_time_s)?;
    dict.set_item("txt", txt)?;
    let unit = if atomic_units { "Ha" } else { "eV" };
    dict.set_item("energy_unit", unit)?;
    let list = |values: &[f64]| -> PyResult<String> {
        Ok(user(values)?
            .iter()
            .map(|v| format!("{v:.6}"))
            .collect::<Vec<_>>()
            .join(" "))
    };
    let record: Vec<(String, String)> = vec![
        ("method".into(), "bethe-salpeter".into()),
        ("approximation".into(), approximation.into()),
        ("kernel".into(), kernel.name().into()),
        ("spin".into(), spin.name().into()),
        (
            "reference".into(),
            format!("kohn-sham {}", result.functional_name()),
        ),
        (
            "mesh".into(),
            format!("{} {} {}", op.mesh[0], op.mesh[1], op.mesh[2]),
        ),
        ("kpoints".into(), nk.to_string()),
        (
            "symmetry".into(),
            symmetry_text(
                Some(bse::whole_mesh_reason(kernel)),
                1,
                nk,
                nk,
                "diagonalized",
            ),
        ),
        (
            "bands_valence_conduction".into(),
            format!("{},{}", op.window.0, op.window.1),
        ),
        ("transitions".into(), op.energies.to_string()),
        ("exchange_vectors".into(), op.vectors.to_string()),
        (format!("scissor_{unit}"), list(&[op.scissor])?),
        (format!("onset_{unit}"), list(&[op.onset])?),
        (format!("energies_{unit}"), list(&excitons.energies)?),
        (format!("binding_{unit}"), list(&summary.binding)?),
        (
            "static_dielectric_diagonal".into(),
            format!(
                "{:.6} {:.6} {:.6}",
                op.static_tensor[0][0], op.static_tensor[1][1], op.static_tensor[2][2]
            ),
        ),
        ("screened_head_ha_bohr3".into(), format!("{:.6}", op.head)),
        ("solver".into(), excitons.solver.into()),
        ("converged".into(), excitons.converged.to_string()),
        ("hermiticity".into(), format!("{:.3e}", op.hermiticity)),
        ("momentum_residual".into(), format!("{:.3e}", op.residual)),
        (
            "wall_time_s".into(),
            format!("{:.2}", started.elapsed().as_secs_f64()),
        ),
    ];
    dict.set_item("record", record)?;
    Ok(dict)
}

/// Second-harmonic generation $\chi^{(2)}(-2\omega; \omega, \omega)$ of a periodic crystal.
#[allow(clippy::too_many_arguments)]
pub fn crystal_shg<'py>(
    py: Python<'py>,
    result: &PyPeriodicResult,
    energies: Option<Vec<f64>>,
    damping: f64,
    atomic_units: bool,
    bands: Option<(usize, usize)>,
    scissor: f64,
    symmetry: bool,
    kpts: Option<[usize; 3]>,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_math::{units::from_user, units::to_user, units::Quantity};
    use mandacaru_periodic::{bloch_mesh::MeshIndex, optics::dielectric as optics, optics::nlo};
    let energy = |v: f64| from_user(v, Quantity::Energy, atomic_units);
    let frequencies = match energies {
        Some(values) => values.iter().map(|v| energy(*v)).collect(),
        None => optics::default_frequencies(),
    };
    let mut request = nlo::NloRequest::new(frequencies, energy(damping));
    request.window = bands;
    request.scissor = energy(scissor);
    request.reduce = symmetry;
    let setup = result.resolve_setup(py)?;
    let started = std::time::Instant::now();
    let out = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            let size = match kpts {
                Some(size) => size,
                None => crystal::scf_mesh(&setup)?,
            };
            with_solved!(&result.inner, (R, periodic, state) => {
            let sampler = Sampler::new(&**periodic, &**state, &setup)?;
                        let mesh = MeshIndex::new(size, [0.; 3])?;
                        nlo::shg(&sampler, &mesh, &request)
                    })
        }))
        .map_err(error)?;

    let n = out.frequencies.len();
    let user = |values: &[f64], quantity| to_user(values, quantity, atomic_units, 1).map_err(error);
    let flatten_complex = |tensors: &[[[[mandacaru_math::C64; 3]; 3]; 3]]| -> Vec<Complex64> {
        tensors
            .iter()
            .flat_map(|t| t.iter().flat_map(|a| a.iter().flatten()))
            .map(|v| Complex64::new(v.re, v.im))
            .collect()
    };
    let flatten_real = |t: &[[[f64; 3]; 3]; 3]| -> Vec<f64> {
        t.iter().flat_map(|a| a.iter().flatten()).copied().collect()
    };
    let labels: Vec<String> = out
        .independent_components
        .iter()
        .map(|c| c.label())
        .collect();
    let dict = PyDict::new(py);
    dict.set_item(
        "energies",
        array(py, &[n], user(&out.frequencies, Quantity::Energy)?)?,
    )?;
    dict.set_item("damping", user(&[out.damping], Quantity::Energy)?[0])?;
    dict.set_item("scissor", user(&[out.scissor], Quantity::Energy)?[0])?;
    dict.set_item("centrosymmetric", out.centrosymmetric)?;
    dict.set_item("point_group_order", out.point_group_order)?;
    dict.set_item("independent_components", &labels)?;
    dict.set_item(
        "tensor_au",
        array(py, &[n, 3, 3, 3], flatten_complex(&out.tensor))?,
    )?;
    dict.set_item(
        "tensor_pm_per_v",
        array(py, &[n, 3, 3, 3], flatten_complex(&out.tensor_pm_per_v))?,
    )?;
    dict.set_item(
        "static_au",
        array(py, &[3, 3, 3], flatten_real(&out.static_tensor))?,
    )?;
    dict.set_item(
        "static_pm_per_v",
        array(py, &[3, 3, 3], flatten_real(&out.static_tensor_pm_per_v))?,
    )?;
    dict.set_item("csv", out.to_csv())?;
    dict.set_item("json", out.to_json().map_err(error)?)?;

    let static_summary = if out.centrosymmetric {
        "0.0 (centrosymmetric)".to_string()
    } else if labels.is_empty() {
        "0.0".to_string()
    } else {
        out.independent_components
            .iter()
            .map(|c| {
                format!(
                    "{}={:.4} pm/V",
                    c.label(),
                    out.static_tensor_pm_per_v[c.a][c.b][c.c]
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    let record: Vec<(String, String)> = vec![
        (
            "reference".into(),
            format!("kohn-sham {}", result.functional_name()),
        ),
        (
            "mesh".into(),
            format!("{} {} {}", out.mesh[0], out.mesh[1], out.mesh[2]),
        ),
        (
            "point_group_order".into(),
            out.point_group_order.to_string(),
        ),
        ("centrosymmetric".into(), out.centrosymmetric.to_string()),
        (
            "independent_components".into(),
            if labels.is_empty() {
                "none".into()
            } else {
                labels.join(" ")
            },
        ),
        ("static_chi2".into(), static_summary),
        (
            "symmetry".into(),
            symmetry_text(
                out.whole_because,
                out.operations,
                out.kpoints,
                out.mesh.iter().product(),
                "diagonalized",
            ),
        ),
        (
            "wall_time_s".into(),
            format!("{:.2}", started.elapsed().as_secs_f64()),
        ),
    ];
    dict.set_item("record", record)?;
    Ok(dict)
}

/// The Godby-Needs plasmon frequency and the broadening of `Sigma_c` the one-shot GW runs with
/// when none is asked for, in eV (what the binding always defaulted to).
const GW_OMEGA_P_EV: f64 = 27.211386;
const GW_DAMPING_EV: f64 = 0.136;

/// One-shot $G_0W_0$ quasiparticle energies of an insulating periodic crystal. Energies and
/// wavenumbers come back in the user's units (eV and 1/Angstrom; Hartree and 1/Bohr with
/// `atomic_units`), the quasiparticle table `(spins * k-points, bands)` included; `omega_p` and
/// `damping` default to 27.211386 eV and 0.136 eV (in the unit asked for).
#[allow(clippy::too_many_arguments)]
pub fn crystal_g0w0<'py>(
    py: Python<'py>,
    result: &PyPeriodicResult,
    cutoff: Option<f64>,
    exchange_cutoff: Option<f64>,
    bands: Option<(usize, usize)>,
    omega_p: Option<f64>,
    damping: Option<f64>,
    self_consistent_omega: bool,
    symmetry: bool,
    atomic_units: bool,
    kpts: Option<[usize; 3]>,
    solvent_optical_mode: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_math::{units::from_user, units::to_user, units::Quantity};
    use mandacaru_periodic::{bloch_mesh::MeshIndex, gw};

    let energy = |v: f64| from_user(v, Quantity::Energy, atomic_units);
    let mut request = gw::GwRequest::default();
    if let Some(c) = cutoff {
        request.cutoff = from_user(c, Quantity::Wavenumber, atomic_units);
    }
    request.exchange_cutoff =
        exchange_cutoff.map(|c| from_user(c, Quantity::Wavenumber, atomic_units));
    request.bands = bands;
    request.omega_p =
        omega_p.map_or_else(|| from_user(GW_OMEGA_P_EV, Quantity::Energy, false), energy);
    request.damping =
        damping.map_or_else(|| from_user(GW_DAMPING_EV, Quantity::Energy, false), energy);
    request.self_consistent_omega = self_consistent_omega;
    request.symmetry = symmetry;
    request.solvent_optical_mode = solvent_optical_mode
        .map(mandacaru_periodic::solvation::SolventOpticalMode::parse)
        .transpose()
        .map_err(error)?;

    let setup = result.resolve_setup(py)?;
    let out = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            let size = match kpts {
                Some(size) => size,
                None => crystal::scf_mesh(&setup)?,
            };
            with_solved!(&result.inner, (R, periodic, state) => {
            let sampler = Sampler::new(&**periodic, &**state, &setup)?;
                        let mesh = MeshIndex::new(size, [0.; 3])?;
                        gw::g0w0(&sampler, &mesh, &request)
                    })
        }))
        .map_err(error)?;

    let user = |values: &[f64], quantity| to_user(values, quantity, atomic_units, 1).map_err(error);
    let dict = PyDict::new(py);
    dict.set_item(
        "ks_direct_gap",
        user(&[out.ks_direct_gap], Quantity::Energy)?[0],
    )?;
    dict.set_item(
        "ks_indirect_gap",
        user(&[out.ks_indirect_gap], Quantity::Energy)?[0],
    )?;
    dict.set_item(
        "qp_direct_gap",
        user(&[out.qp_direct_gap], Quantity::Energy)?[0],
    )?;
    dict.set_item(
        "qp_indirect_gap",
        user(&[out.qp_indirect_gap], Quantity::Energy)?[0],
    )?;
    let tables = out.qp_eigenvalues.len();
    let width = out.qp_eigenvalues.first().map_or(0, Vec::len);
    dict.set_item(
        "qp_eigenvalues",
        array(
            py,
            &[tables, width],
            user(
                &out.qp_eigenvalues
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<f64>>(),
                Quantity::Energy,
            )?,
        )?,
    )?;
    dict.set_item(
        "exchange_cutoff",
        user(&[out.exchange_cutoff], Quantity::Wavenumber)?[0],
    )?;
    dict.set_item("cutoff", user(&[out.cutoff], Quantity::Wavenumber)?[0])?;
    dict.set_item("omega_p", user(&[out.omega_p], Quantity::Energy)?[0])?;
    dict.set_item("damping", user(&[out.damping], Quantity::Energy)?[0])?;
    dict.set_item("symmetry", out.symmetry)?;
    dict.set_item("ibz_kpoints", out.ibz_kpoints)?;
    dict.set_item("ibz_qpoints", out.ibz_qpoints)?;
    dict.set_item("full_kpoints", out.full_kpoints)?;
    dict.set_item("wall_time_s", out.wall_time_s)?;
    dict.set_item("functional", result.functional_name().clone())?;
    dict.set_item("energy_unit", if atomic_units { "Ha" } else { "eV" })?;
    let gap = |v: f64| {
        format!(
            "{:.6}",
            user(&[v], Quantity::Energy).map_or(f64::NAN, |x| x[0])
        )
    };
    let record: Vec<(String, String)> = vec![
        (
            "reference".into(),
            format!("kohn-sham {}", result.functional_name()),
        ),
        (
            "symmetry".into(),
            format!(
                "{} (ibz k {} of {}, ibz q {} of {})",
                out.symmetry, out.ibz_kpoints, out.full_kpoints, out.ibz_qpoints, out.full_kpoints
            ),
        ),
        ("ks_direct_gap".into(), gap(out.ks_direct_gap)),
        ("ks_indirect_gap".into(), gap(out.ks_indirect_gap)),
        ("qp_direct_gap".into(), gap(out.qp_direct_gap)),
        ("qp_indirect_gap".into(), gap(out.qp_indirect_gap)),
        ("wall_time_s".into(), format!("{:.2}", out.wall_time_s)),
    ];
    dict.set_item("record", record)?;
    dict.set_item("txt", out.to_txt())?;
    dict.set_item("json", out.to_json().map_err(error)?)?;
    Ok(dict)
}

fn stub_gw_result(qp_eigenvalues: Vec<Vec<f64>>) -> mandacaru_periodic::gw::GwResult {
    mandacaru_periodic::gw::GwResult {
        states: Vec::new(),
        qp_eigenvalues,
        ks_direct_gap: 0.0,
        ks_indirect_gap: 0.0,
        qp_direct_gap: 0.0,
        qp_indirect_gap: 0.0,
        cutoff: 0.0,
        exchange_cutoff: 0.0,
        omega_p: 0.0,
        damping: 0.0,
        symmetry: false,
        ibz_kpoints: 0,
        ibz_qpoints: 0,
        full_kpoints: 0,
        wall_time_s: 0.0,
        precision: mandacaru_math::storage::Precision::Float64,
    }
}

/// Fourier-interpolated $G_0W_0$ quasiparticle band structure along `k_points_frac`.
#[allow(clippy::too_many_arguments)]
pub fn crystal_gw_bands<'py>(
    py: Python<'py>,
    result: &PyPeriodicResult,
    qp_eigenvalues: Vec<Vec<f64>>,
    k_points_frac: Vec<[f64; 3]>,
    kpts: Option<[usize; 3]>,
    atomic_units: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_math::{units::from_user, units::to_user, units::Quantity};
    use mandacaru_periodic::{bloch_mesh::MeshIndex, gw};

    let setup = result.resolve_setup(py)?;
    let gw_stub = stub_gw_result(
        qp_eigenvalues
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&e| from_user(e, Quantity::Energy, atomic_units))
                    .collect()
            })
            .collect(),
    );
    let out = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            let size = match kpts {
                Some(size) => size,
                None => crystal::scf_mesh(&setup)?,
            };
            with_solved!(&result.inner, (R, periodic, state) => {
            let sampler = Sampler::new(&**periodic, &**state, &setup)?;
                        let mesh = MeshIndex::new(size, [0.; 3])?;
                        gw::bands::gw_band_structure(&sampler, &mesh, &gw_stub, &k_points_frac)
                    })
        }))
        .map_err(error)?;

    let user = |values: &[f64], quantity| to_user(values, quantity, atomic_units, 1).map_err(error);
    let dict = PyDict::new(py);
    dict.set_item("vbm", user(&[out.vbm_ha], Quantity::Energy)?[0])?;
    dict.set_item("cbm", user(&[out.cbm_ha], Quantity::Energy)?[0])?;
    dict.set_item(
        "direct_gap",
        user(&[out.direct_gap_ha], Quantity::Energy)?[0],
    )?;
    dict.set_item(
        "indirect_gap",
        user(&[out.indirect_gap_ha], Quantity::Energy)?[0],
    )?;
    let spins = out.ks_eigenvalues.len();
    let points = out.k_points_frac.len();
    let table = |values: &[Vec<Vec<f64>>]| -> PyResult<Array<'py, f64>> {
        let flat: Vec<f64> = values.iter().flatten().flatten().copied().collect();
        array(
            py,
            &[spins, points, out.bands],
            user(&flat, Quantity::Energy)?,
        )
    };
    dict.set_item("ks_eigenvalues", table(&out.ks_eigenvalues)?)?;
    dict.set_item("qp_eigenvalues", table(&out.qp_eigenvalues)?)?;
    dict.set_item(
        "kpoints",
        array(
            py,
            &[points, 3],
            out.k_points_frac.iter().flatten().copied().collect(),
        )?,
    )?;
    dict.set_item("csv", out.to_csv())?;
    dict.set_item("txt", out.to_txt())?;
    dict.set_item("json", out.to_json().map_err(error)?)?;
    Ok(dict)
}

/// $G_0W_0$ Total DOS and PAW-projected PDOS on `energies`.
pub fn crystal_gw_dos<'py>(
    py: Python<'py>,
    result: &PyPeriodicResult,
    qp_eigenvalues: Vec<Vec<f64>>,
    energies: Vec<f64>,
    width: f64,
    atomic_units: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_math::{units::from_user, units::to_user, units::Quantity};
    use mandacaru_periodic::{bloch_mesh::MeshIndex, gw};

    let energies_ha: Vec<f64> = energies
        .into_iter()
        .map(|e| from_user(e, Quantity::Energy, atomic_units))
        .collect();
    let width_ha = from_user(width, Quantity::Energy, atomic_units);
    let setup = result.resolve_setup(py)?;
    let gw_stub = stub_gw_result(
        qp_eigenvalues
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&e| from_user(e, Quantity::Energy, atomic_units))
                    .collect()
            })
            .collect(),
    );
    let out = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            let size = crystal::scf_mesh(&setup)?;
            with_solved!(&result.inner, (R, periodic, state) => {
            let sampler = Sampler::new(&**periodic, &**state, &setup)?;
                        let mesh = MeshIndex::new(size, [0.; 3])?;
                        gw::bands::gw_dos(&sampler, &mesh, &gw_stub, &energies_ha, width_ha)
                    })
        }))
        .map_err(error)?;

    let user = |values: &[f64], quantity| to_user(values, quantity, atomic_units, 1).map_err(error);
    let dict = PyDict::new(py);
    dict.set_item("vbm", user(&[out.vbm_ha], Quantity::Energy)?[0])?;
    dict.set_item("spins", out.spins)?;
    // States per unit of energy: the table the engine holds per Hartree, in the user's unit.
    let n = out.energies_ha.len();
    let density = |values: &[f64], shape: &[usize]| -> PyResult<Array<'py, f64>> {
        array(py, shape, user(values, Quantity::InverseEnergy)?)
    };
    let orbitals = out.pdos.len().checked_div(n).unwrap_or(0);
    dict.set_item(
        "energies",
        array(py, &[n], user(&out.energies_ha, Quantity::Energy)?)?,
    )?;
    // `total_dos` is `(spins, energies)`; `pdos` is `(energies, bands)`: the weight of each band's
    // orthogonalized orbitals, summed over the mesh (the layout of `projected_dos`).
    dict.set_item("total_dos", density(&out.total_dos, &[out.spins, n])?)?;
    dict.set_item("pdos", density(&out.pdos, &[n, orbitals])?)?;
    dict.set_item("csv", out.to_csv())?;
    dict.set_item("json", out.to_json().map_err(error)?)?;
    Ok(dict)
}

/// Parse common XAS request arguments into a native `XasRequest` (in Hartree).
#[allow(clippy::too_many_arguments)]
pub fn parse_xas_request(
    absorbing_atom: usize,
    core_hole: &str,
    energies: Vec<f64>,
    broadening: &str,
    fwhm: f64,
    fwhm_max: Option<f64>,
    e_onset: Option<f64>,
    e_ramp_end: Option<f64>,
    dscf_onset: Option<f64>,
    polarization: Option<[f64; 3]>,
    atomic_units: bool,
) -> PyResult<mandacaru_periodic::optics::xas::XasRequest> {
    use mandacaru_math::units::{from_user, Quantity};
    use mandacaru_paw::generate::core_hole::CoreHole;
    use mandacaru_periodic::optics::xas;

    let energy = |v: f64| from_user(v, Quantity::Energy, atomic_units);
    let parsed_hole = CoreHole::parse(core_hole).map_err(error)?;
    let energies_ha: Vec<f64> = energies.into_iter().map(energy).collect();
    let fwhm_ha = energy(fwhm);
    let broad = match broadening.to_ascii_lowercase().as_str() {
        "gaussian" => xas::Broadening::Gaussian { fwhm: fwhm_ha },
        "lorentzian" => xas::Broadening::Lorentzian { fwhm: fwhm_ha },
        "lorentzian_ramp" => xas::Broadening::LorentzianRamp {
            fwhm_0: fwhm_ha,
            fwhm_max: energy(fwhm_max.unwrap_or(fwhm * 6.0)),
            e_onset: e_onset.map(energy),
            e_ramp_end: e_ramp_end.map(energy),
        },
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown broadening {other:?}; expected 'gaussian', 'lorentzian', or \
                 'lorentzian_ramp'"
            )))
        }
    };
    Ok(xas::XasRequest {
        absorbing_atom,
        core_hole: parsed_hole,
        energies_ha,
        broadening: broad,
        dscf_onset_ha: dscf_onset.map(energy),
        polarization,
    })
}

/// Convert an `XasResult` into the standard Python dictionary wrapped by `XasSpectrum`.
pub fn xas_result_to_pydict<'py>(
    py: Python<'py>,
    out: &mandacaru_periodic::optics::xas::XasResult,
    reference_label: String,
    functional: String,
    atomic_units: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_math::units::{to_user, Quantity};
    let user = |values: &[f64], quantity| to_user(values, quantity, atomic_units, 1).map_err(error);
    let dict = PyDict::new(py);
    dict.set_item("absorbing_atom", out.absorbing_atom)?;
    dict.set_item("element", out.element.clone())?;
    dict.set_item("core_hole", out.core_hole.label.clone())?;
    dict.set_item(
        "core_energy",
        user(&[out.core_energy_ha], Quantity::Energy)?[0],
    )?;
    dict.set_item(
        "energy_shift",
        user(&[out.energy_shift_ha], Quantity::Energy)?[0],
    )?;
    let n = out.energies_ha.len();
    dict.set_item(
        "energies",
        array(py, &[n], user(&out.energies_ha, Quantity::Energy)?)?,
    )?;
    dict.set_item("sigma_x", array(py, &[n], out.sigma_x.clone())?)?;
    dict.set_item("sigma_y", array(py, &[n], out.sigma_y.clone())?)?;
    dict.set_item("sigma_z", array(py, &[n], out.sigma_z.clone())?)?;
    dict.set_item("sigma_iso", array(py, &[n], out.sigma_iso.clone())?)?;
    dict.set_item(
        "sigma_pol",
        out.sigma_pol
            .clone()
            .map(|values| array(py, &[n], values))
            .transpose()?,
    )?;
    dict.set_item("transitions", out.transitions.len())?;
    dict.set_item("warnings", out.warnings.clone())?;
    dict.set_item("functional", functional)?;
    dict.set_item("energy_unit", if atomic_units { "Ha" } else { "eV" })?;
    let energy_text = |v: f64| {
        format!(
            "{:.6}",
            user(&[v], Quantity::Energy).map_or(f64::NAN, |x| x[0])
        )
    };
    let mut record: Vec<(String, String)> = vec![
        ("reference".into(), reference_label),
        (
            "absorbing_atom".into(),
            format!("{} ({})", out.absorbing_atom, out.element),
        ),
        ("core_hole".into(), out.core_hole.label.clone()),
        ("core_eigenvalue".into(), energy_text(out.core_energy_ha)),
        ("energy_shift".into(), energy_text(out.energy_shift_ha)),
        ("transitions".into(), out.transitions.len().to_string()),
    ];
    if !out.warnings.is_empty() {
        record.push(("warning".into(), out.warnings.join("; ")));
    }
    dict.set_item("record", record)?;
    dict.set_item("txt", out.to_txt())?;
    dict.set_item("csv", out.to_csv())?;
    dict.set_item("sticks_csv", out.sticks_csv())?;
    dict.set_item("json", out.to_json().map_err(error)?)?;
    Ok(dict)
}

#[allow(clippy::too_many_arguments)]
pub fn molecular_xas<'py>(
    py: Python<'py>,
    reference: &PyMeanField,
    absorbing_atom: usize,
    core_hole: &str,
    energies: Vec<f64>,
    broadening: &str,
    fwhm: f64,
    fwhm_max: Option<f64>,
    e_onset: Option<f64>,
    e_ramp_end: Option<f64>,
    dscf_onset: Option<f64>,
    polarization: Option<[f64; 3]>,
    atomic_units: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let req = parse_xas_request(
        absorbing_atom,
        core_hole,
        energies,
        broadening,
        fwhm,
        fwhm_max,
        e_onset,
        e_ramp_end,
        dscf_onset,
        polarization,
        atomic_units,
    )?;
    let (out, functional) = match &reference.held {
        Held::Float64(integrals, state) => {
            let func = state.functional.clone().unwrap_or_else(|| "hf".to_string());
            let res = crate::cancel::detach_cancellable(py, &integrals.context, || {
                mandacaru_molecular::xas::molecular_xas(integrals, state, &req)
            })?;
            (res, func)
        }
        Held::Float32(integrals, state) => {
            let func = state.functional.clone().unwrap_or_else(|| "hf".to_string());
            let res = crate::cancel::detach_cancellable(py, &integrals.context, || {
                mandacaru_molecular::xas::molecular_xas(integrals, state, &req)
            })?;
            (res, func)
        }
    };
    xas_result_to_pydict(
        py,
        &out,
        format!("kohn-sham {functional} (NAO-AE molecular)"),
        functional,
        atomic_units,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn crystal_xas<'py>(
    py: Python<'py>,
    result: &PyPeriodicResult,
    absorbing_atom: usize,
    core_hole: &str,
    energies: Vec<f64>,
    broadening: &str,
    fwhm: f64,
    fwhm_max: Option<f64>,
    e_onset: Option<f64>,
    e_ramp_end: Option<f64>,
    dscf_onset: Option<f64>,
    polarization: Option<[f64; 3]>,
    kpts: Option<[usize; 3]>,
    atomic_units: bool,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_periodic::{bloch_mesh::MeshIndex, optics::xas};

    let req = parse_xas_request(
        absorbing_atom,
        core_hole,
        energies,
        broadening,
        fwhm,
        fwhm_max,
        e_onset,
        e_ramp_end,
        dscf_onset,
        polarization,
        atomic_units,
    )?;

    let setup = result.resolve_setup(py)?;
    let out = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            let size = match kpts {
                Some(size) => size,
                None => crystal::scf_mesh(&setup)?,
            };
            with_solved!(&result.inner, (R, periodic, state) => {
                let sampler = Sampler::new(&**periodic, &**state, &setup)?;
                let mesh = MeshIndex::new(size, [0.; 3])?;
                xas::xas(&sampler, &mesh, &req)
            })
        }))
        .map_err(error)?;

    let functional = result.functional_name().clone();
    xas_result_to_pydict(
        py,
        &out,
        format!("kohn-sham {functional}"),
        functional,
        atomic_units,
    )
}

/// Generate a core-hole PAW-LCAO dataset JSON file for `symbol` (`hch1s`, `fch1s`, `xch1s`, ...).
pub fn generate_core_hole_paw(
    py: Python<'_>,
    symbol: &str,
    functional: &str,
    relativity: &str,
    core_hole: &str,
    output_path: &str,
) -> PyResult<String> {
    use mandacaru_models::relativity::Treatment;
    use mandacaru_paw::generate::core_hole::{generate_core_hole, CoreHole};

    let treat = match relativity.to_ascii_lowercase().as_str() {
        "none" | "non-relativistic" => Treatment::None,
        "scalar" | "sr" => Treatment::Scalar,
        "dirac" | "fr" => Treatment::Dirac,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown relativity {other:?}; expected 'none', 'scalar', or 'dirac'"
            )))
        }
    };
    let hole = CoreHole::parse(core_hole).map_err(error)?;
    let path = std::path::PathBuf::from(output_path);
    py.detach(|| {
        let ctx = mandacaru_math::Context::new(Some(1), 1 << 28)?;
        let generated = generate_core_hole(&ctx, symbol, functional, treat, &hole)?;
        generated.dataset.write_json(&ctx, &path, 1)?;
        Ok::<_, mandacaru_math::Error>(path.to_string_lossy().into_owned())
    })
    .map_err(error)
}
