//! The finite-size corrections of a many-body state: the density matrices come from the quantum
//! problem, the orbitals and integrals from the native handles of the run, and every number is
//! computed in the precision of the run. The values of the returned dictionary are Python floats
//! (float64 objects) whatever that precision.
use crate::arrays::{error, layout};
use crate::molecular::{Held, PyMeanField, PyModel, Source};
use mandacaru_engine::finite_size_state::{self as engine, Rdms, Report, Scheme};
use mandacaru_math::{storage::Sample, Real};
use mandacaru_molecular::{
    atom_centered::periodic::FiniteSizeData, real::MolecularReal, transform::Model,
};
use mandacaru_periodic::finite_size::{lit, two_body, FiniteReal, Scope};
use num_complex::Complex;
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

pub enum FiniteSizeHeld {
    Float64(Arc<FiniteSizeData<f64>>),
    Float32(Arc<FiniteSizeData<f32>>),
}

/// What the finite-size corrections of a NAO-AE crystal read (opaque).
#[pyclass(name = "FiniteSizeData", module = "mandacaru._native", frozen)]
pub struct PyFiniteSizeData {
    pub(crate) held: FiniteSizeHeld,
}

/// The entries of a complex array of the precision of the run: complex64 for float32 and
/// complex128 for float64, as the quantum problem returns them. Nothing is converted.
fn entries<R: Real>(value: &Bound<'_, PyAny>, shape: &[usize]) -> PyResult<Vec<Complex<R>>>
where
    Complex<R>: numpy::Element,
{
    let wrong = || {
        PyValueError::new_err(format!(
            "expected a complex array of the run's precision and shape {shape:?}"
        ))
    };
    let array = value
        .extract::<PyReadonlyArrayDyn<'_, Complex<R>>>()
        .map_err(|_| wrong())?;
    layout(&array)?;
    if array.shape() != shape {
        return Err(wrong());
    }
    Ok(array.as_slice()?.to_vec())
}

/// The spin-orbital density matrices of `n` spatial orbitals.
type SpinOrbital<R> = (Vec<Complex<R>>, Vec<Complex<R>>);

fn spin_orbital<R: Real>(
    one: &Bound<'_, PyAny>,
    two: &Bound<'_, PyAny>,
    n: usize,
) -> PyResult<SpinOrbital<R>>
where
    Complex<R>: numpy::Element,
{
    let d = 2 * n;
    Ok((entries(one, &[d, d])?, entries(two, &[d, d, d, d])?))
}

fn real_parts<R: Real>(values: &[Complex<R>]) -> Vec<R> {
    values.iter().map(|z| z.re).collect()
}

/// The density matrices over every orbital of the integrals from those of the model's active
/// orbitals.
fn model_rdms<R: MolecularReal + FiniteReal>(
    model: &Model<R>,
    m: usize,
    one: &Bound<'_, PyAny>,
    two: &Bound<'_, PyAny>,
) -> PyResult<Rdms<R>>
where
    Complex<R>: numpy::Element,
{
    let n = model.orbital_indices.len();
    let (gamma, gamma2) = spin_orbital::<R>(one, two, n)?;
    let (d, g) = two_body::spatial_rdms(&real_parts(&gamma), Some(&real_parts(&gamma2)), n)
        .map_err(error)?;
    let g = g.ok_or_else(|| PyValueError::new_err("the two-body density matrix is missing"))?;
    let rotation: Option<Vec<R>> = model.orbital_rotation.as_ref().map(|rotation| {
        (0..m * m)
            .map(|k| rotation.matrix[(k / m, k % m)].re)
            .collect()
    });
    let (one, two) = two_body::expand_active_rdms(
        m,
        (&model.frozen_indices, &model.orbital_indices),
        (&d, &g),
        rotation.as_deref(),
    )
    .map_err(error)?;
    Ok(Rdms { one, two })
}

fn report<'py, R: Real>(
    py: Python<'py>,
    report: Report<R>,
    energy_per_cell: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    // What the run should tell its user: a number outside the domain of its scheme.
    let mut warning: Option<String> = None;
    let float = |key: &str, value: R| out.set_item(key, value.report());
    let per_cell = |total: R, scope: Scope<R>| -> PyResult<()> {
        let cell = scope.per_cell(total);
        float("correction_per_cell", cell)?;
        float(
            "corrected_energy_per_cell",
            lit::<R>(energy_per_cell) + cell,
        )
    };
    match report {
        Report::Mpc(r) => {
            per_cell(r.correction, r.scope)?;
            float("per_electron", r.correction / r.n_electrons)?;
            float("hole_energy_periodic", r.hole_periodic)?;
            float("hole_energy_truncated", r.hole_model)?;
            float("correction", r.correction)?;
            float("madelung_shift", r.madelung_shift)?;
            float("v_madelung", r.v_madelung)?;
            float("n_electrons", r.n_electrons)?;
            out.set_item("n_cells", r.scope.n_cells)?;
            float("volume", r.scope.volume)?;
        }
        Report::Ccmh(r) => {
            per_cell(r.correction, r.scope)?;
            float("correction", r.correction)?;
            float("correction_per_electron", r.correction_per_electron)?;
            float("limit", r.limit)?;
            float("quadratic_spread", r.quadratic_spread)?;
            out.set_item("reliable", r.reliable)?;
            if !r.reliable {
                warning = Some(format!(
                    "the CCMH extrapolation is outside the quadratic regime: S(k)/k^2 varies by \
                     {:.0}% across the fitted shells.  Use a larger supercell, or treat this \
                     number as a diagnostic only.",
                    100. * r.quadratic_spread.report()
                ));
            }
            float("rpa_limit", r.rpa_limit)?;
            float("rpa_correction", r.rpa_correction)?;
            float("plasma_frequency", r.plasma_frequency)?;
            float("density", r.density)?;
            float("n_electrons", r.n_electrons)?;
            out.set_item("n_cells", r.scope.n_cells)?;
            float("volume", r.scope.volume)?;
        }
        Report::Kzk(r) => {
            per_cell(r.correction, r.scope)?;
            float("correction", r.correction)?;
            float("xc_infinite", r.xc_infinite)?;
            float("xc_finite", r.xc_finite)?;
            float("length", r.length)?;
            float("volume", r.scope.volume)?;
            out.set_item("n_cells", r.scope.n_cells)?;
            float("n_electrons", r.n_electrons)?;
            float("electrons_below_floor", r.electrons_below_floor)?;
            float("electrons_beyond_gamma_l", r.electrons_beyond_gamma_l)?;
            float("electrons_beyond_gamma", r.electrons_beyond_gamma)?;
            float("correction_beyond_gamma", r.correction_beyond_gamma)?;
            out.set_item("reliable", r.reliable)?;
            if !r.reliable {
                warning = Some(format!(
                    "the KZK correction is outside its domain: {:.3} of the {:.3} electrons sit \
                     where the cell holds fewer than two of their density (r_s above r_s(N = 2)), \
                     and that branch contributes {:+.6} of the {:+.6} Ha. KZK is a functional of \
                     extended systems; treat this number as a diagnostic only.",
                    r.electrons_beyond_gamma.report(),
                    r.n_electrons.report(),
                    r.correction_beyond_gamma.report(),
                    r.correction.report(),
                ));
            }
            float("cubic_deviation", r.cubic_deviation)?;
            out.set_item("rs_range", (r.rs_range.0.report(), r.rs_range.1.report()))?;
        }
    }
    out.set_item("warning", warning)?;
    Ok(out)
}

/// The scheme, the primitive cells, the energy per cell (Hartree) and the shells.
type Request = (Scheme, usize, f64, Option<usize>);

fn crystal<'py, R: MolecularReal + FiniteReal>(
    py: Python<'py>,
    data: &FiniteSizeData<R>,
    model: &Model<R>,
    (scheme, n_cells, energy, shells): Request,
    (one, two): (&Bound<'py, PyAny>, &Bound<'py, PyAny>),
    ctx: &mandacaru_math::Context,
) -> PyResult<Bound<'py, PyDict>>
where
    Complex<R>: numpy::Element,
{
    let rdms = if data.spinors.is_some() {
        // The density matrices of a spin-orbit model are over its spinors, not spin orbitals of
        // spatial ones.
        let n = model.orbital_indices.len();
        let gamma = entries::<R>(one, &[n, n])?;
        let gamma2 = entries::<R>(two, &[n, n, n, n])?;
        let (one, two) = data.spinor_rdms(model, &gamma, &gamma2).map_err(error)?;
        Rdms { one, two }
    } else {
        model_rdms(model, data.m, one, two)?
    };
    let out = crate::cancel::detach_cancellable(py, ctx, || {
        engine::atom_centered(ctx, data, &rdms, scheme, n_cells, shells)
    })?;
    report(py, out, energy)
}

/// The correction of a state of the quantum model `model` of a NAO-AE crystal; `rdm1` and `rdm2`
/// are the spin-orbital density matrices of the state over the model's orbitals.
#[pyfunction]
#[pyo3(signature = (context, data, model, scheme, rdm1, rdm2, n_cells, energy_per_cell, shells = None))]
#[allow(clippy::too_many_arguments)]
fn nao_ae_finite_size<'py>(
    context: PyRef<'_, crate::context::PyContext>,
    py: Python<'py>,
    data: PyRef<'_, PyFiniteSizeData>,
    model: PyRef<'_, PyModel>,
    scheme: &str,
    rdm1: &Bound<'py, PyAny>,
    rdm2: &Bound<'py, PyAny>,
    n_cells: usize,
    energy_per_cell: f64,
    shells: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = &context.inner;
    let request = (
        Scheme::parse(scheme).map_err(error)?,
        n_cells,
        energy_per_cell,
        shells,
    );
    match (&data.held, &model.source) {
        (FiniteSizeHeld::Float64(data), Source::Float64(model)) => {
            crystal(py, data, model, request, (rdm1, rdm2), ctx)
        }
        (FiniteSizeHeld::Float32(data), Source::Float32(model)) => {
            crystal(py, data, model, request, (rdm1, rdm2), ctx)
        }
        _ => Err(PyValueError::new_err(
            "the model and the crystal have different precisions",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn real_space<'py, R: MolecularReal + FiniteReal + Sample>(
    py: Python<'py>,
    integrals: &mandacaru_molecular::MolecularIntegrals<R>,
    state: &mandacaru_molecular::MeanField<R>,
    spinor: bool,
    (scheme, n_cells, energy, shells): Request,
    (one, two): (&Bound<'py, PyAny>, &Bound<'py, PyAny>),
) -> PyResult<Bound<'py, PyDict>>
where
    Complex<R>: numpy::Element,
{
    let m = integrals.lowdin.nrows();
    let (gamma, gamma2) = spin_orbital::<R>(one, two, m)?;
    let coefficients = state
        .coefficients
        .first()
        .ok_or_else(|| PyValueError::new_err("the reference holds no orbitals"))?;
    let (rdms, orbitals) = if spinor {
        let dim = 2 * m;
        if coefficients.nrows() != dim || coefficients.ncols() != dim {
            return Err(PyValueError::new_err(
                "the spinor reference does not match the integrals",
            ));
        }
        let v: Vec<Complex<R>> = (0..dim * dim)
            .map(|k| coefficients[(k / dim, k % dim)])
            .collect();
        let (d, g) = two_body::spinor_spatial_rdms(&gamma, Some(&gamma2), &v, m).map_err(error)?;
        let g = g.ok_or_else(|| PyValueError::new_err("the two-body density matrix is missing"))?;
        (Rdms { one: d, two: g }, None)
    } else {
        let (d, g) = two_body::spatial_rdms(&real_parts(&gamma), Some(&real_parts(&gamma2)), m)
            .map_err(error)?;
        let g = g.ok_or_else(|| PyValueError::new_err("the two-body density matrix is missing"))?;
        if coefficients.nrows() != m || coefficients.ncols() != m {
            return Err(PyValueError::new_err(
                "the reference orbitals do not match the integrals",
            ));
        }
        let v: Vec<R> = (0..m * m)
            .map(|k| coefficients[(k / m, k % m)].re)
            .collect();
        (Rdms { one: d, two: g }, Some(v))
    };
    let out = crate::cancel::detach_cancellable(py, &integrals.context, || {
        engine::supercell(
            integrals,
            orbitals.as_deref(),
            &rdms,
            scheme,
            n_cells,
            shells,
        )
    })?;
    report(py, out, energy)
}

/// The correction of a state on the integrals of a real-space supercell reference; `rdm1` and
/// `rdm2` are its spin-orbital density matrices over the reference's orbitals.
#[pyfunction]
#[pyo3(signature = (reference, spinor, scheme, rdm1, rdm2, n_cells, energy_per_cell, shells = None))]
#[allow(clippy::too_many_arguments)]
fn supercell_finite_size<'py>(
    py: Python<'py>,
    reference: PyRef<'_, PyMeanField>,
    spinor: bool,
    scheme: &str,
    rdm1: &Bound<'py, PyAny>,
    rdm2: &Bound<'py, PyAny>,
    n_cells: usize,
    energy_per_cell: f64,
    shells: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let request = (
        Scheme::parse(scheme).map_err(error)?,
        n_cells,
        energy_per_cell,
        shells,
    );
    match &reference.held {
        Held::Float64(integrals, state) => {
            real_space(py, integrals, state, spinor, request, (rdm1, rdm2))
        }
        Held::Float32(integrals, state) => {
            real_space(py, integrals, state, spinor, request, (rdm1, rdm2))
        }
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFiniteSizeData>()?;
    m.add_function(wrap_pyfunction!(nao_ae_finite_size, m)?)?;
    m.add_function(wrap_pyfunction!(supercell_finite_size, m)?)?;
    Ok(())
}
