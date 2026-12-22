//! Bindings of the Fourier filter of a radial basis function. Arrays are copied in
//! and returned owned; the numerics are in `mandacaru_basis::filter`.
use super::{array, copy, error, Array, PyContext};
use mandacaru_basis::{filter, filter::Method, filter::Options};
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

type FilterReportTuple = (f64, f64, f64, f64, bool, f64, f64, Option<f64>);

/// `(filtered, report)`: the table with the content above `k_c` removed and
/// `(residual_before, residual_after, support_radius, mask_radius, masked,
/// norm_kept, max_change, norm_loss_percent)`; the last is the percentage of the norm the filter
/// removed when that is over `filter::WEIGHT_WARN`, else `None`. A `None` option takes the
/// engine's default.
#[pyfunction]
#[pyo3(signature = (context, r, values, l, k_c, method=None, rolloff=None, oversample=None, renormalize=true, switch_margin=None))]
fn radial_filter<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    r: PyReadonlyArray1<'py, f64>,
    values: PyReadonlyArray1<'py, f64>,
    l: usize,
    k_c: f64,
    method: Option<&str>,
    rolloff: Option<f64>,
    oversample: Option<usize>,
    renormalize: bool,
    switch_margin: Option<f64>,
) -> PyResult<(Array<'py, f64>, FilterReportTuple)> {
    let ctx = context.inner.clone();
    let defaults = Options::default();
    let options = Options {
        method: match method {
            Some(name) => Method::parse(name).map_err(error)?,
            None => defaults.method,
        },
        rolloff: rolloff.unwrap_or(defaults.rolloff),
        oversample: oversample.unwrap_or(defaults.oversample),
        renormalize,
        switch_margin: switch_margin.unwrap_or(defaults.switch_margin),
    };
    let (r, _a) = copy(&ctx, &r)?;
    let (values, _b) = copy(&ctx, &values)?;
    let (filtered, report) = py
        .detach(|| filter::filter(&ctx, &r, &values, l, k_c, &options))
        .map_err(error)?;
    let report = (
        report.residual_before,
        report.residual_after,
        report.support_radius,
        report.mask_radius,
        report.masked,
        report.norm_kept,
        report.max_change,
        report.norm_loss_percent(),
    );
    Ok((array(py, &[filtered.len()], filtered)?, report))
}

/// Resolve a radial-filter cutoff wavevector in 1/Bohr: either from an explicit kinetic energy
/// `energy_ev` (`sqrt(2 E)`) or from a grid spacing `spacing_bohr` (`NYQUIST_FRACTION * pi / h`).
#[pyfunction]
#[pyo3(signature = (*, energy_ev=None, spacing_bohr=None))]
fn filter_cutoff_wavevector(energy_ev: Option<f64>, spacing_bohr: Option<f64>) -> PyResult<f64> {
    match (energy_ev, spacing_bohr) {
        (Some(e), None) => mandacaru_math::derived::free_wavevector(e).map_err(error),
        (None, Some(h)) => {
            mandacaru_math::derived::nyquist_wavevector(filter::NYQUIST_FRACTION, h).map_err(error)
        }
        _ => Err(error(mandacaru_math::Error::Invalid(
            "pass exactly one of energy_ev or spacing_bohr".into(),
        ))),
    }
}

/// `(cutoff, capped, clearly_coarser)` of the default filter cutoff on a grid whose coarsest step
/// is `spacing_bohr` (`filter::default_cutoff`): the Nyquist cutoff of the default grid, capped by
/// the grid in use.
#[pyfunction]
fn default_filter_cutoff(spacing_bohr: f64) -> PyResult<(f64, bool, bool)> {
    let d = filter::default_cutoff(spacing_bohr).map_err(error)?;
    Ok((d.k_c, d.capped, d.clearly_coarser))
}

/// `(cutoff, request_cutoff, capped, clearly_coarser)` of a normalized `filter_cutoff` option that is on
/// (`True` for `"auto"`, `"default"`, or an energy in eV) on a grid whose coarsest step is
/// `spacing_bohr` (`filter::resolve`): `request_cutoff` is `None` when the cutoff follows the grid.
#[pyfunction]
#[pyo3(signature = (spec, spacing_bohr=None))]
fn filter_resolution(
    spec: &Bound<'_, PyAny>,
    spacing_bohr: Option<f64>,
) -> PyResult<(f64, Option<f64>, bool, bool)> {
    let spec = if let Ok(text) = spec.extract::<String>() {
        match text.as_str() {
            "default" => filter::Spec::Default,
            _ => {
                return Err(error(mandacaru_math::Error::Invalid(format!(
                    "unknown filter option {text:?}"
                ))))
            }
        }
    } else if spec.is_instance_of::<pyo3::types::PyBool>() {
        filter::Spec::Auto
    } else {
        filter::Spec::EnergyEv(spec.extract::<f64>()?)
    };
    let r = filter::resolve(spec, spacing_bohr).map_err(error)?;
    Ok((r.k_c, r.request, r.capped, r.clearly_coarser))
}

/// `k^2 / 2` in eV for `k` in 1/Bohr (`derived::free_energy_ev`).
#[pyfunction]
fn free_energy_ev(k: f64) -> PyResult<f64> {
    mandacaru_math::derived::free_energy_ev(k).map_err(error)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The filter methods, the default first: one definition, in Rust.
    m.add("RADIAL_FILTER_METHODS", Method::NAMES.to_vec())?;
    m.add_function(wrap_pyfunction!(radial_filter, m)?)?;
    m.add_function(wrap_pyfunction!(filter_cutoff_wavevector, m)?)?;
    m.add(
        "DEFAULT_FILTER_SPACING_ANGSTROM",
        filter::DEFAULT_SPACING_ANGSTROM,
    )?;
    m.add_function(wrap_pyfunction!(default_filter_cutoff, m)?)?;
    m.add_function(wrap_pyfunction!(filter_resolution, m)?)?;
    m.add_function(wrap_pyfunction!(free_energy_ev, m)?)?;
    Ok(())
}
