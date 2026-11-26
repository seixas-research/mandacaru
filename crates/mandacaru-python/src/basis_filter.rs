//! Bindings of the Fourier filter of a radial basis function. Arrays are copied in
//! and returned owned; the numerics are in `mandacaru_basis::filter`.
use super::{array, copy, error, Array, PyContext};
use mandacaru_basis::{filter, filter::Method, filter::Options};
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

/// `(filtered, report)`: the table with the content above `k_c` removed and
/// `(residual_before, residual_after, support_radius, mask_radius, masked,
/// norm_kept, max_change, norm_loss_percent)`; the last is the percentage of the norm the filter
/// removed when that is over `filter::WEIGHT_WARN`, else `None`. A `None` option takes the
/// engine's default.
#[pyfunction]
#[pyo3(signature = (context, r, values, l, k_c, method=None, rolloff=None, oversample=None, renormalize=true, switch_margin=None))]
#[allow(clippy::type_complexity)]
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
) -> PyResult<(
    Array<'py, f64>,
    (f64, f64, f64, f64, bool, f64, f64, Option<f64>),
)> {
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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The filter methods, the default first: one definition, in Rust.
    m.add("RADIAL_FILTER_METHODS", Method::NAMES.to_vec())?;
    m.add_function(wrap_pyfunction!(radial_filter, m)?)?;
    Ok(())
}
