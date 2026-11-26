//! Bindings of the PAW compensation multipoles the interface reads (the smooth waves, the radial
//! moments, the projector basis transform). Arrays are copied in and returned owned; the work is
//! in `mandacaru_paw`.
use super::{array, copy, error, Array, PyContext};
use mandacaru_paw::{
    multipole_pairs as pairs, multipole_pairs::pair_cut, multipole_pairs::ChannelWaves,
    multipole_pairs::Pair,
};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;

#[pyfunction]
fn paw_smooth_waves<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    l: usize,
    r: PyReadonlyArray1<'py, f64>,
    r_cut: f64,
    ae: PyReadonlyArray2<'py, f64>,
    coefficients: PyReadonlyArray2<'py, f64>,
    wavevectors: PyReadonlyArray2<'py, f64>,
) -> PyResult<Array<'py, f64>> {
    let waves = ae.shape()[0];
    let (r, _a) = copy(&context.inner, &r)?;
    let (ae, _b) = copy(&context.inner, &ae)?;
    let (coefficients, _c) = copy(&context.inner, &coefficients)?;
    let (wavevectors, _d) = copy(&context.inner, &wavevectors)?;
    let out = py
        .detach(|| {
            pairs::smooth_waves(
                &r,
                &ChannelWaves {
                    l,
                    r_cut,
                    ae: &ae,
                    coefficients: &coefficients,
                    wavevectors: &wavevectors,
                    waves,
                },
            )
        })
        .map_err(error)?;
    array(py, &[waves, r.len()], out)
}

#[pyfunction]
fn paw_radial_moments<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    l: usize,
    r: PyReadonlyArray1<'py, f64>,
    r_cut1: f64,
    r_cut2: f64,
    ae1: PyReadonlyArray2<'py, f64>,
    smooth1: PyReadonlyArray2<'py, f64>,
    ae2: PyReadonlyArray2<'py, f64>,
    smooth2: PyReadonlyArray2<'py, f64>,
) -> PyResult<Array<'py, f64>> {
    let waves = [ae1.shape()[0], ae2.shape()[0]];
    let (r, _a) = copy(&context.inner, &r)?;
    let (ae1, _b) = copy(&context.inner, &ae1)?;
    let (s1, _c) = copy(&context.inner, &smooth1)?;
    let (ae2, _d) = copy(&context.inner, &ae2)?;
    let (s2, _e) = copy(&context.inner, &smooth2)?;
    let out = py
        .detach(|| {
            pairs::radial_moments(
                &Pair {
                    r: &r,
                    r_cut: pair_cut(r_cut1, r_cut2),
                    ae: [&ae1, &ae2],
                    smooth: [&s1, &s2],
                    waves,
                },
                l,
            )
        })
        .map_err(error)?;
    array(py, &[waves[0], waves[1]], out)
}

#[pyfunction]
fn paw_projector_basis_transform<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    vanderbilt: PyReadonlyArray2<'py, f64>,
    coupling: PyReadonlyArray2<'py, f64>,
    overlap: PyReadonlyArray2<'py, f64>,
    basis: &str,
) -> PyResult<(Array<'py, f64>, Array<'py, f64>)> {
    let n = vanderbilt.shape()[0];
    if vanderbilt.shape() != [n, n] || coupling.shape() != [n, n] || overlap.shape() != [n, n] {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "projector matrices must be square and have the same shape",
        ));
    }
    let (v, _a) = copy(&context.inner, &vanderbilt)?;
    let (c, _b) = copy(&context.inner, &coupling)?;
    let (o, _c) = copy(&context.inner, &overlap)?;
    let (d_raw, q_raw) = py
        .detach(|| mandacaru_paw::basis_blocks::projector_basis_transform(&v, &c, &o, n, basis))
        .map_err(error)?;
    Ok((array(py, &[n, n], d_raw)?, array(py, &[n, n], q_raw)?))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(paw_smooth_waves, m)?)?;
    m.add_function(wrap_pyfunction!(paw_radial_moments, m)?)?;
    m.add_function(wrap_pyfunction!(paw_projector_basis_transform, m)?)?;
    Ok(())
}
