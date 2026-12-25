//! Input validation and owned NumPy transfers; no scientific computation.
use mandacaru_math::{product, Buffer, Context, Error, Reservation};
use numpy::{
    ndarray::{ArrayD, Dimension, IxDyn},
    Complex64, IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArray, PyUntypedArrayMethods,
};
use pyo3::{
    exceptions::{
        PyKeyboardInterrupt, PyMemoryError, PyNotImplementedError, PyOverflowError, PyRuntimeError,
        PyValueError,
    },
    prelude::*,
};
pub(crate) type Array<'py, T> = Bound<'py, PyArrayDyn<T>>;
/// A Hessian a caller passes in: a two-dimensional `float64` or `float32` array (the dtype a
/// Hessian leaves a run of that precision in), copied row-major as `f64` (a `float32` widens
/// exactly; the run rounds it once into its own type).
pub(crate) fn hessian_in(hessian: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
    use numpy::PyReadonlyArray2;
    hessian
        .map(|h| {
            if let Ok(a) = h.extract::<PyReadonlyArray2<'_, f64>>() {
                return Ok(a.as_array().iter().copied().collect());
            }
            let a = h.extract::<PyReadonlyArray2<'_, f32>>().map_err(|_| {
                pyo3::exceptions::PyTypeError::new_err(
                    "a Hessian is a two-dimensional float64 or float32 array",
                )
            })?;
            Ok(a.as_array().iter().map(|&v| f64::from(v)).collect())
        })
        .transpose()
}
pub(crate) type NativeComplex = mandacaru_math::Complex64;
pub(crate) fn error(error: Error) -> PyErr {
    match error {
        Error::Invalid(_) => PyValueError::new_err(error.to_string()),
        Error::Unsupported(_) => PyNotImplementedError::new_err(error.to_string()),
        Error::Overflow => PyOverflowError::new_err(error.to_string()),
        Error::Budget { .. } | Error::Allocation | Error::LayoutBudget(_) => {
            PyMemoryError::new_err(error.to_string())
        }
        Error::Kernel(_) | Error::Interrupted(_) => PyRuntimeError::new_err(error.to_string()),
        Error::Cancelled => PyKeyboardInterrupt::new_err(""),
    }
}

pub(crate) fn array<'py, T: numpy::Element>(
    py: Python<'py>,
    shape: &[usize],
    data: Vec<T>,
) -> PyResult<Array<'py, T>> {
    Ok(ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py))
}

pub(crate) fn layout<T: numpy::Element, D: Dimension>(
    input: &PyReadonlyArray<'_, T, D>,
) -> PyResult<()> {
    if !input.is_c_contiguous() || (input.data() as usize) % std::mem::align_of::<T>() != 0 {
        return Err(PyValueError::new_err(
            "array must be aligned and C-contiguous",
        ));
    }
    Ok(())
}

pub(crate) fn copy<T: numpy::Element + Copy, D: Dimension>(
    ctx: &Context,
    input: &PyReadonlyArray<'_, T, D>,
) -> PyResult<(Vec<T>, Reservation)> {
    layout(input)?;
    let reservation = ctx
        .reserve(product(&[input.len(), std::mem::size_of::<T>()]).map_err(error)?)
        .map_err(error)?;
    Ok((input.as_slice()?.to_vec(), reservation))
}

pub(crate) fn complex<D: Dimension>(
    ctx: &Context,
    input: &PyReadonlyArray<'_, Complex64, D>,
) -> PyResult<(Vec<NativeComplex>, Reservation)> {
    layout(input)?;
    let reservation = ctx
        .reserve(product(&[input.len(), 16]).map_err(error)?)
        .map_err(error)?;
    Ok((
        input
            .as_slice()?
            .iter()
            .map(|v| NativeComplex::new(v.re, v.im))
            .collect(),
        reservation,
    ))
}

pub(crate) fn complex_array<'py>(
    py: Python<'py>,
    shape: &[usize],
    data: &Buffer<NativeComplex>,
) -> PyResult<Array<'py, Complex64>> {
    array(
        py,
        shape,
        data.as_slice()
            .iter()
            .map(|v| Complex64::new(v.re, v.im))
            .collect(),
    )
}

pub(crate) fn partial_charges_dict<'py>(
    py: Python<'py>,
    out: mandacaru_math::partial_charges::PartialCharges,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let n = out.charges.len();
    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("method", out.method)?;
    dict.set_item("charges", array(py, &[n], out.charges)?)?;
    dict.set_item("populations", array(py, &[n], out.populations)?)?;
    dict.set_item("total_electrons", out.total_electrons)?;
    dict.set_item("net_charge", out.net_charge)?;
    dict.set_item("grid_electrons", out.grid_electrons)?;
    dict.set_item("augmentation", array(py, &[n], out.augmentation)?)?;
    dict.set_item("interpolated", out.interpolated)?;
    match out.magnetic_moments {
        Some(m) => dict.set_item("magnetic_moments", array(py, &[n], m)?)?,
        None => dict.set_item("magnetic_moments", py.None())?,
    }
    Ok(dict)
}
