//! Unit-conversion bindings (`mandacaru_math::units`).
use crate::arrays::error;
use mandacaru_math::units;
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// `values` (a float, a float64 array or a complex128 array, atomic units) in user units: `quantity` is `energy`,
/// `length`, `force`, `gradient_to_force`, `stress`, `area` or `inverse_energy`; `atomic_units` keeps atomic units; `cells`
/// divides a supercell value per primitive cell; `plus` (user units, the shape of `values`) is
/// added after the conversion; `total` sums `values` first and returns one float
/// (`units::to_user_values`, `units::to_user_total`). A complex array converts its real and
/// imaginary parts alike (the conversions are linear), without `plus` or `total`.
#[pyfunction]
#[pyo3(signature=(values, quantity, atomic_units=false, cells=1, total=false, plus=None))]
pub fn to_user_units<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    quantity: &str,
    atomic_units: bool,
    cells: u64,
    total: bool,
    plus: Option<PyReadonlyArrayDyn<'py, f64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let quantity = units::Quantity::parse(quantity).map_err(error)?;
    let plus: Option<Vec<f64>> = plus.map(|p| p.as_array().iter().copied().collect());
    if let Ok(value) = values.extract::<f64>() {
        let out = units::to_user_values(&[value], quantity, atomic_units, cells, plus.as_deref())
            .map_err(error)?;
        return Ok(out[0].into_pyobject(py)?.into_any());
    }
    if let Ok(complex) = values.extract::<PyReadonlyArrayDyn<'py, numpy::Complex64>>() {
        if plus.is_some() || total {
            return Err(error(mandacaru_math::Error::Invalid(
                "a complex array converts without plus or total".into(),
            )));
        }
        let data: Vec<numpy::Complex64> = complex.as_array().iter().copied().collect();
        let part = |f: fn(&numpy::Complex64) -> f64| {
            units::to_user_values(
                &data.iter().map(f).collect::<Vec<_>>(),
                quantity,
                atomic_units,
                cells,
                None,
            )
        };
        let (re, im) = (
            part(|z| z.re).map_err(error)?,
            part(|z| z.im).map_err(error)?,
        );
        let out: Vec<numpy::Complex64> = re
            .iter()
            .zip(&im)
            .map(|(&r, &i)| numpy::Complex64::new(r, i))
            .collect();
        let result: Bound<'py, PyArrayDyn<numpy::Complex64>> =
            out.into_pyarray(py).reshape(complex.shape().to_vec())?;
        return Ok(result.into_any());
    }
    let array: PyReadonlyArrayDyn<'py, f64> = values.extract()?;
    let data = array.as_array().iter().copied().collect::<Vec<_>>();
    if total {
        let sum = units::to_user_total(&data, quantity, atomic_units, cells).map_err(error)?;
        return Ok(sum.into_pyobject(py)?.into_any());
    }
    let shape = array.shape().to_vec();
    let out = units::to_user_values(&data, quantity, atomic_units, cells, plus.as_deref())
        .map_err(error)?;
    let result: Bound<'py, PyArrayDyn<f64>> = out.into_pyarray(py).reshape(shape)?;
    Ok(result.into_any())
}

/// Apply `conversion` to a float, a complex, or a float64 / complex128 array (a complex value
/// part by part), returning the same kind.
fn convert_any<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    conversion: units::EnergyConversion,
) -> PyResult<Bound<'py, PyAny>> {
    use mandacaru_math::C64;
    if let Ok(value) = values.extract::<f64>() {
        return Ok(conversion.apply(value).into_pyobject(py)?.into_any());
    }
    if let Ok(value) = values.cast::<pyo3::types::PyComplex>() {
        return Ok(pyo3::types::PyComplex::from_doubles(
            py,
            conversion.apply(value.real()),
            conversion.apply(value.imag()),
        )
        .into_any());
    }
    if let Ok(array) = values.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        let shape = array.shape().to_vec();
        let out: Vec<f64> = array
            .as_array()
            .iter()
            .map(|&v| conversion.apply(v))
            .collect();
        let result: Bound<'py, PyArrayDyn<f64>> = out.into_pyarray(py).reshape(shape)?;
        return Ok(result.into_any());
    }
    let array: PyReadonlyArrayDyn<'py, C64> = values.extract()?;
    let shape = array.shape().to_vec();
    let out: Vec<C64> = array
        .as_array()
        .iter()
        .map(|v| C64::new(conversion.apply(v.re), conversion.apply(v.im)))
        .collect();
    let result: Bound<'py, PyArrayDyn<C64>> = out.into_pyarray(py).reshape(shape)?;
    Ok(result.into_any())
}

/// An energy in Hartree (float, complex or array) in `unit` (`units::energy_factor`).
#[pyfunction]
pub fn energy_from_hartree<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    unit: &str,
) -> PyResult<Bound<'py, PyAny>> {
    convert_any(
        py,
        values,
        units::EnergyConversion::FromHartree(units::energy_factor(unit).map_err(error)?),
    )
}

/// An energy in `unit` (float, complex or array) in Hartree.
#[pyfunction]
pub fn energy_to_hartree<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    unit: &str,
) -> PyResult<Bound<'py, PyAny>> {
    convert_any(
        py,
        values,
        units::EnergyConversion::ToHartree(units::energy_factor(unit).map_err(error)?),
    )
}

/// An energy from `from_unit` to `to_unit` (the value itself when the units agree).
#[pyfunction]
pub fn convert_energy<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    from_unit: &str,
    to_unit: &str,
) -> PyResult<Bound<'py, PyAny>> {
    convert_any(
        py,
        values,
        units::EnergyConversion::between(from_unit, to_unit).map_err(error)?,
    )
}

/// A length in `unit` (float or array) in Bohr (`units::length_factor_to_bohr`).
#[pyfunction]
pub fn length_to_bohr<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    unit: &str,
) -> PyResult<Bound<'py, PyAny>> {
    convert_any(
        py,
        values,
        units::EnergyConversion::FromHartree(units::length_factor_to_bohr(unit).map_err(error)?),
    )
}

/// The Hartree-to-`unit` factor of an accepted energy spelling (`units::energy_factor`).
#[pyfunction]
pub fn energy_unit_factor(unit: &str) -> PyResult<f64> {
    units::energy_factor(unit).map_err(error)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(to_user_units, m)?)?;
    m.add_function(wrap_pyfunction!(energy_from_hartree, m)?)?;
    m.add_function(wrap_pyfunction!(energy_to_hartree, m)?)?;
    m.add_function(wrap_pyfunction!(convert_energy, m)?)?;
    m.add_function(wrap_pyfunction!(length_to_bohr, m)?)?;
    m.add_function(wrap_pyfunction!(energy_unit_factor, m)?)?;
    Ok(())
}
