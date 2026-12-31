//! Unit-conversion bindings (`mandacaru_math::units`).
use crate::arrays::error;
use mandacaru_math::{units, Real};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;

/// `values` (a float, or a float32/float64/complex64/complex128 array, atomic units) in user
/// units: `quantity` is `energy`, `length`, `force`, `gradient_to_force`, `stress`, `area` or
/// `inverse_energy`; `atomic_units` keeps atomic units; `cells` divides a supercell value per
/// primitive cell; `plus` (user units, the shape and dtype of `values`) is added after the
/// conversion; `total` sums `values` first and returns one float (`units::to_user_values`,
/// `units::to_user_total`). The conversion is made in the precision of the array, which it keeps:
/// a float32 array stays float32. A complex array converts its real and imaginary parts alike
/// (the conversions are linear), without `plus` or `total`.
#[pyfunction]
#[pyo3(signature=(values, quantity, atomic_units=false, cells=1, total=false, plus=None, voigt=false))]
pub fn to_user_units<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    quantity: &str,
    atomic_units: bool,
    cells: u64,
    total: bool,
    plus: Option<&Bound<'py, PyAny>>,
    voigt: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let quantity = units::Quantity::parse(quantity).map_err(error)?;
    let request = Request {
        quantity,
        atomic: atomic_units,
        cells,
        total,
        plus,
        voigt,
    };
    if let Ok(value) = values.extract::<f64>() {
        if voigt {
            return Err(error(mandacaru_math::Error::Invalid(
                "voigt=True requires a 3x3 or 6-element stress array".into(),
            )));
        }
        let plus: Option<Vec<f64>> = plus
            .map(|p| {
                p.extract::<PyReadonlyArrayDyn<'py, f64>>()
                    .map(|a| a.as_array().iter().copied().collect())
            })
            .transpose()?;
        let out = units::to_user_values(&[value], quantity, atomic_units, cells, plus.as_deref())
            .map_err(error)?;
        return Ok(out[0].into_pyobject(py)?.into_any());
    }
    if let Ok(array) = values.extract::<PyReadonlyArrayDyn<'py, numpy::Complex64>>() {
        return request.complex(py, array);
    }
    if let Ok(array) = values.extract::<PyReadonlyArrayDyn<'py, numpy::Complex32>>() {
        return request.complex(py, array);
    }
    if let Ok(array) = values.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        return request.real(py, array);
    }
    request.real(py, values.extract::<PyReadonlyArrayDyn<'py, f32>>()?)
}

/// What `to_user_units` was asked, apart from the values.
struct Request<'a, 'py> {
    quantity: units::Quantity,
    atomic: bool,
    cells: u64,
    total: bool,
    plus: Option<&'a Bound<'py, PyAny>>,
    voigt: bool,
}

fn expand_stress_3x3<T: Real>(
    data: &[T],
    shape: &[usize],
) -> Result<Vec<T>, mandacaru_math::Error> {
    if shape == [3, 3] && data.len() == 9 {
        return Ok(data.to_vec());
    }
    if shape == [6] && data.len() == 6 {
        // ASE Voigt order: [xx, yy, zz, yz, xz, xy]
        let (xx, yy, zz, yz, xz, xy) = (data[0], data[1], data[2], data[3], data[4], data[5]);
        return Ok(vec![xx, xy, xz, xy, yy, yz, xz, yz, zz]);
    }
    Err(mandacaru_math::Error::Invalid(format!(
        "stress tensor must have shape (3, 3) or (6,), got {shape:?}"
    )))
}

impl<'py> Request<'_, 'py> {
    /// A real array converted in its own precision `T`.
    fn real<T: Real + numpy::Element>(
        &self,
        py: Python<'py>,
        array: PyReadonlyArrayDyn<'py, T>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let raw_data = array.as_array().iter().copied().collect::<Vec<T>>();
        if self.total {
            let sum = units::to_user_total(&raw_data, self.quantity, self.atomic, self.cells)
                .map_err(error)?;
            return Ok(sum.report().into_pyobject(py)?.into_any());
        }
        let is_stress_pack = self.quantity == units::Quantity::Stress
            && (self.voigt || (array.shape() == [6] && self.plus.is_some()));
        let (data, out_shape) = if is_stress_pack
            || (self.quantity == units::Quantity::Stress && array.shape() == [6])
        {
            (
                expand_stress_3x3(&raw_data, array.shape()).map_err(error)?,
                vec![3, 3],
            )
        } else {
            (raw_data, array.shape().to_vec())
        };
        let plus: Option<Vec<T>> = self
            .plus
            .map(|p| -> PyResult<Vec<T>> {
                let arr = p.extract::<PyReadonlyArrayDyn<'py, T>>()?;
                let v: Vec<T> = arr.as_array().iter().copied().collect();
                if self.quantity == units::Quantity::Stress
                    && arr.shape() == [6]
                    && out_shape == [3, 3]
                {
                    expand_stress_3x3(&v, arr.shape()).map_err(error)
                } else {
                    Ok(v)
                }
            })
            .transpose()?;
        let out = units::to_user_values(
            &data,
            self.quantity,
            self.atomic,
            self.cells,
            plus.as_deref(),
        )
        .map_err(error)?;
        if self.voigt {
            if self.quantity != units::Quantity::Stress || out.len() != 9 {
                return Err(error(mandacaru_math::Error::Invalid(
                    "voigt=True is only valid for a 3x3 or 6-element stress tensor".into(),
                )));
            }
            let packed = vec![out[0], out[4], out[8], out[5], out[2], out[1]];
            let result: Bound<'py, PyArrayDyn<T>> = packed.into_pyarray(py).reshape(vec![6])?;
            return Ok(result.into_any());
        }
        let result: Bound<'py, PyArrayDyn<T>> = out.into_pyarray(py).reshape(out_shape)?;
        Ok(result.into_any())
    }
    /// A complex array converted in its own precision `T`, part by part.
    fn complex<T: Real>(
        &self,
        py: Python<'py>,
        array: PyReadonlyArrayDyn<'py, num_complex::Complex<T>>,
    ) -> PyResult<Bound<'py, PyAny>>
    where
        num_complex::Complex<T>: numpy::Element,
    {
        if self.plus.is_some() || self.total {
            return Err(error(mandacaru_math::Error::Invalid(
                "a complex array converts without plus or total".into(),
            )));
        }
        let data: Vec<num_complex::Complex<T>> = array.as_array().iter().copied().collect();
        let part = |f: fn(&num_complex::Complex<T>) -> T| {
            units::to_user_values(
                &data.iter().map(f).collect::<Vec<_>>(),
                self.quantity,
                self.atomic,
                self.cells,
                None,
            )
        };
        let (re, im) = (
            part(|z| z.re).map_err(error)?,
            part(|z| z.im).map_err(error)?,
        );
        let out: Vec<num_complex::Complex<T>> = re
            .iter()
            .zip(&im)
            .map(|(&r, &i)| num_complex::Complex::new(r, i))
            .collect();
        let result: Bound<'py, PyArrayDyn<num_complex::Complex<T>>> =
            out.into_pyarray(py).reshape(array.shape().to_vec())?;
        Ok(result.into_any())
    }
}

/// Apply `conversion` to a float, a complex, or a float32/float64/complex64/complex128 array (a
/// complex value part by part), returning the same kind, in the precision of the array.
fn convert_any<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    conversion: units::EnergyConversion,
) -> PyResult<Bound<'py, PyAny>> {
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
        return converted(py, array, conversion);
    }
    if let Ok(array) = values.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        return converted(py, array, conversion);
    }
    if let Ok(array) = values.extract::<PyReadonlyArrayDyn<'py, numpy::Complex32>>() {
        return converted_complex(py, array, conversion);
    }
    converted_complex(
        py,
        values.extract::<PyReadonlyArrayDyn<'py, numpy::Complex64>>()?,
        conversion,
    )
}

/// A real array under `conversion`, in its own precision.
fn converted<'py, T: Real + numpy::Element>(
    py: Python<'py>,
    array: PyReadonlyArrayDyn<'py, T>,
    conversion: units::EnergyConversion,
) -> PyResult<Bound<'py, PyAny>> {
    let out: Vec<T> = array
        .as_array()
        .iter()
        .map(|&v| conversion.apply(v))
        .collect();
    let result: Bound<'py, PyArrayDyn<T>> = out.into_pyarray(py).reshape(array.shape().to_vec())?;
    Ok(result.into_any())
}

/// A complex array under `conversion`, in its own precision.
fn converted_complex<'py, T: Real>(
    py: Python<'py>,
    array: PyReadonlyArrayDyn<'py, num_complex::Complex<T>>,
    conversion: units::EnergyConversion,
) -> PyResult<Bound<'py, PyAny>>
where
    num_complex::Complex<T>: numpy::Element,
{
    let out: Vec<num_complex::Complex<T>> = array
        .as_array()
        .iter()
        .map(|v| num_complex::Complex::new(conversion.apply(v.re), conversion.apply(v.im)))
        .collect();
    let result: Bound<'py, PyArrayDyn<num_complex::Complex<T>>> =
        out.into_pyarray(py).reshape(array.shape().to_vec())?;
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
