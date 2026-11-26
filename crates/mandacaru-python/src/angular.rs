//! Bindings of the angular tables the interface reads (`math::derived::magnetic_numbers`).
use mandacaru_math::derived;
use pyo3::prelude::*;

/// The magnetic quantum numbers `-l, ..., l` (`derived::magnetic_numbers`).
#[pyfunction]
fn magnetic_numbers(l: usize) -> Vec<i32> {
    derived::magnetic_numbers(l)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(magnetic_numbers, m)?)?;
    Ok(())
}
