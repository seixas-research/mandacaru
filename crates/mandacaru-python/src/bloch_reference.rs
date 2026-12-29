//! The reference of the Bloch views as Python holds it: the one a `NAO-AE` crystal hands out with
//! its model, or the one formed from a supercell mean field on the molecular integrals.
use crate::arrays::error;
use crate::molecular::{Held, PyMeanField};
use mandacaru_math::Real;
use mandacaru_molecular::periodic::BlochReference;
use pyo3::prelude::*;
use std::sync::Arc;

/// A reference at the precision of its calculation.
#[derive(Clone)]
pub(crate) enum ReferenceHeld {
    Float64(Arc<BlochReference<f64>>),
    Float32(Arc<BlochReference<f32>>),
}

impl ReferenceHeld {
    pub(crate) fn context(&self) -> &mandacaru_math::Context {
        match self {
            Self::Float64(r) => &r.context,
            Self::Float32(r) => &r.context,
        }
    }
}

/// What the unfolded bands and the spectral function read of a crystal's supercell solution.
#[pyclass(name = "BlochReference", frozen)]
pub struct PyBlochReference {
    pub(crate) held: ReferenceHeld,
}

#[pymethods]
impl PyBlochReference {
    /// The highest occupied level of the supercell solution in eV.
    fn highest_occupied_ev(&self) -> PyResult<f64> {
        let hartree = match &self.held {
            ReferenceHeld::Float64(r) => r.highest_occupied,
            ReferenceHeld::Float32(r) => r.highest_occupied.map(|e| e.report()),
        }
        .ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("the reference has no occupied level")
        })?;
        Ok(hartree * mandacaru_math::units::HARTREE_TO_EV)
    }
}

/// The reference of `source`: a `BlochReference` or the mean field of a periodic supercell.
pub(crate) fn reference_of(source: &Bound<'_, PyAny>) -> PyResult<ReferenceHeld> {
    if let Ok(reference) = source.cast::<PyBlochReference>() {
        return Ok(reference.get().held.clone());
    }
    let mean_field = source.cast::<PyMeanField>()?.borrow();
    Ok(match &mean_field.held {
        Held::Float64(integrals, state) => ReferenceHeld::Float64(Arc::new(
            BlochReference::from_molecular(integrals, state).map_err(error)?,
        )),
        Held::Float32(integrals, state) => ReferenceHeld::Float32(Arc::new(
            BlochReference::from_molecular(integrals, state).map_err(error)?,
        )),
    })
}
