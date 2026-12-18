//! The levels of a plane-wave solve as the ASE readouts serve them (`get_eigenvalues`,
//! `get_occupation_numbers`, `get_fermi_level`, `get_ibz_k_points` and the spectrum behind
//! `get_k_point_weights`, `get_number_of_spins` and `get_number_of_bands`).
//!
//! The object owns copies of the solve's arrays in the precision of the solve (a float32 solve
//! answers float32 arrays), in the `(spins, k-points, bands)` layout of the orbital crystal's
//! snapshot, and hands out the row a getter asks for in user units. Python only calls it.
use crate::arrays::error;
use crate::arrays::{array, Array};
use mandacaru_math::units::{self, Quantity};
use mandacaru_periodic::plane_waves::PlaneWaveResult;
use mandacaru_periodic::real::PeriodicReal;
use pyo3::exceptions::{PyIndexError, PyNotImplementedError};
use pyo3::prelude::*;

/// The solve's levels in the precision `R`.
pub(crate) struct Data<R> {
    spins: usize,
    kpoints: usize,
    bands: usize,
    /// `(spins, k-points, bands)`, Hartree.
    eigenvalues: Vec<R>,
    /// `(spins, k-points, bands)`, the level degeneracy included.
    occupations: Vec<R>,
    weights: Vec<R>,
    /// `(k-points, 3)`, fractional.
    fractional: Vec<R>,
    fermi: R,
    refusal: Option<String>,
}

/// The two precisions of a solve.
pub(crate) enum Held {
    Single(Data<f32>),
    Double(Data<f64>),
}

/// A precision a solve runs in.
pub(crate) trait Level: PeriodicReal + Into<f64> + numpy::Element {
    fn hold(data: Data<Self>) -> Held;
}
impl Level for f32 {
    fn hold(data: Data<Self>) -> Held {
        Held::Single(data)
    }
}
impl Level for f64 {
    fn hold(data: Data<Self>) -> Held {
        Held::Double(data)
    }
}

/// The levels of a plane-wave solve: see the module documentation.
#[pyclass(name = "PlaneWaveLevels", module = "mandacaru._native", frozen)]
pub struct PyPlaneWaveLevels {
    held: Held,
}

impl PyPlaneWaveLevels {
    /// The levels of `result` on the k-points `weights` and `fractional` of its setup; `refusal`
    /// says why one spin channel's levels are not served (`None` when they are).
    pub(crate) fn new<R: Level>(
        result: &PlaneWaveResult<R>,
        weights: &[f64],
        fractional: &[[f64; 3]],
        refusal: Option<String>,
    ) -> Self {
        let spins = result.spins.max(1);
        let bands = result.eigenvalues.first().map_or(0, Vec::len);
        Self {
            held: R::hold(Data {
                spins,
                kpoints: result.eigenvalues.len() / spins,
                bands,
                eigenvalues: result.eigenvalues.concat(),
                occupations: result.occupations.concat(),
                weights: weights.iter().map(|&w| R::constant(w)).collect(),
                fractional: fractional
                    .iter()
                    .flatten()
                    .map(|&x| R::constant(x))
                    .collect(),
                fermi: result.fermi,
                refusal,
            }),
        }
    }
}

/// `index` of an axis of `length` entries, a negative one counting from the end as in NumPy.
fn position(index: isize, length: usize, axis: &str) -> PyResult<usize> {
    let shifted = if index < 0 {
        index + length as isize
    } else {
        index
    };
    usize::try_from(shifted)
        .ok()
        .filter(|&i| i < length)
        .ok_or_else(|| {
            PyIndexError::new_err(format!(
                "{axis} {index} is out of range for {length} entries"
            ))
        })
}

impl<R: Level> Data<R> {
    fn require_per_spin(&self) -> PyResult<()> {
        self.refusal.as_ref().map_or(Ok(()), |why| {
            Err(PyNotImplementedError::new_err(why.clone()))
        })
    }

    /// The bands of `spin` at the `kpt`-th k-point of `values`, which a per-spin readout asks for.
    fn row<'a>(&self, values: &'a [R], kpt: isize, spin: isize) -> PyResult<&'a [R]> {
        self.require_per_spin()?;
        let spin = position(spin, self.spins, "spin")?;
        let kpt = position(kpt, self.kpoints, "kpt")?;
        let start = (spin * self.kpoints + kpt) * self.bands;
        Ok(&values[start..start + self.bands])
    }

    fn eigenvalues<'py>(
        &self,
        py: Python<'py>,
        kpt: isize,
        spin: isize,
    ) -> PyResult<Array<'py, R>> {
        let row = self.row(&self.eigenvalues, kpt, spin)?;
        let ev = units::to_user_values(row, Quantity::Energy, false, 1, None).map_err(error)?;
        array(py, &[self.bands], ev)
    }

    fn occupations<'py>(
        &self,
        py: Python<'py>,
        kpt: isize,
        spin: isize,
    ) -> PyResult<Array<'py, R>> {
        array(
            py,
            &[self.bands],
            self.row(&self.occupations, kpt, spin)?.to_vec(),
        )
    }

    fn fermi_level(&self) -> PyResult<f64> {
        let ev = units::to_user_values(&[self.fermi], Quantity::Energy, false, 1, None)
            .map_err(error)?;
        Ok(ev[0].into())
    }

    fn ibz_k_points<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, R>> {
        array(py, &[self.kpoints, 3], self.fractional.clone())
    }

    fn spectrum<'py>(
        &self,
        py: Python<'py>,
        per_spin: Option<&str>,
    ) -> PyResult<(Array<'py, R>, Array<'py, R>)> {
        if per_spin.is_some() {
            self.require_per_spin()?;
        }
        Ok((
            array(
                py,
                &[self.spins, self.kpoints, self.bands],
                self.eigenvalues.clone(),
            )?,
            array(py, &[self.kpoints], self.weights.clone())?,
        ))
    }
}

/// Dispatch a call on the data of the precision the solve ran in.
macro_rules! held {
    ($self:ident, $data:ident => $call:expr) => {
        match &$self.held {
            Held::Single($data) => Ok($call?.into_any()),
            Held::Double($data) => Ok($call?.into_any()),
        }
    };
}

#[pymethods]
impl PyPlaneWaveLevels {
    /// The levels (eV) of `spin` at the `kpt`-th k-point, ascending, in the precision of the
    /// solve. A mesh reduced by operations that exchange the spin channels raises
    /// `NotImplementedError`; an index out of range `IndexError`.
    #[pyo3(signature = (kpt = 0, spin = 0))]
    fn eigenvalues<'py>(
        &self,
        py: Python<'py>,
        kpt: isize,
        spin: isize,
    ) -> PyResult<Bound<'py, PyAny>> {
        held!(self, d => d.eigenvalues(py, kpt, spin))
    }

    /// The occupations of `spin` at the `kpt`-th k-point, the level degeneracy included (two for a
    /// filled level of a run without spin, one for a collinear or spinor run), refused like
    /// `eigenvalues`.
    #[pyo3(signature = (kpt = 0, spin = 0))]
    fn occupations<'py>(
        &self,
        py: Python<'py>,
        kpt: isize,
        spin: isize,
    ) -> PyResult<Bound<'py, PyAny>> {
        held!(self, d => d.occupations(py, kpt, spin))
    }

    /// The Fermi level (eV).
    fn fermi_level(&self) -> PyResult<f64> {
        match &self.held {
            Held::Single(d) => d.fermi_level(),
            Held::Double(d) => d.fermi_level(),
        }
    }

    /// The k-points of the solve (fractional, `(k-points, 3)`).
    fn ibz_k_points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        held!(self, d => d.ibz_k_points(py))
    }

    /// `(eigenvalues, weights)`: the levels in Hartree as `(spins, k-points, bands)` and the k-point
    /// weights (adding up to 1). `per_spin` names a readout that follows one spin channel, which a
    /// mesh reduced by operations that exchange the channels refuses.
    #[pyo3(signature = (per_spin = None))]
    fn spectrum<'py>(
        &self,
        py: Python<'py>,
        per_spin: Option<&str>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        match &self.held {
            Held::Single(d) => d
                .spectrum(py, per_spin)
                .map(|(a, b)| (a.into_any(), b.into_any())),
            Held::Double(d) => d
                .spectrum(py, per_spin)
                .map(|(a, b)| (a.into_any(), b.into_any())),
        }
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPlaneWaveLevels>()?;
    Ok(())
}
