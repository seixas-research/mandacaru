//! A crystal split over the ranks of a group, as the interface sees it.
//!
//! On a group of more than one rank a crystal is built, solved and differentiated by
//! `mandacaru_periodic::{Distributed, SharedState}`: each rank holds the matrices and the bands of
//! its own k-points, and everything every rank holds alike (the energies, the eigenvalues and
//! occupations of every point, the density, the forces and the stress) equals one process bit for
//! bit. These types are not [`PyCrystal`](super::periodic::PyCrystal) and
//! [`PyPeriodicResult`](super::periodic::PyPeriodicResult): a whole crystal's views (the bands
//! of every point, the density of states, the localization, the optics) visit every k-point, and a
//! rank has only its share. They offer the energy, the replicated numbers of the run, the forces
//! and the stress, and any other name raises, by name, instead of computing another crystal.

use super::periodic::{PyCrystal, PyPeriodicResult};
use super::{array, error, group, Array};
use mandacaru_periodic::setup::PeriodicSetup;
use mandacaru_periodic::solver::Iteration;
use mandacaru_periodic::{Crystal, Distributed, Options, SharedState};
use pyo3::exceptions::{PyAttributeError, PyNotImplementedError};
use pyo3::{prelude::*, types::PyDict};
use std::sync::{Arc, OnceLock};

/// What a crystal split over ranks refuses, by the name asked for.
fn refuse(what: &str, ranks: usize) -> PyErr {
    PyNotImplementedError::new_err(format!(
        "`{what}` is not available on a crystal split over {ranks} ranks: each rank holds the \
         bands of its own k-points only. A group of ranks runs the self-consistent field, its \
         energies, the forces and the stress; launch one process for the rest"
    ))
}

/// The crystal one rank of a group built: its share of the k-points.
#[pyclass(name = "DistributedProblem", module = "mandacaru._native", frozen)]
pub struct PyDistributedCrystal {
    pub(crate) inner: Arc<Distributed>,
    /// The setup the share was built from, which every rank holds alike.
    pub(crate) setup: Arc<PeriodicSetup>,
}

impl PyDistributedCrystal {
    pub(crate) fn new(inner: Distributed, setup: Arc<PeriodicSetup>) -> Self {
        Self {
            inner: Arc::new(inner),
            setup,
        }
    }
}

#[pymethods]
impl PyDistributedCrystal {
    /// The basis functions of the cell, the same on every rank.
    #[getter]
    fn n_orbitals(&self) -> usize {
        self.inner.replicated().m
    }

    #[getter]
    fn functional(&self) -> &str {
        &self.inner.replicated().functional
    }

    #[getter]
    fn precision(&self) -> &'static str {
        self.inner.replicated().precision.name()
    }

    #[getter]
    fn orbital_groups(&self) -> Vec<(usize, usize)> {
        super::periodic::orbital_groups_of(self.inner.replicated())
    }

    #[pyo3(signature=(*,max_iterations=300,tolerance=1e-7,density_tolerance=1e-5,smearing="fermi-dirac",width_ha=0.003674932217565499,mixing=0.25,history=7,exxdiv_treatment="none",algorithm="diis",spin_mixing=None,eigensolver="davidson",switch_tolerance=1e-2,checkpoint=None,checkpoint_every=None,resume=None))]
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &self,
        py: Python<'_>,
        max_iterations: usize,
        tolerance: f64,
        density_tolerance: f64,
        smearing: &str,
        width_ha: f64,
        mixing: f64,
        history: usize,
        exxdiv_treatment: &str,
        algorithm: &str,
        spin_mixing: Option<f64>,
        eigensolver: &str,
        switch_tolerance: f64,
        checkpoint: Option<String>,
        checkpoint_every: Option<usize>,
        resume: Option<String>,
    ) -> PyResult<PyDistributedResult> {
        let options = super::periodic::scf_options(
            max_iterations,
            tolerance,
            density_tolerance,
            smearing,
            width_ha,
            mixing,
            history,
            exxdiv_treatment,
            algorithm,
            spin_mixing,
            eigensolver,
            switch_tolerance,
        )?;
        let schedule = mandacaru_math::checkpoint::Schedule::new(
            checkpoint.as_deref(),
            checkpoint_every,
            resume.as_deref(),
        )
        .map_err(error)?;
        let state = py
            .detach(|| {
                group::with_ranks(|ranks| match &schedule {
                    Some(schedule) => self.inner.solve_checkpointed_on(ranks, &options, schedule),
                    None => self.inner.solve_on(ranks, &options),
                })
            })
            .map_err(error)?;
        Ok(PyDistributedResult {
            state,
            problem: self.inner.clone(),
            response: OnceLock::new(),
        })
    }

    fn __getattr__(&self, name: &str) -> PyResult<Py<PyAny>> {
        if name.starts_with('_') {
            return Err(PyAttributeError::new_err(name.to_string()));
        }
        Err(refuse(name, group::size()))
    }
}

/// The self-consistent state of one rank of a split crystal, with its forces and stress.
#[pyclass(name = "DistributedResult", module = "mandacaru._native", frozen)]
pub struct PyDistributedResult {
    state: SharedState,
    problem: Arc<Distributed>,
    /// The force and stress engine, formed by the first of them.
    response: OnceLock<mandacaru_periodic::response::Response>,
}

impl PyDistributedResult {
    fn response(&self) -> mandacaru_math::Result<&mandacaru_periodic::response::Response> {
        if let Some(response) = self.response.get() {
            return Ok(response);
        }
        let response = self.problem.response()?;
        Ok(self.response.get_or_init(|| response))
    }

    fn crystal(&self) -> &Crystal {
        self.problem.replicated()
    }
}

#[pymethods]
impl PyDistributedResult {
    /// The electrons of each spin of this crystal.
    #[getter]
    fn electron_counts(&self) -> PyResult<(f64, f64)> {
        let [a, b] = self.state.electron_counts(&self.problem).map_err(error)?;
        Ok((a, b))
    }

    #[getter]
    fn converged(&self) -> bool {
        self.state.converged()
    }

    #[getter]
    fn n_iterations(&self) -> usize {
        self.state.history().len()
    }

    #[getter]
    fn spin_orbit_energy(&self) -> Option<f64> {
        self.state.spin_orbit_energy()
    }

    #[getter]
    fn hubbard_energy(&self) -> Option<f64> {
        None
    }

    #[getter]
    fn exxdiv_treatment(&self) -> &'static str {
        self.state.options().exxdiv_treatment.as_str()
    }

    /// The analytic force `-dF/dtau` per atom, Hartree/Bohr, shape `(n_atoms, 3)`: every rank
    /// returns the force of one process, bit for bit.
    fn forces<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, f64>> {
        let forces = py
            .detach(|| {
                group::with_ranks(|ranks| {
                    Ok(self
                        .response()?
                        .breakdown_on(ranks, &self.problem, &self.state)?
                        .forces())
                })
            })
            .map_err(error)?;
        array(
            py,
            &[forces.len(), 3],
            forces.into_iter().flatten().collect(),
        )
    }

    /// The analytic stress, Hartree/Bohr^3 (`sigma`), its energy gradient (`gradient`, Hartree)
    /// and the cell `volume` (Bohr^3), as one process computes them.
    fn stress<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stress = py
            .detach(|| {
                group::with_ranks(|ranks| {
                    self.response()?
                        .stress_on(ranks, &self.problem, &self.state)
                })
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        for (name, tensor) in [("sigma", stress.sigma), ("gradient", stress.gradient)] {
            out.set_item(
                name,
                array(py, &[3, 3], tensor.into_iter().flatten().collect())?,
            )?;
        }
        out.set_item("volume", stress.volume)?;
        Ok(out)
    }

    /// The numbers every rank holds alike, as `PeriodicResult.snapshot` states them; the
    /// matrices (`include_matrices=True`) are the share of each rank and are refused.
    #[pyo3(signature=(*,include_matrices=true))]
    fn snapshot<'py>(
        &self,
        py: Python<'py>,
        include_matrices: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if include_matrices {
            return Err(refuse("snapshot(include_matrices=True)", group::size()));
        }
        let c = self.crystal();
        let s = &self.state;
        let nk = c.points.len();
        let m = c.bands();
        let spins = c.spins;
        let n = c.grid.index.points();
        let out = PyDict::new(py);
        for (name, value) in [
            ("energy", s.energy()),
            ("free_energy", s.free_energy()),
            ("extrapolated_energy", s.extrapolated_energy()),
            ("fermi_level", s.fermi()),
            ("magnetic_moment", s.magnetization()),
        ] {
            out.set_item(name, value)?;
        }
        out.set_item("functional", &c.functional)?;
        out.set_item("n_spins", spins)?;
        out.set_item("spinor", c.spinor)?;
        out.set_item("time_reversal", c.time_reversal)?;
        out.set_item("spin_orbit_energy", s.spin_orbit_energy())?;
        out.set_item("converged", s.converged())?;
        out.set_item("n_iterations", s.history().len())?;
        out.set_item("precision", c.precision.name())?;
        out.set_item("exxdiv_treatment", s.options().exxdiv_treatment.as_str())?;
        out.set_item("smearing", (s.options().smearing.name(), s.options().width))?;
        out.set_item(
            "eigenvalues",
            array(
                py,
                &[spins, nk, m],
                s.eigenvalues().iter().flatten().copied().collect(),
            )?,
        )?;
        out.set_item(
            "occupations",
            array(
                py,
                &[spins, nk, m],
                s.occupations().iter().flatten().copied().collect(),
            )?,
        )?;
        out.set_item(
            "density",
            array(py, &[c.field_channels(), n], s.density().to_vec())?,
        )?;
        out.set_item("moments", array(py, &[c.channels], s.moments().to_vec())?)?;
        out.set_item(
            "kpoints",
            array(py, &[nk, 3], c.points.iter().flat_map(|p| p.k).collect())?,
        )?;
        out.set_item(
            "fractional_kpoints",
            array(
                py,
                &[nk, 3],
                c.points.iter().flat_map(|p| p.fractional).collect(),
            )?,
        )?;
        out.set_item(
            "weights",
            c.points.iter().map(|p| p.weight).collect::<Vec<_>>(),
        )?;
        let terms = PyDict::new(py);
        for (name, value) in ["band_fixed", "electrostatic", "xc", "constant", "entropy"]
            .iter()
            .zip(s.terms())
        {
            terms.set_item(*name, value)?;
        }
        out.set_item("terms", terms)?;
        out.set_item(
            "history",
            s.history()
                .iter()
                .map(|i| {
                    (
                        i.iteration,
                        i.free_energy,
                        i.delta,
                        i.residual,
                        i.moment_residual,
                        i.magnetization,
                    )
                })
                .collect::<Vec<_>>(),
        )?;
        Ok(out)
    }

    fn __getattr__(&self, name: &str) -> PyResult<Py<PyAny>> {
        if name.starts_with('_') {
            return Err(PyAttributeError::new_err(name.to_string()));
        }
        Err(refuse(name, group::size()))
    }
}

/// The result of a crystal as the run log reads it: the whole result of one process or the state
/// of one rank of a group. The run log states the crystal, the options of the field and its
/// iterations, which every rank holds alike.
pub(crate) enum PeriodicResultView<'py> {
    Whole(PyRef<'py, PyPeriodicResult>),
    Split(PyRef<'py, PyDistributedResult>),
}

impl<'py> PeriodicResultView<'py> {
    pub(crate) fn of(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        match value.cast::<PyPeriodicResult>() {
            Ok(whole) => Ok(Self::Whole(whole.borrow())),
            Err(_) => Ok(Self::Split(value.cast::<PyDistributedResult>()?.borrow())),
        }
    }

    pub(crate) fn crystal(&self) -> &Crystal {
        match self {
            Self::Whole(result) => result.crystal.as_ref(),
            Self::Split(result) => result.crystal(),
        }
    }

    pub(crate) fn options(&self) -> &Options {
        match self {
            Self::Whole(result) => &result.inner.options,
            Self::Split(result) => result.state.options(),
        }
    }

    pub(crate) fn history(&self) -> &[Iteration] {
        match self {
            Self::Whole(result) => result.inner.history.as_slice(),
            Self::Split(result) => result.state.history(),
        }
    }
}

/// The crystal of a calculation as the run log reads it: the whole crystal of one process or
/// the share of one rank of a group.
pub(crate) enum CrystalView<'py> {
    Whole(PyRef<'py, PyCrystal>),
    Split(PyRef<'py, PyDistributedCrystal>),
}

impl<'py> CrystalView<'py> {
    pub(crate) fn of(value: &Bound<'py, PyAny>) -> PyResult<Self> {
        match value.cast::<PyCrystal>() {
            Ok(whole) => Ok(Self::Whole(whole.borrow())),
            Err(_) => Ok(Self::Split(value.cast::<PyDistributedCrystal>()?.borrow())),
        }
    }

    /// The setup the crystal was built from, when it was built from one.
    pub(crate) fn setup(&self) -> Option<&PeriodicSetup> {
        match self {
            Self::Whole(crystal) => crystal.setup.as_deref(),
            Self::Split(crystal) => Some(crystal.setup.as_ref()),
        }
    }

    pub(crate) fn flipped_operations(&self) -> usize {
        match self {
            Self::Whole(crystal) => crystal.inner.flipped_operations(),
            Self::Split(crystal) => crystal.inner.replicated().flipped_operations(),
        }
    }
}
