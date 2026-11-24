//! Execution context and dispatch to Python-independent scientific operations.
use super::{
    advanced, array, atom, complex, complex_array, copy, error, models, molecular, periodic,
    persistence, quantum, Array, PyGeometry, PyGrid, PySpatialGrid, Workspace,
};
use mandacaru_core::periodic::{
    ewald::Ewald,
    spectrum::{self, Smearing},
    Crystal,
};
use mandacaru_core::{kernels, product, Context, Error};
use numpy::{
    Complex64, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use periodic::PyCrystal;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::sync::Arc;
type GateRecord = (String, usize, Option<usize>, Option<f64>);

enum PeriodicOperator<'py> {
    Real(PyReadonlyArray2<'py, f64>),
    Complex(PyReadonlyArray2<'py, Complex64>),
}
enum PeriodicOperatorView<'a> {
    Real(&'a [f64]),
    Complex(&'a [Complex64]),
}
impl PeriodicOperatorView<'_> {
    fn get(&self, i: usize) -> Complex64 {
        match self {
            Self::Real(values) => Complex64::new(values[i], 0.),
            Self::Complex(values) => values[i],
        }
    }
}
impl<'py> PeriodicOperator<'py> {
    fn extract(value: &Bound<'py, PyAny>, p: usize) -> PyResult<Self> {
        let result = if let Ok(a) = value.extract::<PyReadonlyArray2<'py, f64>>() {
            super::layout(&a)?;
            if a.shape() != [p, p] {
                return Err(PyValueError::new_err(
                    "operator shape must be (projectors, projectors)",
                ));
            }
            Self::Real(a)
        } else {
            let a = value.extract::<PyReadonlyArray2<'py, Complex64>>()?;
            super::layout(&a)?;
            if a.shape() != [p, p] {
                return Err(PyValueError::new_err(
                    "operator shape must be (projectors, projectors)",
                ));
            }
            Self::Complex(a)
        };
        Ok(result)
    }
    fn view(&self) -> PyResult<PeriodicOperatorView<'_>> {
        Ok(match self {
            Self::Real(a) => PeriodicOperatorView::Real(a.as_slice()?),
            Self::Complex(a) => PeriodicOperatorView::Complex(a.as_slice()?),
        })
    }
}
#[pyclass(name = "Context", module = "mandacaru._native", frozen)]
pub(crate) struct PyContext {
    pub(crate) inner: Context,
}
#[pymethods]
impl PyContext {
    /// Complete the PAW overlap and fixed matrices without Python products.
    fn periodic_paw_matrices<'py>(
        &self,
        py: Python<'py>,
        projections: PyReadonlyArray2<'py, Complex64>,
        overlap: Bound<'py, PyAny>,
        ionic: Bound<'py, PyAny>,
        grid_overlap: PyReadonlyArray2<'py, Complex64>,
        kinetic: PyReadonlyArray2<'py, Complex64>,
        local: PyReadonlyArray2<'py, Complex64>,
    ) -> PyResult<(Array<'py, Complex64>, Array<'py, Complex64>)> {
        for a in [&projections, &grid_overlap, &kinetic, &local] {
            super::layout(a)?;
        }
        let (m, p) = (projections.shape()[0], projections.shape()[1]);
        if [grid_overlap.shape(), kinetic.shape(), local.shape()]
            .iter()
            .any(|shape| *shape != [m, m])
        {
            return Err(PyValueError::new_err(
                "grid, kinetic and local matrices must have shape (functions, functions)",
            ));
        }
        let q = PeriodicOperator::extract(&overlap, p)?;
        let d = PeriodicOperator::extract(&ionic, p)?;
        let (q, d, c) = (q.view()?, d.view()?, projections.as_slice()?);
        let (s, h) = mandacaru_core::periodic::setup::matrices::assemble_paw_matrices(
            &self.inner,
            m,
            p,
            grid_overlap.as_slice()?,
            kinetic.as_slice()?,
            local.as_slice()?,
            |i, j| c[i * p + j],
            |i, j| q.get(i * p + j),
            |i, j| d.get(i * p + j),
        )
        .map_err(error)?;
        let rows = |matrix: &nalgebra::DMatrix<Complex64>| {
            (0..m)
                .flat_map(|i| (0..m).map(move |j| (i, j)))
                .map(|(i, j)| matrix[(i, j)])
                .collect()
        };
        Ok((array(py, &[m, m], rows(&s))?, array(py, &[m, m], rows(&h))?))
    }

    /// Grid overlap, borrowing aligned contiguous orbital samples.
    fn periodic_overlap<'py>(
        &self,
        py: Python<'py>,
        orbitals: PyReadonlyArray2<'py, Complex64>,
        dv: f64,
    ) -> PyResult<Array<'py, Complex64>> {
        super::layout(&orbitals)?;
        let (m, n) = (orbitals.shape()[0], orbitals.shape()[1]);
        let matrix =
            mandacaru_core::periodic::setup::matrices::grid_overlap(orbitals.as_slice()?, m, n, dv)
                .map_err(error)?;
        let rows = (0..m)
            .flat_map(|i| (0..m).map(move |j| (i, j)))
            .map(|(i, j)| matrix[(i, j)])
            .collect();
        array(py, &[m, m], rows)
    }

    /// Dense reciprocal-space compensation and ion couplings for a periodic cell.
    #[pyo3(signature=(lattice, centers, charges, radii, channels, tables=None, sigma=0.0, cutoff=15.0))]
    fn periodic_compensation_couplings<'py>(
        &self,
        py: Python<'py>,
        lattice: [[f64; 3]; 3],
        centers: Vec<[f64; 3]>,
        charges: Vec<f64>,
        radii: Vec<f64>,
        channels: Vec<(usize, usize, i32)>,
        tables: Option<
            Vec<(
                f64,
                usize,
                PyReadonlyArray1<'py, f64>,
                PyReadonlyArray1<'py, f64>,
            )>,
        >,
        sigma: f64,
        cutoff: f64,
    ) -> PyResult<(Array<'py, Complex64>, Array<'py, Complex64>, f64)> {
        use mandacaru_core::periodic::setup::{electrostatics, shapes};
        if centers.len() != charges.len() || centers.len() != radii.len() {
            return Err(PyValueError::new_err(
                "centers, charges and radii must have equal lengths",
            ));
        }
        let atoms: Vec<_> = centers
            .into_iter()
            .zip(charges)
            .zip(radii)
            .map(|((center, charge), compensation_radius)| shapes::Atom {
                center,
                charge,
                compensation_radius,
            })
            .collect();
        let cell = nalgebra::Matrix3::from_fn(|i, j| lattice[i][j]);
        let count = channels.len();
        let owned_tables = if let Some(tables) = tables {
            let mut table_bytes = 0usize;
            for (_, _, q, f) in &tables {
                let elements = q
                    .len()
                    .checked_add(f.len())
                    .ok_or_else(|| error(Error::Overflow))?;
                table_bytes = table_bytes
                    .checked_add(product(&[elements, 8]).map_err(error)?)
                    .ok_or_else(|| error(Error::Overflow))?;
            }
            let table_reservation = self.inner.reserve(table_bytes).map_err(error)?;
            let mut owned = Vec::with_capacity(tables.len());
            for (radius, l, q, f) in &tables {
                super::layout(q)?;
                super::layout(f)?;
                owned.push((*radius, *l, q.as_slice()?.to_vec(), f.as_slice()?.to_vec()));
            }
            drop(table_reservation);
            Some(owned)
        } else {
            None
        };
        let result = py
            .detach(|| {
                let sites = shapes::Sites {
                    atoms: &atoms,
                    channels: &channels,
                    lattice: cell,
                    sigma,
                };
                let shapes = match owned_tables {
                    Some(tbls) => {
                        let shapes = shapes::Shapes::from_tables(&self.inner, &sites, tbls)?;
                        if shapes.top() < cutoff {
                            return Err(mandacaru_core::Error::Invalid(
                                "compensation table does not reach the cutoff".into(),
                            ));
                        }
                        shapes
                    }
                    None => shapes::Shapes::new(&self.inner, &sites, cutoff)?,
                };
                electrostatics::couplings(&self.inner, &shapes, &sites, cutoff)
            })
            .map_err(error)?;
        Ok((
            array(py, &[count, count], result.u.as_slice().to_vec())?,
            array(py, &[count], result.u_ion.as_slice().to_vec())?,
            result.e_ion,
        ))
    }

    /// Spherical Bessel transform of tabulated radial function using trapezoidal rule.
    #[pyo3(signature=(r, values, l, q))]
    fn periodic_radial_transform<'py>(
        &self,
        py: Python<'py>,
        r: PyReadonlyArray1<'py, f64>,
        values: PyReadonlyArray1<'py, f64>,
        l: i32,
        q: PyReadonlyArrayDyn<'py, f64>,
    ) -> PyResult<Array<'py, f64>> {
        let fw =
            mandacaru_core::math::radial::trapezoid_r2_weights(r.as_slice()?, values.as_slice()?)
                .map_err(error)?;
        let q_view = q.as_array();
        let flat_q: Vec<f64> = q_view.iter().copied().collect();
        let (r_buf, _r) = copy(&self.inner, &r)?;
        let res = kernels::fourier_bessel(&self.inner, l, &r_buf, &fw, &flat_q).map_err(error)?;
        array(py, q_view.shape(), res.as_slice().to_vec())
    }

    #[pyo3(signature=(l,*,real=false))]
    fn spin_orbit_angular<'py>(
        &self,
        py: Python<'py>,
        l: usize,
        real: bool,
    ) -> PyResult<Array<'py, Complex64>> {
        let out = py
            .detach(|| mandacaru_core::models::spin_orbit::angular(&self.inner, l, real))
            .map_err(error)?;
        let size = 2 * (2 * l + 1);
        array(py, &[size, size], out.as_slice().to_vec())
    }
    #[pyo3(signature=(left,right,channels,*,hermitian=false))]
    fn spin_orbit_pair<'py>(
        &self,
        py: Python<'py>,
        left: PyReadonlyArray2<'py, Complex64>,
        right: PyReadonlyArray2<'py, Complex64>,
        channels: Vec<(usize, bool, Vec<usize>, PyReadonlyArray2<'py, Complex64>)>,
        hermitian: bool,
    ) -> PyResult<Array<'py, Complex64>> {
        use mandacaru_core::models::spin_orbit::{self, Channel, Projectors};
        let rows = left.shape()[0];
        let columns = right.shape()[0];
        let count = left.shape()[1];
        if right.shape()[1] != count {
            return Err(PyValueError::new_err(
                "left and right spin-orbit projections need matching projector counts",
            ));
        }
        let (left, _left) = copy(&self.inner, &left)?;
        let (right, _right) = copy(&self.inner, &right)?;
        let mut owned = Vec::with_capacity(channels.len());
        let _channels = self
            .inner
            .reserve(product(&[channels.len(), 128]).map_err(error)?)
            .map_err(error)?;
        for (l, real, indices, coupling) in channels {
            super::layout(&coupling)?;
            if coupling.shape()[0] != coupling.shape()[1] {
                return Err(PyValueError::new_err(
                    "spin-orbit radial coupling must be square",
                ));
            }
            owned.push(Channel {
                l,
                real,
                indices: self.inner.copy_slice(&indices).map_err(error)?,
                radial: coupling.shape()[0],
                coupling: self.inner.copy_slice(coupling.as_slice()?).map_err(error)?,
            });
        }
        let out = py
            .detach(|| {
                spin_orbit::pair(
                    &self.inner,
                    Projectors {
                        left: &left,
                        right: &right,
                        rows,
                        columns,
                        count,
                    },
                    &owned,
                    hermitian,
                )
            })
            .map_err(error)?;
        array(py, &[2 * rows, 2 * columns], out.as_slice().to_vec())
    }
    fn remove_force_translation<'py>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Array<'py, f64>> {
        let atoms = values.shape()[0];
        if values.shape()[1] != 3 {
            return Err(PyValueError::new_err("forces must have shape (atoms,3)"));
        }
        let (values, _memory) = copy(&self.inner, &values)?;
        let projected = py
            .detach(|| mandacaru_core::math::rigid::remove_translation(&self.inner, &values))
            .map_err(error)?;
        array(py, &[atoms, 3], projected.as_slice().to_vec())
    }
    #[pyo3(signature=(data,*,group_by="molecule",fractions=vec![0.25,0.5,1.0],seed=0,folds=None,gnn_epochs=100,mixing=0.3,temperature=1.0,kinds=vec!["graph".to_string()]))]
    fn fit_proposal(
        &self,
        py: Python<'_>,
        data: &str,
        group_by: &str,
        fractions: Vec<f64>,
        seed: u64,
        folds: Option<usize>,
        gnn_epochs: usize,
        mixing: f64,
        temperature: f64,
        kinds: Vec<String>,
    ) -> PyResult<String> {
        use mandacaru_core::quantum::search::learning::training::{self, Kind, Options};
        let kinds = kinds
            .iter()
            .map(|k| Kind::parse(k))
            .collect::<mandacaru_core::Result<Vec<_>>>()
            .map_err(error)?;
        py.detach(|| {
            let options = Options {
                fractions,
                seed,
                folds,
                epochs: gnn_epochs,
                mixing,
                temperature,
                kinds,
                ..Default::default()
            };
            training::fit_json(&self.inner, data, group_by, &options)
        })
        .map_err(error)
    }
    #[pyo3(signature=(data,*,group_by="molecule",l2=1e-2,moves=vec!["insert".to_string(),"delete".to_string(),"replace".to_string()]))]
    fn fit_edit_proposal(
        &self,
        py: Python<'_>,
        data: &str,
        group_by: &str,
        l2: f64,
        moves: Vec<String>,
    ) -> PyResult<String> {
        use mandacaru_core::quantum::search::learning::{data::EditKind, training};
        let moves = moves
            .iter()
            .map(|m| EditKind::parse(m))
            .collect::<mandacaru_core::Result<Vec<_>>>()
            .map_err(error)?;
        py.detach(|| training::fit_edit_json(&self.inner, data, group_by, l2, &moves))
            .map_err(error)
    }
    #[pyo3(signature=(qubits,num_particles=None))]
    fn active_space_dimension(
        &self,
        qubits: usize,
        num_particles: Option<[usize; 2]>,
    ) -> PyResult<usize> {
        mandacaru_core::quantum::expressibility::dimension(qubits, num_particles).map_err(error)
    }
    fn expressibility_kl(
        &self,
        py: Python<'_>,
        fidelities: PyReadonlyArray1<'_, f64>,
        bins: usize,
        dimension: usize,
    ) -> PyResult<f64> {
        let (values, _memory) = super::copy(&self.inner, &fidelities)?;
        py.detach(|| {
            mandacaru_core::quantum::expressibility::kl(&self.inner, &values, bins, dimension)
        })
        .map_err(error)
    }
    #[pyo3(signature=(geometry,*,basis_spec="{\"name\":\"HAO\"}"))]
    fn basis_size(
        &self,
        py: Python<'_>,
        geometry: &PyGeometry,
        basis_spec: &str,
    ) -> PyResult<usize> {
        py.detach(|| {
            mandacaru_core::basis::Basis::build(&self.inner, &geometry.inner, basis_spec)
                .map(|basis| basis.orbitals.len())
        })
        .map_err(error)
    }
    #[pyo3(signature=(levels,weights,axis,*,width_ha=0.01,degeneracy=2.))]
    fn density_of_states<'py>(
        &self,
        py: Python<'py>,
        levels: PyReadonlyArray3<'py, f64>,
        weights: PyReadonlyArray1<'py, f64>,
        axis: PyReadonlyArray1<'py, f64>,
        width_ha: f64,
        degeneracy: f64,
    ) -> PyResult<Array<'py, f64>> {
        let shape: [usize; 3] = levels.shape().try_into().unwrap();
        let (levels, _levels) = copy(&self.inner, &levels)?;
        let (weights, _weights) = copy(&self.inner, &weights)?;
        let (axis, _axis) = copy(&self.inner, &axis)?;
        let out = py
            .detach(|| {
                mandacaru_core::models::spectrum::gaussian_dos(
                    &self.inner,
                    mandacaru_core::models::spectrum::DosInput {
                        shape,
                        levels: &levels,
                        weights: &weights,
                    },
                    &axis,
                    width_ha,
                    degeneracy,
                )
            })
            .map_err(error)?;
        array(py, &[axis.len()], out.as_slice().to_vec())
    }
    /// Whether `operator` conserves the electron count but not the alpha and beta counts
    /// separately: a spinor Hamiltonian, which `quantum_problem` then builds as a spinor problem.
    #[pyo3(signature=(operator,n_spatial_orbitals,num_particles,*,mapping="jordan_wigner"))]
    fn spin_mixed(
        &self,
        py: Python<'_>,
        operator: &quantum::PyOperator,
        n_spatial_orbitals: usize,
        num_particles: [usize; 2],
        mapping: &str,
    ) -> PyResult<bool> {
        py.detach(|| {
            let modes = n_spatial_orbitals.checked_mul(2).ok_or(Error::Overflow)?;
            let encoding = mandacaru_core::quantum::Encoding::new(mapping, modes, num_particles)?;
            let operator = operator.inner.copy_into(&self.inner)?;
            mandacaru_core::quantum::QuantumProblem::spin_mixed(&self.inner, &encoding, &operator)
        })
        .map_err(error)
    }
    #[pyo3(signature=(operator,n_spatial_orbitals,num_particles,*,mapping="jordan_wigner",sector=true,include_singles=true,sparse=false,pool="fermionic",precision="float64",taper=false,register_free=false))]
    fn quantum_problem(
        &self,
        py: Python<'_>,
        operator: &quantum::PyOperator,
        n_spatial_orbitals: usize,
        num_particles: [usize; 2],
        mapping: &str,
        sector: bool,
        include_singles: bool,
        sparse: bool,
        pool: &str,
        precision: &str,
        taper: bool,
        register_free: bool,
    ) -> PyResult<quantum::PyQuantumProblem> {
        let precision = quantum::parse_precision(precision)?;
        if register_free && sparse {
            return Err(PyValueError::new_err(
                "a sparse Hamiltonian matrix needs a state-vector register; a register-free (shot-based) problem builds none",
            ));
        }
        let inner = py
            .detach(|| {
                let modes = n_spatial_orbitals.checked_mul(2).ok_or(Error::Overflow)?;
                let encoding =
                    mandacaru_core::quantum::Encoding::new(mapping, modes, num_particles)?;
                let operator = operator.inner.copy_into(&self.inner)?;
                let mut problem = mandacaru_core::quantum::QuantumProblem::from_operator_in(
                    &self.inner,
                    encoding,
                    operator,
                    quantum::space(register_free, sector),
                    false,
                    include_singles,
                )?
                .with_precision(precision);
                // The problem's own pool (the collinear fermionic one, or a spinor problem's
                // spin-orbit one) stays as built; any other name replaces it, and a spinor
                // problem refuses the names that keep the spin of an excitation.
                if pool != problem.pool_name {
                    problem.use_pool(pool, include_singles)?;
                }
                if taper {
                    problem.taper()?;
                }
                Ok::<_, Error>(problem)
            })
            .map_err(error)?;
        let mut inner = inner;
        if sparse {
            quantum::attach_sparse(py, &mut inner)?;
        }
        Ok(quantum::PyQuantumProblem { inner })
    }
    #[pyo3(signature=(variables,*,omega=mandacaru_core::models::HSE06_OMEGA,exact_fraction=mandacaru_core::models::HSE06_EXACT_FRACTION))]
    fn hybrid_points<'py>(
        &self,
        py: Python<'py>,
        variables: PyReadonlyArray2<'py, f64>,
        omega: f64,
        exact_fraction: f64,
    ) -> PyResult<Array<'py, f64>> {
        if variables.shape()[1] != 7 {
            return Err(PyValueError::new_err("hybrid points require shape (n,7)"));
        }
        let rows = variables.shape()[0];
        let (values, _memory) = copy(&self.inner, &variables)?;
        let out = py
            .detach(|| {
                mandacaru_core::models::xc::hybrid_batch(
                    &self.inner,
                    &values,
                    omega,
                    exact_fraction,
                )
            })
            .map_err(error)?;
        array(py, &[rows, 8], out.as_slice().to_vec())
    }
    #[pyo3(signature=(grid,density,sigma,*,b=11.95,c=0.0093,q_min=1e-4,q_cut=0.5,nodes=16,padding=2))]
    fn nonlocal_correlation<'py>(
        &self,
        py: Python<'py>,
        grid: &PySpatialGrid,
        density: PyReadonlyArray1<'py, f64>,
        sigma: PyReadonlyArray1<'py, f64>,
        b: f64,
        c: f64,
        q_min: f64,
        q_cut: f64,
        nodes: usize,
        padding: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (rho, _rho_memory) = copy(&self.inner, &density)?;
        let (sigma, _sigma_memory) = copy(&self.inner, &sigma)?;
        let options = mandacaru_core::models::nonlocal::Options {
            b,
            c,
            q_min,
            q_cut,
            nodes,
            padding,
        };
        let terms = py
            .detach(|| {
                mandacaru_core::models::nonlocal::calculate(
                    &self.inner,
                    &grid.inner,
                    &rho,
                    &sigma,
                    options,
                )
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("energy", terms.energy)?;
        out.set_item(
            "d_density",
            array(py, &[rho.len()], terms.density.as_slice().to_vec())?,
        )?;
        out.set_item(
            "d_sigma",
            array(py, &[rho.len()], terms.sigma.as_slice().to_vec())?,
        )?;
        Ok(out)
    }
    #[pyo3(signature=(functional,variables,*,relativistic=false))]
    fn xc_points<'py>(
        &self,
        py: Python<'py>,
        functional: &str,
        variables: PyReadonlyArray2<'py, f64>,
        relativistic: bool,
    ) -> PyResult<Array<'py, f64>> {
        if variables.shape()[1] != 7 {
            return Err(PyValueError::new_err("point XC requires shape (n,7)"));
        }
        let rows = variables.shape()[0];
        let (variables, _memory) = copy(&self.inner, &variables)?;
        let out = py
            .detach(|| {
                mandacaru_core::models::xc::point_batch(
                    &self.inner,
                    functional,
                    &variables,
                    relativistic,
                )
            })
            .map_err(error)?;
        array(py, &[rows, 8], out.as_slice().to_vec())
    }
    #[pyo3(signature=(path,data,origin,step,numbers,positions,*,format="cube",charges=None,cell=None,periodic=false,comment=""))]
    fn write_field(
        &self,
        py: Python<'_>,
        path: &str,
        data: PyReadonlyArrayDyn<'_, f64>,
        origin: [f64; 3],
        step: [[f64; 3]; 3],
        numbers: Vec<u8>,
        positions: Vec<[f64; 3]>,
        format: &str,
        charges: Option<Vec<f64>>,
        cell: Option<[[f64; 3]; 3]>,
        periodic: bool,
        comment: &str,
    ) -> PyResult<()> {
        let shape: [usize; 3] = data
            .shape()
            .try_into()
            .map_err(|_| PyValueError::new_err("field must be three-dimensional"))?;
        let (data, _memory) = copy(&self.inner, &data)?;
        let _metadata = self
            .inner
            .reserve(product(&[numbers.len(), 64]).map_err(error)?)
            .map_err(error)?;
        let charges = charges.unwrap_or_else(|| numbers.iter().map(|&z| z as f64).collect());
        py.detach(|| {
            mandacaru_core::volumetric::Field {
                shape,
                data: &data,
                origin,
                step,
                numbers: &numbers,
                positions: &positions,
                charges: &charges,
            }
            .write(
                &self.inner,
                std::path::Path::new(path),
                format,
                comment,
                cell,
                periodic,
            )
        })
        .map_err(error)
    }
    #[pyo3(signature=(path,energies,reciprocal_cell,fermi_level,*,comment="Mandacaru band energies"))]
    fn write_bands(
        &self,
        py: Python<'_>,
        path: &str,
        energies: PyReadonlyArrayDyn<'_, f64>,
        reciprocal_cell: [[f64; 3]; 3],
        fermi_level: f64,
        comment: &str,
    ) -> PyResult<()> {
        let shape: [usize; 4] = energies
            .shape()
            .try_into()
            .map_err(|_| PyValueError::new_err("band grid must be four-dimensional"))?;
        let (data, _memory) = copy(&self.inner, &energies)?;
        py.detach(|| {
            mandacaru_core::volumetric::bxsf(
                &self.inner,
                std::path::Path::new(path),
                shape,
                &data,
                reciprocal_cell,
                fermi_level,
                comment,
            )
        })
        .map_err(error)
    }
    /// `{"energies", "reciprocal_cell", "fermi_level"}` of a `.bxsf` file
    /// (`volumetric::read_bxsf`): the energies `(bands, n1, n2, n3)` on the periodic mesh.
    fn read_bands<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
        let grid = py
            .detach(|| {
                mandacaru_core::volumetric::read_bxsf(&self.inner, std::path::Path::new(path))
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("energies", array(py, &grid.shape, grid.data)?)?;
        out.set_item("reciprocal_cell", grid.cell)?;
        out.set_item("fermi_level", grid.fermi)?;
        Ok(out)
    }
    fn read_snapshot(
        &self,
        py: Python<'_>,
        path: &str,
        kind: &str,
    ) -> PyResult<persistence::PySnapshot> {
        let inner = py
            .detach(|| {
                mandacaru_core::persistence::Document::read(
                    &self.inner,
                    std::path::Path::new(path),
                    kind,
                )
            })
            .map_err(error)?;
        Ok(persistence::PySnapshot {
            context: self.inner.clone(),
            inner,
        })
    }
    fn read_snapshot_header(
        &self,
        py: Python<'_>,
        path: &str,
        kind: &str,
    ) -> PyResult<persistence::PySnapshot> {
        let inner = py
            .detach(|| {
                mandacaru_core::persistence::Document::read_header(
                    &self.inner,
                    std::path::Path::new(path),
                    kind,
                )
            })
            .map_err(error)?;
        Ok(persistence::PySnapshot {
            context: self.inner.clone(),
            inner,
        })
    }
    fn read_parquet<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
        super::parquet::read_parquet_with_ctx(&self.inner, py, path)
    }
    fn read_parquet_metadata<'py>(
        &self,
        py: Python<'py>,
        path: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        super::parquet::read_parquet_metadata_with_ctx(&self.inner, py, path)
    }
    #[pyo3(signature = (path, columns, metadata, compression = "zstd"))]
    fn write_parquet(
        &self,
        py: Python<'_>,
        path: &str,
        columns: &Bound<'_, PyDict>,
        metadata: &Bound<'_, PyDict>,
        compression: &str,
    ) -> PyResult<()> {
        super::parquet::write_parquet_with_ctx(
            &self.inner,
            py,
            path,
            columns,
            metadata,
            compression,
        )
    }
    fn parse_snapshot(
        &self,
        py: Python<'_>,
        text: &str,
        kind: &str,
    ) -> PyResult<persistence::PySnapshot> {
        let inner = py
            .detach(|| mandacaru_core::persistence::Document::parse(&self.inner, text, kind))
            .map_err(error)?;
        Ok(persistence::PySnapshot {
            context: self.inner.clone(),
            inner,
        })
    }
    #[pyo3(signature=(labels,weights=None))]
    fn qwc_groups(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        weights: Option<Vec<f64>>,
    ) -> PyResult<Vec<(String, Vec<usize>)>> {
        let out = py
            .detach(|| mandacaru_core::execution::qwc(&self.inner, &labels, weights.as_deref()))
            .map_err(error)?;
        Ok(out.groups)
    }
    fn count_expectations(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        counts: Vec<(String, f64)>,
    ) -> PyResult<Vec<f64>> {
        py.detach(|| mandacaru_core::execution::expectations(&self.inner, &labels, &counts))
            .map_err(error)
    }
    /// `(values, standard errors)` of `labels` read off bit-string counts
    /// (`execution::count_statistics`).
    fn count_statistics(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        counts: Vec<(String, f64)>,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        py.detach(|| mandacaru_core::execution::count_statistics(&self.inner, &labels, &counts))
            .map_err(error)
    }
    /// `(groups, identity)`: the qubit-wise-commuting measurement groups of a Hamiltonian's
    /// strings above `atol`, `[(basis, [(label, re, im)])]`, and its identity coefficient
    /// (`execution::qwc_hamiltonian`).
    #[pyo3(signature=(terms, drop_identity=true, atol=1e-12))]
    #[allow(clippy::type_complexity)]
    fn qwc_hamiltonian(
        &self,
        py: Python<'_>,
        terms: Vec<(String, f64, f64)>,
        drop_identity: bool,
        atol: f64,
    ) -> PyResult<(Vec<(String, Vec<(String, f64, f64)>)>, f64)> {
        let out = py
            .detach(|| {
                mandacaru_core::execution::qwc_hamiltonian(&self.inner, &terms, drop_identity, atol)
            })
            .map_err(error)?;
        Ok((out.groups, out.identity))
    }
    /// The label positions of each submission of whole commuting bases, `max_bases` to a
    /// submission (`execution::basis_chunks`).
    #[pyo3(signature=(labels, max_bases=None, weights=None))]
    fn basis_chunks(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        max_bases: Option<u64>,
        weights: Option<Vec<f64>>,
    ) -> PyResult<Vec<Vec<usize>>> {
        py.detach(|| {
            mandacaru_core::execution::basis_chunks(
                &self.inner,
                &labels,
                weights.as_deref(),
                max_bases,
            )
        })
        .map_err(error)
    }
    /// `(strings, bases)` of a batch of measurement requests, one circuit each
    /// (`execution::batch_size`).
    fn batch_size(&self, py: Python<'_>, requests: Vec<Vec<String>>) -> PyResult<(u64, u64)> {
        py.detach(|| mandacaru_core::execution::batch_size(&self.inner, &requests))
            .map_err(error)
    }
    /// `<psi|P|psi>` of each string on a whole-register state (`execution::state_expectations`).
    fn state_expectations(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        state: numpy::PyReadonlyArray1<'_, mandacaru_core::quantum::C64>,
    ) -> PyResult<Vec<f64>> {
        let state = state.as_slice()?.to_vec();
        py.detach(|| mandacaru_core::execution::state_expectations(&self.inner, &labels, &state))
            .map_err(error)
    }
    fn compile_circuit(
        &self,
        py: Python<'_>,
        num_qubits: usize,
        occupied: Vec<usize>,
        generators: Vec<Vec<(String, f64, f64)>>,
        parameters: Vec<f64>,
    ) -> PyResult<Vec<GateRecord>> {
        let out = py
            .detach(|| {
                mandacaru_core::execution::compile(
                    &self.inner,
                    num_qubits,
                    &occupied,
                    &generators,
                    &parameters,
                )
            })
            .map_err(error)?;
        Ok(out
            .gates
            .into_iter()
            .map(|g| (g.name.to_owned(), g.first, g.second, g.angle))
            .collect())
    }
    /// `(jobs, shots)` of one measurement of `bases` QWC bases (`execution::measurement_cost`).
    #[pyo3(signature=(bases, *, max_bases_per_job=None, job_per_basis=false, shots=0, noise_factors=1,
                      randomizations=1, shots_per_randomization=0))]
    #[allow(clippy::too_many_arguments)]
    fn measurement_cost(
        &self,
        bases: u64,
        max_bases_per_job: Option<u64>,
        job_per_basis: bool,
        shots: u64,
        noise_factors: u64,
        randomizations: u64,
        shots_per_randomization: u64,
    ) -> PyResult<(u64, u64)> {
        mandacaru_core::execution::measurement_cost(
            bases,
            max_bases_per_job,
            job_per_basis,
            shots,
            noise_factors,
            randomizations,
            shots_per_randomization,
        )
        .map_err(error)
    }
    #[pyo3(signature=(*,jobs=None,total_shots=None))]
    fn run_ledger(&self, jobs: Option<u64>, total_shots: Option<u64>) -> persistence::PyLedger {
        persistence::PyLedger {
            inner: std::sync::Mutex::new(mandacaru_core::execution::RunLedger::new(
                &self.inner,
                jobs,
                total_shots,
            )),
        }
    }
    #[pyo3(signature=(links,*,tolerance=1e-10))]
    fn wilson_loop<'py>(
        &self,
        py: Python<'py>,
        links: PyReadonlyArrayDyn<'py, Complex64>,
        tolerance: f64,
    ) -> PyResult<(f64, f64)> {
        let shape = links.shape();
        if shape.len() != 3 || shape[1] != shape[2] {
            return Err(PyValueError::new_err(
                "Wilson links need shape (n_links,n_occupied,n_occupied)",
            ));
        }
        let count = shape[0];
        let occupied = shape[1];
        if count == 0 || occupied == 0 {
            return Err(PyValueError::new_err(
                "Wilson links need at least one nonempty link",
            ));
        }
        let (values, _memory) = copy(&self.inner, &links)?;
        py.detach(|| {
            let _work = self.inner.reserve(mandacaru_core::product(&[
                count, occupied, occupied, 16, 2,
            ])?)?;
            let matrices: Vec<_> = values
                .chunks(occupied * occupied)
                .map(|block| nalgebra::DMatrix::from_row_slice(occupied, occupied, block))
                .collect();
            mandacaru_core::periodic::berry::links::string_phase(&matrices, tolerance)
        })
        .map_err(error)
    }

    /// With consume=True, remove input arrays as they are copied, including if
    /// validation of a later array fails. The default leaves the dictionary intact.
    #[pyo3(signature = (metadata_json, arrays, *, consume=false))]
    fn periodic_problem(
        &self,
        py: Python<'_>,
        metadata_json: &str,
        arrays: &Bound<'_, PyDict>,
        consume: bool,
    ) -> PyResult<PyCrystal> {
        let snapshot_json = metadata_json;
        let arrays = periodic::input_arrays(&self.inner, arrays, metadata_json, None, consume)?;
        let _input = self.inner.reserve(snapshot_json.len()).map_err(error)?;
        let owned = snapshot_json.to_owned();
        let inner = py
            .detach(|| Crystal::from_arrays(&self.inner, &owned, arrays))
            .map_err(error)?;
        Ok(PyCrystal {
            inner: Arc::new(inner),
            setup: None,
        })
    }
    #[pyo3(signature = (request_json, dataset_paths))]
    fn periodic_problem_from_request(
        &self,
        py: Python<'_>,
        request_json: &str,
        dataset_paths: Vec<String>,
    ) -> PyResult<periodic::PyCrystal> {
        self._periodic_problem_from_request(py, request_json, dataset_paths)
    }
    #[doc(hidden)]
    fn _periodic_problem_from_request(
        &self,
        py: Python<'_>,
        request_json: &str,
        dataset_paths: Vec<String>,
    ) -> PyResult<periodic::PyCrystal> {
        let v: serde_json::Value = serde_json::from_str(request_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let setup = setup_from_request(&self.inner, &v, &dataset_paths)?;
        let setup_arc = std::sync::Arc::new(setup);
        let setup_for_build = setup_arc.clone();
        let crystal = py
            .detach(|| setup_for_build.build(&self.inner))
            .map_err(error)?;
        Ok(periodic::PyCrystal {
            inner: std::sync::Arc::new(crystal),
            setup: Some(setup_arc),
        })
    }
    fn load_crystal(&self, py: Python<'_>, path: &str) -> PyResult<PyCrystal> {
        let inner = py
            .detach(|| Crystal::load(&self.inner, path))
            .map_err(error)?;
        Ok(PyCrystal {
            inner: Arc::new(inner),
            setup: None,
        })
    }
    #[pyo3(signature=(size,*,gamma=false,rotations=Vec::new(),time_reversal=true))]
    fn kmesh<'py>(
        &self,
        py: Python<'py>,
        size: [usize; 3],
        gamma: bool,
        rotations: Vec<[i32; 9]>,
        time_reversal: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mesh = py
            .detach(|| spectrum::mesh(&self.inner, size, gamma, &rotations, time_reversal))
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item(
            "full",
            array(
                py,
                &[mesh.full.len(), 3],
                mesh.full.iter().flatten().copied().collect(),
            )?,
        )?;
        out.set_item(
            "points",
            array(
                py,
                &[mesh.points.len(), 3],
                mesh.points.iter().flatten().copied().collect(),
            )?,
        )?;
        out.set_item("weights", mesh.weights.clone())?;
        out.set_item("mapping", mesh.mapping.clone())?;
        Ok(out)
    }
    #[pyo3(signature=(eigenvalues,weights,electrons,*,method="fermi-dirac",width_ha=0.003674932217565499,degeneracy=2.))]
    fn fermi_distribution<'py>(
        &self,
        py: Python<'py>,
        eigenvalues: Vec<Vec<f64>>,
        weights: Vec<f64>,
        electrons: f64,
        method: &str,
        width_ha: f64,
        degeneracy: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let method = Smearing::parse(method).map_err(error)?;
        let (mu, occupations, entropy) = py
            .detach(|| {
                let mu = spectrum::fermi(
                    &eigenvalues,
                    &weights,
                    electrons,
                    method,
                    width_ha,
                    degeneracy,
                )?;
                let (occupations, entropy) = spectrum::occupations_and_entropy(
                    &eigenvalues,
                    &weights,
                    mu,
                    method,
                    width_ha,
                    degeneracy,
                );
                Ok::<_, mandacaru_core::Error>((mu, occupations, entropy))
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("fermi_level", mu)?;
        out.set_item("occupations", occupations)?;
        out.set_item("entropy", entropy)?;
        Ok(out)
    }
    #[pyo3(signature=(positions_bohr,charges,cell_bohr,*,accuracy=1e-12,eta=None,points_bohr=None,softening_bohr=0.))]
    fn ewald<'py>(
        &self,
        py: Python<'py>,
        positions_bohr: PyReadonlyArray2<'py, f64>,
        charges: PyReadonlyArray1<'py, f64>,
        cell_bohr: PyReadonlyArray2<'py, f64>,
        accuracy: f64,
        eta: Option<f64>,
        points_bohr: Option<PyReadonlyArray2<'py, f64>>,
        softening_bohr: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        if positions_bohr.shape()[1] != 3
            || positions_bohr.shape()[0] != charges.len()
            || cell_bohr.shape() != [3, 3]
            || points_bohr.as_ref().is_some_and(|p| p.shape()[1] != 3)
        {
            return Err(PyValueError::new_err(
                "Ewald positions/points need (N,3), charges (N,) and cell (3,3)",
            ));
        }
        let (positions, _p) = copy(&self.inner, &positions_bohr)?;
        let (charges, _q) = copy(&self.inner, &charges)?;
        let (cell, _c) = copy(&self.inner, &cell_bohr)?;
        let points = points_bohr
            .as_ref()
            .map(|p| copy(&self.inner, p))
            .transpose()?;
        let (result, potential) = py
            .detach(|| {
                let _coordinates = self.inner.reserve(product(&[
                    positions
                        .len()
                        .checked_add(points.as_ref().map_or(0, |v| v.0.len()))
                        .ok_or(mandacaru_core::Error::Overflow)?,
                    8,
                ])?)?;
                let positions: Vec<[f64; 3]> = positions
                    .chunks_exact(3)
                    .map(|r| r.try_into().unwrap())
                    .collect();
                let system = Ewald::new(
                    &self.inner,
                    &positions,
                    &charges,
                    cell.as_slice().try_into().unwrap(),
                    accuracy,
                    eta,
                )?;
                let result = system.evaluate(&self.inner)?;
                let potential = points
                    .as_ref()
                    .map(|(v, _)| {
                        let points: Vec<[f64; 3]> =
                            v.chunks_exact(3).map(|r| r.try_into().unwrap()).collect();
                        system.potential(&self.inner, &points, softening_bohr)
                    })
                    .transpose()?;
                Ok::<_, mandacaru_core::Error>((result, potential))
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("energy", result.energy)?;
        out.set_item(
            "forces",
            array(py, &[charges.len(), 3], result.forces.as_slice().to_vec())?,
        )?;
        out.set_item("stress", array(py, &[3, 3], result.stress.to_vec())?)?;
        if let Some(potential) = potential {
            out.set_item(
                "potential",
                array(
                    py,
                    &[potential.as_slice().len()],
                    potential.as_slice().to_vec(),
                )?,
            )?;
        }
        Ok(out)
    }

    #[pyo3(signature=(atomic_number,*,points=4000,r_max=25.,max_iterations=200,tolerance=1e-6,mixing=0.3,configuration=None,confinement=None,functional="lda",relativity="none",polish=12))]
    fn solve_atom<'py>(
        &self,
        py: Python<'py>,
        atomic_number: u8,
        points: usize,
        r_max: f64,
        max_iterations: usize,
        tolerance: f64,
        mixing: f64,
        configuration: Option<Vec<(usize, usize, f64)>>,
        confinement: Option<PyReadonlyArray1<'py, f64>>,
        functional: &str,
        relativity: &str,
        polish: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let model = mandacaru_core::models::atom::AtomModel {
            functional: functional.to_string(),
            relativity: mandacaru_core::models::relativity::Treatment::parse(relativity)
                .map_err(error)?,
            polish,
            j_shares: mandacaru_core::models::configuration::JShares::LowerFirst,
        };
        let options = mandacaru_core::models::atom::AtomOptions {
            points,
            r_max,
            max_iterations,
            tolerance,
            mixing,
        };
        atom::solve(
            self,
            py,
            atomic_number,
            options,
            model,
            configuration,
            confinement,
        )
    }
    #[pyo3(signature=(atomic_number,*,functional="lda",relativity="none",r_max=25.,points=None))]
    fn relaxed_configuration(
        &self,
        py: Python<'_>,
        atomic_number: u8,
        functional: &str,
        relativity: &str,
        r_max: f64,
        points: Option<usize>,
    ) -> PyResult<Vec<(usize, usize, f64)>> {
        atom::relaxed_configuration(
            self,
            py,
            atomic_number,
            functional,
            relativity,
            r_max,
            points,
        )
    }
    #[pyo3(signature=(r,potential,l,n_nodes,*,relativity="none",kappa=None,atomic_number=0.,energy_guess=None))]
    fn solve_radial<'py>(
        &self,
        py: Python<'py>,
        r: PyReadonlyArray1<'py, f64>,
        potential: PyReadonlyArray1<'py, f64>,
        l: usize,
        n_nodes: usize,
        relativity: &str,
        kappa: Option<i32>,
        atomic_number: f64,
        energy_guess: Option<f64>,
    ) -> PyResult<(Array<'py, f64>, f64)> {
        atom::solve_radial(
            self,
            py,
            r,
            potential,
            l,
            n_nodes,
            relativity,
            kappa,
            atomic_number,
            energy_guess,
        )
    }
    fn lda_terms<'py>(
        &self,
        py: Python<'py>,
        density: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Array<'py, f64>> {
        atom::lda_terms(self, py, density)
    }
    #[pyo3(signature=(n,l,charge,radius_bohr,*,intervals=2000))]
    fn confined_radial<'py>(
        &self,
        py: Python<'py>,
        n: usize,
        l: usize,
        charge: f64,
        radius_bohr: f64,
        intervals: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let table = py
            .detach(|| {
                mandacaru_core::basis::radial::confined(
                    &self.inner,
                    n,
                    l,
                    charge,
                    radius_bohr,
                    intervals,
                )
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        let size = table.values.as_slice().len();
        out.set_item(
            "r",
            array(
                py,
                &[size],
                (0..size).map(|i| i as f64 * table.step).collect::<Vec<_>>(),
            )?,
        )?;
        out.set_item(
            "radial",
            array(py, &[size], table.values.as_slice().to_vec())?,
        )?;
        out.set_item("energy", table.energy)?;
        Ok(out)
    }
    #[pyo3(signature=(grid,densities,*,functional="lda",kinetic_densities=None,gradient_densities=None,relativistic=false))]
    fn exchange_correlation<'py>(
        &self,
        py: Python<'py>,
        grid: &PySpatialGrid,
        densities: PyReadonlyArray2<'py, f64>,
        functional: &str,
        kinetic_densities: Option<PyReadonlyArray2<'py, f64>>,
        gradient_densities: Option<PyReadonlyArray2<'py, f64>>,
        relativistic: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if densities.shape() != [2, grid.inner.index.points()] {
            return Err(PyValueError::new_err("densities must have shape (2,ngrid)"));
        }
        let (rho, _memory) = copy(&self.inner, &densities)?;
        if kinetic_densities
            .as_ref()
            .is_some_and(|v| v.shape() != densities.shape())
        {
            return Err(PyValueError::new_err(
                "kinetic densities must match spin densities",
            ));
        }
        let kinetic = kinetic_densities
            .as_ref()
            .map(|v| copy(&self.inner, v))
            .transpose()?;
        if gradient_densities
            .as_ref()
            .is_some_and(|v| v.shape() != [6, grid.inner.index.points()])
        {
            return Err(PyValueError::new_err(
                "gradient densities must have shape (6,ngrid)",
            ));
        }
        let grad = gradient_densities
            .as_ref()
            .map(|v| copy(&self.inner, v))
            .transpose()?;
        let value = py
            .detach(|| {
                mandacaru_core::models::xc::evaluate_fields_relativistic(
                    &self.inner,
                    &grid.inner,
                    &rho,
                    kinetic.as_ref().map(|v| v.0.as_slice()),
                    grad.as_ref().map(|v| v.0.as_slice()),
                    functional,
                    relativistic,
                )
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("energy", value.energy)?;
        if let Some(tau) = value.tau_potentials {
            out.set_item(
                "tau_potentials",
                array(py, &[2, grid.inner.index.points()], tau.as_slice().to_vec())?,
            )?;
        }
        if let Some(gp) = value.gradient_potentials {
            out.set_item(
                "gradient_potentials",
                array(py, &[6, grid.inner.index.points()], gp.as_slice().to_vec())?,
            )?;
        }
        out.set_item(
            "potentials",
            array(
                py,
                &[2, grid.inner.index.points()],
                value.potentials.as_slice().to_vec(),
            )?,
        )?;
        Ok(out)
    }
    #[pyo3(signature=(geometry,coordinates,*,basis_spec="{\"name\":\"HAO\"}"))]
    fn sample_basis<'py>(
        &self,
        py: Python<'py>,
        geometry: &PyGeometry,
        coordinates: PyReadonlyArray2<'py, f64>,
        basis_spec: &str,
    ) -> PyResult<Array<'py, f64>> {
        if coordinates.shape()[1] != 3 {
            return Err(PyValueError::new_err(
                "coordinates must have shape (N,3) in Bohr",
            ));
        }
        let (points, _memory) = copy(&self.inner, &coordinates)?;
        let (m, out) = py
            .detach(|| {
                mandacaru_core::finite(&points, "basis coordinates")?;
                let basis =
                    mandacaru_core::basis::Basis::build(&self.inner, &geometry.inner, basis_spec)?;
                let out = basis.evaluate_points(&self.inner, &points)?;
                Ok::<_, Error>((basis.orbitals.len(), out))
            })
            .map_err(error)?;
        array(py, &[m, points.len() / 3], out.as_slice().to_vec())
    }
    #[pyo3(signature=(geometry,*,basis_spec="{\"name\":\"HAO\"}",spacing_bohr=0.37794522492515404,grid=None,kinetic="spectral",cholesky_tolerance=None,precision="float64"))]
    #[allow(clippy::too_many_arguments)]
    fn molecular_integrals(
        &self,
        py: Python<'_>,
        geometry: &PyGeometry,
        basis_spec: &str,
        spacing_bohr: f64,
        grid: Option<&PySpatialGrid>,
        kinetic: &str,
        cholesky_tolerance: Option<f64>,
        precision: &str,
    ) -> PyResult<molecular::PyIntegrals> {
        let precision =
            mandacaru_core::math::storage::Precision::parse(precision).map_err(error)?;
        let geometry = geometry.inner.clone();
        let grid = match grid {
            Some(grid) => grid.inner.clone(),
            None => mandacaru_core::math::SpatialGrid::from_geometry(
                &geometry,
                [spacing_bohr; 3],
                false,
                false,
            )
            .map_err(error)?,
        };
        let inner = py
            .detach(|| {
                mandacaru_core::molecular::MolecularIntegrals::new(
                    &self.inner,
                    geometry,
                    grid,
                    basis_spec,
                    kinetic,
                    cholesky_tolerance,
                    precision,
                )
            })
            .map_err(error)?;
        Ok(molecular::PyIntegrals {
            inner: std::sync::Arc::new(inner),
        })
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(geometry, grid, metadata, arrays, *, kinetic="spectral", cholesky_tolerance=mandacaru_core::molecular::integrals::DEFAULT_CHOLESKY_TOLERANCE_HA, precision="float64", consume=false))]
    fn paw_molecular_integrals(
        &self,
        py: Python<'_>,
        geometry: &PyGeometry,
        grid: &PySpatialGrid,
        metadata: &str,
        arrays: &Bound<'_, PyDict>,
        kinetic: &str,
        cholesky_tolerance: f64,
        precision: &str,
        consume: bool,
    ) -> PyResult<molecular::PyIntegrals> {
        let precision =
            mandacaru_core::math::storage::Precision::parse(precision).map_err(error)?;
        let mut tables = mandacaru_core::paw::molecular::Arrays::new();
        for py_key in arrays.keys().iter() {
            let key: String = py_key.extract()?;
            let value = arrays.get_item(&py_key)?.ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err("molecular array disappeared during transfer")
            })?;
            let values: PyReadonlyArrayDyn<'_, f64> = value.extract()?;
            super::layout(&values)?;
            tables.insert(
                key,
                self.inner.copy_slice(values.as_slice()?).map_err(error)?,
            );
            if consume {
                arrays.del_item(&py_key)?;
            }
        }
        let _metadata = self.inner.reserve(metadata.len()).map_err(error)?;
        let inner = py
            .detach(|| {
                mandacaru_core::paw::molecular::build(
                    &self.inner,
                    geometry.inner.clone(),
                    grid.inner.clone(),
                    metadata,
                    tables,
                    kinetic,
                    cholesky_tolerance,
                    precision,
                )
            })
            .map_err(error)?;
        Ok(molecular::PyIntegrals {
            inner: Arc::new(inner),
        })
    }
    #[pyo3(signature=(grid,density,*,periodic=false,slab_axis=None))]
    fn poisson<'py>(
        &self,
        py: Python<'py>,
        grid: &PySpatialGrid,
        density: PyReadonlyArray1<'py, Complex64>,
        periodic: bool,
        slab_axis: Option<usize>,
    ) -> PyResult<Array<'py, Complex64>> {
        molecular::poisson(py, &self.inner, grid, density, periodic, slab_axis)
    }
    fn pauli_operator(
        &self,
        py: Python<'_>,
        num_qubits: usize,
        terms: Vec<(String, f64, f64)>,
    ) -> PyResult<quantum::PyOperator> {
        py.detach(|| quantum::operator(&self.inner, num_qubits, terms))
    }
    #[pyo3(signature=(num_qubits,terms,*,order=2,precision="float64"))]
    fn propagator(
        &self,
        py: Python<'_>,
        num_qubits: usize,
        terms: Vec<(String, f64, f64)>,
        order: usize,
        precision: &str,
    ) -> PyResult<advanced::PyPropagator> {
        py.detach(|| advanced::PyPropagator::new(&self.inner, num_qubits, terms, order, precision))
    }
    fn mp2<'py>(
        &self,
        py: Python<'py>,
        one: PyReadonlyArray2<'py, Complex64>,
        two: PyReadonlyArrayDyn<'py, Complex64>,
        occupied: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        advanced::mp2(py, &self.inner, one, two, occupied)
    }
    fn mp2_from_block<'py>(
        &self,
        py: Python<'py>,
        oovv: PyReadonlyArrayDyn<'py, f64>,
        energies: PyReadonlyArray1<'py, f64>,
        occupied: usize,
        canonical: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let m = energies.len();
        if occupied == 0
            || occupied >= m
            || canonical.shape() != [m, m]
            || oovv.shape() != [occupied, occupied, m - occupied, m - occupied]
        {
            return Err(PyValueError::new_err("MP2 block dimensions disagree"));
        }
        let (oovv, _b) = copy(&self.inner, &oovv)?;
        let (energies, _e) = copy(&self.inner, &energies)?;
        let (canonical, _c) = copy(&self.inner, &canonical)?;
        let out = py
            .detach(|| {
                mandacaru_core::molecular::correlation::from_block(
                    &self.inner,
                    &oovv,
                    &energies,
                    occupied,
                    &canonical,
                )
            })
            .map_err(error)?;
        advanced::mp2_result(py, out)
    }
    #[pyo3(signature=(n_modes,num_particles,terms,*,mapping="jordan_wigner"))]
    fn fermion_operator(
        &self,
        py: Python<'_>,
        n_modes: usize,
        num_particles: Option<[usize; 2]>,
        terms: quantum::FermionTerms,
        mapping: &str,
    ) -> PyResult<quantum::PyOperator> {
        py.detach(|| quantum::fermion(&self.inner, n_modes, num_particles, mapping, terms))
    }
    /// `((ladders, re, im), ...)` of spin-orbital integrals `h_pq` and `<pq|rs>`.
    #[pyo3(signature=(one,two=None,*,tol=1e-12))]
    fn fermion_integral_terms(
        &self,
        py: Python<'_>,
        one: &Bound<'_, PyAny>,
        two: Option<&Bound<'_, PyAny>>,
        tol: f64,
    ) -> PyResult<quantum::FermionTerms> {
        quantum::fermion_integral_terms(py, &self.inner, one, two, tol)
    }
    /// `(n_modes, terms)` of spatial (or spin-resolved) integrals in spin-orbital order.
    #[pyo3(signature=(one,two=None,spin=None,*,tol=1e-12))]
    fn fermion_spatial_terms(
        &self,
        py: Python<'_>,
        one: &Bound<'_, PyAny>,
        two: Option<&Bound<'_, PyAny>>,
        spin: Option<&Bound<'_, PyAny>>,
        tol: f64,
    ) -> PyResult<(usize, quantum::FermionTerms)> {
        quantum::fermion_spatial_terms(py, &self.inner, one, two, spin, tol)
    }
    #[pyo3(signature=(path,*,sector=true,dense=false,include_singles=true,sparse=false,precision="float64"))]
    fn load_hamiltonian(
        &self,
        py: Python<'_>,
        path: String,
        sector: bool,
        dense: bool,
        include_singles: bool,
        sparse: bool,
        precision: &str,
    ) -> PyResult<quantum::PyQuantumProblem> {
        let precision = quantum::parse_precision(precision)?;
        if sparse && dense {
            return Err(PyValueError::new_err(
                "choose either dense or sparse storage",
            ));
        }
        let mut inner = py
            .detach(|| {
                mandacaru_core::quantum::QuantumProblem::load(
                    &self.inner,
                    std::path::Path::new(&path),
                    sector,
                    dense,
                    include_singles,
                )
                .map(|problem| problem.with_precision(precision))
            })
            .map_err(error)?;
        if sparse {
            quantum::attach_sparse(py, &mut inner)?;
        }
        Ok(quantum::PyQuantumProblem { inner })
    }
    /// A calculation context of `kpts x bands x threads` processors (`threads=None`: the
    /// default worker count, `MANDACARU_NUM_THREADS`, then `OMP_NUM_THREADS`, then the hardware).
    #[new]
    #[pyo3(signature = (threads=None, kpts=1, bands=1, memory_limit_bytes=34359738368, disk_offload_bytes=None, scratch_dir=None, auto=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        threads: Option<usize>,
        kpts: usize,
        bands: usize,
        memory_limit_bytes: usize,
        disk_offload_bytes: Option<usize>,
        scratch_dir: Option<std::path::PathBuf>,
        auto: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Context::with_offload_and_scratch(
                threads,
                memory_limit_bytes,
                disk_offload_bytes.unwrap_or(mandacaru_core::context::DEFAULT_OFFLOAD_BYTES),
                scratch_dir,
            )
            .and_then(|context| context.with_layout(kpts, bands))
            .and_then(|context| {
                if auto {
                    context.with_auto_layout()
                } else {
                    Ok(context)
                }
            })
            .map_err(error)?,
        })
    }
    /// Whether the processors are spread over the k-point tasks of each region (`auto`, P7).
    #[getter]
    fn auto(&self) -> bool {
        self.inner.auto_layout()
    }
    #[getter]
    fn disk_offload_bytes(&self) -> usize {
        self.inner.offload_threshold()
    }
    /// Hands the pages the allocator holds free back to the operating system; `False` on a
    /// platform without such a call. A best-effort hygiene step between calculations.
    fn release_freed_memory(&self) -> bool {
        self.inner.release_freed_memory()
    }
    /// Bytes this context's archives have written to the scratch folder so far.
    #[getter]
    fn disk_archived_bytes(&self) -> usize {
        self.inner.archived_bytes()
    }
    /// The workers of each band group (the innermost level of the layout).
    #[getter]
    fn threads(&self) -> usize {
        self.inner.layout().threads
    }
    /// The k-point (and spin channel) task groups of the layout.
    #[getter]
    fn kpts(&self) -> usize {
        self.inner.layout().kpts
    }
    /// The occupied-state groups of each k-point task.
    #[getter]
    fn bands(&self) -> usize {
        self.inner.layout().bands
    }
    /// The processor count, `kpts * bands * threads`.
    #[getter]
    fn workers(&self) -> usize {
        self.inner.layout().workers()
    }
    /// The layout as `{"kpts": ..., "bands": ..., "threads": ...}`.
    #[getter]
    fn parallelization(&self) -> std::collections::BTreeMap<&'static str, usize> {
        let layout = self.inner.layout();
        [
            ("kpts", layout.kpts),
            ("bands", layout.bands),
            ("threads", layout.threads),
        ]
        .into_iter()
        .collect()
    }
    #[getter]
    fn memory_limit_bytes(&self) -> usize {
        self.inner.memory_limit()
    }
    #[getter]
    fn memory_used_bytes(&self) -> usize {
        self.inner.memory_used()
    }
    #[getter]
    fn memory_peak_bytes(&self) -> usize {
        self.inner.memory_peak()
    }
    #[getter]
    fn worker_peak(&self) -> usize {
        self.inner.workers_peak()
    }
    #[getter]
    fn workers_launched(&self) -> usize {
        self.inner.workers_total()
    }

    fn workspace(&self, elements: usize) -> PyResult<Workspace> {
        Ok(Workspace {
            buffer: self.inner.allocate(elements).map_err(error)?,
        })
    }

    fn laplacian<'py>(
        &self,
        py: Python<'py>,
        grid: &PyGrid,
        fields: PyReadonlyArrayDyn<'py, f64>,
    ) -> PyResult<Array<'py, f64>> {
        let shape = fields.shape().to_vec();
        if shape.len() != 4 || shape[1..] != grid.inner.shape() {
            return Err(PyValueError::new_err("fields must have shape (N,nx,ny,nz)"));
        }
        let (input, _input) = copy(&self.inner, &fields)?;
        let result = py
            .detach(|| kernels::laplacian(&self.inner, &grid.inner, shape[0], &input))
            .map_err(error)?;
        array(py, &shape, result.as_slice().to_vec())
    }
    fn laplacian_f32<'py>(
        &self,
        py: Python<'py>,
        grid: &PyGrid,
        fields: PyReadonlyArrayDyn<'py, f32>,
    ) -> PyResult<Array<'py, f32>> {
        let shape = fields.shape().to_vec();
        if shape.len() != 4 || shape[1..] != grid.inner.shape() {
            return Err(PyValueError::new_err("fields must have shape (N,nx,ny,nz)"));
        }
        let (input, _input) = copy(&self.inner, &fields)?;
        let result = py
            .detach(|| kernels::laplacian_f32(&self.inner, &grid.inner, shape[0], &input))
            .map_err(error)?;
        array(py, &shape, result.as_slice().to_vec())
    }
    fn one_body<'py>(
        &self,
        py: Python<'py>,
        grid: &PyGrid,
        orbitals: PyReadonlyArray2<'py, Complex64>,
        potential: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Array<'py, Complex64>, Array<'py, Complex64>)> {
        let m = orbitals.shape()[0];
        let (psi, _psi) = complex(&self.inner, &orbitals)?;
        let (potential, _potential) = copy(&self.inner, &potential)?;
        let (kinetic, local) = py
            .detach(|| kernels::one_body(&self.inner, &grid.inner, m, &psi, &potential))
            .map_err(error)?;
        Ok((
            complex_array(py, &[m, m], &kinetic)?,
            complex_array(py, &[m, m], &local)?,
        ))
    }
    fn project<'py>(
        &self,
        py: Python<'py>,
        dv_bohr3: f64,
        orbitals: PyReadonlyArray2<'py, Complex64>,
        projectors: PyReadonlyArray2<'py, Complex64>,
    ) -> PyResult<Array<'py, Complex64>> {
        let (m, g, p) = (
            orbitals.shape()[0],
            orbitals.shape()[1],
            projectors.shape()[0],
        );
        if projectors.shape()[1] != g {
            return Err(PyValueError::new_err(
                "projector and orbital grid lengths differ",
            ));
        }
        let (psi, _psi) = complex(&self.inner, &orbitals)?;
        let (chi, _chi) = complex(&self.inner, &projectors)?;
        let result = py
            .detach(|| kernels::project(&self.inner, g, m, p, dv_bohr3, &psi, &chi))
            .map_err(error)?;
        complex_array(py, &[m, p], &result)
    }
    fn bessel<'py>(
        &self,
        py: Python<'py>,
        l: i32,
        radii: PyReadonlyArray1<'py, f64>,
        wave_numbers: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Array<'py, f64>> {
        let (r, _r) = copy(&self.inner, &radii)?;
        let (k, _k) = copy(&self.inner, &wave_numbers)?;
        let result = py
            .detach(|| kernels::bessel(&self.inner, l, &r, &k))
            .map_err(error)?;
        array(py, &[r.len(), k.len()], result.as_slice().to_vec())
    }
    fn fourier_bessel<'py>(
        &self,
        py: Python<'py>,
        l: i32,
        radii: PyReadonlyArray1<'py, f64>,
        weighted: PyReadonlyArray1<'py, f64>,
        wave_numbers: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Array<'py, f64>> {
        let (r, _r) = copy(&self.inner, &radii)?;
        let (w, _w) = copy(&self.inner, &weighted)?;
        let (k, _k) = copy(&self.inner, &wave_numbers)?;
        let result = py
            .detach(|| kernels::fourier_bessel(&self.inner, l, &r, &w, &k))
            .map_err(error)?;
        array(py, &[k.len()], result.as_slice().to_vec())
    }
    fn radial_hartree<'py>(
        &self,
        py: Python<'py>,
        r: PyReadonlyArray1<'py, f64>,
        density: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Array<'py, f64>> {
        models::radial_hartree(self, py, r, density)
    }
    fn eigenpair<'py>(
        &self,
        py: Python<'py>,
        diagonal: PyReadonlyArray1<'py, f64>,
        off_diagonal: PyReadonlyArray1<'py, f64>,
        index: usize,
    ) -> PyResult<(f64, Array<'py, f64>)> {
        let (d, _d) = copy(&self.inner, &diagonal)?;
        let (e, _e) = copy(&self.inner, &off_diagonal)?;
        let (value, vector) = py
            .detach(|| kernels::eigenpair(&self.inner, &d, &e, index))
            .map_err(error)?;
        Ok((value, array(py, &[d.len()], vector.as_slice().to_vec())?))
    }
    #[pyo3(signature=(radii,potential,projectors,coupling,overlap,*,state=0,vectors=true))]
    fn paw_eigenpair<'py>(
        &self,
        py: Python<'py>,
        radii: PyReadonlyArray1<'py, f64>,
        potential: PyReadonlyArray1<'py, f64>,
        projectors: PyReadonlyArray2<'py, f64>,
        coupling: PyReadonlyArray2<'py, f64>,
        overlap: PyReadonlyArray2<'py, f64>,
        state: usize,
        vectors: bool,
    ) -> PyResult<(f64, Option<Array<'py, f64>>)> {
        let n = radii.len();
        let rank = projectors.shape()[0];
        if projectors.shape()[1] != n
            || coupling.shape() != [rank, rank]
            || overlap.shape() != [rank, rank]
        {
            return Err(PyValueError::new_err(
                "PAW projectors must be (rank,nodes) and coupling/overlap (rank,rank)",
            ));
        }
        let (radii, _r) = copy(&self.inner, &radii)?;
        let (potential, _v) = copy(&self.inner, &potential)?;
        let (projectors, _p) = copy(&self.inner, &projectors)?;
        let (coupling, _d) = copy(&self.inner, &coupling)?;
        let (overlap, _q) = copy(&self.inner, &overlap)?;
        let result = py
            .detach(|| {
                mandacaru_core::paw::spectrum::eigenpair(
                    &self.inner,
                    mandacaru_core::paw::spectrum::Channel {
                        radii: &radii,
                        potential: &potential,
                        projectors: &projectors,
                        coupling: &coupling,
                        overlap: &overlap,
                        rank,
                    },
                    state,
                    vectors,
                )
            })
            .map_err(error)?;
        let vector = result
            .vector
            .as_ref()
            .map(|v| array(py, &[n], v.as_slice().to_vec()))
            .transpose()?;
        Ok((result.energy, vector))
    }
    #[pyo3(signature=(coefficient, source, initial, step_squared, boundary, inward=false))]
    fn numerov<'py>(
        &self,
        py: Python<'py>,
        coefficient: PyReadonlyArray1<'py, f64>,
        source: PyReadonlyArray1<'py, f64>,
        initial: PyReadonlyArray1<'py, f64>,
        step_squared: f64,
        boundary: usize,
        inward: bool,
    ) -> PyResult<Array<'py, f64>> {
        let (f, _f) = copy(&self.inner, &coefficient)?;
        let (s, _s) = copy(&self.inner, &source)?;
        let (u, _u) = copy(&self.inner, &initial)?;
        let result = py
            .detach(|| kernels::numerov(&self.inner, &f, &s, &u, step_squared, boundary, inward))
            .map_err(error)?;
        array(py, &[f.len()], result.as_slice().to_vec())
    }
    #[pyo3(signature=(coordinates, center, support, knots, coefficients, cutoff, l, ms, derivative=-1))]
    fn real_shell<'py>(
        &self,
        py: Python<'py>,
        coordinates: PyReadonlyArray2<'py, f64>,
        center: [f64; 3],
        support: f64,
        knots: PyReadonlyArray1<'py, f64>,
        coefficients: PyReadonlyArray1<'py, f64>,
        cutoff: f64,
        l: i32,
        ms: PyReadonlyArray1<'py, i32>,
        derivative: i32,
    ) -> PyResult<Array<'py, f64>> {
        if coordinates.shape()[0] != 3 {
            return Err(PyValueError::new_err("coordinates must have shape (3,G)"));
        }
        let points = coordinates.shape()[1];
        let (xyz, _xyz) = copy(&self.inner, &coordinates)?;
        let (b, _b) = copy(&self.inner, &knots)?;
        let (c, _c) = copy(&self.inner, &coefficients)?;
        let (ms, _ms) = copy(&self.inner, &ms)?;
        let spline = kernels::Spline::new(&b, &c, cutoff, l).map_err(error)?;
        let result = py
            .detach(|| {
                kernels::real_shell(
                    &self.inner,
                    [&xyz[..points], &xyz[points..2 * points], &xyz[2 * points..]],
                    center,
                    support,
                    &spline,
                    &ms,
                    derivative,
                )
            })
            .map_err(error)?;
        array(py, &[ms.len(), points], result.as_slice().to_vec())
    }
    #[pyo3(signature=(geometry, functional, volume_ratios=None, s_r=None, r_max_angstrom=None, l_decay_angstrom=None))]
    fn tkatchenko_scheffler<'py>(
        &self,
        py: Python<'py>,
        geometry: &PyGeometry,
        functional: &str,
        volume_ratios: Option<PyReadonlyArray1<'py, f64>>,
        s_r: Option<f64>,
        r_max_angstrom: Option<f64>,
        l_decay_angstrom: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ratios = match volume_ratios {
            Some(ref v) => Some(copy(&self.inner, v)?),
            None => None,
        };
        let ratios_slice = ratios.as_ref().map(|(vec, _res)| vec.as_slice());
        let out = py
            .detach(|| {
                mandacaru_core::models::ts::tkatchenko_scheffler(
                    &geometry.inner,
                    functional,
                    ratios_slice,
                    s_r,
                    r_max_angstrom,
                    l_decay_angstrom,
                )
            })
            .map_err(error)?;
        let n = geometry.inner.numbers().len();
        let dict = PyDict::new(py);
        dict.set_item("energy_ha", out.energy_ha)?;
        dict.set_item("energy_ev", out.energy_ev)?;
        let mut forces_ha_flat = Vec::with_capacity(n * 3);
        let mut forces_ev_flat = Vec::with_capacity(n * 3);
        for i in 0..n {
            for a in 0..3 {
                forces_ha_flat.push(out.forces_ha_bohr[i][a]);
                forces_ev_flat.push(out.forces_ev_angstrom[i][a]);
            }
        }
        dict.set_item("forces_ha_bohr", array(py, &[n, 3], forces_ha_flat)?)?;
        dict.set_item("forces_ev_angstrom", array(py, &[n, 3], forces_ev_flat)?)?;
        Ok(dict)
    }

    #[pyo3(signature=(lattice_columns))]
    fn periodic_reciprocal_vectors<'py>(
        &self,
        py: Python<'py>,
        lattice_columns: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Array<'py, f64>> {
        let cell_slice = lattice_columns.as_slice()?;
        if cell_slice.len() != 9 {
            return Err(PyValueError::new_err("lattice_columns must be 3x3"));
        }
        let a: [f64; 9] = cell_slice.try_into().expect("a (3, 3) lattice");
        let b = mandacaru_core::math::grid::reciprocal_matrix(&a).map_err(error)?;
        array(py, &[3, 3], b.to_vec())
    }
}

/// The crystal setup of a request (`Context.periodic_problem_from_request`): the parsed input with
/// the dataset files (and their content digests) of `dataset_paths`, indexed by species.
pub(crate) fn setup_from_request(
    ctx: &Context,
    v: &serde_json::Value,
    dataset_paths: &[String],
) -> PyResult<mandacaru_core::periodic::setup::PeriodicSetup> {
    let mut input = mandacaru_core::periodic::setup::parse_input_json(v).map_err(error)?;
    if input.dataset_files.is_none() && !dataset_paths.is_empty() {
        let mut files = Vec::with_capacity(dataset_paths.len());
        for p in dataset_paths {
            let digest =
                mandacaru_core::paw::digest::dataset_content_sha256(ctx, std::path::Path::new(p))
                    .map_err(error)?;
            files.push((p.clone(), digest));
        }
        // The supplied paths are indexed by species. Store them in atom
        // order, including when the species and atom counts happen to match.
        input.dataset_files = Some(
            input
                .atoms
                .iter()
                .map(|atom| {
                    files.get(atom.species).cloned().ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(
                            "atom dataset index is out of range",
                        )
                    })
                })
                .collect::<PyResult<Vec<_>>>()?,
        );
    }
    let mut datasets = Vec::with_capacity(dataset_paths.len());
    for p in dataset_paths {
        datasets.push(std::sync::Arc::new(
            mandacaru_core::paw::record::PawDataset::read(ctx, std::path::Path::new(p))
                .map_err(error)?,
        ));
    }
    let directions = mandacaru_core::periodic::setup::parse_directions_json(v).map_err(error)?;
    mandacaru_core::periodic::setup::create_setup_directed(ctx, input, directions, datasets)
        .map_err(error)
}

/// The worker count a context takes when none is requested (`MANDACARU_NUM_THREADS`, then
/// `OMP_NUM_THREADS`, then the hardware parallelism).
#[pyfunction]
pub fn num_threads() -> usize {
    mandacaru_core::default_threads()
}

/// The hardware threads this process may use: the width of a dense product over a grid.
#[pyfunction]
pub fn grid_blas_threads() -> usize {
    mandacaru_core::hardware_threads()
}

/// The workers each of `workers` concurrent jobs may use (the hardware threads shared out).
#[pyfunction]
pub fn worker_threads(workers: usize) -> usize {
    mandacaru_core::worker_threads(workers)
}
