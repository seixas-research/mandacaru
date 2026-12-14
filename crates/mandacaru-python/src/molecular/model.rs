use super::*;

#[pyclass(name = "MolecularModel", module = "mandacaru._native", frozen)]
pub struct PyModel {
    pub(super) context: Context,
    pub(crate) source: Arc<Model>,
}
impl PyModel {
    pub(super) fn inner(&self) -> &Model {
        &self.source
    }
}
#[pymethods]
impl PyModel {
    #[getter]
    fn orbital_symmetry_sets(&self) -> Vec<Vec<usize>> {
        self.inner().orbital_symmetry_sets.clone()
    }
    /// The point-group irreps of the source orbitals of a selection made with `symmetry`
    /// (`molecular::irreps`), or `None`: `group`, `subgroup`, `generators`, `elements`, `order`,
    /// `sets` with their `decomposition` (`(signature, count)` pairs; empty when the multiplet is
    /// not adapted), per orbital `signatures` (`None` without one) and `labels`, `irrep_names`
    /// by signature bits, `violation`, and `reason` for a molecule whose irreps are unavailable.
    #[getter]
    fn orbital_irreps<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(irreps) = &self.inner().orbital_irreps else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        out.set_item("group", &irreps.group)?;
        out.set_item("subgroup", &irreps.subgroup)?;
        out.set_item("generators", &irreps.generators)?;
        out.set_item("elements", &irreps.elements)?;
        out.set_item("order", irreps.order)?;
        out.set_item("sets", &irreps.sets)?;
        let decomposition: Vec<Vec<(Vec<i8>, usize)>> = irreps
            .decomposition
            .iter()
            .map(|set| {
                set.iter()
                    .map(|(signature, count)| (signature.0.clone(), *count))
                    .collect()
            })
            .collect();
        out.set_item("decomposition", decomposition)?;
        let signatures: Vec<Option<Vec<i8>>> = irreps
            .orbital
            .iter()
            .map(|signature| signature.as_ref().map(|s| s.0.clone()))
            .collect();
        out.set_item("signatures", signatures)?;
        out.set_item("labels", &irreps.labels)?;
        out.set_item("irrep_names", &irreps.irrep_names)?;
        out.set_item("violation", irreps.violation)?;
        out.set_item("reason", &irreps.reason)?;
        Ok(Some(out))
    }
    #[getter]
    fn crystal_point_symmetry(&self) -> Option<PointSymmetryTuple> {
        self.inner().crystal_point_symmetry.as_ref().map(|s| {
            (
                s.labels.clone(),
                s.characters
                    .iter()
                    .map(|row| row.iter().map(|c| (c.re, c.im)).collect())
                    .collect(),
            )
        })
    }
    #[getter]
    fn one_body<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, C64>> {
        let n = if self.inner().spinor {
            2 * self.inner().m
        } else {
            self.inner().m
        };
        array(py, &[n, n], self.inner().one.as_slice().to_vec())
    }
    #[getter]
    fn two_body<'py>(&self, py: Python<'py>) -> PyResult<Array<'py, C64>> {
        let n = if self.inner().spinor {
            2 * self.inner().m
        } else {
            self.inner().m
        };
        let two = self
            .inner()
            .dense_two(&self.context, "two_body")
            .map_err(error)?;
        array(py, &[n, n, n, n], two.to_vec())
    }
    /// The two-body representation and, when double-factorized, its truncation and size.
    #[getter]
    fn two_body_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let model = self.inner();
        let out = PyDict::new(py);
        out.set_item("representation", model.representation())?;
        if let Some(f) = &model.factorized {
            out.set_item("truncation_ha", f.truncation)?;
            out.set_item("leaves", f.leaves.len())?;
            out.set_item("candidates", f.candidates)?;
            out.set_item("eigenpairs", f.eigenpairs)?;
            out.set_item("kept", f.kept)?;
            out.set_item("stored_numbers", f.stored_numbers())?;
            out.set_item("error_bound_ha", f.error_bound)?;
            if let Some(gap) = f.truncation_gap {
                out.set_item("truncation_gap", gap.relative)?;
                out.set_item("truncation_gap_leaf", gap.leaf)?;
            }
            if let Some(crossing) = f.crossing() {
                out.set_item("crossing_leaf", crossing.leaf)?;
                out.set_item("crossing_gap", crossing.gap)?;
                out.set_item("crossing_rate_per_bohr", crossing.rate)?;
                out.set_item("crossing_distance_bohr", crossing.distance)?;
            }
        } else if let Some(f) = &model.spinor_factorized {
            out.set_item("truncation_ha", f.truncation)?;
            out.set_item("leaves", f.leaves.len())?;
            out.set_item("candidates", f.candidates)?;
            out.set_item("eigenpairs", f.eigenpairs)?;
            out.set_item("kept", f.kept)?;
            out.set_item("stored_numbers", f.stored_numbers())?;
            out.set_item("error_bound_ha", f.error_bound)?;
        }
        Ok(out)
    }
    #[getter]
    fn orbital_rotation<'py>(&self, py: Python<'py>) -> PyResult<Option<Array<'py, C64>>> {
        self.inner()
            .orbital_rotation
            .as_ref()
            .map(|r| matrix(py, &r.matrix))
            .transpose()
    }
    #[getter]
    fn selection_occupations<'py>(&self, py: Python<'py>) -> PyResult<Option<Array<'py, f64>>> {
        self.inner()
            .orbital_rotation
            .as_ref()
            .map(|r| array(py, &[r.occupations.len()], r.occupations.clone()))
            .transpose()
    }
    #[getter]
    fn mp2_correlation_energy(&self) -> Option<f64> {
        self.inner()
            .orbital_rotation
            .as_ref()
            .map(|r| r.correlation_energy)
    }
    fn mp2<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let model = self.inner();
        if model.spinor || model.particles[0] != model.particles[1] {
            return Err(PyValueError::new_err(
                "native MP2 requires a closed-shell spatial model",
            ));
        }
        let two = model
            .dense_two(&self.context, "mp2_natural_orbitals")
            .map_err(error)?;
        let out = py
            .detach(|| {
                mandacaru_molecular::correlation::natural_orbitals(
                    &self.context,
                    model.m,
                    model.one.as_slice(),
                    &two,
                    model.particles[0],
                    model.exchange_madelung,
                )
            })
            .map_err(error)?;
        crate::advanced::mp2_result(py, out)
    }
    #[getter]
    fn orbital_indices(&self) -> Vec<usize> {
        self.inner().orbital_indices.clone()
    }
    #[getter]
    fn frozen_indices(&self) -> Vec<usize> {
        self.inner().frozen_indices.clone()
    }
    #[getter]
    fn context(&self) -> crate::PyContext {
        crate::PyContext {
            inner: self.context.clone(),
        }
    }
    #[pyo3(signature=(path,*,mapping="jordan_wigner"))]
    fn save(&self, py: Python<'_>, path: String, mapping: &str) -> PyResult<()> {
        // On a group of ranks only the rank 0 writes.
        if !crate::group::writes_output() {
            return Ok(());
        }
        py.detach(|| {
            self.inner()
                .save(&self.context, std::path::Path::new(&path), mapping)
        })
        .map_err(error)
    }
    #[pyo3(signature=(path,*,mapping="jordan_wigner",compression="zstd"))]
    fn save_parquet(
        &self,
        py: Python<'_>,
        path: String,
        mapping: &str,
        compression: &str,
    ) -> PyResult<()> {
        let codec = mandacaru_parquet::Codec::parse(compression).map_err(error)?;
        if !crate::group::writes_output() {
            return Ok(());
        }
        py.detach(|| {
            self.inner()
                .save_parquet(&self.context, std::path::Path::new(&path), mapping, codec)
        })
        .map_err(error)
    }
    #[getter]
    fn n_spatial_orbitals(&self) -> usize {
        self.inner().m
    }
    #[getter]
    fn num_particles(&self) -> [usize; 2] {
        self.inner().particles
    }
    #[getter]
    fn constant_energy(&self) -> f64 {
        self.inner().constant
    }
    #[getter]
    fn spinor(&self) -> bool {
        self.inner().spinor
    }
    fn reduce(&self, py: Python<'_>, frozen: Vec<usize>, active: Vec<usize>) -> PyResult<Self> {
        let model = py
            .detach(|| self.inner().reduce(&self.context, &frozen, &active))
            .map_err(error)?;
        Ok(Self {
            context: self.context.clone(),
            source: Arc::new(model),
        })
    }
    /// The model restricted to the active space `specification` (the JSON of the `active_space`
    /// option) chosen among its own orbitals, the frozen core folded in.
    fn active_space(&self, py: Python<'_>, specification: &str) -> PyResult<Self> {
        let model = py
            .detach(|| self.inner().with_active_space(&self.context, specification))
            .map_err(error)?;
        Ok(Self {
            context: self.context.clone(),
            source: Arc::new(model),
        })
    }
    fn fermion_terms(&self, py: Python<'_>) -> PyResult<crate::quantum::FermionTerms> {
        let n = 2 * self.inner().m;
        let _terms = self
            .context
            .reserve(mandacaru_math::product(&[n, n, n, n, 128]).map_err(error)?)
            .map_err(error)?;
        Ok(py
            .detach(|| self.inner().fermion_terms())
            .map_err(error)?
            .into_iter()
            .map(|(l, c)| (l, c.re, c.im))
            .collect())
    }
    #[pyo3(signature=(mapping="jordan_wigner"))]
    fn operator(&self, py: Python<'_>, mapping: &str) -> PyResult<PyOperator> {
        let inner = py
            .detach(|| self.inner().operator(&self.context, mapping))
            .map_err(error)?;
        Ok(PyOperator {
            context: self.context.clone(),
            inner,
        })
    }
    #[pyo3(signature=(*,mapping="jordan_wigner",sector=true,symmetry_sector=false,dense=false,include_singles=true,sparse=false,pool="fermionic",precision="float64",taper=false,register_free=false,measurement="qwc",bloch_momentum=None,whole_pool=None))]
    #[allow(clippy::too_many_arguments)]
    fn problem(
        &self,
        py: Python<'_>,
        mapping: &str,
        sector: bool,
        symmetry_sector: bool,
        dense: bool,
        include_singles: bool,
        sparse: bool,
        pool: &str,
        precision: &str,
        taper: bool,
        register_free: bool,
        measurement: &str,
        bloch_momentum: Option<BlochMomentumSpec>,
        whole_pool: Option<String>,
    ) -> PyResult<PyQuantumProblem> {
        let measurement = Measurement::parse(measurement).map_err(error)?;
        let precision = crate::quantum::parse_precision(precision)?;
        let register_free =
            crate::group::register_free_on_ranks(register_free, symmetry_sector).map_err(error)?;
        let options = ProblemOptions {
            mapping: mapping.to_string(),
            sector,
            symmetry_sector,
            dense,
            include_singles,
            sparse,
            pool: pool.to_string(),
            precision,
            taper,
            register_free,
            measurement,
            bloch_momentum: bloch_momentum
                .map(|(mesh, orbital_k)| mandacaru_algebra::CrystalMomentum::new(mesh, orbital_k))
                .transpose()
                .map_err(error)?,
            whole_pool,
        };
        let inner = crate::quantum::by_precision!(precision, T => py
            .detach(|| self.inner().problem_with_as::<T>(&self.context, &options))
            .map_err(error)?);
        Ok(PyQuantumProblem { inner })
    }
    #[pyo3(signature=(mapping="jordan_wigner"))]
    fn reference_state<'py>(&self, py: Python<'py>, mapping: &str) -> PyResult<Array<'py, C64>> {
        let out = py
            .detach(|| {
                let encoding = Encoding::new(mapping, 2 * self.inner().m, self.inner().particles)?;
                let basis = Basis::register(&self.context, encoding.n_qubits())?;
                let mut state = self.context.allocate::<C64>(basis.len())?;
                state.as_mut_slice()[encoding.reference() as usize] = C64::new(1., 0.);
                Ok::<_, mandacaru_math::Error>(state)
            })
            .map_err(error)?;
        array(py, &[out.as_slice().len()], out.as_slice().to_vec())
    }
}
