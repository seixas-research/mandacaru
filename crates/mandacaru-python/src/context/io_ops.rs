use super::*;

impl PyContext {
    pub(super) fn density_of_states_impl<'py>(
        &self,
        py: Python<'py>,
        levels: PyReadonlyArray3<'py, f64>,
        weights: Option<PyReadonlyArray1<'py, f64>>,
        axis: PyReadonlyArray1<'py, f64>,
        width_ha: f64,
        spinor: bool,
    ) -> PyResult<Array<'py, f64>> {
        let shape: [usize; 3] = levels
            .shape()
            .try_into()
            .map_err(|_| PyValueError::new_err("levels must be 3-dimensional"))?;
        let degeneracy = mandacaru_math::derived::level_degeneracy(shape[0], spinor);
        let (levels, _levels) = copy(&self.inner, &levels)?;
        let (weights_vec, _weights_res) = match weights {
            Some(w) => {
                let (v, r) = copy(&self.inner, &w)?;
                (v, Some(r))
            }
            None => (
                mandacaru_math::derived::uniform_weights(shape[1]).map_err(error)?,
                None,
            ),
        };
        let (axis, _axis) = copy(&self.inner, &axis)?;
        let out = py
            .detach(|| {
                mandacaru_models::spectrum::gaussian_dos(
                    &self.inner,
                    mandacaru_models::spectrum::DosInput {
                        shape,
                        levels: &levels,
                        weights: &weights_vec,
                    },
                    &axis,
                    width_ha,
                    degeneracy,
                )
            })
            .map_err(error)?;
        array(py, &[axis.len()], out.as_slice().to_vec())
    }

    pub(super) fn quantum_problem_impl(
        &self,
        py: Python<'_>,
        operator: &quantum::PyOperator,
        n_spatial_orbitals: usize,
        num_particles: [usize; 2],
        mapping: &str,
        sector: bool,
        symmetry_sector: bool,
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
        let space = crate::group::problem_space(register_free, sector, symmetry_sector)
            .map_err(crate::error)?;
        let modes = n_spatial_orbitals
            .checked_mul(2)
            .ok_or(Error::Overflow)
            .map_err(error)?;
        let encoding =
            mandacaru_algebra::Encoding::new(mapping, modes, num_particles).map_err(error)?;
        // The problem's own pool (the collinear fermionic one, or a spinor problem's spin-orbit
        // one) stays as built; any other name replaces it, and a spinor problem refuses the
        // names that keep the spin of an excitation.
        let shape = quantum::Shape {
            pool,
            taper,
            symmetry_sector,
            dense: false,
            sparse,
            include_singles,
        };
        let inner = match precision {
            mandacaru_math::storage::Precision::Float64 => {
                let operator = py
                    .detach(|| operator.inner.copy_into(&self.inner))
                    .map_err(error)?;
                quantum::Problem::Float64(self.problem_of(py, encoding, operator, space, &shape)?)
            }
            mandacaru_math::storage::Precision::Float32 => {
                let operator = py
                    .detach(|| quantum::operator_in::<f32>(&self.inner, &operator.inner))
                    .map_err(error)?;
                quantum::Problem::Float32(self.problem_of(py, encoding, operator, space, &shape)?)
            }
        };
        Ok(quantum::PyQuantumProblem { inner })
    }
    /// The problem of `operator` under `encoding`, shaped as the call asks.
    fn problem_of<T: mandacaru_algebra::Scalar>(
        &self,
        py: Python<'_>,
        encoding: mandacaru_algebra::Encoding,
        operator: mandacaru_algebra::Operator<T>,
        space: mandacaru_quantum::Space,
        shape: &quantum::Shape<'_>,
    ) -> PyResult<mandacaru_quantum::QuantumProblem<T>> {
        let problem = py
            .detach(|| {
                mandacaru_quantum::QuantumProblem::from_operator_in(
                    &self.inner,
                    encoding,
                    operator,
                    space,
                    false,
                    shape.include_singles,
                )
            })
            .map_err(error)?;
        quantum::shaped(py, problem, shape)
    }

    pub(super) fn nonlocal_correlation_impl<'py>(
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
        let options = mandacaru_models::nonlocal::Options {
            b,
            c,
            q_min,
            q_cut,
            nodes,
            padding,
        };
        let terms = py
            .detach(|| {
                mandacaru_models::nonlocal::calculate(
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

    pub(super) fn write_field_impl(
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
        // On a group of ranks only the rank 0 writes.
        if !crate::group::writes_output() {
            return Ok(());
        }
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
            mandacaru_math::volumetric::Field {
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

    pub(super) fn write_bands_impl(
        &self,
        py: Python<'_>,
        path: &str,
        energies: PyReadonlyArrayDyn<'_, f64>,
        reciprocal_cell: [[f64; 3]; 3],
        fermi_level: f64,
        comment: &str,
    ) -> PyResult<()> {
        if !crate::group::writes_output() {
            return Ok(());
        }
        let shape: [usize; 4] = energies
            .shape()
            .try_into()
            .map_err(|_| PyValueError::new_err("band grid must be four-dimensional"))?;
        let (data, _memory) = copy(&self.inner, &energies)?;
        py.detach(|| {
            mandacaru_math::volumetric::bxsf(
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

    pub(super) fn read_bands_impl<'py>(
        &self,
        py: Python<'py>,
        path: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let grid = py
            .detach(|| {
                mandacaru_math::volumetric::read_bxsf(&self.inner, std::path::Path::new(path))
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("energies", array(py, &grid.shape, grid.data)?)?;
        out.set_item("reciprocal_cell", grid.cell)?;
        out.set_item("fermi_level", grid.fermi)?;
        Ok(out)
    }

    pub(super) fn read_snapshot_impl(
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

    pub(super) fn read_snapshot_header_impl(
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

    pub(super) fn write_parquet_impl(
        &self,
        py: Python<'_>,
        path: &str,
        columns: &Bound<'_, PyDict>,
        metadata: &Bound<'_, PyDict>,
        compression: &str,
    ) -> PyResult<()> {
        crate::parquet::write_parquet_with_ctx(
            &self.inner,
            py,
            path,
            columns,
            metadata,
            compression,
        )
    }

    pub(super) fn parse_snapshot_impl(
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

    pub(super) fn qwc_groups_impl(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        weights: Option<Vec<f64>>,
    ) -> PyResult<Vec<(String, Vec<usize>)>> {
        let out = py
            .detach(|| {
                mandacaru_quantum::measurement::qwc(&self.inner, &labels, weights.as_deref())
            })
            .map_err(error)?;
        Ok(out.groups)
    }

    pub(super) fn count_expectations_impl(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        counts: Vec<(String, f64)>,
    ) -> PyResult<Vec<f64>> {
        py.detach(|| mandacaru_quantum::measurement::expectations(&self.inner, &labels, &counts))
            .map_err(error)
    }

    pub(super) fn count_statistics_impl(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        counts: std::collections::HashMap<String, f64>,
        frame: (Vec<String>, Vec<f64>, &str),
        verifier: Option<PyRef<'_, crate::verification::PyVerifier>>,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        // A mapping has no order: sort it, so the sums of a read do not depend on the hashing.
        let mut counts: Vec<(String, f64)> = counts.into_iter().collect();
        counts.sort_by(|a, b| a.0.cmp(&b.0));
        let (circuit, angles, basis) = frame;
        let verifier = verifier.map(|v| v.inner.clone());
        py.detach(|| match &verifier {
            Some(verifier) => {
                verifier.read(&self.inner, &circuit, &angles, basis, &labels, &counts)
            }
            None => mandacaru_quantum::measurement::count_statistics(&self.inner, &labels, &counts),
        })
        .map_err(error)
    }

    pub(super) fn qwc_hamiltonian_impl(
        &self,
        py: Python<'_>,
        terms: Vec<QwcTerm>,
        drop_identity: bool,
        atol: f64,
    ) -> PyResult<QwcHamiltonianOut> {
        let out = py
            .detach(|| {
                mandacaru_quantum::measurement::qwc_hamiltonian(
                    &self.inner,
                    &terms,
                    drop_identity,
                    atol,
                )
            })
            .map_err(error)?;
        Ok((out.groups, out.identity))
    }

    pub(super) fn basis_chunks_impl(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        max_bases: Option<u64>,
        weights: Option<Vec<f64>>,
    ) -> PyResult<Vec<Vec<usize>>> {
        py.detach(|| {
            mandacaru_quantum::measurement::basis_chunks(
                &self.inner,
                &labels,
                weights.as_deref(),
                max_bases,
            )
        })
        .map_err(error)
    }

    pub(super) fn state_expectations_impl(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        state: super::StateAmplitudes<'_>,
    ) -> PyResult<Vec<f64>> {
        use mandacaru_quantum::measurement::state_expectations;
        match state {
            super::StateAmplitudes::Float32(state) => {
                let state = state.as_slice()?.to_vec();
                // Computed in float32; the answer is Python floats.
                py.detach(|| state_expectations(&self.inner, &labels, &state))
                    .map(|values| values.into_iter().map(f64::from).collect())
                    .map_err(error)
            }
            super::StateAmplitudes::Float64(state) => {
                let state = state.as_slice()?.to_vec();
                py.detach(|| state_expectations(&self.inner, &labels, &state))
                    .map_err(error)
            }
        }
    }

    pub(super) fn compile_circuit_impl(
        &self,
        py: Python<'_>,
        num_qubits: usize,
        occupied: Vec<usize>,
        generators: Vec<Vec<(String, f64, f64)>>,
        parameters: Vec<f64>,
    ) -> PyResult<Vec<GateRecord>> {
        let out = py
            .detach(|| {
                mandacaru_quantum::measurement::compile(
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

    pub(super) fn measurement_cost_impl(
        &self,
        bases: u64,
        max_bases_per_job: Option<u64>,
        job_per_basis: bool,
        shots: u64,
        noise_factors: u64,
        randomizations: u64,
        shots_per_randomization: u64,
    ) -> PyResult<(u64, u64)> {
        mandacaru_quantum::measurement::measurement_cost(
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

    pub(super) fn load_hamiltonian_impl(
        &self,
        py: Python<'_>,
        path: String,
        sector: bool,
        symmetry_sector: bool,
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
        let document = py
            .detach(|| {
                mandacaru_core::persistence::Document::read(
                    &self.inner,
                    std::path::Path::new(&path),
                    mandacaru_core::persistence::HAMILTONIAN,
                )
            })
            .map_err(error)?;
        let space =
            mandacaru_quantum::Space::requested(false, sector, symmetry_sector).map_err(error)?;
        let inner = quantum::by_precision!(precision, T => {
            let problem = py
                .detach(|| {
                    document.problem_in::<T>(
                        &self.inner,
                        space,
                        dense && !symmetry_sector,
                        include_singles,
                    )
                })
                .map_err(error)?;
            // The file's own pool stays as built.
            let shape = quantum::Shape {
                pool: &problem.pool_name.clone(),
                taper: false,
                symmetry_sector,
                dense,
                sparse,
                include_singles,
            };
            quantum::shaped(py, problem, &shape)?
        });
        Ok(quantum::PyQuantumProblem { inner })
    }
}
