//! Execution context and dispatch to Python-independent scientific operations.
use super::periodic_group::Split;
use super::periodic_held::Built;
use super::{
    advanced, array, atom, complex, complex_array, copy, error, models, molecular, periodic,
    persistence, quantum, Array, PyGeometry, PyGrid, PySpatialGrid, Workspace,
};
use mandacaru_math::{kernels, product, Context, Error};
use mandacaru_periodic::{ewald::Ewald, spectrum, spectrum::Smearing, Crystal};
use numpy::{
    Complex64, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use periodic::PyCrystal;
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use std::sync::Arc;
type GateRecord = (String, usize, Option<usize>, Option<f64>);
type GroupedColumns<'py> = (Vec<String>, Vec<Array<'py, f64>>);
type QwcTerm = (String, f64, f64);
type QwcGroup = (String, Vec<QwcTerm>);
type QwcHamiltonianOut = (Vec<QwcGroup>, f64);

mod io_ops;
mod kernel_ops;
mod periodic_ops;
pub(crate) use periodic_ops::{medium_setup_from_request, setup_from_request};

/// The amplitudes of a state of either precision.
#[derive(FromPyObject)]
pub(crate) enum StateAmplitudes<'py> {
    Float32(numpy::PyReadonlyArray1<'py, numpy::Complex32>),
    Float64(numpy::PyReadonlyArray1<'py, mandacaru_math::C64>),
}

#[pyclass(name = "Context", module = "mandacaru._native", frozen)]
pub(crate) struct PyContext {
    pub(crate) inner: Context,
}

/// The settings of a proposal-model training a caller enters as `f64`: each is rounded once into
/// the precision the training runs in.
struct ProposalTraining {
    fractions: Vec<f64>,
    seed: u64,
    folds: Option<usize>,
    epochs: usize,
    mixing: f64,
    temperature: f64,
    kinds: Vec<mandacaru_quantum::search::learning::training::Kind>,
}
impl ProposalTraining {
    fn fit_json<T: mandacaru_math::Real>(
        &self,
        context: &Context,
        data: &str,
        group_by: &str,
    ) -> mandacaru_math::Result<String> {
        use mandacaru_quantum::search::learning::training::{self, Options};
        let options = Options::<T> {
            fractions: quantum::entered(&self.fractions),
            seed: self.seed,
            folds: self.folds,
            epochs: self.epochs,
            mixing: T::constant(self.mixing),
            temperature: T::constant(self.temperature),
            kinds: self.kinds.clone(),
            ..Default::default()
        };
        training::fit_json(context, data, group_by, &options)
    }
}

/// The memory budget of a binding call that is handed no `Context` of its own: one gigabyte, a
/// ceiling and not an allocation (a call reserves only what it uses). Symmetry detection, the
/// finite-size grid kernels and the Fourier spectrum share it. An address-space bound such as
/// `usize::MAX` is refused by `Context::new`.
pub(crate) const DEFAULT_MEMORY_BYTES: usize = 1 << 30;

/// The one context a binding call without a `Context` of its own runs in: `threads` (`None` for
/// the hardware default, `Some(1)` for a call that is serial anyway) and
/// [`DEFAULT_MEMORY_BYTES`].
pub(crate) fn default_context(threads: Option<usize>) -> PyResult<Context> {
    Context::new(threads, DEFAULT_MEMORY_BYTES).map_err(error)
}

/// The caller's context, or [`default_context`] when the call gives none.
pub(crate) fn context_or(
    given: Option<&Bound<'_, PyContext>>,
    threads: Option<usize>,
) -> PyResult<Context> {
    match given {
        Some(context) => Ok(context.borrow().inner.clone()),
        None => default_context(threads),
    }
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
        self.periodic_paw_matrices_impl(
            py,
            projections,
            overlap,
            ionic,
            grid_overlap,
            kinetic,
            local,
        )
    }

    /// Grid overlap, borrowing aligned contiguous orbital samples.
    fn periodic_overlap<'py>(
        &self,
        py: Python<'py>,
        orbitals: PyReadonlyArray2<'py, Complex64>,
        dv: f64,
    ) -> PyResult<Array<'py, Complex64>> {
        self.periodic_overlap_impl(py, orbitals, dv)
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
        self.periodic_compensation_couplings_impl(
            py, lattice, centers, charges, radii, channels, tables, sigma, cutoff,
        )
    }

    #[pyo3(signature=(l,*,real=false))]
    fn spin_orbit_angular<'py>(
        &self,
        py: Python<'py>,
        l: usize,
        real: bool,
    ) -> PyResult<Array<'py, Complex64>> {
        self.spin_orbit_angular_impl(py, l, real)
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
        self.spin_orbit_pair_impl(py, left, right, channels, hermitian)
    }
    /// The `(atoms, 3)` forces or gradient less their mean, in their own precision (a float32
    /// molecule's excited-state gradient is float32).
    fn remove_force_translation<'py>(
        &self,
        py: Python<'py>,
        values: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Ok(values) = values.extract::<PyReadonlyArray2<'py, f64>>() {
            return self
                .force_translation_removed(py, values)
                .map(|a| a.into_any());
        }
        let values = values.extract::<PyReadonlyArray2<'py, f32>>()?;
        self.force_translation_removed(py, values)
            .map(|a| a.into_any())
    }
    /// Trains the proposal models on recorded edits in the precision of the run: the records are
    /// rounded once into it and the training runs in it; the model file holds its numbers.
    #[pyo3(signature=(data,*,group_by="molecule",fractions=vec![0.25,0.5,1.0],seed=0,folds=None,gnn_epochs=100,mixing=0.3,temperature=1.0,kinds=vec!["graph".to_string()],precision="float64"))]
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
        precision: &str,
    ) -> PyResult<String> {
        use mandacaru_math::storage::Precision;
        use mandacaru_quantum::search::learning::training::Kind;
        let kinds = kinds
            .iter()
            .map(|k| Kind::parse(k))
            .collect::<mandacaru_math::Result<Vec<_>>>()
            .map_err(error)?;
        let precision = quantum::parse_precision(precision)?;
        let request = ProposalTraining {
            fractions,
            seed,
            folds,
            epochs: gnn_epochs,
            mixing,
            temperature,
            kinds,
        };
        py.detach(|| match precision {
            Precision::Float64 => request.fit_json::<f64>(&self.inner, data, group_by),
            Precision::Float32 => request.fit_json::<f32>(&self.inner, data, group_by),
        })
        .map_err(error)
    }
    /// Fits the multi-move edit rankers in the precision of the run (as [`Self::fit_proposal`]).
    #[pyo3(signature=(data,*,group_by="molecule",l2=1e-2,moves=vec!["insert".to_string(),"delete".to_string(),"replace".to_string()],precision="float64"))]
    fn fit_edit_proposal(
        &self,
        py: Python<'_>,
        data: &str,
        group_by: &str,
        l2: f64,
        moves: Vec<String>,
        precision: &str,
    ) -> PyResult<String> {
        use mandacaru_math::{storage::Precision, Real};
        use mandacaru_quantum::{search::learning::data::EditKind, search::learning::training};
        let moves = moves
            .iter()
            .map(|m| EditKind::parse(m))
            .collect::<mandacaru_math::Result<Vec<_>>>()
            .map_err(error)?;
        let precision = quantum::parse_precision(precision)?;
        py.detach(|| match precision {
            Precision::Float64 => training::fit_edit_json(
                &self.inner,
                data,
                group_by,
                <f64 as Real>::constant(l2),
                &moves,
            ),
            Precision::Float32 => training::fit_edit_json(
                &self.inner,
                data,
                group_by,
                <f32 as Real>::constant(l2),
                &moves,
            ),
        })
        .map_err(error)
    }
    #[pyo3(signature=(qubits,num_particles=None))]
    fn active_space_dimension(
        &self,
        qubits: usize,
        num_particles: Option<[usize; 2]>,
    ) -> PyResult<usize> {
        mandacaru_quantum::expressibility::dimension(qubits, num_particles).map_err(error)
    }
    fn expressibility_kl(
        &self,
        py: Python<'_>,
        fidelities: PyReadonlyArray1<'_, f64>,
        bins: usize,
        dimension: usize,
    ) -> PyResult<f64> {
        let (values, _memory) = super::copy(&self.inner, &fidelities)?;
        py.detach(|| mandacaru_quantum::expressibility::kl(&self.inner, &values, bins, dimension))
            .map_err(error)
    }
    #[pyo3(signature=(geometry,*,basis_spec))]
    fn basis_size(
        &self,
        py: Python<'_>,
        geometry: &PyGeometry,
        basis_spec: &str,
    ) -> PyResult<usize> {
        py.detach(|| {
            mandacaru_basis::Basis::build(&self.inner, &geometry.inner, basis_spec)
                .map(|basis| basis.orbitals.len())
        })
        .map_err(error)
    }
    #[pyo3(signature=(levels,weights,axis,*,width_ha=0.01,spinor=false))]
    fn density_of_states<'py>(
        &self,
        py: Python<'py>,
        levels: PyReadonlyArray3<'py, f64>,
        weights: Option<PyReadonlyArray1<'py, f64>>,
        axis: PyReadonlyArray1<'py, f64>,
        width_ha: f64,
        spinor: bool,
    ) -> PyResult<Array<'py, f64>> {
        self.density_of_states_impl(py, levels, weights, axis, width_ha, spinor)
    }

    /// The energy axis (eV) of a Gaussian density of states of standard deviation `width` eV: the
    /// width is checked first (positive and finite, the rule of the broadening itself) whichever
    /// axis is asked for; then the axis is `energies` as given, or an even one over `levels_ha`
    /// (Hartree) widened by eight widths.
    #[pyo3(signature=(levels_ha, npoints, width, energies=None))]
    fn dos_energy_axis<'py>(
        &self,
        py: Python<'py>,
        levels_ha: PyReadonlyArrayDyn<'py, f64>,
        npoints: usize,
        width: f64,
        energies: Option<Vec<f64>>,
    ) -> PyResult<Array<'py, f64>> {
        let data: Vec<f64> = levels_ha.as_array().iter().copied().collect();
        let axis =
            mandacaru_math::derived::dos_energy_axis(&data, npoints, width, energies.as_deref())
                .map_err(error)?;
        array(py, &[axis.len()], axis)
    }

    /// `(labels, sums)`: columns of `(rows, labels)` values summed per label.
    fn group_columns<'py>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray2<'py, f64>,
        labels: Vec<String>,
    ) -> PyResult<GroupedColumns<'py>> {
        let rows = values.shape()[0];
        let data: Vec<f64> = values.as_array().iter().copied().collect();
        let (names, sums) =
            mandacaru_math::derived::column_groups(&data, rows, &labels).map_err(error)?;
        let arrays = sums
            .into_iter()
            .map(|v| array(py, &[v.len()], v))
            .collect::<PyResult<Vec<_>>>()?;
        Ok((names, arrays))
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
            let encoding = mandacaru_algebra::Encoding::new(mapping, modes, num_particles)?;
            let operator = operator.inner.copy_into(&self.inner)?;
            mandacaru_quantum::QuantumProblem::spin_mixed(&self.inner, &encoding, &operator)
        })
        .map_err(error)
    }
    #[pyo3(signature=(operator,n_spatial_orbitals,num_particles,*,mapping="jordan_wigner",sector=true,symmetry_sector=false,include_singles=true,sparse=false,pool="fermionic",precision="float64",taper=false,register_free=false))]
    fn quantum_problem(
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
        self.quantum_problem_impl(
            py,
            operator,
            n_spatial_orbitals,
            num_particles,
            mapping,
            sector,
            symmetry_sector,
            include_singles,
            sparse,
            pool,
            precision,
            taper,
            register_free,
        )
    }
    #[pyo3(signature=(variables,*,omega=mandacaru_models::HSE06_OMEGA,exact_fraction=mandacaru_models::HSE06_EXACT_FRACTION))]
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
                mandacaru_models::xc::hybrid_batch(&self.inner, &values, omega, exact_fraction)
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
        self.nonlocal_correlation_impl(py, grid, density, sigma, b, c, q_min, q_cut, nodes, padding)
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
        let kind = mandacaru_models::Semilocal::parse(functional).ok_or_else(|| {
            error(mandacaru_math::Error::Invalid(
                "unknown canonical point XC functional".into(),
            ))
        })?;
        let rows = variables.shape()[0];
        let (variables, _memory) = copy(&self.inner, &variables)?;
        let out = py
            .detach(|| {
                mandacaru_models::xc::point_batch(&self.inner, kind, &variables, relativistic)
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
        self.write_field_impl(
            py, path, data, origin, step, numbers, positions, format, charges, cell, periodic,
            comment,
        )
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
        self.write_bands_impl(py, path, energies, reciprocal_cell, fermi_level, comment)
    }
    /// `{"energies", "reciprocal_cell", "fermi_level"}` of a `.bxsf` file
    /// (`volumetric::read_bxsf`): the energies `(bands, n1, n2, n3)` on the periodic mesh.
    fn read_bands<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
        self.read_bands_impl(py, path)
    }
    fn read_snapshot(
        &self,
        py: Python<'_>,
        path: &str,
        kind: &str,
    ) -> PyResult<persistence::PySnapshot> {
        self.read_snapshot_impl(py, path, kind)
    }
    fn read_snapshot_header(
        &self,
        py: Python<'_>,
        path: &str,
        kind: &str,
    ) -> PyResult<persistence::PySnapshot> {
        self.read_snapshot_header_impl(py, path, kind)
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
        self.write_parquet_impl(py, path, columns, metadata, compression)
    }
    fn parse_snapshot(
        &self,
        py: Python<'_>,
        text: &str,
        kind: &str,
    ) -> PyResult<persistence::PySnapshot> {
        self.parse_snapshot_impl(py, text, kind)
    }
    #[pyo3(signature=(labels,weights=None))]
    fn qwc_groups(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        weights: Option<Vec<f64>>,
    ) -> PyResult<Vec<(String, Vec<usize>)>> {
        self.qwc_groups_impl(py, labels, weights)
    }
    fn count_expectations(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        counts: Vec<(String, f64)>,
    ) -> PyResult<Vec<f64>> {
        self.count_expectations_impl(py, labels, counts)
    }
    /// `(values, standard errors)` of `labels` read off the bit-string `counts` of `basis`,
    /// measured after the Pauli rotations `circuit` at `angles`. With a `verifier`, the counts
    /// that violate a symmetry diagonal in that frame are discarded first
    /// (`verification::Verifier::read`); without one the frame is not read
    /// (`measurement::count_statistics`).
    #[pyo3(signature=(labels,counts,circuit,angles,basis,verifier=None))]
    #[allow(clippy::too_many_arguments)]
    fn count_statistics(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        counts: std::collections::HashMap<String, f64>,
        circuit: Vec<String>,
        angles: Vec<f64>,
        basis: &str,
        verifier: Option<PyRef<'_, crate::verification::PyVerifier>>,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        self.count_statistics_impl(py, labels, counts, (circuit, angles, basis), verifier)
    }
    /// `(groups, identity)`: the qubit-wise-commuting measurement groups of a Hamiltonian's
    /// strings above `atol`, `[(basis, [(label, re, im)])]`, and its identity coefficient
    /// (`measurement::qwc_hamiltonian`).
    #[pyo3(signature=(terms, drop_identity=true, atol=1e-12))]
    fn qwc_hamiltonian(
        &self,
        py: Python<'_>,
        terms: Vec<QwcTerm>,
        drop_identity: bool,
        atol: f64,
    ) -> PyResult<QwcHamiltonianOut> {
        self.qwc_hamiltonian_impl(py, terms, drop_identity, atol)
    }
    /// The label positions of each submission of whole commuting bases, `max_bases` to a
    /// submission (`measurement::basis_chunks`).
    #[pyo3(signature=(labels, max_bases=None, weights=None))]
    fn basis_chunks(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        max_bases: Option<u64>,
        weights: Option<Vec<f64>>,
    ) -> PyResult<Vec<Vec<usize>>> {
        self.basis_chunks_impl(py, labels, max_bases, weights)
    }
    /// `(strings, bases)` of a batch of measurement requests, one circuit each
    /// (`measurement::batch_size`).
    fn batch_size(&self, py: Python<'_>, requests: Vec<Vec<String>>) -> PyResult<(u64, u64)> {
        py.detach(|| mandacaru_quantum::measurement::batch_size(&self.inner, &requests))
            .map_err(error)
    }
    /// `<psi|P|psi>` of each string on a whole-register state (`measurement::state_expectations`),
    /// computed in the state's precision.
    fn state_expectations(
        &self,
        py: Python<'_>,
        labels: Vec<String>,
        state: StateAmplitudes<'_>,
    ) -> PyResult<Vec<f64>> {
        self.state_expectations_impl(py, labels, state)
    }
    fn compile_circuit(
        &self,
        py: Python<'_>,
        num_qubits: usize,
        occupied: Vec<usize>,
        generators: Vec<Vec<(String, f64, f64)>>,
        parameters: Vec<f64>,
    ) -> PyResult<Vec<GateRecord>> {
        self.compile_circuit_impl(py, num_qubits, occupied, generators, parameters)
    }
    /// `(jobs, shots)` of one measurement of `bases` QWC bases (`measurement::measurement_cost`).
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
        self.measurement_cost_impl(
            bases,
            max_bases_per_job,
            job_per_basis,
            shots,
            noise_factors,
            randomizations,
            shots_per_randomization,
        )
    }
    #[pyo3(signature=(*,jobs=None,total_shots=None))]
    fn run_ledger(&self, jobs: Option<u64>, total_shots: Option<u64>) -> persistence::PyLedger {
        persistence::PyLedger {
            inner: std::sync::Mutex::new(mandacaru_quantum::measurement::RunLedger::new(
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
        self.wilson_loop_impl(py, links, tolerance)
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
            .detach(crate::cancel::pooled(&self.inner, || {
                Built::from_loaded(Crystal::from_arrays(&self.inner, &owned, arrays)?)
            }))
            .map_err(error)?;
        Ok(PyCrystal { inner, setup: None })
    }
    #[pyo3(signature = (request_json, dataset_paths))]
    fn periodic_problem_from_request(
        &self,
        py: Python<'_>,
        request_json: &str,
        dataset_paths: Vec<String>,
    ) -> PyResult<Py<PyAny>> {
        self._periodic_problem_from_request(py, request_json, dataset_paths)
    }
    /// The crystal of a request: the whole crystal of one process, or, on a group of more than
    /// one rank, the share of this rank (`DistributedProblem`).
    #[doc(hidden)]
    fn _periodic_problem_from_request(
        &self,
        py: Python<'_>,
        request_json: &str,
        dataset_paths: Vec<String>,
    ) -> PyResult<Py<PyAny>> {
        let v: serde_json::Value = serde_json::from_str(request_json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let setup = setup_from_request(&self.inner, &v, &dataset_paths)?;
        let setup_arc = std::sync::Arc::new(setup);
        let setup_for_build = setup_arc.clone();
        let float32 = setup_arc.precision == mandacaru_math::storage::Precision::Float32;
        if crate::group::size() > 1 {
            let share = py
                .detach(|| {
                    crate::group::with_ranks(|ranks| {
                        Ok(if float32 {
                            Split::Float32(Arc::new(setup_for_build.build_on_in::<f32>(ranks)?))
                        } else {
                            Split::Float64(Arc::new(setup_for_build.build_on_in::<f64>(ranks)?))
                        })
                    })
                })
                .map_err(error)?;
            return Ok(Py::new(
                py,
                crate::periodic_group::PyDistributedCrystal::new(share, setup_arc),
            )?
            .into_any());
        }
        let crystal = py
            .detach(crate::cancel::pooled(&self.inner, || {
                Ok::<_, mandacaru_math::Error>(if float32 {
                    Built::Float32(Arc::new(setup_for_build.build_in::<f32>(&self.inner)?))
                } else {
                    Built::Float64(Arc::new(setup_for_build.build_in::<f64>(&self.inner)?))
                })
            }))
            .map_err(error)?;
        Ok(Py::new(
            py,
            periodic::PyCrystal {
                inner: crystal,
                setup: Some(setup_arc),
            },
        )?
        .into_any())
    }
    fn load_crystal(&self, py: Python<'_>, path: &str) -> PyResult<PyCrystal> {
        crate::group::require_alone("loading a saved crystal").map_err(error)?;
        let inner = py
            .detach(|| Built::from_loaded(Crystal::load(&self.inner, path)?))
            .map_err(error)?;
        Ok(PyCrystal { inner, setup: None })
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
        self.kmesh_impl(py, size, gamma, rotations, time_reversal)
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
        self.fermi_distribution_impl(
            py,
            eigenvalues,
            weights,
            electrons,
            method,
            width_ha,
            degeneracy,
        )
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
        self.ewald_impl(
            py,
            positions_bohr,
            charges,
            cell_bohr,
            accuracy,
            eta,
            points_bohr,
            softening_bohr,
        )
    }

    #[pyo3(signature=(atomic_number,*,points=4000,r_max=25.,max_iterations=200,tolerance=1e-6,mixing=0.3,configuration=None,confinement=None,functional="lda",relativity="none"))]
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
    ) -> PyResult<Bound<'py, PyDict>> {
        self.solve_atom_impl(
            py,
            atomic_number,
            points,
            r_max,
            max_iterations,
            tolerance,
            mixing,
            configuration,
            confinement,
            functional,
            relativity,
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
        self.solve_radial_impl(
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
        self.exchange_correlation_impl(
            py,
            grid,
            densities,
            functional,
            kinetic_densities,
            gradient_densities,
            relativistic,
        )
    }
    #[pyo3(signature=(geometry,coordinates,*,basis_spec))]
    fn sample_basis<'py>(
        &self,
        py: Python<'py>,
        geometry: &PyGeometry,
        coordinates: PyReadonlyArray2<'py, f64>,
        basis_spec: &str,
    ) -> PyResult<Array<'py, f64>> {
        self.sample_basis_impl(py, geometry, coordinates, basis_spec)
    }
    #[pyo3(signature=(geometry,*,basis_spec,spacing_bohr=0.37794522492515404,grid=None,kinetic="spectral",cholesky_tolerance=None,precision="float64"))]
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
        self.molecular_integrals_impl(
            py,
            geometry,
            basis_spec,
            spacing_bohr,
            grid,
            kinetic,
            cholesky_tolerance,
            precision,
        )
    }
    /// The molecule's integrals in float32 (`MolecularIntegralsF32`): the generic driver's
    /// scalar. Not reached from `Mandacaru` until the entry switches to it.
    #[pyo3(signature=(geometry,*,basis_spec,spacing_bohr=0.37794522492515404,grid=None,kinetic="spectral",cholesky_tolerance=None))]
    fn molecular_integrals_f32(
        &self,
        py: Python<'_>,
        geometry: &PyGeometry,
        basis_spec: &str,
        spacing_bohr: f64,
        grid: Option<&PySpatialGrid>,
        kinetic: &str,
        cholesky_tolerance: Option<f64>,
    ) -> PyResult<molecular::PyIntegralsF32> {
        molecular::PyIntegralsF32::build(
            py,
            &self.inner,
            geometry,
            basis_spec,
            grid,
            spacing_bohr,
            (kinetic, cholesky_tolerance),
        )
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(geometry, grid, metadata, arrays, *, kinetic="spectral", cholesky_tolerance=mandacaru_molecular::integrals::DEFAULT_CHOLESKY_TOLERANCE_HA, precision="float64", consume=false, integration_level=None))]
    fn paw_molecular_integrals(
        &self,
        py: Python<'_>,
        geometry: &PyGeometry,
        grid: Option<&PySpatialGrid>,
        metadata: &str,
        arrays: &Bound<'_, PyDict>,
        kinetic: &str,
        cholesky_tolerance: f64,
        precision: &str,
        consume: bool,
        integration_level: Option<u8>,
    ) -> PyResult<molecular::PyIntegrals> {
        self.paw_molecular_integrals_impl(
            py,
            geometry,
            grid,
            metadata,
            arrays,
            kinetic,
            cholesky_tolerance,
            precision,
            consume,
            integration_level,
        )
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
        oovv: &Bound<'py, PyAny>,
        energies: &Bound<'py, PyAny>,
        occupied: usize,
        canonical: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.mp2_from_block_impl(py, oovv, energies, occupied, canonical)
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
    #[pyo3(signature=(path,*,sector=true,symmetry_sector=false,dense=false,include_singles=true,sparse=false,precision="float64"))]
    fn load_hamiltonian(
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
        self.load_hamiltonian_impl(
            py,
            path,
            sector,
            symmetry_sector,
            dense,
            include_singles,
            sparse,
            precision,
        )
    }
    /// A calculation context of `kpts x bands x threads` processors (`threads=None`: the
    /// default worker count, `MANDACARU_NUM_THREADS`, then `OMP_NUM_THREADS`, then the hardware
    /// threads shared out among the MPI ranks on the node).
    #[new]
    #[pyo3(signature = (threads=None, kpts=1, bands=1, memory_limit_bytes=34359738368, disk_offload_bytes=None, scratch_dir=None, auto=false, device=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        threads: Option<usize>,
        kpts: usize,
        bands: usize,
        memory_limit_bytes: usize,
        disk_offload_bytes: Option<usize>,
        scratch_dir: Option<std::path::PathBuf>,
        auto: bool,
        device: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Context::with_offload_and_scratch(
                threads,
                memory_limit_bytes,
                disk_offload_bytes.unwrap_or(mandacaru_math::context::DEFAULT_OFFLOAD_BYTES),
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
            .map(|context| {
                if device {
                    context
                } else {
                    context.without_device()
                }
            })
            .map_err(error)?,
        })
    }
    /// Whether the processors are spread over the k-point tasks of each region (`auto`).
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
    /// The rows of the step about to run, written as each iteration completes, as a context
    /// manager: `with context.live_progress(path, append, echo, unit): ...`. Every row the solvers
    /// of this context report (an SCF iteration, an optimizer evaluation, a growth step, a chain
    /// proposal) is rendered with its energies in `unit`, appended to `path` (emptied first
    /// unless `append`) and flushed, and written to `echo` (a text stream, the terminal of
    /// `trace=True`). On a clean exit the rows are cut from `path`, for the step's record; on an
    /// exception they stay, ended by `[STOPPED]` and the reason. A rank that writes no output
    /// writes nothing.
    /// Concise compute-device label (`GPU (...)` or `CPU (...)`) for upfront run logs.
    fn compute_device(&self) -> String {
        match self.inner.device() {
            Some(dev) => format!("GPU ({}, {})", dev.name(), dev.backend()),
            None => self.inner.device_report(),
        }
    }

    #[pyo3(signature = (path, append, echo, unit="eV"))]
    fn live_progress(
        &self,
        path: Option<std::path::PathBuf>,
        append: bool,
        echo: Option<Py<PyAny>>,
        unit: &str,
    ) -> PyResult<PyLiveProgress> {
        let quiet = !crate::group::writes_output();
        // `"<stdout>"` names the terminal, as it does for the run log's writer.
        let terminal = path.as_deref().is_some_and(|p| p.as_os_str() == "<stdout>");
        let echo = match (echo, terminal) {
            (None, true) => Some(Python::attach(|py| -> PyResult<Py<PyAny>> {
                Ok(py.import("sys")?.getattr("stdout")?.unbind())
            })?),
            (echo, _) => echo,
        };
        Ok(PyLiveProgress {
            context: self.inner.clone(),
            path: path.filter(|_| !quiet && !terminal),
            append,
            state: Arc::new(std::sync::Mutex::new(LiveState {
                log: mandacaru_engine::run_log::live::LiveLog::new(unit).map_err(error)?,
                file: None,
                echo: echo.filter(|_| !quiet),
                cancel_guard: None,
            })),
        })
    }
    /// The exclusive wall seconds of the native stages the context has timed so far, in the
    /// order they first closed; with `since` (an earlier answer), what each gained after it.
    #[pyo3(signature = (since=None))]
    fn stage_seconds(&self, since: Option<Vec<(String, f64)>>) -> Vec<(&'static str, f64)> {
        match since {
            Some(marks) => self.inner.stage_seconds_since(&marks),
            None => self.inner.stage_seconds(),
        }
    }
    /// The context's high-water marks as `[PERFORMANCE]` writes them: `context_peak_MiB` (the
    /// reservation peak), `workers_peak` (the most worker threads that ran at once) and `device`
    /// (the Metal device the float32 kernels ran on and what ran there, or why none did).
    fn peaks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let peaks = PyDict::new(py);
        peaks.set_item("context_peak_MiB", self.inner.memory_peak_mib())?;
        peaks.set_item("workers_peak", self.inner.workers_peak())?;
        peaks.set_item("device", self.inner.device_report())?;
        Ok(peaks)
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
        self.paw_eigenpair_impl(
            py, radii, potential, projectors, coupling, overlap, state, vectors,
        )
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
        self.real_shell_impl(
            py,
            coordinates,
            center,
            support,
            knots,
            coefficients,
            cutoff,
            l,
            ms,
            derivative,
        )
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
        self.tkatchenko_scheffler_impl(
            py,
            geometry,
            functional,
            volume_ratios,
            s_r,
            r_max_angstrom,
            l_decay_angstrom,
        )
    }

    #[pyo3(signature=(geometry, functional, options, *, periodic=None, reference=None, crystal=None))]
    #[allow(clippy::too_many_arguments)]
    fn mbd<'py>(
        &self,
        py: Python<'py>,
        geometry: &PyGeometry,
        functional: &str,
        options: &Bound<'py, PyDict>,
        periodic: Option<&crate::periodic::PyPeriodicResult>,
        reference: Option<&crate::molecular::PyMeanField>,
        crystal: Option<&crate::periodic::PyCrystal>,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.mbd_impl(
            py, geometry, functional, options, periodic, reference, crystal,
        )
    }

    #[pyo3(signature=(lattice_columns))]
    fn periodic_reciprocal_vectors<'py>(
        &self,
        py: Python<'py>,
        lattice_columns: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Array<'py, f64>> {
        self.periodic_reciprocal_vectors_impl(py, lattice_columns)
    }
}

/// The worker count a context takes when none is requested (`MANDACARU_NUM_THREADS`, then
/// `OMP_NUM_THREADS`, then the hardware parallelism shared out among the MPI ranks on the node).
#[pyfunction]
pub fn num_threads() -> usize {
    mandacaru_math::default_threads()
}

/// The hardware threads this process may use: the width of a dense product over a grid.
#[pyfunction]
pub fn grid_blas_threads() -> usize {
    mandacaru_math::hardware_threads()
}

/// The workers each of `workers` concurrent jobs may use (the hardware threads shared out).
#[pyfunction]
pub fn worker_threads(workers: usize) -> usize {
    mandacaru_math::worker_threads(workers)
}

/// What a step's rows are written to, shared by the sink and its context manager.
struct LiveState {
    log: mandacaru_engine::run_log::live::LiveLog,
    file: Option<mandacaru_engine::run_log::live::LiveFile>,
    echo: Option<Py<PyAny>>,
    cancel_guard: Option<crate::cancel::SignalCancelGuard>,
}

impl LiveState {
    /// Writes `lines` to the file and the echo stream, flushing both.
    fn write(&mut self, py: Python<'_>, lines: &[String]) -> PyResult<()> {
        if lines.is_empty() {
            return Ok(());
        }
        if let Some(file) = &mut self.file {
            file.write(lines).map_err(error)?;
        }
        if let Some(echo) = &self.echo {
            let echo = echo.bind(py);
            echo.call_method1("write", (lines.join("\n") + "\n",))?;
            echo.call_method0("flush")?;
        }
        Ok(())
    }
}

/// The context manager of [`PyContext::live_progress`].
#[pyclass(name = "LiveProgress", module = "mandacaru._native")]
pub(crate) struct PyLiveProgress {
    context: Context,
    path: Option<std::path::PathBuf>,
    append: bool,
    state: Arc<std::sync::Mutex<LiveState>>,
}

fn lock(state: &std::sync::Mutex<LiveState>) -> std::sync::MutexGuard<'_, LiveState> {
    state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Format local wall-clock time as `HH:MM:SS` in pure Rust without acquiring the Python GIL.
fn local_clock_hms() -> String {
    #[cfg(unix)]
    {
        // SAFETY: standard POSIX `time` + thread-safe `localtime_r` with stack-allocated `tm`.
        unsafe {
            let now = libc::time(std::ptr::null_mut());
            let mut tm: libc::tm = std::mem::zeroed();
            if !libc::localtime_r(&now, &mut tm).is_null() {
                return format!("{:02}:{:02}:{:02}", tm.tm_hour, tm.tm_min, tm.tm_sec);
            }
        }
    }
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() % 86400)
        .unwrap_or(0);
    format!(
        "{:02}:{:02}:{:02}",
        secs / 3600,
        (secs % 3600) / 60,
        secs % 60
    )
}

#[pymethods]
impl PyLiveProgress {
    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        lock(&slf.state).cancel_guard = Some(crate::cancel::SignalCancelGuard::enter(&slf.context));
        if let Some(path) = &slf.path {
            let file =
                mandacaru_engine::run_log::live::LiveFile::open(path, slf.append).map_err(error)?;
            lock(&slf.state).file = file;
        }
        if slf.path.is_none() && lock(&slf.state).echo.is_none() {
            return Ok(slf);
        }
        let state = slf.state.clone();
        let sink = move |row: &mandacaru_math::progress::Progress| {
            let clock = local_clock_hms();
            let mut state = lock(&state);
            let lines = match state.log.lines(row, &clock) {
                Ok(lines) => lines,
                Err(_) => return,
            };
            if lines.is_empty() {
                return;
            }
            // Write directly to file without acquiring the Python GIL when trace=False.
            if let Some(file) = &mut state.file {
                let _ = file.write(&lines);
            }
            if state.echo.is_some() {
                Python::attach(|py| {
                    if let Some(echo) = &state.echo {
                        let text = lines.join("\n") + "\n";
                        let _ = echo.bind(py).call_method1("write", (text,));
                        let _ = echo.bind(py).call_method0("flush");
                    }
                });
            }
        };
        slf.context.set_progress(Some(Arc::new(sink)));
        Ok(slf)
    }

    /// Canonical section names already written live during this step.
    fn emitted(&self) -> Vec<String> {
        lock(&self.state).log.emitted().to_vec()
    }

    /// Clock timestamps (`HH:MM:SS`) captured for each live SCF iteration row.
    fn scf_clock_times(&self) -> Vec<String> {
        lock(&self.state).log.scf_clock_times().to_vec()
    }

    #[pyo3(signature = (kind, value, _traceback))]
    fn __exit__(
        &self,
        py: Python<'_>,
        kind: Option<Bound<'_, PyAny>>,
        value: Option<Bound<'_, PyAny>>,
        _traceback: Option<Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.context.set_progress(None);
        let mut state = lock(&self.state);
        state.cancel_guard = None;
        // Ending the rows never raises: it would fail a converged run or hide the error that
        // ended the step. Live rows are never truncated/discarded — they are the single
        // authoritative log stream, followed directly by the summary block on clean exit or
        // `[STOPPED]` on interruption/error.
        let ended = match (kind, value) {
            (Some(kind), Some(value)) => (|| -> PyResult<()> {
                let name: String = kind.getattr("__name__")?.extract()?;
                let detail: String = value.str()?.extract()?;
                let reason = if detail.trim().is_empty() {
                    name
                } else {
                    format!("{name}: {detail}")
                };
                let lines = state.log.stopped(&reason);
                state.write(py, &lines)
            })(),
            _ => {
                let lines = state.log.finish();
                state.write(py, &lines)
            }
        };
        state.file = None;
        if let Err(err) = ended {
            err.write_unraisable(py, None);
        }
        Ok(false)
    }
}
