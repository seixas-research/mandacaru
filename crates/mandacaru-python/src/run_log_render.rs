//! PyO3 bindings for `mandacaru_engine::run_log::{render, parse}` and `hubbard_response`.
use super::error;
use super::hubbard::PyHubbardResponse;
use mandacaru_engine::run_log::{
    self, ChainStepInput, EchoSample, EchoSpectrumInfo, ExcitationRoot, ExcitationsBlock, Fields,
    ForcesBlock, IterationRowInput, LogValue, Magmoms, NestedOtocBlock, OptStep, OptSummaryBlock,
    OptimizerSetupBlock, OtocSample, OtocSpectrumInfo, PerfValue, QuantumEchoesBlock,
    RealTimeBlock, RealTimePeriodic, SummaryBlock, SystemBlock, Table,
};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyList, PySequence};

type EchoSampleTuple = (f64, f64, f64, f64, f64, f64, f64, f64, f64);
type EchoSpectrumPeak = (f64, f64, f64, f64);
type EchoSpectrumTuple = (
    String,
    String,
    usize,
    f64,
    f64,
    f64,
    f64,
    f64,
    Option<i64>,
    Vec<EchoSpectrumPeak>,
);

fn log_value_to_py<'py>(py: Python<'py>, value: LogValue) -> PyResult<Bound<'py, PyAny>> {
    match value {
        LogValue::None => Ok(py.None().into_bound(py)),
        LogValue::Bool(b) => Ok(PyBool::new(py, b).to_owned().into_any()),
        LogValue::Int(i) => Ok(i.into_pyobject(py)?.into_any()),
        LogValue::Float(f) => Ok(f.into_pyobject(py)?.into_any()),
        LogValue::Str(s) => Ok(s.into_pyobject(py)?.into_any()),
        LogValue::List(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(log_value_to_py(py, item)?)?;
            }
            Ok(list.into_any())
        }
        LogValue::Map(entries) => {
            let dict = PyDict::new(py);
            for (k, v) in entries {
                dict.set_item(k, log_value_to_py(py, v)?)?;
            }
            Ok(dict.into_any())
        }
    }
}

fn extract_fields(dict: Option<&Bound<'_, PyDict>>, skip_none: bool) -> PyResult<Fields> {
    let Some(dict) = dict else {
        return Ok(Fields::new());
    };
    let mut out = Fields::with_capacity(dict.len());
    for (k, v) in dict.iter() {
        if skip_none && v.is_none() {
            continue;
        }
        out.push((k.str()?.to_string(), v.str()?.to_string()));
    }
    Ok(out)
}

fn extract_perf_entries(dict: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<(String, PerfValue)>> {
    let Some(dict) = dict else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(dict.len());
    for (k, v) in dict.iter() {
        let key = k.str()?.to_string();
        let val = if v.is_none() {
            PerfValue::None
        } else if v.is_instance_of::<PyFloat>() {
            PerfValue::Float(v.extract::<f64>()?)
        } else {
            PerfValue::Text(v.str()?.to_string())
        };
        out.push((key, val));
    }
    Ok(out)
}

fn extract_pbc(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<bool>>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(Some(vec![b]));
    }
    if let Ok(seq) = obj.cast::<PySequence>() {
        let len = seq.len()?;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(seq.get_item(i)?.is_truthy()?);
        }
        return Ok(Some(out));
    }
    if let Ok(iter) = obj.try_iter() {
        let mut out = Vec::new();
        for item in iter {
            out.push(item?.is_truthy()?);
        }
        return Ok(Some(out));
    }
    Ok(Some(vec![obj.is_truthy()?]))
}

fn extract_magmoms(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Magmoms>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(Some(Magmoms::Collinear(vec![v])));
    }
    if let Ok(vecs) = obj.extract::<Vec<[f64; 3]>>() {
        return Ok(Some(Magmoms::Vectors(vecs)));
    }
    if let Ok(vals) = obj.extract::<Vec<f64>>() {
        return Ok(Some(Magmoms::Collinear(vals)));
    }
    // Fallback for numpy arrays or arbitrary iterables of rows/scalars.
    let list: Bound<'_, PyAny> = if let Ok(m) = obj.getattr("tolist") {
        m.call0()?
    } else {
        obj.clone()
    };
    if let Ok(v) = list.extract::<f64>() {
        return Ok(Some(Magmoms::Collinear(vec![v])));
    }
    if let Ok(vecs) = list.extract::<Vec<[f64; 3]>>() {
        return Ok(Some(Magmoms::Vectors(vecs)));
    }
    let vals = list.extract::<Vec<f64>>()?;
    Ok(Some(Magmoms::Collinear(vals)))
}

fn extract_positions(obj: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 3]>> {
    let list: Bound<'_, PyAny> = if let Ok(m) = obj.getattr("tolist") {
        m.call0()?
    } else {
        obj.clone()
    };
    if let Ok(rows) = list.extract::<Vec<[f64; 3]>>() {
        return Ok(rows);
    }
    if let Ok(single) = list.extract::<[f64; 3]>() {
        return Ok(vec![single]);
    }
    Err(pyo3::exceptions::PyValueError::new_err(
        "expected an (N, 3) array of floats",
    ))
}

fn extract_cell(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<[[f64; 3]; 3]>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    let list: Bound<'_, PyAny> = if let Ok(m) = obj.getattr("tolist") {
        m.call0()?
    } else {
        obj.clone()
    };
    Ok(Some(list.extract::<[[f64; 3]; 3]>()?))
}

/// The `[HUBBARD RESPONSE]` block's keyed lines from a native `HubbardResponse`.
#[pyfunction]
pub fn run_log_hubbard_response<'py>(
    py: Python<'py>,
    resp: PyRef<'py, PyHubbardResponse>,
) -> PyResult<Bound<'py, PyDict>> {
    let fields = resp.log_fields();
    let out = PyDict::new(py);
    for (k, v) in fields {
        out.set_item(k, v)?;
    }
    Ok(out)
}

/// Parse an `output.txt` run log file into the structured dict returned by `parse_output`.
#[pyfunction]
pub fn run_log_parse<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let parsed = run_log::parse_output_file(std::path::Path::new(path)).map_err(error)?;
    let out = PyDict::new(py);
    for (k, v) in parsed {
        out.set_item(k, log_value_to_py(py, v)?)?;
    }
    Ok(out)
}

/// Stateless renderer for every block and table of Mandacaru's `output.txt` run-log protocol.
#[pyclass(name = "RunLogRenderer", module = "mandacaru._native", frozen)]
pub struct PyRunLogRenderer;

#[pymethods]
impl PyRunLogRenderer {
    #[staticmethod]
    fn pbc_text(pbc: Option<Bound<'_, PyAny>>) -> PyResult<String> {
        let flags = extract_pbc(pbc.as_ref())?;
        Ok(run_log::pbc_text(flags.as_deref()))
    }

    #[staticmethod]
    fn magmom_text(magmoms: Option<Bound<'_, PyAny>>) -> PyResult<String> {
        let m = extract_magmoms(magmoms.as_ref())?;
        Ok(run_log::magmom_text(m.as_ref()))
    }

    #[staticmethod]
    #[pyo3(signature = (step, title, units, symbols=None, positions=None, cell=None, pbc=None, magmoms=None, extra=None))]
    #[allow(clippy::too_many_arguments)]
    fn system(
        step: usize,
        title: &str,
        units: &str,
        symbols: Option<Vec<String>>,
        positions: Option<Bound<'_, PyAny>>,
        cell: Option<Bound<'_, PyAny>>,
        pbc: Option<Bound<'_, PyAny>>,
        magmoms: Option<Bound<'_, PyAny>>,
        extra: Option<Bound<'_, PyDict>>,
    ) -> PyResult<Vec<String>> {
        let pos = positions
            .as_ref()
            .filter(|p| !p.is_none())
            .map(extract_positions)
            .transpose()?;
        let cell = extract_cell(cell.as_ref())?;
        let pbc = extract_pbc(pbc.as_ref())?;
        let mag = extract_magmoms(magmoms.as_ref())?;
        let extra = extract_fields(extra.as_ref(), false)?;
        let block = SystemBlock {
            step,
            title,
            units,
            symbols: symbols.as_deref(),
            positions: pos.as_deref(),
            cell,
            pbc: pbc.as_deref(),
            magmoms: mag.as_ref(),
            extra: &extra,
        };
        run_log::render_system(&block).map_err(error)
    }

    #[staticmethod]
    #[pyo3(signature = (section, fields, tables=None))]
    fn fields_and_tables(
        section: &str,
        fields: &Bound<'_, PyDict>,
        tables: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Vec<String>> {
        let fields = extract_fields(Some(fields), true)?;
        let mut tbls: Vec<Table> = Vec::new();
        if let Some(tables) = tables {
            for (name, rows_obj) in tables.iter() {
                let mut rows: Vec<Vec<String>> = Vec::new();
                for row_obj in rows_obj.try_iter()? {
                    let row_obj = row_obj?;
                    let mut cells = Vec::new();
                    for cell in row_obj.try_iter()? {
                        cells.push(cell?.str()?.to_string());
                    }
                    rows.push(cells);
                }
                tbls.push((name.str()?.to_string(), rows));
            }
        }
        Ok(run_log::render_fields_and_tables(section, &fields, &tbls))
    }

    #[staticmethod]
    fn electrons(
        fields: &Bound<'_, PyDict>,
        n_qubits: Option<usize>,
        detailed: bool,
    ) -> PyResult<Vec<String>> {
        let fields = extract_fields(Some(fields), true)?;
        Ok(run_log::render_electrons_block(&fields, n_qubits, detailed))
    }

    #[staticmethod]
    #[pyo3(signature = (section, fields, framed=false))]
    fn block(section: &str, fields: &Bound<'_, PyDict>, framed: bool) -> PyResult<Vec<String>> {
        let fields = extract_fields(Some(fields), true)?;
        Ok(run_log::render_block(section, &fields, framed))
    }

    #[staticmethod]
    fn append_block(title: &str, fields: &Bound<'_, PyDict>) -> PyResult<Vec<String>> {
        let fields = extract_fields(Some(fields), true)?;
        Ok(run_log::render_append_block(title, &fields))
    }

    #[staticmethod]
    #[pyo3(signature = (optimizer_method, reference_energy, energy_unit, convergence=None, max_iterations=None, extra=None, gradient_method=None, gradient_formula=None, gradient_units=None, lineage=None))]
    #[allow(clippy::too_many_arguments)]
    fn optimizer_setup(
        optimizer_method: &str,
        reference_energy: f64,
        energy_unit: &str,
        convergence: Option<&Bound<'_, PyDict>>,
        max_iterations: Option<i64>,
        extra: Option<&Bound<'_, PyDict>>,
        gradient_method: Option<&str>,
        gradient_formula: Option<&str>,
        gradient_units: Option<&str>,
        lineage: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<(Vec<String>, Option<f64>, Option<f64>)> {
        let (has_convergence, conv_grad, conv_energy) = match convergence {
            None => (false, None, None),
            Some(c) => {
                let g: Option<f64> = c
                    .get_item("gradient")?
                    .filter(|v| !v.is_none())
                    .map(|v| v.extract())
                    .transpose()?;
                let e: Option<f64> = c
                    .get_item("energy")?
                    .filter(|v| !v.is_none())
                    .map(|v| v.extract())
                    .transpose()?;
                (true, g, e)
            }
        };
        let extra = extract_fields(extra, false)?;
        let lineage = extract_fields(lineage, false)?;
        let block = OptimizerSetupBlock {
            optimizer_method,
            reference_energy,
            energy_unit,
            has_convergence,
            convergence_gradient: conv_grad,
            convergence_energy_ev: conv_energy,
            max_iterations,
            extra: &extra,
            gradient_method,
            gradient_formula,
            gradient_units,
            lineage: &lineage,
        };
        run_log::render_optimizer_setup(&block).map_err(error)
    }

    #[staticmethod]
    fn iteration_heading(
        energy_unit: &str,
        has_expr: bool,
        has_sigma: bool,
        grad_threshold: Option<f64>,
        de_threshold: Option<f64>,
    ) -> Vec<String> {
        run_log::render_iteration_heading(
            energy_unit,
            has_expr,
            has_sigma,
            grad_threshold,
            de_threshold,
        )
    }

    #[staticmethod]
    #[pyo3(signature = (iteration, clock_time, energy, previous_energy, selected_gradient_ha, grad_threshold, de_threshold, energy_unit, has_expr, has_sigma, expressivity, energy_error, optimizer_steps, cnot_count, depth, num_1q_gates, operator_label, detailed, fallback_pool_index, log_pool, pool_entries, selected_index))]
    #[allow(clippy::too_many_arguments)]
    fn iteration_row(
        iteration: i64,
        clock_time: &str,
        energy: f64,
        previous_energy: Option<f64>,
        selected_gradient_ha: f64,
        grad_threshold: Option<f64>,
        de_threshold: Option<f64>,
        energy_unit: &str,
        has_expr: bool,
        has_sigma: bool,
        expressivity: Option<f64>,
        energy_error: Option<f64>,
        optimizer_steps: Option<i64>,
        cnot_count: Option<i64>,
        depth: Option<i64>,
        num_1q_gates: Option<i64>,
        operator_label: &str,
        detailed: bool,
        fallback_pool_index: usize,
        log_pool: bool,
        pool_entries: Vec<(String, f64)>,
        selected_index: usize,
    ) -> PyResult<Vec<String>> {
        let input = IterationRowInput {
            iteration,
            clock_time,
            energy,
            previous_energy,
            selected_gradient_ha,
            grad_threshold,
            de_threshold,
            energy_unit,
            has_expr,
            has_sigma,
            expressivity,
            energy_error,
            optimizer_steps,
            cnot_count,
            depth,
            num_1q_gates,
            operator_label,
            detailed,
            fallback_pool_index,
            log_pool,
            pool_entries: &pool_entries,
            selected_index,
        };
        run_log::render_iteration_row(&input).map_err(error)
    }

    #[staticmethod]
    fn chain_heading(energy_unit: &str) -> Vec<String> {
        run_log::render_chain_heading(energy_unit)
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn chain_row(
        step: i64,
        clock_time: &str,
        move_name: &str,
        length: i64,
        energy: f64,
        delta_energy: f64,
        current_energy: f64,
        temperature: f64,
        log_acceptance: f64,
        accepted: bool,
        energy_unit: &str,
        optimizer_steps: Option<i64>,
        action: &str,
    ) -> Vec<String> {
        let input = ChainStepInput {
            step,
            clock_time,
            move_name,
            length,
            energy,
            delta_energy,
            current_energy,
            temperature,
            log_acceptance,
            accepted,
            energy_unit,
            optimizer_steps,
            action,
        };
        run_log::render_chain_row(&input)
    }

    #[staticmethod]
    #[pyo3(signature = (converged, optimal_energy, num_operators=None, energy_unit="eV", correlation_energy=None, num_parameters=None, final_max_gradient=None, grad_threshold=None, expressivity=None, num_evaluations=None, optimizer_steps=None, cnot_count=None, circuit_depth=None, one_qubit_gates=None, total_gates=None, extra=None, energy_error=None, energy_error_reason=None))]
    #[allow(clippy::too_many_arguments)]
    fn summary(
        converged: Option<bool>,
        optimal_energy: f64,
        num_operators: Option<i64>,
        energy_unit: &str,
        correlation_energy: Option<f64>,
        num_parameters: Option<i64>,
        final_max_gradient: Option<f64>,
        grad_threshold: Option<f64>,
        expressivity: Option<f64>,
        num_evaluations: Option<i64>,
        optimizer_steps: Option<i64>,
        cnot_count: Option<i64>,
        circuit_depth: Option<i64>,
        one_qubit_gates: Option<i64>,
        total_gates: Option<i64>,
        extra: Option<&Bound<'_, PyDict>>,
        energy_error: Option<f64>,
        energy_error_reason: Option<&str>,
    ) -> PyResult<Vec<String>> {
        let extra = extract_fields(extra, false)?;
        let block = SummaryBlock {
            converged,
            optimal_energy,
            num_operators,
            energy_unit,
            correlation_energy,
            num_parameters,
            final_max_gradient,
            grad_threshold,
            expressivity,
            num_evaluations,
            optimizer_steps,
            cnot_count,
            circuit_depth,
            one_qubit_gates,
            total_gates,
            extra: &extra,
            energy_error,
            energy_error_reason,
        };
        Ok(run_log::render_summary(&block))
    }

    #[staticmethod]
    fn scf_heading(
        energy_unit: &str,
        spin: bool,
        energy_name: &str,
        timed: bool,
    ) -> (Vec<String>, Vec<usize>) {
        run_log::render_scf_heading(energy_unit, spin, energy_name, timed)
    }

    #[staticmethod]
    fn scf_row(
        widths: Vec<usize>,
        iteration: i64,
        clock_time: Option<&str>,
        energy: f64,
        delta: Option<f64>,
        residual: f64,
        moment: Option<f64>,
    ) -> Vec<String> {
        run_log::render_scf_row(
            &widths, iteration, clock_time, energy, delta, residual, moment,
        )
    }

    #[staticmethod]
    #[pyo3(signature = (symbols, forces, hellmann_feynman=None, pulay=None, units="eV/Angstrom", extra=None, unprojected=None, step=None, convention=None))]
    #[allow(clippy::too_many_arguments)]
    fn forces(
        symbols: Vec<String>,
        forces: Bound<'_, PyAny>,
        hellmann_feynman: Option<Bound<'_, PyAny>>,
        pulay: Option<Bound<'_, PyAny>>,
        units: &str,
        extra: Option<&Bound<'_, PyDict>>,
        unprojected: Option<Bound<'_, PyAny>>,
        step: Option<i64>,
        convention: Option<&str>,
    ) -> PyResult<Vec<String>> {
        let f_vecs = extract_positions(&forces)?;
        let hf_vecs = hellmann_feynman
            .as_ref()
            .filter(|v| !v.is_none())
            .map(extract_positions)
            .transpose()?;
        let pulay_vecs = pulay
            .as_ref()
            .filter(|v| !v.is_none())
            .map(extract_positions)
            .transpose()?;
        let unproj_vecs = unprojected
            .as_ref()
            .filter(|v| !v.is_none())
            .map(extract_positions)
            .transpose()?;
        let extra = extract_fields(extra, false)?;
        let block = ForcesBlock {
            symbols: &symbols,
            forces: &f_vecs,
            hellmann_feynman: hf_vecs.as_deref(),
            pulay: pulay_vecs.as_deref(),
            unprojected: unproj_vecs.as_deref(),
            units,
            extra: &extra,
            step,
            convention,
        };
        run_log::render_forces(&block).map_err(error)
    }

    #[staticmethod]
    #[pyo3(signature = (stages=None, wall_time_s=None, resources=None, step=None, extra=None, native_stages=None))]
    fn performance(
        stages: Option<&Bound<'_, PyDict>>,
        wall_time_s: Option<f64>,
        resources: Option<&Bound<'_, PyDict>>,
        step: Option<i64>,
        extra: Option<&Bound<'_, PyDict>>,
        native_stages: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Vec<String>> {
        let mut stage_vec = Vec::new();
        if let Some(st) = stages {
            for (k, v) in st.iter() {
                stage_vec.push((k.str()?.to_string(), v.extract::<f64>()?));
            }
        }
        let mut native_vec = Vec::new();
        if let Some(st) = native_stages {
            for (k, v) in st.iter() {
                native_vec.push((k.str()?.to_string(), v.extract::<f64>()?));
            }
        }
        let res = extract_perf_entries(resources)?;
        let ext = extract_perf_entries(extra)?;
        Ok(run_log::render_performance(
            &stage_vec,
            &native_vec,
            wall_time_s,
            &res,
            step,
            &ext,
        ))
    }

    #[staticmethod]
    #[pyo3(signature = (history, symbols=None, positions=None, cell=None, units="Angstrom", energy_unit="eV", fmax=None, converged=None, status=None, extra=None))]
    #[allow(clippy::too_many_arguments)]
    fn optimization_summary(
        history: Vec<Bound<'_, PyDict>>,
        symbols: Option<Vec<String>>,
        positions: Option<Bound<'_, PyAny>>,
        cell: Option<Bound<'_, PyAny>>,
        units: &str,
        energy_unit: &str,
        fmax: Option<f64>,
        converged: Option<bool>,
        status: Option<&str>,
        extra: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Vec<String>> {
        let mut steps = Vec::with_capacity(history.len());
        for entry in &history {
            let energy: f64 = entry
                .get_item("energy")?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("energy"))?
                .extract()?;
            let max_force: f64 = entry
                .get_item("max_force")?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("max_force"))?
                .extract()?;
            let net_force: f64 = entry
                .get_item("net_force")?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err("net_force"))?
                .extract()?;
            let wall_time_s: Option<f64> = entry
                .get_item("wall_time_s")?
                .filter(|v| !v.is_none())
                .map(|v| v.extract())
                .transpose()?;
            let com: Option<Vec<f64>> = entry
                .get_item("com")?
                .filter(|v| !v.is_none())
                .map(|v| {
                    let list = if let Ok(m) = v.getattr("tolist") {
                        m.call0()?
                    } else {
                        v
                    };
                    list.extract::<Vec<f64>>()
                })
                .transpose()?;
            steps.push(OptStep {
                energy,
                max_force,
                net_force,
                wall_time_s,
                com,
            });
        }
        let pos = positions
            .as_ref()
            .filter(|p| !p.is_none())
            .map(extract_positions)
            .transpose()?;
        let cell = extract_cell(cell.as_ref())?;
        let extra = extract_fields(extra, false)?;
        let block = OptSummaryBlock {
            history: &steps,
            symbols: symbols.as_deref(),
            positions: pos.as_deref(),
            cell,
            units,
            energy_unit,
            fmax,
            converged,
            status,
            extra: &extra,
        };
        run_log::render_optimization_summary(&block).map_err(error)
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn excitations(
        energy_unit: &str,
        approximation: &str,
        spin: &str,
        kernel: &str,
        functional: Option<&str>,
        requested: i64,
        added: i64,
        tolerance: f64,
        iterations: i64,
        applications: i64,
        work: &Bound<'_, PyDict>,
        irreps: Option<Vec<String>>,
        irrep_blocking: &str,
        reference_spin_squared: Option<f64>,
        has_spin_squared: bool,
        has_one_center_hartree: bool,
        has_one_center_xc: bool,
        roots: Vec<(
            f64,
            f64,
            f64,
            f64,
            f64,
            Option<f64>,
            Option<f64>,
            Option<f64>,
            String,
        )>,
    ) -> PyResult<Vec<String>> {
        let count = |key: &str| -> PyResult<i64> {
            work.get_item(key)?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(key.to_string()))?
                .extract()
        };
        let root_items: Vec<ExcitationRoot> = roots
            .into_iter()
            .enumerate()
            .map(|(k, r)| ExcitationRoot {
                irrep: irreps.as_ref().and_then(|labels| labels.get(k).cloned()),
                energy: r.0,
                wavelength: r.1,
                oscillator_strength: r.2,
                velocity_oscillator_strength: r.3,
                residual: r.4,
                spin_squared: r.5,
                one_center_hartree: r.6,
                one_center_xc: r.7,
                transitions: r.8,
            })
            .collect();
        let block = ExcitationsBlock {
            energy_unit,
            approximation,
            spin,
            kernel,
            functional,
            requested,
            added,
            tolerance,
            iterations,
            applications,
            pair_products: count("pair_products")?,
            grid_lanes: count("grid_lanes")?,
            grid_passes: count("grid_passes")?,
            poisson_solves: count("poisson_solves")?,
            xc_evaluations: count("xc_evaluations")?,
            irreps: irrep_blocking,
            reference_spin_squared,
            has_spin_squared,
            has_one_center_hartree,
            has_one_center_xc,
            roots: &root_items,
        };
        Ok(run_log::render_excitations(&block))
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn real_time(
        energy_unit: &str,
        time_unit: &str,
        length_unit: &str,
        functional: Option<&str>,
        propagator: &str,
        time_step: f64,
        steps: i64,
        duration: f64,
        corrector_tolerance: f64,
        effective_corrector_tolerance: f64,
        corrector_iterations: i64,
        builds: i64,
        kick: &str,
        gauge: &str,
        direction: Vec<f64>,
        strength: f64,
        width: f64,
        step_width: f64,
        step_width_bound: f64,
        aliased_weight: f64,
        kick_energy: f64,
        energy_drift: f64,
        max_energy_drift: &str,
        worst_norm_error: f64,
        periodic: Option<(
            String,
            Vec<i64>,
            i64,
            f64,
            Vec<f64>,
            Vec<f64>,
            String,
            f64,
            String,
        )>,
        seconds: f64,
    ) -> Vec<String> {
        let periodic_ref = periodic.as_ref().map(|p| RealTimePeriodic {
            kernel: &p.0,
            mesh: &p.1,
            kpoints: p.2,
            electrons: p.3,
            diamagnetic: &p.4,
            deficit: &p.5,
            diamagnetic_source: &p.6,
            momentum_residual: p.7,
            symmetry: &p.8,
        });
        let block = RealTimeBlock {
            energy_unit,
            time_unit,
            length_unit,
            functional,
            propagator,
            time_step,
            steps,
            duration,
            corrector_tolerance,
            effective_corrector_tolerance,
            corrector_iterations,
            builds,
            kick,
            gauge,
            direction: &direction,
            strength,
            width,
            step_width,
            step_width_bound,
            aliased_weight,
            kick_energy,
            energy_drift,
            max_energy_drift,
            worst_norm_error,
            periodic: periodic_ref,
            seconds,
        };
        run_log::render_real_time(&block)
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn quantum_echoes(
        order: i64,
        steps: i64,
        kick_steps: i64,
        max_perturbation: f64,
        field: Option<Vec<f64>>,
        field_direction: Option<Vec<f64>>,
        orbital_reference: Option<(f64, f64, f64)>,
        samples: Vec<EchoSampleTuple>,
        spectrum: Option<EchoSpectrumTuple>,
    ) -> PyResult<Vec<String>> {
        let sample_items: Vec<EchoSample> = samples
            .into_iter()
            .map(|s| EchoSample {
                time: s.0,
                tau_p: s.1,
                perturbation_bound: s.2,
                fidelity: s.3,
                amplitude_real: s.4,
                amplitude_imag: s.5,
                response: s.6,
                correlation_real: s.7,
                correlation_imag: s.8,
            })
            .collect();
        let sp_info = spectrum.as_ref().map(|sp| EchoSpectrumInfo {
            file: &sp.0,
            window: &sp.1,
            num_samples: sp.2,
            time_step: sp.3,
            last_time: sp.4,
            resolution_ha: sp.5,
            nyquist_ha: sp.6,
            elastic: sp.7,
            steps_per_sample: sp.8,
            peaks: sp.9.clone(),
        });
        let block = QuantumEchoesBlock {
            order,
            steps,
            kick_steps,
            max_perturbation,
            field: field.as_deref(),
            field_direction: field_direction.as_deref(),
            orbital_reference,
            samples: &sample_items,
            spectrum: sp_info.as_ref(),
        };
        run_log::render_quantum_echoes(&block).map_err(error)
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn nested_otoc(
        trotter_order: i64,
        steps: i64,
        butterfly: &str,
        measurement: &str,
        samples: Vec<(f64, i64, f64, f64, f64)>,
        spectrum: Option<(String, i64, usize, f64, String, f64, f64, Option<i64>)>,
    ) -> Vec<String> {
        let sample_items: Vec<OtocSample> = samples
            .into_iter()
            .map(|s| OtocSample {
                time: s.0,
                otoc_order: s.1,
                c_real: s.2,
                c_imag: s.3,
                m_mean: s.4,
            })
            .collect();
        let sp_info = spectrum.as_ref().map(|sp| OtocSpectrumInfo {
            file: &sp.0,
            otoc_order: sp.1,
            num_samples: sp.2,
            time_step: sp.3,
            window: &sp.4,
            resolution_ha: sp.5,
            nyquist_ha: sp.6,
            steps_per_sample: sp.7,
        });
        let block = NestedOtocBlock {
            trotter_order,
            steps,
            butterfly,
            measurement,
            samples: &sample_items,
            spectrum: sp_info.as_ref(),
        };
        run_log::render_nested_otoc(&block)
    }
}
