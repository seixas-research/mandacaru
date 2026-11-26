//! The calculation request (`mandacaru_engine::request`): the options the `Mandacaru` constructor
//! validates, checked by the engine in the constructor's order, with the engine's messages.
use crate::arrays::error;
use mandacaru_engine::methods::{self, Capability};
use mandacaru_engine::request::{self, Entries, OptimizerRequest, Value};
use mandacaru_engine::RequestError;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};

pub(crate) fn raise(e: RequestError) -> PyErr {
    match e {
        RequestError::Value(m) => PyValueError::new_err(m),
        RequestError::Type(m) => PyTypeError::new_err(m),
        RequestError::Engine(e) => error(e),
    }
}

/// A Python value as the engine reads it (`bool` before `int`: a Python bool is an int). An
/// integer-like object (a NumPy integer: `__index__`, as `operator.index` reads it) is an `int`,
/// as the stage bindings extract it.
fn value(v: &Bound<'_, PyAny>) -> PyResult<Value> {
    Ok(if v.is_none() {
        Value::None
    } else if v.is_instance_of::<PyBool>() {
        Value::Bool(v.extract()?)
    } else if v.is_instance_of::<PyInt>() {
        match v.extract::<i64>() {
            Ok(i) => Value::Int(i),
            Err(_) => Value::Other(v.repr()?.to_string()),
        }
    } else if v.is_instance_of::<PyFloat>() {
        Value::Float(v.extract()?)
    } else if v.is_instance_of::<PyString>() {
        Value::Str(v.extract()?)
    } else if let Ok(i) = v.call_method0("__index__").and_then(|i| i.extract::<i64>()) {
        Value::Int(i)
    } else {
        Value::Other(v.repr()?.to_string())
    })
}

/// A Python mapping as ordered entries (insertion order kept).
pub(crate) fn entries(v: &Bound<'_, PyAny>) -> PyResult<Entries> {
    let dict = v.cast::<PyDict>()?;
    dict.iter()
        .map(|(k, v)| Ok((k.str()?.to_string(), value(&v)?)))
        .collect()
}

fn into_dict<'py>(py: Python<'py>, entries: &Entries) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (k, v) in entries {
        match v {
            Value::None => out.set_item(k, py.None())?,
            Value::Bool(b) => out.set_item(k, *b)?,
            Value::Int(i) => out.set_item(k, *i)?,
            Value::Float(x) => out.set_item(k, *x)?,
            Value::Str(s) => out.set_item(k, s)?,
            Value::Other(_) => {
                return Err(PyValueError::new_err(format!(
                    "the optimizer option {k} holds an object the engine does not read"
                )))
            }
        }
    }
    Ok(out)
}

/// Every method and what it can do, in the interface's order: `name`, `quantum`, `forces`,
/// `periodic`, `default_pool`, `objective`, `solver`, `learned`.
#[pyfunction]
pub fn method_table(py: Python<'_>) -> PyResult<Vec<Bound<'_, PyDict>>> {
    methods::METHODS
        .iter()
        .map(|m| {
            let d = PyDict::new(py);
            d.set_item("name", m.name)?;
            d.set_item("quantum", m.quantum)?;
            d.set_item("forces", m.forces)?;
            d.set_item("periodic", m.periodic)?;
            d.set_item("default_pool", m.default_pool)?;
            d.set_item("objective", m.objective)?;
            d.set_item("solver", m.solver)?;
            d.set_item("learned", m.learned)?;
            Ok(d)
        })
        .collect()
}

/// The request of one `Mandacaru` calculation: built from the constructor's options, it resolves
/// the method and refuses the options the method would ignore; its methods check the rest at the
/// points of the constructor where they apply.
#[pyclass(name = "Request", module = "mandacaru._native", frozen)]
pub struct PyRequest {
    capability: Capability,
}

#[pymethods]
impl PyRequest {
    /// `options`: every constructor option by name; `defaults`: their defaults. An option the
    /// method would ignore given another value than its default raises.
    #[new]
    fn new(options: &Bound<'_, PyDict>, defaults: &Bound<'_, PyDict>) -> PyResult<Self> {
        let method = options
            .get_item("method")?
            .ok_or_else(|| PyValueError::new_err("the request names no method"))?;
        let name = match method.extract::<String>() {
            Ok(name) => name,
            Err(_) => {
                return Err(PyValueError::new_err(format!(
                    "unsupported native method {}; available: {}",
                    method.repr()?,
                    methods::METHODS
                        .iter()
                        .map(|m| m.name)
                        .collect::<Vec<_>>()
                        .join(", ")
                )))
            }
        };
        let capability = methods::resolve(&name).map_err(raise)?;
        let mut changed = Vec::new();
        for (option, _) in request::scoped_options() {
            let given = options.get_item(option)?;
            let default = defaults.get_item(option)?;
            let (Some(given), Some(default)) = (given, default) else {
                continue;
            };
            // `value is not default and value != default`; a comparison that raises counts as
            // a change.
            let differs = !given.is(&default) && given.ne(&default).unwrap_or(true);
            if differs {
                changed.push(option.to_string());
            }
        }
        request::refuse_inapplicable(&name, &changed).map_err(raise)?;
        Ok(Self { capability })
    }

    #[getter]
    fn method(&self) -> &'static str {
        self.capability.name
    }

    /// The method's capability as `method_table` writes it.
    #[getter]
    fn capability<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        Ok(method_table(py)?
            .into_iter()
            .nth(
                methods::METHODS
                    .iter()
                    .position(|m| m.name == self.capability.name)
                    .expect("a resolved method is in the table"),
            )
            .expect("one row per method"))
    }

    /// `two_body=` parsed: `(representation, truncation_ev, truncation_ha, tolerance_ev,
    /// cholesky_tolerance_ha)`.
    fn two_body(
        &self,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<(&'static str, Option<f64>, Option<f64>, f64, f64)> {
        let spec = if spec.is_none() {
            None
        } else if spec.is_instance_of::<PyString>() {
            Some(vec![("method".to_string(), value(spec)?)])
        } else {
            let dict = PyDict::new(spec.py());
            for item in spec.call_method0("items")?.try_iter()? {
                let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
                dict.set_item(k, v)?;
            }
            Some(entries(dict.as_any())?)
        };
        let t = request::two_body(spec.as_ref()).map_err(raise)?;
        Ok((
            t.representation,
            t.truncation_ev,
            t.truncation_ha,
            t.tolerance_ev,
            t.cholesky_tolerance_ha,
        ))
    }

    /// The validated optimizer configuration (`optimizer=` as a name, a dict or an `Optimizer`).
    fn optimizer<'py>(
        &self,
        py: Python<'py>,
        optimizer: &Bound<'py, PyAny>,
        precision: &str,
        execute_circuits: bool,
        shots: f64,
        convergence: &Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let keys = ["method", "maxiter", "maxfev", "tol", "track_best"];
        let requested: Entries = if optimizer.is_instance_of::<PyString>() {
            vec![("method".into(), value(optimizer)?)]
        } else if optimizer.hasattr("method")? && !optimizer.is_instance_of::<PyDict>() {
            // An `Optimizer`: its method, maxiter and tol, and its options, the known keys only.
            let mut raw: Entries = vec![
                ("method".into(), value(&optimizer.getattr("method")?)?),
                ("maxiter".into(), value(&optimizer.getattr("maxiter")?)?),
                ("tol".into(), value(&optimizer.getattr("tol")?)?),
            ];
            if let Ok(options) = optimizer.getattr("options") {
                for (k, v) in entries(&options)? {
                    match raw.iter_mut().find(|(key, _)| *key == k) {
                        Some(entry) => entry.1 = v,
                        None => raw.push((k, v)),
                    }
                }
            }
            raw.into_iter()
                .filter(|(k, v)| keys.contains(&k.as_str()) && *v != Value::None)
                .collect()
        } else if optimizer.is_none() {
            vec![]
        } else {
            entries(optimizer)?
        };
        let convergence = entries(convergence.as_any())?;
        let config = request::optimizer(OptimizerRequest {
            requested,
            precision,
            capability: self.capability,
            execute_circuits,
            shots,
            convergence: &convergence,
        })
        .map_err(raise)?;
        into_dict(py, &config)
    }

    /// The canonical divergence treatment of the exact exchange (`exxdiv_treatment=`,
    /// `gygi_baldereschi=`; the keys of `periodic_scf_options` are checked for the old route).
    fn exchange_divergence(
        &self,
        treatment: &Bound<'_, PyAny>,
        gygi_baldereschi: &Bound<'_, PyAny>,
        periodic_scf_options: &Bound<'_, PyAny>,
    ) -> PyResult<&'static str> {
        let keys: Vec<String> = if periodic_scf_options.is_none() {
            vec![]
        } else {
            periodic_scf_options
                .call_method0("keys")?
                .try_iter()?
                .map(|k| Ok(k?.str()?.to_string()))
                .collect::<PyResult<_>>()?
        };
        request::exchange_divergence(&value(treatment)?, &value(gygi_baldereschi)?, &keys)
            .map_err(raise)
    }

    /// Raises for a divergence treatment no exact exchange would use.
    #[staticmethod]
    fn refuse_divergence_without_hybrid(
        treatment: &str,
        functional: &str,
        periodic: bool,
    ) -> PyResult<()> {
        request::refuse_exchange_divergence_without_hybrid(treatment, functional, periodic)
            .map_err(raise)
    }

    /// Checks the execution controls (`options`: the constructor's) and returns whether the run
    /// executes circuits; `normalize` resolves a provider name (the SDK adapter's
    /// `normalize_provider`), called only when the engine needs it.
    fn execution(
        &self,
        options: &Bound<'_, PyDict>,
        normalize: &Bound<'_, PyAny>,
    ) -> PyResult<bool> {
        let entries = entries(options.as_any())?;
        let failed: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
        let provider = || -> Result<String, RequestError> {
            let given = options
                .get_item("backend_provider")
                .ok()
                .flatten()
                .ok_or_else(|| RequestError::Value("no backend_provider".into()))?;
            match normalize
                .call1((given,))
                .and_then(|name| name.extract::<String>())
            {
                Ok(name) => Ok(name),
                Err(e) => {
                    *failed.borrow_mut() = Some(e);
                    Err(RequestError::Value(String::new()))
                }
            }
        };
        let result = request::execution(request::Execution {
            capability: self.capability,
            options: &entries,
            provider: &provider,
        });
        if let Some(e) = failed.into_inner() {
            return Err(e);
        }
        result.map_err(raise)
    }

    /// Checks `mapping`, `pool`, `ansatz`, `sector` and `project_translation`; returns the pool
    /// (the method's default when left out) and the HVA options (`None` for UCCSD), warning on an
    /// HVA that cannot lower the Hartree-Fock energy.
    fn ansatz<'py>(
        &self,
        py: Python<'py>,
        mapping: &Bound<'py, PyAny>,
        pool: &Bound<'py, PyAny>,
        ansatz: &Bound<'py, PyAny>,
        sector: &Bound<'py, PyAny>,
        project_translation: &Bound<'py, PyAny>,
    ) -> PyResult<(Option<String>, Option<Bound<'py, PyDict>>)> {
        // `{"name": ansatz}` for a name, a copy of the mapping otherwise.
        let spec = PyDict::new(py);
        if ansatz.is_instance_of::<PyString>() {
            spec.set_item("name", ansatz)?;
        } else {
            for item in ansatz.call_method0("items")?.try_iter()? {
                let (k, v): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
                spec.set_item(k, v)?;
            }
        }
        let resolved = request::ansatz(
            self.capability,
            &value(mapping)?,
            &value(pool)?,
            &entries(spec.as_any())?,
            &value(sector)?,
            &value(project_translation)?,
        )
        .map_err(raise)?;
        if let Some(message) = resolved.warning {
            let category = py.get_type::<pyo3::exceptions::PyRuntimeWarning>();
            PyErr::warn(py, &category, &std::ffi::CString::new(message)?, 2)?;
        }
        let hva = match resolved.hva {
            Some(_) => {
                let options = PyDict::new(py);
                for (k, v) in spec.iter() {
                    if k.extract::<String>()? != "name" {
                        options.set_item(k, v)?;
                    }
                }
                Some(options)
            }
            None => None,
        };
        Ok((resolved.pool, hva))
    }

    /// `kpts=` as a spec: `{"size": (1, 1, 1), "gamma": True}` when left out, a copy of a dict,
    /// `{"size": tuple(kpts), "gamma": False}` for a sequence; the size must be three positive
    /// integers (exactly `int`).
    #[staticmethod]
    fn kpts<'py>(py: Python<'py>, kpts: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
        let spec = PyDict::new(py);
        if kpts.is_none() {
            spec.set_item("size", (1, 1, 1))?;
            spec.set_item("gamma", true)?;
        } else if kpts.is_instance_of::<PyDict>() {
            for (k, v) in kpts.cast::<PyDict>()?.iter() {
                spec.set_item(k, v)?;
            }
        } else {
            let size =
                pyo3::types::PyTuple::new(py, kpts.try_iter()?.collect::<PyResult<Vec<_>>>()?)?;
            spec.set_item("size", size)?;
            spec.set_item("gamma", false)?;
        }
        let size = match spec.get_item("size")? {
            Some(size) => size,
            None => pyo3::types::PyTuple::new(py, [1, 1, 1])?.into_any(),
        };
        let values = size
            .try_iter()?
            .map(|n| {
                let n = n?;
                Ok(if n.is_exact_instance_of::<PyInt>() {
                    value(&n)?
                } else {
                    Value::Other(n.repr()?.to_string())
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        request::kpts_size(&values).map_err(raise)?;
        Ok(spec)
    }

    /// The supercell mesh of a quantum method on a crystal from the `kpts` spec: Gamma-centered,
    /// one point along every axis that is not periodic (`pbc`).
    #[staticmethod]
    fn supercell_mesh(spec: &Bound<'_, PyDict>, pbc: [bool; 3]) -> PyResult<[usize; 3]> {
        let gamma = match spec.get_item("gamma")? {
            Some(g) => g.is_truthy()?,
            None => false,
        };
        let size: [usize; 3] = match spec.get_item("size")? {
            Some(s) => s.extract()?,
            None => [1, 1, 1],
        };
        request::supercell_mesh(gamma, size, pbc).map_err(raise)
    }

    /// `crystal_orbitals=` checked.
    #[staticmethod]
    fn crystal_orbitals(value_: &Bound<'_, PyAny>) -> PyResult<&'static str> {
        request::crystal_orbitals(&value(value_)?).map_err(raise)
    }

    /// `eigensolver=` canonicalized (`None` when left out).
    #[staticmethod]
    fn eigensolver(given: &Bound<'_, PyAny>) -> PyResult<Option<&'static str>> {
        if given.is_none() {
            return Ok(None);
        }
        request::eigensolver(&given.str()?.to_string(), &value(given)?)
            .map(Some)
            .map_err(raise)
    }

    /// `smearing=` as `(method, width_ha)`: a width in eV (Fermi-Dirac), `(method, width)`, or
    /// `{method, width}` (defaults `"fermi-dirac"`, 0.1 eV); `None` when left out.
    #[staticmethod]
    fn smearing<'py>(smearing: &Bound<'py, PyAny>) -> PyResult<Option<(Bound<'py, PyAny>, f64)>> {
        let py = smearing.py();
        if smearing.is_none() {
            return Ok(None);
        }
        let real = py.import("numbers")?.getattr("Real")?;
        let (method, width) = if smearing.is_instance_of::<PyDict>() {
            let dict = smearing.cast::<PyDict>()?;
            for k in dict.keys() {
                let k: String = k.extract()?;
                if k != "method" && k != "width" {
                    return Err(PyValueError::new_err("smearing accepts method and width"));
                }
            }
            (
                dict.get_item("method")?
                    .unwrap_or_else(|| PyString::new(py, "fermi-dirac").into_any()),
                dict.get_item("width")?
                    .unwrap_or_else(|| PyFloat::new(py, 0.1).into_any()),
            )
        } else if smearing.is_instance(&real)? {
            (
                PyString::new(py, "fermi-dirac").into_any(),
                smearing.clone(),
            )
        } else {
            smearing.extract::<(Bound<'py, PyAny>, Bound<'py, PyAny>)>()?
        };
        // `float(width)`, as the interface converted it (a numeric string included).
        let width: f64 = py
            .import("builtins")?
            .getattr("float")?
            .call1((width,))?
            .extract()?;
        Ok(Some((method, request::smearing_width_ha(width))))
    }

    /// `grid_spacing=` checked, as a float (a NumPy scalar reads as its number).
    #[staticmethod]
    fn grid_spacing(given: &Bound<'_, PyAny>) -> PyResult<f64> {
        let v = if given.is_instance_of::<PyString>() {
            value(given)?
        } else {
            match given.extract::<f64>() {
                Ok(x) => Value::Float(x),
                Err(_) => value(given)?,
            }
        };
        request::grid_spacing(&v).map_err(raise)
    }

    /// `charge=` checked (exactly an `int`).
    #[staticmethod]
    fn charge(given: &Bound<'_, PyAny>) -> PyResult<i64> {
        let v = if given.is_exact_instance_of::<PyInt>() {
            value(given)?
        } else {
            Value::Other(given.repr()?.to_string())
        };
        request::charge(&v).map_err(raise)
    }

    /// `checkpoint_every=` checked against `checkpoint=` (exactly an `int`).
    #[staticmethod]
    fn checkpoint_every(
        every: &Bound<'_, PyAny>,
        checkpoint: &Bound<'_, PyAny>,
    ) -> PyResult<Option<i64>> {
        let v = if every.is_none() || every.is_exact_instance_of::<PyInt>() {
            value(every)?
        } else {
            Value::Other(every.repr()?.to_string())
        };
        request::checkpoint_every(&v, !checkpoint.is_none()).map_err(raise)
    }

    /// The state weights: `num_states` exactly a positive `int`; `n, n - 1, ..., 1` when
    /// `weights` is left out, otherwise one positive finite value per state.
    #[staticmethod]
    fn state_weights<'py>(
        py: Python<'py>,
        num_states: &Bound<'py, PyAny>,
        weights: &Bound<'py, PyAny>,
    ) -> PyResult<crate::arrays::Array<'py, f64>> {
        let n = if num_states.is_exact_instance_of::<PyInt>() {
            value(num_states)?
        } else {
            Value::Other(num_states.repr()?.to_string())
        };
        let given = if weights.is_none() {
            None
        } else {
            // One value per state: a flat sequence of numbers (anything else is not one).
            Some(weights.extract::<Vec<f64>>().unwrap_or_default())
        };
        let w = request::state_weights(&n, given.as_deref()).map_err(raise)?;
        crate::arrays::array(py, &[w.len()], w)
    }

    /// Raises, before any run, when the crystal force of the HAO supercell (central differences
    /// of full calculations) cannot be taken: an architecture search, or a Hamiltonian supplied
    /// by an option of `supplied` (`hamiltonian`, `load_hamiltonian`, `native_model`), is
    /// refused by name (`session::periodic_quantum::refuse_finite_difference`).
    fn refuse_finite_difference_forces(&self, supplied: Vec<String>) -> PyResult<()> {
        let supplied: Vec<&str> = supplied.iter().map(String::as_str).collect();
        mandacaru_engine::session::periodic_quantum::refuse_finite_difference(
            self.capability,
            &supplied,
        )
        .map_err(raise)
    }

    /// Raises for a `parallelization` level (`kpts`, `bands`) the calculation does not have.
    fn unavailable_levels(&self, kpts: usize, bands: usize, xc: Option<&str>) -> PyResult<()> {
        request::refuse_unavailable_levels(kpts, bands, self.capability.name, xc).map_err(raise)
    }
}
