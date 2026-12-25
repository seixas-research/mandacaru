//! The calculation request (`mandacaru_engine::request`): the options the `Mandacaru` constructor
//! validates, checked by the engine in the constructor's order, with the engine's messages.
use crate::arrays::error;
use mandacaru_engine::methods::{self, Capability};
use mandacaru_engine::request::{self, Entries, OptimizerRequest, Value};
use mandacaru_engine::session::lifecycle::{self, MeanFieldRoute, RunValidation};
use mandacaru_engine::RequestError;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};

/// A Python value (a dict of options or diagnostics) as the JSON text the engine reads: the
/// interface's own `json.dumps`, so the engine never sees another spelling.
pub(crate) fn json_text(value: &Bound<'_, PyAny>) -> PyResult<String> {
    value
        .py()
        .import("json")?
        .call_method1("dumps", (value,))?
        .extract()
}

/// JSON text as the Python value it spells: the interface's own `json.loads`.
pub(crate) fn json_value<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("json")?.call_method1("loads", (text,))
}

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
/// `periodic`, `default_pool`, `objective`, `solver`, `learned`, `whole_pool` (why the method keeps a molecule's operator pool whole, or `None`).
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
            d.set_item("whole_pool", m.whole_pool_reason())?;
            Ok(d)
        })
        .collect()
}

/// The session of one `Mandacaru` calculation: built from the constructor's options, it resolves
/// the method and refuses the options the method would ignore; its methods check options and
/// orchestrate lifecycle routes (`mandacaru_engine::request`, `mandacaru_engine::session`).
#[pyclass(name = "Session", module = "mandacaru._native", frozen)]
pub struct PySession {
    capability: Capability,
    symmetry_verification: bool,
    /// Every property `calculate()` was asked for so far: a crystal solve carries the
    /// derivatives asked now or at an earlier geometry, so one SCF serves all of them.
    requested: std::sync::Mutex<std::collections::BTreeSet<String>>,
}

/// `two_body=` (`None`, a method name or a mapping) parsed and validated.
fn two_body_request(spec: &Bound<'_, PyAny>) -> PyResult<request::TwoBody> {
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
    request::two_body(spec.as_ref()).map_err(raise)
}

/// A density fit (`two_body={"method": "ri-v" | "ri-lvl"}`) fits the exact exchange of an
/// all-electron molecule: it needs `basis="NAO-AE"`, and a `dft` run needs a functional with
/// exact exchange (a pure functional has none to fit).
fn validate_fit(options: &Bound<'_, PyDict>, method: &str) -> PyResult<()> {
    let Some(spec) = options.get_item("two_body")?.filter(|s| !s.is_none()) else {
        return Ok(());
    };
    // A malformed request is the error of `two_body` itself, raised there.
    if two_body_request(&spec).map_or(true, |t| t.fit.is_none()) {
        return Ok(());
    }
    let basis = options.get_item("basis")?;
    let name = match &basis {
        Some(b) if b.is_instance_of::<PyString>() => b.extract::<String>().ok(),
        Some(b) if b.is_instance_of::<PyDict>() => b
            .get_item("name")
            .ok()
            .and_then(|n| n.extract::<String>().ok()),
        _ => None,
    };
    if name.as_deref() != Some("NAO-AE") {
        return Err(PyValueError::new_err(
            "two_body methods \"ri-v\" and \"ri-lvl\" fit the exact exchange of an all-electron \
             molecule: they need basis=\"NAO-AE\"",
        ));
    }
    if method == "dft" {
        let xc = options
            .get_item("xc")?
            .and_then(|x| x.extract::<String>().ok())
            .unwrap_or_else(|| "lda".to_string());
        let base_xc = xc.split('+').next().unwrap_or(&xc).trim().to_ascii_lowercase();
        if mandacaru_models::functional(&base_xc).is_ok_and(|f| f.screened_exchange.is_none()) {
            return Err(PyValueError::new_err(format!(
                "two_body methods \"ri-v\" and \"ri-lvl\" fit the exact exchange, and the \
                 functional '{xc}' has none: use a hybrid (pbe0, hse06, b3lyp) or Hartree-Fock"
            )));
        }
    }
    Ok(())
}

#[pymethods]
impl PySession {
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
        // A calculation joins the group of the launch it runs in (`mpiexec`, a batch scheduler):
        // the ranks come from the launcher and from no option. The node's memory is the
        // calculation's `memory_limit_bytes` and a rank's processors are its `threads`: one when
        // `parallelization` names a layout without them, the automatic count when it is omitted.
        let given = |option: &str, key: &str| -> Option<usize> {
            options
                .get_item(option)
                .ok()
                .flatten()
                .and_then(|value| value.get_item(key).ok())
                .and_then(|value| value.extract::<usize>().ok())
        };
        let layout_named = options
            .get_item("parallelization")?
            .is_some_and(|layout| !layout.is_none());
        crate::group::join_group(
            options.py(),
            given("resources", "memory_limit_bytes")
                .unwrap_or(crate::group::DEFAULT_NODE_MEMORY_BYTES),
            layout_named.then(|| given("parallelization", "threads").unwrap_or(1)),
        )?;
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
        validate_fit(options, capability.name)?;
        // The `symmetrize` key of `scf_options=` is a flag whatever the method. Any mapping is
        // read through its protocol, as the interface's `dict(scf_options or {})` reads it.
        if let Some(scf) = options.get_item("scf_options")? {
            if scf.is_truthy()? && scf.contains("symmetrize")? {
                let symmetrize = value(&scf.get_item("symmetrize")?)?;
                request::scf_symmetrize(Some(&symmetrize), false).map_err(raise)?;
            }
        }
        let symmetry_verification = match options.get_item("symmetry_verification")? {
            Some(flag) => value(&flag)? == Value::Bool(true),
            None => false,
        };
        Ok(Self {
            capability,
            symmetry_verification,
            requested: std::sync::Mutex::default(),
        })
    }

    #[getter]
    fn method(&self) -> &'static str {
        self.capability.name
    }

    /// Whether the run post-selects measured bit strings on the Z2 symmetries
    /// (`symmetry_verification=True`, validated by `execution`).
    #[getter]
    fn symmetry_verification(&self) -> bool {
        self.symmetry_verification
    }

    /// The method's capability as `method_table` writes it.
    #[getter]
    fn capability<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let index = methods::METHODS
            .iter()
            .position(|m| m.name == self.capability.name)
            .ok_or_else(|| PyValueError::new_err("resolved method is not in method table"))?;
        method_table(py)?
            .into_iter()
            .nth(index)
            .ok_or_else(|| PyValueError::new_err("method table row missing"))
    }

    /// `two_body=` parsed: `(representation, truncation_ev, truncation_ha, tolerance_ev,
    /// cholesky_tolerance_ha)`.
    fn two_body(
        &self,
        spec: &Bound<'_, PyAny>,
    ) -> PyResult<(&'static str, Option<f64>, Option<f64>, f64, f64)> {
        let t = two_body_request(spec)?;
        Ok((
            t.representation,
            t.truncation_ev,
            t.truncation_ha,
            t.tolerance_ev,
            t.cholesky_tolerance_ha,
        ))
    }

    /// The density fit `two_body=` asks for (`{"method": "ri-v", ...}`) as the json of the `"fit"`
    /// entry of the basis specification, `None` for the Cholesky route.
    fn two_body_fit(&self, spec: &Bound<'_, PyAny>) -> PyResult<Option<String>> {
        Ok(two_body_request(spec)?.fit)
    }

    /// The validated optimizer configuration (`optimizer=` as a name, a dict or an `Optimizer`).
    fn optimizer<'py>(
        &self,
        py: Python<'py>,
        optimizer: &Bound<'py, PyAny>,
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

    /// The `sector=` option as the native `(sector, symmetry_sector)` flags (`resolve_sector`,
    /// the one owner of its default and of what `sector="symmetry"` refuses). `spinor` is `None`
    /// while the model is not built: what depends on it is resolved at the build.
    #[allow(clippy::too_many_arguments)]
    fn resolve_sector(
        &self,
        sector: &Bound<'_, PyAny>,
        pool: Option<&str>,
        hva: bool,
        shots: f64,
        transfer: bool,
        spinor: Option<bool>,
    ) -> PyResult<(bool, bool)> {
        request::resolve_sector(&value(sector)?, pool, hva, shots, transfer, spinor).map_err(raise)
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
        } else if smearing.is_instance_of::<PyString>() {
            (smearing.clone(), PyFloat::new(py, 0.1).into_any())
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

    /// `save_state=`, `load_state=`, `checkpoint=` and `resume=` checked against each other: each
    /// is given (not `None`) or not.
    #[staticmethod]
    fn state_files(
        save_state: &Bound<'_, PyAny>,
        load_state: &Bound<'_, PyAny>,
        checkpoint: &Bound<'_, PyAny>,
        resume: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        request::state_files(
            !save_state.is_none(),
            !load_state.is_none(),
            !checkpoint.is_none(),
            !resume.is_none(),
        )
        .map_err(raise)
    }

    /// `integration=` and `irreducible=` of a density of states checked (`ValueError`); a value
    /// that is not a string is no integration method.
    #[staticmethod]
    fn dos_integration(integration: &Bound<'_, PyAny>, irreducible: bool) -> PyResult<()> {
        let named = integration.extract::<String>().unwrap_or_default();
        request::dos_integration(&named, irreducible).map_err(raise)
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

    /// Resolve effective total charge from calculator `charge` and ASE `atoms.get_initial_charges()`.
    #[staticmethod]
    fn resolve_charge(explicit: f64, initial_total: f64) -> PyResult<f64> {
        if initial_total.abs() <= 1e-12 {
            return Ok(explicit);
        }
        if explicit.abs() <= 1e-12 {
            return Ok(initial_total);
        }
        if (explicit - initial_total).abs() <= 1e-6 {
            return Ok(explicit);
        }
        Err(PyValueError::new_err(format!(
            "calculator charge ({explicit}) disagrees with sum of atoms.get_initial_charges() ({initial_total})"
        )))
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

    /// The checkpoint arguments of a self-consistent-field run: the file the run writes, the
    /// steps between two writes and the file it resumes from, for the classical methods; empty
    /// for a quantum method, whose `checkpoint` and `resume` are the wavefunction files.
    #[staticmethod]
    fn scf_checkpoint<'py>(
        py: Python<'py>,
        quantum: bool,
        checkpoint: &Bound<'py, PyAny>,
        every: Option<i64>,
        resume: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        if quantum {
            return Ok(out);
        }
        if !checkpoint.is_none() {
            out.set_item("checkpoint", checkpoint.str()?.to_string())?;
        }
        if let Some(every) = every {
            out.set_item("checkpoint_every", every)?;
        }
        if !resume.is_none() {
            out.set_item("resume", resume.str()?.to_string())?;
        }
        Ok(out)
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

    /// Validates mutual exclusion and completeness of supplied models, Hamiltonians, and caches.
    fn validate_supplied_sources(
        &self,
        has_native_model: bool,
        has_resources: bool,
        has_parallelization: bool,
        has_load_hamiltonian: bool,
        has_load_crystal: bool,
        has_hamiltonian: bool,
        has_hamiltonian_orbitals: bool,
        has_hamiltonian_particles: bool,
        has_active_space: bool,
    ) -> PyResult<()> {
        lifecycle::validate_supplied_sources(lifecycle::SuppliedSources {
            quantum: self.capability.quantum,
            has_native_model,
            has_resources,
            has_parallelization,
            has_load_hamiltonian,
            has_load_crystal,
            has_hamiltonian,
            has_hamiltonian_orbitals,
            has_hamiltonian_particles,
            has_active_space,
        })
        .map_err(raise)
    }

    /// Returns the ASE `implemented_properties` list for this calculator configuration.
    fn implemented_properties(&self, kinetic: &str) -> Vec<&'static str> {
        lifecycle::implemented_properties(self.capability, kinetic)
    }

    /// Validates `run()` preconditions and returns the resolved route name.
    #[pyo3(signature = (*, log_expressivity, shots, symmetry_sector, has_geometry, is_periodic, has_load_crystal, has_supplied_quantum, crystal_orbitals, kpts_workers, bands_workers, exxdiv_treatment, xc))]
    fn validate_run(
        &self,
        log_expressivity: &Bound<'_, PyAny>,
        shots: f64,
        symmetry_sector: bool,
        has_geometry: bool,
        is_periodic: bool,
        has_load_crystal: bool,
        has_supplied_quantum: bool,
        crystal_orbitals: &str,
        kpts_workers: usize,
        bands_workers: usize,
        exxdiv_treatment: &str,
        xc: &str,
    ) -> PyResult<&'static str> {
        if !log_expressivity.is_exact_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "log_expressivity must be True or False, got {}",
                log_expressivity.repr()?
            )));
        }
        let log_expr: bool = log_expressivity.extract()?;
        let route = lifecycle::validate_run(&RunValidation {
            capability: self.capability,
            log_expressivity: log_expr,
            shots,
            symmetry_sector,
            has_geometry,
            is_periodic,
            has_load_crystal,
            has_supplied_quantum,
            crystal_orbitals,
            kpts_workers,
            bands_workers,
            exxdiv_treatment,
            xc,
            ranks: crate::group::size(),
        })
        .map_err(raise)?;
        Ok(route.as_str())
    }

    /// The `scf_options` of a molecular Kohn-Sham run with the point-group switch of the `NAO-AE`
    /// basis (`mandacaru_basis::nao_ae::wedge_requested`): `symmetrize` is set when the wedge is
    /// swept and the options do not say; an explicit `symmetrize` is kept.
    fn wedge_scf_options<'py>(
        &self,
        py: Python<'py>,
        spec_json: &str,
        scf_options: &Bound<'py, PyDict>,
        symmetry: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let options = scf_options.copy()?;
        if !options.contains("symmetrize")? && self.wedge(spec_json, scf_options, symmetry)? {
            options.set_item("symmetrize", PyBool::new(py, true))?;
        }
        Ok(options)
    }

    /// The basis recipe (JSON text) of a molecular `NAO-AE` run: `hubbard_u` attached and
    /// `oriented_grid` set when the wedge is swept (`mandacaru_basis::nao_ae::molecular_spec`).
    #[pyo3(signature = (spec_json, hubbard_u, scf_options, symmetry, fit=None))]
    fn molecular_basis_spec(
        &self,
        spec_json: &str,
        hubbard_u: Option<&str>,
        scf_options: &Bound<'_, PyDict>,
        symmetry: bool,
        fit: Option<&str>,
    ) -> PyResult<String> {
        let spec = parse_spec(spec_json)?;
        let wedge = self.wedge(spec_json, scf_options, symmetry)?;
        let mut out = mandacaru_basis::nao_ae::molecular_spec(&spec, hubbard_u, wedge);
        if let Some(text) = fit {
            out["fit"] = parse_spec(text)?;
        }
        Ok(out.to_string())
    }

    /// Resolves the molecular mean-field SCF route; returns `(route, flag_or_kind)`.
    fn resolve_mean_field_route(
        &self,
        has_moment_vectors: bool,
        has_molecular_smearing: bool,
        has_spin_orbit: bool,
        particles: (usize, usize),
        unrestricted: bool,
        checkpointed: bool,
    ) -> PyResult<(&'static str, Option<String>)> {
        let route = lifecycle::resolve_mean_field_route(
            self.capability.name,
            has_moment_vectors,
            has_molecular_smearing,
            has_spin_orbit,
            particles,
            unrestricted,
        )
        .map_err(raise)?;
        if checkpointed && !matches!(route, MeanFieldRoute::HartreeFock(_)) {
            return Err(raise(RequestError::Engine(
                mandacaru_math::Error::Unsupported(format!(
                    "method={:?} on this molecule takes a route with no SCF checkpoint: only \
                     restricted and unrestricted Hartree-Fock ('rhf', 'uhf') and the crystal \
                     'dft' write and resume one",
                    self.capability.name
                )),
            )));
        }
        match route {
            MeanFieldRoute::SpinorNoncollinear => Ok(("spinor_noncollinear", None)),
            MeanFieldRoute::SpinorKohnSham => Ok(("spinor_ks", None)),
            MeanFieldRoute::KohnSham { unrestricted } => Ok((
                "kohn_sham",
                Some(if unrestricted { "true" } else { "false" }.into()),
            )),
            MeanFieldRoute::HartreeFock(kind) => Ok(("hartree_fock", Some(kind.into()))),
        }
    }

    /// Validates `calculate()` derivative preconditions and returns a plan dict.
    #[pyo3(signature = (properties, *, is_periodic, precision, kinetic, project_translation_false, n_atoms, is_paw_basis, xc))]
    fn validate_calculate<'py>(
        &self,
        py: Python<'py>,
        properties: Vec<String>,
        is_periodic: bool,
        precision: &str,
        kinetic: &str,
        project_translation_false: bool,
        n_atoms: usize,
        is_paw_basis: bool,
        xc: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        self.requested
            .lock()
            .map_err(|_| PyValueError::new_err("the requested-property record is poisoned"))?
            .extend(properties.iter().cloned());
        let plan = lifecycle::validate_calculate(lifecycle::CalculateSpec {
            capability: self.capability,
            properties: &properties,
            is_periodic,
            precision,
            kinetic,
            project_translation_false,
            n_atoms,
            is_paw_basis,
            xc,
            ranks: crate::group::size(),
        })
        .map_err(raise)?;
        let out = PyDict::new(py);
        out.set_item("want_forces", plan.want_forces)?;
        out.set_item("want_stress", plan.want_stress)?;
        out.set_item("stress_nonperiodic", plan.stress_nonperiodic)?;
        out.set_item("need_force_grid", plan.need_force_grid)?;
        out.set_item("project_translation", plan.project_translation)?;
        out.set_item("internal_forces", plan.internal_forces)?;
        Ok(out)
    }

    /// The derivatives (`forces`, `stress`) among every property asked of this session so far, as
    /// the keyword flags of a solve that computes them on its own SCF.
    fn requested_derivatives<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let asked = self
            .requested
            .lock()
            .map_err(|_| PyValueError::new_err("the requested-property record is poisoned"))?;
        let out = PyDict::new(py);
        out.set_item("forces", asked.contains("forces"))?;
        out.set_item("stress", asked.contains("stress"))?;
        Ok(out)
    }

    /// Validates periodic DFT entry preconditions.
    fn validate_periodic_entry(&self, has_excited_state: bool, xc: &str) -> PyResult<()> {
        lifecycle::validate_periodic_entry(self.capability.name, has_excited_state, xc)
            .map_err(raise)
    }

    /// Validates a loaded/configured crystal's precision, functional, and exchange divergence.
    #[pyo3(signature = (*, requested_xc, xc, precision, loaded_crystal_path, loaded_precision, crystal_functional, exxdiv_treatment))]
    fn validate_periodic_post_load(
        &self,
        requested_xc: Option<&str>,
        xc: &str,
        precision: &str,
        loaded_crystal_path: Option<&str>,
        loaded_precision: Option<&str>,
        crystal_functional: &str,
        exxdiv_treatment: &str,
    ) -> PyResult<()> {
        lifecycle::validate_periodic_post_load(
            requested_xc,
            xc,
            precision,
            loaded_crystal_path,
            loaded_precision,
            crystal_functional,
            exxdiv_treatment,
        )
        .map_err(raise)
    }

    /// Validates finite-size correction inputs and returns the canonical scheme name.
    fn validate_finite_size(
        &self,
        scheme: &str,
        is_periodic: bool,
        has_spin_orbit: bool,
    ) -> PyResult<&'static str> {
        lifecycle::validate_finite_size(scheme, self.capability.name, is_periodic, has_spin_orbit)
            .map_err(raise)
    }

    /// Converts Hubbard linear-response shift amplitudes and tolerances to Hartree.
    #[staticmethod]
    #[pyo3(signature = (alphas, *, tolerance=None, spread_tolerance=None, atomic_units=false))]
    fn hubbard_response_units(
        alphas: Vec<f64>,
        tolerance: Option<f64>,
        spread_tolerance: Option<f64>,
        atomic_units: bool,
    ) -> (&'static str, f64, Vec<f64>, Option<f64>, Option<f64>) {
        let u =
            lifecycle::hubbard_response_units(&alphas, tolerance, spread_tolerance, atomic_units);
        (
            u.unit,
            u.energy_scale,
            u.alphas_ha,
            u.tolerance_ha,
            u.spread_tolerance_ha,
        )
    }

    /// Builds the ASE `results` dict (`energy`, `free_energy`, optional `magmom`).
    #[pyo3(signature = (energy_ha, free_energy_ha, *, cells=1, periodic_magmom=None, particles=None))]
    fn run_results<'py>(
        &self,
        py: Python<'py>,
        energy_ha: f64,
        free_energy_ha: f64,
        cells: usize,
        periodic_magmom: Option<f64>,
        particles: Option<(usize, usize)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (energy, free_energy, magmom) = lifecycle::run_results(
            energy_ha,
            free_energy_ha,
            cells,
            matches!(self.capability.name, "dft" | "uhf" | "ghf"),
            periodic_magmom,
            particles,
        )
        .map_err(raise)?;
        let out = PyDict::new(py);
        out.set_item("energy", energy)?;
        out.set_item("free_energy", free_energy)?;
        if let Some(m) = magmom {
            out.set_item("magmom", m)?;
        }
        Ok(out)
    }

    /// Returns the checkpoint method label for this quantum calculation.
    fn checkpoint_method_name(&self) -> &'static str {
        lifecycle::checkpoint_method_name(self.capability)
    }

    /// Parses `(xc, vdw)` into `(canonical_xc, canonical_vdw)`.
    #[staticmethod]
    #[pyo3(signature = (xc=None, vdw=None))]
    fn parse_method(
        xc: Option<&Bound<'_, PyAny>>,
        vdw: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Option<String>, Option<&'static str>)> {
        crate::models::parse_method(xc, vdw)
    }

    /// Validates MBD@rsSCS options and returns a normalized dictionary.
    #[staticmethod]
    #[pyo3(signature = (*, xc=None, vdw=None, mbd_beta=None, mbd_gradients=None, mbd_expansion=None, mbd_eigenvalue_remapping=None, mbd_kpts=None, mbd_r_sr_cut=None, mbd_n_freq=None, mbd_volume_ratios=None, mbd_params=None))]
    #[allow(clippy::too_many_arguments)]
    fn mbd_options<'py>(
        py: Python<'py>,
        xc: Option<&str>,
        vdw: Option<&str>,
        mbd_beta: Option<&Bound<'_, PyAny>>,
        mbd_gradients: Option<&Bound<'_, PyAny>>,
        mbd_expansion: Option<&Bound<'_, PyAny>>,
        mbd_eigenvalue_remapping: Option<&Bound<'_, PyAny>>,
        mbd_kpts: Option<&Bound<'_, PyAny>>,
        mbd_r_sr_cut: Option<&Bound<'_, PyAny>>,
        mbd_n_freq: Option<&Bound<'_, PyAny>>,
        mbd_volume_ratios: Option<&Bound<'_, PyAny>>,
        mbd_params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let extract_float = |v: Option<&Bound<'_, PyAny>>, name: &str| -> PyResult<Option<f64>> {
            let Some(val) = v else { return Ok(None) };
            if val.is_none() {
                return Ok(None);
            }
            if val.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(format!(
                    "{name} must be a float or None"
                )));
            }
            val.extract::<f64>()
                .map(Some)
                .map_err(|_| PyTypeError::new_err(format!("{name} must be a float or None")))
        };
        let extract_bool =
            |v: Option<&Bound<'_, PyAny>>, default: bool, name: &str| -> PyResult<bool> {
                let Some(val) = v else { return Ok(default) };
                if val.is_instance_of::<PyBool>() {
                    val.extract::<bool>()
                } else {
                    Err(PyTypeError::new_err(format!(
                        "{name} must be True or False"
                    )))
                }
            };
        let extract_int = |v: Option<&Bound<'_, PyAny>>, name: &str| -> PyResult<Option<i64>> {
            let Some(val) = v else { return Ok(None) };
            if val.is_none() {
                return Ok(None);
            }
            if val.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err(format!(
                    "{name} must be an int or None"
                )));
            }
            if let Ok(i) = val.extract::<i64>() {
                return Ok(Some(i));
            }
            if let Ok(i) = val
                .call_method0("__index__")
                .and_then(|x| x.extract::<i64>())
            {
                return Ok(Some(i));
            }
            Err(PyTypeError::new_err(format!(
                "{name} must be an int or None"
            )))
        };

        let beta = extract_float(mbd_beta, "mbd_beta")?;
        let gradients = extract_bool(mbd_gradients, true, "mbd_gradients")?;
        let expansion = extract_int(mbd_expansion, "mbd_expansion")?;
        let eigenvalue_remapping =
            extract_bool(mbd_eigenvalue_remapping, true, "mbd_eigenvalue_remapping")?;
        let r_sr_cut = extract_float(mbd_r_sr_cut, "mbd_r_sr_cut")?;
        let n_freq = extract_int(mbd_n_freq, "mbd_n_freq")?.unwrap_or(15);

        let kpts = match mbd_kpts {
            Some(val) if !val.is_none() => {
                if val.is_instance_of::<PyString>() || val.is_instance_of::<PyBool>() {
                    return Err(PyTypeError::new_err(
                        "mbd_kpts must be a 3-tuple of positive integers or None",
                    ));
                }
                let items: Vec<Bound<'_, PyAny>> = val
                    .try_iter()
                    .map_err(|_| {
                        PyTypeError::new_err(
                            "mbd_kpts must be a 3-tuple of positive integers or None",
                        )
                    })?
                    .collect::<PyResult<_>>()?;
                if items.len() != 3 {
                    return Err(PyValueError::new_err(
                        "mbd_kpts must have exactly 3 entries (kx, ky, kz)",
                    ));
                }
                let mut arr = [0usize; 3];
                for (i, item) in items.iter().enumerate() {
                    if item.is_instance_of::<PyBool>() {
                        return Err(PyTypeError::new_err(
                            "mbd_kpts entries must be positive integers",
                        ));
                    }
                    let k = item.extract::<isize>().map_err(|_| {
                        PyTypeError::new_err("mbd_kpts entries must be positive integers")
                    })?;
                    if k < 1 {
                        return Err(PyValueError::new_err(
                            "mbd_kpts entries must be positive integers",
                        ));
                    }
                    arr[i] = k as usize;
                }
                Some(arr)
            }
            _ => None,
        };

        let volume_ratios = match mbd_volume_ratios {
            Some(val) if !val.is_none() => {
                if val.is_instance_of::<PyString>() {
                    return Err(PyTypeError::new_err(
                        "mbd_volume_ratios must be a sequence of floats or None",
                    ));
                }
                let items: Vec<Bound<'_, PyAny>> = val
                    .try_iter()
                    .map_err(|_| {
                        PyTypeError::new_err(
                            "mbd_volume_ratios must be a sequence of floats or None",
                        )
                    })?
                    .collect::<PyResult<_>>()?;
                let mut ratios = Vec::with_capacity(items.len());
                for item in &items {
                    if item.is_instance_of::<PyBool>() {
                        return Err(PyTypeError::new_err(
                            "mbd_volume_ratios entries must be floats",
                        ));
                    }
                    ratios.push(item.extract::<f64>().map_err(|_| {
                        PyTypeError::new_err("mbd_volume_ratios entries must be floats")
                    })?);
                }
                Some(ratios)
            }
            _ => None,
        };

        if let Some(params) = mbd_params {
            if !params.is_none() && !params.is_instance_of::<PyDict>() {
                return Err(PyTypeError::new_err("mbd_params must be a dict or None"));
            }
        }

        let validated = request::validate_mbd_options(request::MbdOptionsRequest {
            xc,
            vdw,
            mbd_beta: beta,
            mbd_gradients: gradients,
            mbd_expansion: expansion,
            mbd_eigenvalue_remapping: eigenvalue_remapping,
            mbd_kpts: kpts,
            mbd_r_sr_cut: r_sr_cut,
            mbd_n_freq: n_freq,
            mbd_volume_ratios: volume_ratios.as_deref(),
        })
        .map_err(raise)?;

        let out = PyDict::new(py);
        out.set_item("method", vdw.unwrap_or("mbd"))?;
        out.set_item("beta", validated.beta)?;
        out.set_item("gradients", validated.gradients)?;
        out.set_item("expansion", validated.expansion)?;
        out.set_item("eigenvalue_remapping", validated.eigenvalue_remapping)?;
        out.set_item("kpts", validated.kpts.map(|k| (k[0], k[1], k[2])))?;
        out.set_item("r_sr_cut", validated.r_sr_cut)?;
        out.set_item("n_freq", validated.n_freq)?;
        out.set_item("volume_ratios", validated.volume_ratios)?;
        out.set_item(
            "params",
            match mbd_params {
                Some(p) if !p.is_none() => p.clone().into_any(),
                _ => py.None().into_bound(py),
            },
        )?;
        Ok(out)
    }

    /// Parses `excited_state=` into SCF keyword arguments.
    #[staticmethod]
    #[pyo3(signature = (value))]
    fn excited_state_options<'py>(
        py: Python<'py>,
        value: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::excitations::excited_state_options(py, value)
    }

    /// Evaluates the rotated orbital density for KZK finite-size corrections.
    #[staticmethod]
    #[pyo3(signature = (context, psi, x, v, d))]
    fn rotated_density<'py>(
        context: PyRef<'_, crate::PyContext>,
        py: Python<'py>,
        psi: numpy::PyReadonlyArray2<'py, f64>,
        x: Option<numpy::PyReadonlyArray2<'py, f64>>,
        v: Option<numpy::PyReadonlyArray2<'py, num_complex::Complex64>>,
        d: numpy::PyReadonlyArray2<'py, f64>,
    ) -> PyResult<crate::arrays::Array<'py, f64>> {
        crate::finite_size::rotated_density(context, py, psi, x, v, d)
    }

    /// Linear-response excitations of a converged molecular reference.
    #[staticmethod]
    #[pyo3(signature=(mean_field, *, num_states, approximation="tda", spin=None, kernel="adiabatic", tolerance=1e-5, max_iterations=200))]
    fn molecular_excitations(
        py: Python<'_>,
        mean_field: &crate::molecular::PyMeanField,
        num_states: usize,
        approximation: &str,
        spin: Option<&str>,
        kernel: &str,
        tolerance: f64,
        max_iterations: usize,
    ) -> PyResult<crate::excitations::PyExcitations> {
        crate::excitations::molecular_excitations(
            py,
            mean_field,
            num_states,
            approximation,
            spin,
            kernel,
            tolerance,
            max_iterations,
        )
    }

    /// Bethe-Salpeter excitations of a converged insulating crystal.
    #[staticmethod]
    #[pyo3(signature=(result, *, num_states=5, approximation="tda", spin=None, kernel=None,
                      tolerance=1e-5, max_iterations=200, atomic_units=false, bands=None,
                      scissor=0.0, cutoff=None, symmetry=true, kpts=None))]
    #[allow(clippy::too_many_arguments)]
    fn crystal_excitations<'py>(
        py: Python<'py>,
        result: &crate::periodic::PyPeriodicResult,
        num_states: usize,
        approximation: &str,
        spin: Option<&str>,
        kernel: Option<&str>,
        tolerance: f64,
        max_iterations: usize,
        atomic_units: bool,
        bands: Option<(usize, usize)>,
        scissor: f64,
        cutoff: Option<f64>,
        symmetry: bool,
        kpts: Option<[usize; 3]>,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::real_time::crystal_excitations(
            py,
            result,
            num_states,
            approximation,
            spin,
            kernel,
            tolerance,
            max_iterations,
            atomic_units,
            bands,
            scissor,
            cutoff,
            symmetry,
            kpts,
            None,
        )
    }

    /// Real-time TD-DFT propagation of a converged molecular reference.
    #[staticmethod]
    #[pyo3(signature=(mean_field, *, direction, strength, time_step, duration, atomic_units=false,
                      kick="density", gauge=None, propagator="etrs", corrector_tolerance=1e-6,
                      max_corrector_iterations=8, max_energy_drift=Some(0.05),
                      kernel="adiabatic", kpts=None))]
    fn molecular_real_time<'py>(
        py: Python<'py>,
        mean_field: &crate::molecular::PyMeanField,
        direction: &Bound<'py, PyAny>,
        strength: f64,
        time_step: f64,
        duration: f64,
        atomic_units: bool,
        kick: &str,
        gauge: Option<&str>,
        propagator: &str,
        corrector_tolerance: f64,
        max_corrector_iterations: usize,
        max_energy_drift: Option<f64>,
        kernel: &str,
        kpts: Option<[usize; 3]>,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::real_time::molecular_real_time(
            py,
            mean_field,
            direction,
            strength,
            time_step,
            duration,
            atomic_units,
            kick,
            gauge,
            propagator,
            corrector_tolerance,
            max_corrector_iterations,
            max_energy_drift,
            kernel,
            kpts,
        )
    }

    /// Real-time TD-DFT propagation of a converged crystal.
    #[staticmethod]
    #[pyo3(signature=(result, *, direction, strength, time_step, duration, atomic_units=false,
                      kick="density", gauge=None, kernel="adiabatic", propagator="etrs",
                      corrector_tolerance=1e-6, max_corrector_iterations=8,
                      max_energy_drift=Some(0.05), kpts=None, formulation="fixed"))]
    fn crystal_real_time<'py>(
        py: Python<'py>,
        result: &crate::periodic::PyPeriodicResult,
        direction: &Bound<'py, PyAny>,
        strength: f64,
        time_step: f64,
        duration: f64,
        atomic_units: bool,
        kick: &str,
        gauge: Option<&str>,
        kernel: &str,
        propagator: &str,
        corrector_tolerance: f64,
        max_corrector_iterations: usize,
        max_energy_drift: Option<f64>,
        kpts: Option<[usize; 3]>,
        formulation: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::real_time::crystal_real_time(
            py,
            result,
            direction,
            strength,
            time_step,
            duration,
            atomic_units,
            kick,
            gauge,
            kernel,
            propagator,
            corrector_tolerance,
            max_corrector_iterations,
            max_energy_drift,
            kpts,
            formulation,
        )
    }

    /// Macroscopic dielectric function of a converged crystal.
    #[staticmethod]
    #[pyo3(signature=(result, *, energies=None, damping=0.1, atomic_units=false, kernel="hartree",
                      bands=None, scissor=0.0, cutoff=None, direction=None, kpts=None, alpha=None,
                      solvent_optical_mode=None, drude_damping=None))]
    #[allow(clippy::too_many_arguments)]
    fn crystal_dielectric_function<'py>(
        py: Python<'py>,
        result: &crate::periodic::PyPeriodicResult,
        energies: Option<Vec<f64>>,
        damping: f64,
        atomic_units: bool,
        kernel: &str,
        bands: Option<(usize, usize)>,
        scissor: f64,
        cutoff: Option<f64>,
        direction: Option<&Bound<'py, PyAny>>,
        kpts: Option<[usize; 3]>,
        alpha: Option<f64>,
        solvent_optical_mode: Option<&str>,
        drude_damping: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::real_time::crystal_dielectric_function(
            py,
            result,
            energies,
            damping,
            atomic_units,
            kernel,
            bands,
            scissor,
            cutoff,
            direction,
            kpts,
            alpha,
            solvent_optical_mode,
            drude_damping,
        )
    }

    /// Finite-momentum-transfer (`q != 0`) TD-DFT dielectric function and EELS loss spectrum.
    #[staticmethod]
    #[pyo3(signature=(result, q_fractional, *, energies=None, damping=0.5, cutoff=3.0,
                      atomic_units=false, kernel="hartree", local_fields=true, use_symmetry=true,
                      kpts=None, long_range_alpha=0.2))]
    #[allow(clippy::too_many_arguments)]
    fn crystal_eels_spectrum<'py>(
        py: Python<'py>,
        result: &crate::periodic::PyPeriodicResult,
        q_fractional: [f64; 3],
        energies: Option<Vec<f64>>,
        damping: f64,
        cutoff: f64,
        atomic_units: bool,
        kernel: &str,
        local_fields: bool,
        use_symmetry: bool,
        kpts: Option<[usize; 3]>,
        long_range_alpha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::real_time::crystal_eels_spectrum(
            py,
            result,
            q_fractional,
            energies,
            damping,
            cutoff,
            atomic_units,
            kernel,
            local_fields,
            use_symmetry,
            kpts,
            long_range_alpha,
        )
    }

    #[staticmethod]
    #[pyo3(signature=(result, *, energies=None, damping=0.1, atomic_units=false,
                      bands=None, scissor=0.0, symmetry=true, kpts=None))]
    #[allow(clippy::too_many_arguments)]
    fn crystal_shg<'py>(
        py: Python<'py>,
        result: &crate::periodic::PyPeriodicResult,
        energies: Option<Vec<f64>>,
        damping: f64,
        atomic_units: bool,
        bands: Option<(usize, usize)>,
        scissor: f64,
        symmetry: bool,
        kpts: Option<[usize; 3]>,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::real_time::crystal_shg(
            py,
            result,
            energies,
            damping,
            atomic_units,
            bands,
            scissor,
            symmetry,
            kpts,
        )
    }

    #[staticmethod]
    #[pyo3(signature=(result, *, cutoff=None, exchange_cutoff=None, bands=None, omega_p=None,
                      damping=None, self_consistent_omega=false, symmetry=true, atomic_units=false,
                      kpts=None, solvent_optical_mode=None))]
    #[allow(clippy::too_many_arguments)]
    fn crystal_g0w0<'py>(
        py: Python<'py>,
        result: &crate::periodic::PyPeriodicResult,
        cutoff: Option<f64>,
        exchange_cutoff: Option<f64>,
        bands: Option<(usize, usize)>,
        omega_p: Option<f64>,
        damping: Option<f64>,
        self_consistent_omega: bool,
        symmetry: bool,
        atomic_units: bool,
        kpts: Option<[usize; 3]>,
        solvent_optical_mode: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::real_time::crystal_g0w0(
            py,
            result,
            cutoff,
            exchange_cutoff,
            bands,
            omega_p,
            damping,
            self_consistent_omega,
            symmetry,
            atomic_units,
            kpts,
            solvent_optical_mode,
        )
    }

    #[staticmethod]
    #[pyo3(signature=(result, qp_eigenvalues, k_points_frac, *, kpts=None, atomic_units=false))]
    fn crystal_gw_bands<'py>(
        py: Python<'py>,
        result: &crate::periodic::PyPeriodicResult,
        qp_eigenvalues: Vec<Vec<f64>>,
        k_points_frac: Vec<[f64; 3]>,
        kpts: Option<[usize; 3]>,
        atomic_units: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::real_time::crystal_gw_bands(
            py,
            result,
            qp_eigenvalues,
            k_points_frac,
            kpts,
            atomic_units,
        )
    }

    #[staticmethod]
    #[pyo3(signature=(result, qp_eigenvalues, energies, *, width=0.1, atomic_units=false))]
    fn crystal_gw_dos<'py>(
        py: Python<'py>,
        result: &crate::periodic::PyPeriodicResult,
        qp_eigenvalues: Vec<Vec<f64>>,
        energies: Vec<f64>,
        width: f64,
        atomic_units: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::real_time::crystal_gw_dos(py, result, qp_eigenvalues, energies, width, atomic_units)
    }

    #[staticmethod]
    #[pyo3(signature=(reference, *, absorbing_atom=0, core_hole="hch1s", energies, broadening="gaussian",
                      fwhm=0.5, fwhm_max=None, e_onset=None, e_ramp_end=None, dscf_onset=None,
                      polarization=None, atomic_units=false))]
    #[allow(clippy::too_many_arguments)]
    fn molecular_xas<'py>(
        py: Python<'py>,
        reference: &crate::molecular::PyMeanField,
        absorbing_atom: usize,
        core_hole: &str,
        energies: Vec<f64>,
        broadening: &str,
        fwhm: f64,
        fwhm_max: Option<f64>,
        e_onset: Option<f64>,
        e_ramp_end: Option<f64>,
        dscf_onset: Option<f64>,
        polarization: Option<[f64; 3]>,
        atomic_units: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::real_time::molecular_xas(
            py,
            reference,
            absorbing_atom,
            core_hole,
            energies,
            broadening,
            fwhm,
            fwhm_max,
            e_onset,
            e_ramp_end,
            dscf_onset,
            polarization,
            atomic_units,
        )
    }

    #[staticmethod]
    #[pyo3(signature=(result, *, absorbing_atom=0, core_hole="hch1s", energies, broadening="gaussian",
                      fwhm=0.5, fwhm_max=None, e_onset=None, e_ramp_end=None, dscf_onset=None,
                      polarization=None, kpts=None, atomic_units=false))]
    #[allow(clippy::too_many_arguments)]
    fn crystal_xas<'py>(
        py: Python<'py>,
        result: &crate::periodic::PyPeriodicResult,
        absorbing_atom: usize,
        core_hole: &str,
        energies: Vec<f64>,
        broadening: &str,
        fwhm: f64,
        fwhm_max: Option<f64>,
        e_onset: Option<f64>,
        e_ramp_end: Option<f64>,
        dscf_onset: Option<f64>,
        polarization: Option<[f64; 3]>,
        kpts: Option<[usize; 3]>,
        atomic_units: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::real_time::crystal_xas(
            py,
            result,
            absorbing_atom,
            core_hole,
            energies,
            broadening,
            fwhm,
            fwhm_max,
            e_onset,
            e_ramp_end,
            dscf_onset,
            polarization,
            kpts,
            atomic_units,
        )
    }

    #[staticmethod]
    #[pyo3(signature=(symbol, *, functional="pbe", relativity="scalar", core_hole="hch1s", output_path))]
    fn generate_core_hole_paw(
        py: Python<'_>,
        symbol: &str,
        functional: &str,
        relativity: &str,
        core_hole: &str,
        output_path: &str,
    ) -> PyResult<String> {
        crate::real_time::generate_core_hole_paw(
            py,
            symbol,
            functional,
            relativity,
            core_hole,
            output_path,
        )
    }
}

fn parse_spec(spec_json: &str) -> PyResult<serde_json::Value> {
    serde_json::from_str(spec_json).map_err(|e| PyValueError::new_err(e.to_string()))
}

impl PySession {
    /// Whether the molecular run sweeps the wedge of the grid's point group
    /// (`mandacaru_basis::nao_ae::wedge_requested`).
    fn wedge(
        &self,
        spec_json: &str,
        scf_options: &Bound<'_, PyDict>,
        symmetry: bool,
    ) -> PyResult<bool> {
        let symmetrize = match scf_options.get_item("symmetrize")? {
            Some(value) => Some(value.is_truthy()?),
            None => None,
        };
        Ok(mandacaru_basis::nao_ae::wedge_requested(
            self.capability.name,
            &parse_spec(spec_json)?,
            symmetrize,
            symmetry,
        ))
    }
}
