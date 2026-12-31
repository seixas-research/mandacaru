//! The options a calculation is asked for, validated once: each rule and its message
//! as the Python interface wrote them, so a refused option reads the same.

use crate::format::repr;
use crate::methods::{self, Capability};
use crate::RequestError;
use mandacaru_math::units::{energy_factor, EnergyConversion};

/// An option value as the interface passes it: what Python's `None`, `bool`, `int`, `float` and
/// `str` hold, and anything else by its `repr`.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    /// Another object, by its Python `repr`.
    Other(String),
}

impl Value {
    /// Python's `repr` of the value.
    pub fn repr(&self) -> String {
        match self {
            Value::None => "None".into(),
            Value::Bool(true) => "True".into(),
            Value::Bool(false) => "False".into(),
            Value::Int(i) => i.to_string(),
            Value::Float(x) => python_float(*x),
            Value::Str(s) => repr(s),
            Value::Other(r) => r.clone(),
        }
    }
    /// Python's `str` of the value (a string unquoted).
    pub fn text(&self) -> String {
        match self {
            Value::Str(s) => s.clone(),
            other => other.repr(),
        }
    }
    /// The number of an `int` or a `float` (not of a `bool`).
    pub fn number(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(x) => Some(*x),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// `repr(float)`: the shortest text that reads back as the value, with Python's spelling.
fn python_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0. { "inf".into() } else { "-inf".into() };
    }
    let text = format!("{x:?}");
    let magnitude = x.abs();
    if magnitude != 0. && !(1e-4..1e16).contains(&magnitude) {
        // Python switches to the exponent form outside [1e-4, 1e16).
        let e = format!("{x:e}");
        if let Some((mantissa, exponent)) = e
            .split_once('e')
            .and_then(|(m, ex)| ex.parse::<i32>().ok().map(|ex| (m, ex)))
        {
            let sign = if exponent < 0 { '-' } else { '+' };
            return format!("{mantissa}e{sign}{:02}", exponent.abs());
        }
        return e;
    }
    text
}

/// An ordered set of named values (a Python `dict`, insertion order kept).
pub type Entries = Vec<(String, Value)>;

fn get<'a>(entries: &'a Entries, key: &str) -> Option<&'a Value> {
    entries.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn set(entries: &mut Entries, key: &str, value: Value) {
    match entries.iter_mut().find(|(k, _)| k == key) {
        Some(entry) => entry.1 = value,
        None => entries.push((key.to_string(), value)),
    }
}

fn to_hartree(ev: f64) -> f64 {
    EnergyConversion::ToHartree(energy_factor("eV").unwrap_or(1.0)).apply(ev)
}

/// The divergence treatments of a periodic exact exchange.
pub const EXCHANGE_DIVERGENCE: [&str; 2] = ["none", "gygi-baldereschi"];

/// The canonical divergence treatment of the exact exchange: `exxdiv_treatment` is `None` (left
/// out), `"none"` or `"gygi-baldereschi"`; `gygi_baldereschi=True` is the one shorthand for the
/// second. Any other spelling, a non-boolean flag, a flag that contradicts an explicit treatment,
/// and the old route through `periodic_scf_options` (`scf_keys`) raise.
pub fn exchange_divergence(
    treatment: &Value,
    gygi_baldereschi: &Value,
    scf_keys: &[String],
) -> Result<&'static str, RequestError> {
    for key in ["exxdiv_treatment", "gygi_baldereschi"] {
        if scf_keys.iter().any(|k| k == key) {
            return Err(RequestError::Value(format!(
                "{key} is a Mandacaru option, not a periodic_scf_options key; pass Mandacaru({key}=...)"
            )));
        }
    }
    let named = match treatment {
        Value::None => None,
        Value::Str(s) if EXCHANGE_DIVERGENCE.contains(&s.as_str()) => {
            EXCHANGE_DIVERGENCE.iter().copied().find(|t| t == s)
        }
        other => {
            return Err(RequestError::Value(format!(
                "unknown exxdiv_treatment {}; use 'none' or 'gygi-baldereschi'",
                other.repr()
            )))
        }
    };
    let flag = match gygi_baldereschi {
        Value::None => return Ok(named.unwrap_or("none")),
        Value::Bool(b) => *b,
        _ => {
            return Err(RequestError::Type(
                "gygi_baldereschi must be True, False or None".into(),
            ))
        }
    };
    let wanted = if flag { "gygi-baldereschi" } else { "none" };
    if let Some(named) = named {
        if named != wanted {
            return Err(RequestError::Value(format!(
                "gygi_baldereschi={} contradicts exxdiv_treatment={}; give one of them",
                gygi_baldereschi.repr(),
                repr(named)
            )));
        }
    }
    Ok(wanted)
}

/// Inputs for validating MBD@rsSCS options (`vdw="mbd"`).
#[derive(Clone, Debug)]
pub struct MbdOptionsRequest<'a> {
    pub xc: Option<&'a str>,
    pub vdw: Option<&'a str>,
    pub mbd_beta: Option<f64>,
    pub mbd_gradients: bool,
    pub mbd_expansion: Option<i64>,
    pub mbd_eigenvalue_remapping: bool,
    pub mbd_kpts: Option<[usize; 3]>,
    pub mbd_r_sr_cut: Option<f64>,
    pub mbd_n_freq: i64,
    pub mbd_volume_ratios: Option<&'a [f64]>,
}

/// Validated MBD@rsSCS options.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidatedMbdOptions {
    pub beta: Option<f64>,
    pub gradients: bool,
    pub expansion: Option<usize>,
    pub eigenvalue_remapping: bool,
    pub kpts: Option<[usize; 3]>,
    pub r_sr_cut: Option<f64>,
    pub n_freq: usize,
    pub volume_ratios: Option<Vec<f64>>,
}

/// Validates all MBD@rsSCS options and checks functional parametrization when `vdw == Some("mbd")`.
pub fn validate_mbd_options(
    req: MbdOptionsRequest<'_>,
) -> Result<ValidatedMbdOptions, RequestError> {
    if let Some(beta) = req.mbd_beta {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(RequestError::Value(
                "mbd_beta must be a finite positive number".into(),
            ));
        }
    }
    let expansion = match req.mbd_expansion {
        None => None,
        Some(k) if (2..=6).contains(&k) => Some(k as usize),
        Some(_) => {
            return Err(RequestError::Value(
                "mbd_expansion must be an integer between 2 and 6, or None".into(),
            ))
        }
    };
    if let Some(kpts) = req.mbd_kpts {
        if kpts.contains(&0) {
            return Err(RequestError::Value(
                "mbd_kpts entries must be positive integers".into(),
            ));
        }
    }
    if let Some(r_cut) = req.mbd_r_sr_cut {
        if !r_cut.is_finite() || r_cut <= 0.0 {
            return Err(RequestError::Value(
                "mbd_r_sr_cut must be a finite positive distance in Angstrom".into(),
            ));
        }
    }
    if req.mbd_n_freq < 1 {
        return Err(RequestError::Value(
            "mbd_n_freq must be a positive integer".into(),
        ));
    }
    let volume_ratios = match req.mbd_volume_ratios {
        None => None,
        Some(ratios) => {
            if ratios.is_empty() || ratios.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err(RequestError::Value(
                    "mbd_volume_ratios must be a non-empty sequence of finite positive numbers"
                        .into(),
                ));
            }
            Some(ratios.to_vec())
        }
    };
    let mut resolved_beta = req.mbd_beta;
    if matches!(req.vdw, Some("mbd" | "mbd-nl")) {
        let xc_eff = req.xc.unwrap_or("lda");
        let func = mandacaru_models::functional(xc_eff).map_err(RequestError::Engine)?;
        if resolved_beta.is_none() {
            let default_beta = if req.vdw == Some("mbd-nl") {
                func.mbd_nl_beta
            } else {
                func.mbd_beta
            };
            match default_beta {
                Some(b) => resolved_beta = Some(b),
                None => {
                    mandacaru_models::capability::check(
                        mandacaru_models::capability::Feature::MbdUnparametrized,
                        mandacaru_models::capability::System::Any,
                        mandacaru_models::capability::Property::Energy,
                        xc_eff,
                    )
                    .map_err(RequestError::Engine)?;
                }
            }
        }
    }
    Ok(ValidatedMbdOptions {
        beta: resolved_beta,
        gradients: req.mbd_gradients,
        expansion,
        eigenvalue_remapping: req.mbd_eigenvalue_remapping,
        kpts: req.mbd_kpts,
        r_sr_cut: req.mbd_r_sr_cut,
        n_freq: req.mbd_n_freq as usize,
        volume_ratios,
    })
}

/// Raises for a divergence treatment no exact exchange would use.
pub fn refuse_exchange_divergence_without_hybrid(
    treatment: &str,
    functional: &str,
    periodic: bool,
) -> Result<(), RequestError> {
    if treatment == "none" {
        return Ok(());
    }
    if !periodic {
        return Err(RequestError::Value(format!(
            "exxdiv_treatment={} treats the divergence of a periodic exact exchange; a molecule \
             has none, so leave the option out",
            repr(treatment)
        )));
    }
    if !matches!(
        functional,
        "hf" | "hse06" | "hse06+rvv10" | "b3lyp" | "pbe0" | "b2plyp" | "pbe0-dh" | "hse06-dh"
    ) {
        return Err(RequestError::Value(format!(
            "exxdiv_treatment={} applies to a hybrid functional (xc='hse06', 'pbe0' or 'b3lyp'), not to xc={}",
            repr(treatment),
            repr(functional)
        )));
    }
    Ok(())
}

/// `two_body=`: the two-body representation, its truncation and the Cholesky tolerance.
#[derive(Clone, Debug, PartialEq)]
pub struct TwoBody {
    pub representation: &'static str,
    pub truncation_ev: Option<f64>,
    pub truncation_ha: Option<f64>,
    pub tolerance_ev: f64,
    pub cholesky_tolerance_ha: f64,
    /// The density fit of an all-electron molecule's exchange (`method` `"ri-v"` or `"ri-lvl"`): the `"fit"`
    /// entry of the basis specification as json text; `None` for the Cholesky route.
    pub fit: Option<String>,
}

/// The two-body factorization methods: Cholesky factors of the pair-density integrals, or the
/// Coulomb-metric density fit (`"ri-v"`) or its localized form (`"ri-lvl"`), both of an
/// all-electron NAO molecule.
pub const TWO_BODY_METHODS: [&str; 3] = ["cholesky", "ri-v", "ri-lvl"];

/// Parses `two_body=`: `None`, a method name, or `{method, tolerance, representation,
/// truncation}` (`entries`).
pub fn two_body(spec: Option<&Entries>) -> Result<TwoBody, RequestError> {
    let default_tolerance = mandacaru_molecular::integrals::DEFAULT_CHOLESKY_TOLERANCE_EV;
    let Some(spec) = spec else {
        return Ok(TwoBody {
            representation: "dense",
            truncation_ev: None,
            truncation_ha: None,
            tolerance_ev: default_tolerance,
            cholesky_tolerance_ha: to_hartree(default_tolerance),
            fit: None,
        });
    };
    let known = [
        "method",
        "tolerance",
        "representation",
        "truncation",
        "threshold",
        "l_max",
        "extra",
    ];
    let method_ok = match get(spec, "method") {
        None => true,
        Some(Value::Str(m)) => TWO_BODY_METHODS.contains(&m.as_str()),
        Some(_) => false,
    };
    if spec.iter().any(|(k, _)| !known.contains(&k.as_str())) || !method_ok {
        return Err(RequestError::Value(
            "two_body accepts Cholesky factors with their tolerance, and a representation \
             ('dense' or 'double-factorized') with its truncation, or the Coulomb-metric \
             density fits 'ri-v' and 'ri-lvl' of an all-electron molecule with their auxiliary \
             basis options (threshold, l_max, extra)"
                .into(),
        ));
    }
    let fit_method = match get(spec, "method") {
        Some(Value::Str(m)) if m == "ri-v" || m == "ri-lvl" => Some(m.clone()),
        _ => None,
    };
    let fit_requested = fit_method.is_some();
    let fit_keys = ["threshold", "l_max", "extra"];
    if fit_requested {
        if get(spec, "tolerance").is_some() {
            return Err(RequestError::Value(
                "two_body tolerance is the Cholesky tolerance; a density fit takes its \
                 auxiliary basis options (threshold, l_max, extra)"
                    .into(),
            ));
        }
    } else if spec.iter().any(|(k, _)| fit_keys.contains(&k.as_str())) {
        return Err(RequestError::Value(
            "two_body threshold, l_max and extra are the auxiliary basis options of the density \
             fit methods 'ri-v' and 'ri-lvl'"
                .into(),
        ));
    }
    let truncation_ev = match get(spec, "truncation") {
        None | Some(Value::None) => None,
        Some(v) => Some(v.number().ok_or_else(|| {
            RequestError::Value("two_body truncation must be an energy in eV".into())
        })?),
    };
    let truncation_ha = truncation_ev.map(to_hartree);
    let name = match get(spec, "representation") {
        None => "dense".to_string(),
        Some(Value::Str(s)) => s.clone(),
        Some(other) => {
            return Err(RequestError::Type(format!(
                "argument 'name': {} object cannot be converted to 'PyString'",
                python_type(other)
            )))
        }
    };
    use mandacaru_molecular::double_factorized::Representation;
    let representation = match Representation::parse(&name, truncation_ha)? {
        Representation::Dense => "dense",
        Representation::DoubleFactorized { .. } => "double-factorized",
    };
    let tolerance_ev = match get(spec, "tolerance") {
        None => default_tolerance,
        Some(v) => match v.number() {
            Some(t) if t.is_finite() && t > 0. => t,
            _ => {
                return Err(RequestError::Value(
                    "two_body tolerance must be a finite positive energy in eV".into(),
                ))
            }
        },
    };
    let fit = if fit_requested {
        let mut entry = serde_json::Map::new();
        entry.insert("method".into(), fit_method.unwrap_or_default().into());
        for key in fit_keys {
            let Some(v) = get(spec, key).filter(|v| !matches!(v, Value::None)) else {
                continue;
            };
            let json = match (key, v) {
                ("threshold", v) => v.number().map(serde_json::Value::from),
                ("l_max", Value::Int(i)) => Some(serde_json::Value::from(*i)),
                ("extra", Value::Other(text)) => serde_json::from_str(text).ok(),
                _ => None,
            };
            entry.insert(
                key.into(),
                json.ok_or_else(|| {
                    RequestError::Value(format!(
                        "two_body {key} must be a number, an integer, or a list of [L, zeta]"
                    ))
                })?,
            );
        }
        // The auxiliary basis options are checked where they are used; refuse a bad one here
        // too, so the constructor raises.
        mandacaru_basis::auxiliary::Fit::from_spec(&serde_json::json!({ "fit": entry }))
            .map_err(|e| RequestError::Value(e.to_string()))?;
        Some(serde_json::Value::Object(entry).to_string())
    } else {
        None
    };
    Ok(TwoBody {
        representation,
        truncation_ev,
        truncation_ha,
        tolerance_ev,
        cholesky_tolerance_ha: to_hartree(tolerance_ev),
        fit,
    })
}

fn python_type(value: &Value) -> &'static str {
    match value {
        Value::None => "'NoneType'",
        Value::Bool(_) => "'bool'",
        Value::Int(_) => "'int'",
        Value::Float(_) => "'float'",
        Value::Str(_) => "'str'",
        Value::Other(_) => "'object'",
    }
}

/// Raises for a `parallelization` level the calculation does not have: `kpts` and `bands`
/// distribute a crystal's Kohn-Sham / Hartree-Fock k-point tasks and band lanes.
pub fn refuse_unavailable_levels(
    kpts: usize,
    bands: usize,
    method: &str,
    _xc: Option<&str>,
) -> Result<(), RequestError> {
    let is_periodic_dft = crate::methods::resolve(method).is_ok_and(|c| c.periodic && !c.quantum);
    for (level, count) in [("kpts", kpts), ("bands", bands)] {
        if count > 1 && !is_periodic_dft {
            return Err(RequestError::Value(format!(
                "parallelization {level}={count} applies to method='dft' on a crystal; method={} \
                 takes parallelization={{'threads': N}}",
                repr(method)
            )));
        }
    }
    Ok(())
}

/// The optimizers that difference the energy at tiny steps: refused on a measured energy.
pub const NOISE_INTOLERANT: [&str; 4] = ["SLSQP", "BFGS", "L-BFGS", "CG"];

/// What `_resolve_optimizer` was given and the run it configures.
pub struct OptimizerRequest<'a> {
    /// The requested settings (`optimizer=` as a dict, a name or an `Optimizer`).
    pub requested: Entries,
    /// `shots=` as given (a count; the interface does not require an integer here).
    pub shots: f64,
    /// `convergence=` resolved (`{"gradient": 1e-3, "energy": 1e-3}` when left out).
    pub convergence: &'a Entries,
}

/// The validated optimizer configuration: the defaults of the run, overridden by the request.
pub fn optimizer(request: OptimizerRequest) -> Result<Entries, RequestError> {
    let keys = ["method", "maxiter", "maxfev", "tol", "track_best"];
    let spsa = get(&request.requested, "method").is_none()
        || get(&request.requested, "method") == Some(&Value::Str("SPSA".into()));
    let mut config: Entries = if request.shots > 0. && spsa {
        vec![
            ("method".into(), Value::Str("SPSA".into())),
            ("maxiter".into(), Value::Int(100)),
            ("tol".into(), Value::None),
            ("track_best".into(), Value::Bool(false)),
        ]
    } else {
        vec![
            ("method".into(), Value::Str("SLSQP".into())),
            ("maxiter".into(), Value::Int(2000)),
            // A tolerance the precision of the run cannot reach is raised to the floor of that
            // precision where the optimizer is built (`amplitude::floors`), never refused.
            ("tol".into(), Value::Float(1e-12)),
        ]
    };
    for (k, v) in &request.requested {
        set(&mut config, k, v.clone());
    }
    let names = mandacaru_quantum::optimizer::Method::NAMES;
    let method_value = get(&config, "method").cloned().unwrap_or(Value::None);
    let Some(optimizer_method) = method_value
        .as_str()
        .and_then(|s| mandacaru_quantum::optimizer::Method::parse(s).ok())
    else {
        return Err(RequestError::Value(format!(
            "expected a native optimizer in ({})",
            names.iter().map(|n| repr(n)).collect::<Vec<_>>().join(", ")
        )));
    };
    let method = optimizer_method.name();
    let mut unknown: Vec<&str> = config
        .iter()
        .map(|(k, _)| k.as_str())
        .filter(|k| !keys.contains(k))
        .collect();
    unknown.sort_unstable();
    if !unknown.is_empty() {
        return Err(RequestError::Value(format!(
            "unknown optimizer option(s) [{}]; optimizer options are method, maxiter, maxfev, tol \
             and track_best",
            unknown
                .iter()
                .map(|k| repr(k))
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    if request.shots > 0. && NOISE_INTOLERANT.contains(&method) {
        return Err(RequestError::Value(format!(
            "optimizer {} differences the energy at tiny steps, which turns shot noise into \
             gradient noise; with shots > 0 use 'SPSA' (the default) or 'COBYLA'",
            repr(method)
        )));
    }
    if request
        .convergence
        .iter()
        .any(|(k, _)| k != "gradient" && k != "energy")
    {
        return Err(RequestError::Value(
            "convergence options are gradient and energy".into(),
        ));
    }
    Ok(config)
}

/// The options that act only for some methods (a value other than the default on any other
/// method raises: nothing is silently ignored), and the methods each acts for. `spin` and
/// `unrestricted` also suit `uhf`, unrestricted by definition. `mapping` and `active_space` are
/// not listed: the classical methods use them to export their Hamiltonian as a quantum problem.
pub fn scoped_options() -> Vec<(&'static str, Vec<&'static str>)> {
    let search = methods::names(|m| m.solver == "search");
    let single_variational =
        methods::names(|m| m.objective == "single" && (m.solver == "vqe" || m.solver == "adapt"));
    let single_adapt = methods::names(|m| m.objective == "single" && m.solver == "adapt");
    let mut out: Vec<(&'static str, Vec<&'static str>)> = [
        "seed",
        "min_length",
        "max_length",
        "move_weights",
        "temperature",
        "length_penalty",
        "warm_start",
        "replace_start",
        "proposal_temperature",
        "position_temperature",
        "proposal",
        "replicas",
        "replica_spacing",
        "early_reject",
        "screen_hamiltonian_terms",
        "strip_zero_operators",
        "carry_hessian",
        "transfer_temperature",
        "transfer_from",
    ]
    .into_iter()
    .map(|o| (o, search.clone()))
    .collect();
    for o in [
        "xc",
        "vdw",
        "mbd_beta",
        "mbd_gradients",
        "mbd_expansion",
        "mbd_eigenvalue_remapping",
        "mbd_kpts",
        "mbd_r_sr_cut",
        "mbd_n_freq",
        "mbd_volume_ratios",
        "mbd_params",
        "smearing",
        "hubbard_u",
        "sic",
        "dipole_correction",
        "sawtooth_center",
    ] {
        out.push((o, vec!["dft"]));
    }
    // An implicit solvent: a Kohn-Sham or a Hartree-Fock solution.
    for o in [
        "solvent",
        "solvent_optical_mode",
        "electrolyte_conc",
        "ionic_valence",
        "electrolyte_temperature",
        "pb_mode",
        "ion_exclusion_scale",
    ] {
        out.push((o, vec!["dft", "rhf", "uhf", "ghf"]));
    }
    for o in [
        "charge_analysis",
        "electric_field",
        "periodic_scf_options",
        "eigensolver",
        "exxdiv_treatment",
        "gygi_baldereschi",
    ] {
        out.push((o, vec!["dft", "rhf", "uhf", "ghf"]));
    }
    // The converged state of a crystal's SCF (`save_state`, `load_state`): a Kohn-Sham option.
    for o in ["save_state", "load_state"] {
        out.push((o, vec!["dft"]));
    }
    out.push(("excited_state", vec!["dft", "rhf", "uhf", "ghf"]));
    out.push((
        "taper",
        methods::names(|m| m.solver == "vqe" || m.solver == "adapt"),
    ));
    out.push(("measurement_scheme", single_variational.clone()));
    out.push(("symmetry_verification", single_variational.clone()));
    out.push(("quenching", single_variational.clone()));
    // The self-consistent field of a crystal or a molecule writes its checkpoint at the same
    // cadence as the wavefunction checkpoint of the single variational methods.
    let mut writes = single_variational;
    writes.extend(["rhf", "uhf", "dft"]);
    out.push(("checkpoint_every", writes));
    out.push(("tetris", single_adapt.clone()));
    out.push(("prune", single_adapt));
    out.push(("kpts", methods::names(|m| m.periodic)));
    out.push((
        "crystal_orbitals",
        methods::names(|m| m.quantum && m.periodic),
    ));
    out.push(("spin", vec!["dft", "uhf"]));
    out.push(("unrestricted", vec!["dft", "uhf"]));
    out.push(("pool", methods::names(|m| m.quantum)));
    out.push(("embedding", methods::names(|m| m.quantum)));
    out
}

/// Raises for the options `changed` (given a non-default value) that `method` would ignore, in
/// the order of [`scoped_options`].
pub fn refuse_inapplicable(method: &str, changed: &[String]) -> Result<(), RequestError> {
    // A quantum method takes an implicit solvent in its Hartree-Fock reference and Hamiltonian,
    // and `+U`, which belongs to a Kohn-Sham solution, for the environment of an `embedding`
    // (the routes whose environment has neither refuse them).
    let environment = changed.iter().any(|c| c == "embedding");
    let quantum = methods::names(|m| m.quantum).contains(&method);
    let solvent = [
        "solvent",
        "solvent_optical_mode",
        "electrolyte_conc",
        "ionic_valence",
        "electrolyte_temperature",
        "pb_mode",
        "ion_exclusion_scale",
    ];
    let refused: Vec<String> = scoped_options()
        .into_iter()
        .filter(|(name, methods)| !methods.contains(&method) && changed.iter().any(|c| c == name))
        .filter(|(name, _)| {
            !(quantum && (solvent.contains(name) || (environment && *name == "hubbard_u")))
        })
        .map(|(name, methods)| format!("{name} (for {})", methods.join(", ")))
        .collect();
    if refused.is_empty() {
        return Ok(());
    }
    Err(RequestError::Value(format!(
        "method={} does not use: {}; remove the option or choose a method it applies to",
        repr(method),
        refused.join("; ")
    )))
}

/// The `symmetrize` key of `scf_options=` (`None`: absent, so `default`): `True` or `False`, any
/// other value is refused naming it. The one validator of the key, for the molecule's constructor
/// check and the crystal route's SCF options alike. Whether the route can project the density is
/// the SCF's to say, at the run.
pub fn scf_symmetrize(symmetrize: Option<&Value>, default: bool) -> Result<bool, RequestError> {
    match symmetrize {
        None => Ok(default),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(other) => Err(RequestError::Value(format!(
            "scf_options['symmetrize'] must be True or False, got {}",
            other.repr()
        ))),
    }
}

/// The execution controls the constructor checks first: precision, gradient, the boolean
/// controls, `profile`, `execute_circuits`, and the quantum-only options on a classical method.
pub struct Execution<'a> {
    pub capability: Capability,
    /// The options by name (`precision`, `gradient`, the boolean controls, `profile`,
    /// `execute_circuits`, `backend_provider`, `device`, `shots`, `backend_options`,
    /// `measurement_budget`, `hamiltonian`, `load_hamiltonian`, `native_model`, `pool`); the objects among
    /// them (a provider, a model) as `Value::Other`.
    pub options: &'a Entries,
    /// Normalizes `backend_provider` (the interface's SDK adapter), called only when a provider
    /// is given and `execute_circuits` is left out.
    pub provider: &'a dyn Fn() -> Result<String, RequestError>,
}

/// The boolean controls of the constructor.
pub const BOOLEAN_CONTROLS: [&str; 12] = [
    "quenching",
    "tetris",
    "prune",
    "spin",
    "unrestricted",
    "trotter",
    "include_singles",
    "sparse",
    "atomic_units",
    "trace",
    "symmetry",
    "symmetry_verification",
];

/// Checks the execution controls; returns whether the run executes circuits (a device, shots,
/// `execute_circuits=True`, or a non-Qiskit provider named with `execute_circuits` left out).
pub fn execution(e: Execution) -> Result<bool, RequestError> {
    let opt = |k: &str| get(e.options, k).cloned().unwrap_or(Value::None);
    if !matches!(opt("precision").as_str(), Some("float32" | "float64")) {
        return Err(RequestError::Value(
            "precision must be 'float32' or 'float64'".into(),
        ));
    }
    if opt("gradient") != Value::Str("analytic".into()) {
        return Err(RequestError::Value(
            "the native state-vector solver uses analytic gradients".into(),
        ));
    }
    // `symmetry` also takes "time_reversal": no operation, `k` and `-k` paired on a collinear
    // magnet's mesh.
    let pairs_only = opt("symmetry") == Value::Str("time_reversal".into());
    if let Some(name) = BOOLEAN_CONTROLS.iter().find(|k| {
        let allowed = matches!(opt(k), Value::Bool(_)) || (**k == "symmetry" && pairs_only);
        !allowed
    }) {
        // Both texts the calculator raised before the port: the control's own, and the rule.
        return Err(RequestError::Type(if *name == "symmetry" {
            "symmetry must be True, False or 'time_reversal'".to_string()
        } else {
            format!("{name} must be True or False (boolean calculation controls require booleans)")
        }));
    }
    if !matches!(opt("profile"), Value::None | Value::Bool(_)) {
        return Err(RequestError::Type(
            "profile must be True, False or None".into(),
        ));
    }
    let execute = opt("execute_circuits");
    if !matches!(execute, Value::None | Value::Bool(_)) {
        return Err(RequestError::Type(
            "execute_circuits must be a boolean or None".into(),
        ));
    }
    let shots = opt("shots").number().unwrap_or(0.);
    let device_is_default = opt("device") == Value::Str("AER_simulator".into());
    if !e.capability.quantum {
        let requested: Vec<&str> = [
            ("shots", shots > 0.),
            ("execute_circuits", execute == Value::Bool(true)),
            ("backend_provider", opt("backend_provider") != Value::None),
            ("device", !device_is_default),
            ("backend_options", opt("backend_options") != Value::None),
            (
                "measurement_budget",
                opt("measurement_budget") != Value::None,
            ),
        ]
        .into_iter()
        .filter(|(_, given)| *given)
        .map(|(name, _)| name)
        .collect();
        if !requested.is_empty() {
            return Err(RequestError::Value(format!(
                "{} apply to quantum methods: method={} is a classical mean-field calculation \
                 with no quantum state to measure",
                requested.join(", "),
                opt("method").repr()
            )));
        }
    }
    // Naming a non-Qiskit provider is a request to use it; the Qiskit default keeps the fast
    // state-vector numerics unless asked.
    let requested = match execute {
        Value::Bool(b) => b,
        _ => opt("backend_provider") != Value::None && (e.provider)()? != "qiskit",
    };
    let execute_circuits = requested || shots > 0. || !device_is_default;
    // Refused before any job is queued: a refusal found after a submission has spent the quota.
    if opt("symmetry_verification") == Value::Bool(true) {
        if shots <= 0. {
            return Err(RequestError::Value(
                "symmetry_verification=True post-selects measured bit strings, and a run with \
                 shots=0 reads an exact state vector and has none: pass shots > 0 on a device \
                 that returns counts (the Braket devices; an IBM Runtime Estimator returns \
                 expectation values only)"
                    .into(),
            ));
        }
        if opt("taper") == Value::Bool(true) {
            return Err(RequestError::Value(
                "symmetry_verification=True does not combine with taper=True: tapering removed \
                 the qubits the symmetries act on, so no measured bit string can violate them"
                    .into(),
            ));
        }
    }
    if (execute_circuits || opt("backend_provider") != Value::None)
        && !matches!(opt("shots"), Value::Int(count) if count >= 0)
    {
        return Err(RequestError::Value(
            "shots must be a nonnegative integer".into(),
        ));
    }
    // A pool with a generator no circuit can run is refused here, before any job is spent (the
    // name is validated by `ansatz`; an unknown one is its to raise).
    if let Some(why) = opt("pool")
        .as_str()
        .and_then(mandacaru_quantum::pools::circuit_refusal)
    {
        if e.capability.quantum && execute_circuits {
            return Err(RequestError::Value(format!(
                "{why}. Use shots=0 on the local device (no hardware device, no \
                 execute_circuits=True), or another pool for a circuit run"
            )));
        }
    }
    Ok(execute_circuits)
}

/// The circuit templates of `method="vqe"` (`ansatz=`).
pub const ANSATZ_NAMES: [&str; 2] = ["uccsd", "hva"];
/// The canonical fermion-to-qubit mappings.
pub const MAPPINGS: [&str; 4] = ["jordan_wigner", "parity", "bravyi_kitaev", "parity_reduced"];

/// The ansatz controls resolved.
#[derive(Debug, PartialEq)]
pub struct Ansatz {
    pub pool: Option<String>,
    /// The HVA options (`layers`, `evolution`, `order`, `steps`, `seed_angle`), `None` for UCCSD.
    pub hva: Option<Entries>,
    /// The warning to give (an HVA with one layer cannot lower the Hartree-Fock energy).
    pub warning: Option<&'static str>,
}

/// Checks `mapping`, `pool`, `ansatz` (a name or `{name, ...}`), `sector` and
/// `project_translation`.
pub fn ansatz(
    capability: Capability,
    mapping: &Value,
    pool: &Value,
    ansatz: &Entries,
    sector: &Value,
    project_translation: &Value,
) -> Result<Ansatz, RequestError> {
    if *mapping != Value::None && !mapping.as_str().is_some_and(|m| MAPPINGS.contains(&m)) {
        return Err(RequestError::Value(format!(
            "expected a canonical mapping in ({})",
            MAPPINGS
                .iter()
                .map(|m| repr(m))
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    let pool = match pool {
        // The one owner of the default: the method's (`None` for a classical method, which has
        // no pool and refuses an explicit one).
        Value::None => capability.default_pool.map(str::to_string),
        Value::Str(p) if mandacaru_quantum::pools::kind(p).is_ok() => Some(p.clone()),
        _ => return Err(RequestError::Value("unknown native operator pool".into())),
    };
    // A subspace method looks for levels above the lowest: a pool whose ansatz keeps the spin of
    // its reference cannot reach them, so it is refused here, not at the run.
    if let Some(name) = pool.as_deref() {
        // An unknown name cannot be shown to reach them: it is refused too (it was validated
        // above, so this is the flag of a pool in the table).
        if capability.objective == "subspace"
            && !mandacaru_quantum::pools::reaches_excited_levels(name).unwrap_or(false)
        {
            return Err(RequestError::Value(format!(
                "method={} cannot use pool={name:?}: its references are determinants of every \
                 spin pattern, and the generators of this pool keep the spin of the state they act \
                 on, so the levels would be those of a mixed-spin ansatz; use pool='fermionic'",
                repr(capability.name)
            )));
        }
    }
    let name = get(ansatz, "name").and_then(Value::as_str);
    if !name.is_some_and(|n| ANSATZ_NAMES.contains(&n)) {
        return Err(RequestError::Value(
            "native variational ansätze are uccsd and hva".into(),
        ));
    }
    let (hva, warning) = if name == Some("hva") {
        if capability.name != "vqe" || pool.as_deref() != Some("fermionic") {
            return Err(RequestError::Value(
                "HVA uses fixed VQE Hamiltonian groups".into(),
            ));
        }
        let known = [
            "name",
            "layers",
            "evolution",
            "order",
            "steps",
            "seed_angle",
        ];
        if ansatz.iter().any(|(k, _)| !known.contains(&k.as_str())) {
            return Err(RequestError::Value("unknown HVA option".into()));
        }
        let options: Entries = ansatz
            .iter()
            .filter(|(k, _)| k != "name")
            .cloned()
            .collect();
        let one_layer = get(&options, "layers").is_some_and(|l| l.number() == Some(1.));
        let warning = one_layer.then_some(
            "ansatz='hva' with layers=1 cannot lower the Hartree-Fock energy: each Hamiltonian \
             group acts on the real reference with an imaginary relative amplitude, so the energy \
             has no first-order term. The result is exactly the Hartree-Fock energy; use layers \
             >= 2.",
        );
        (Some(options), warning)
    } else {
        if ansatz.len() != 1 {
            return Err(RequestError::Value("uccsd accepts only its name".into()));
        }
        (None, None)
    };
    if !matches!(sector, Value::None | Value::Bool(_)) && sector.as_str() != Some("symmetry") {
        return Err(RequestError::Type(
            "sector must be True, False, 'symmetry' or None for automatic selection".into(),
        ));
    }
    if !matches!(project_translation, Value::Bool(_))
        && project_translation.as_str() != Some("auto")
    {
        return Err(RequestError::Value(
            "project_translation must be True, False or 'auto'".into(),
        ));
    }
    Ok(Ansatz { pool, hva, warning })
}

/// The `sector=` option as the two flags the quantum problem takes, `(number, symmetry)`: the
/// one owner of its default.
///
/// `sector=None` is the number sector unless the pool or the ansatz leave it: the qubit pool and
/// the Hamiltonian-variational ansatz simulate the whole register (the whole tapered register,
/// when tapered); a collinear model also leaves it with a spin-orbit pool, while a `spinor`
/// model's sector is the total-number one those pools conserve. A tapered register keeps the
/// sector: its basis is the image of the number sector in the reference's Z2 sector, so the state
/// vector has the sector's size, not `2^(n-k)`. `True` and `False` stand as given, except that
/// `True` with the Hamiltonian-variational ansatz is refused (its Trotter stages leave the number
/// sector, and the ansatz is always built on the whole register). `"symmetry"` is the number sector restricted to the symmetry
/// labels of the reference determinant (a state-vector basis of particle-conserving excitations;
/// on a tapered register, its image there), so it is refused, naming the combination, with
/// `shots > 0`, the Hamiltonian-variational ansatz, the qubit pool, a spin-orbit pool on a
/// collinear model and `transfer=True`.
///
/// `spinor` is whether the model has a spinor register: `Some` once the model is known (the
/// build), `None` while it is not (the calculator's constructor, which cannot tell a spin-orbit
/// dataset, a loaded snapshot or a supplied Hamiltonian from a collinear model). Everything that
/// depends on it waits: with `None` a spin-orbit pool is not refused for the symmetry sector
/// (the build resolves again with the real flag and refuses it there on a collinear model), and
/// the default is the collinear one. Every other refusal does not depend on the model and is
/// raised at once.
pub fn resolve_sector(
    sector: &Value,
    pool: Option<&str>,
    hva: bool,
    shots: f64,
    transfer: bool,
    spinor: Option<bool>,
) -> Result<(bool, bool), RequestError> {
    match sector {
        Value::None => {
            let stays = pool.is_none_or(mandacaru_quantum::pools::conserves_number) && !hva;
            let spin_mixing = pool.is_some_and(mandacaru_quantum::pools::is_spin_orbit);
            Ok((stays && (spinor == Some(true) || !spin_mixing), false))
        }
        Value::Bool(true) if hva => Err(RequestError::Value(
            "sector=True does not combine with ansatz='hva': the Trotter stages of the ansatz \
             leave the particle-number sector, so it simulates the whole register (the whole \
             tapered register with taper=True); leave sector unset"
                .into(),
        )),
        Value::Bool(flag) => Ok((*flag, false)),
        Value::Str(name) if name == "symmetry" => {
            if shots > 0. {
                return Err(RequestError::Value(
                    "sector='symmetry' is a state-vector basis; a shot-based run builds none. \
                     Use taper=True to spend symmetry on qubits"
                        .into(),
                ));
            }
            for (refused, reason) in [
                (
                    hva,
                    "ansatz='hva' (its Trotter stages leave the number sector)",
                ),
                (
                    pool.is_some_and(|name| !mandacaru_quantum::pools::conserves_number(name)),
                    "a pool whose generators do not conserve the particle number (the qubit pool)",
                ),
                (
                    spinor == Some(false)
                        && pool.is_some_and(mandacaru_quantum::pools::is_spin_orbit),
                    "a spin-orbit pool on a collinear model (its generators change the \
                     alpha/beta parity, so every one would leave the sector)",
                ),
                (
                    transfer,
                    "transfer=True (a carried ansatz indexes the pool the sector renumbers)",
                ),
            ] {
                if refused {
                    return Err(RequestError::Value(format!(
                        "sector='symmetry' does not combine with {reason}"
                    )));
                }
            }
            Ok((true, true))
        }
        _ => Err(RequestError::Type(
            "sector must be True, False, 'symmetry' or None for automatic selection".into(),
        )),
    }
}

/// Checks a k-point mesh size: three positive integers (`Value::Int` only: the interface passes
/// any other type, a NumPy integer included, as another value).
pub fn kpts_size(size: &[Value]) -> Result<(), RequestError> {
    if size.len() != 3 || size.iter().any(|n| !matches!(n, Value::Int(i) if *i >= 1)) {
        return Err(RequestError::Value(
            "kpts needs three positive integer mesh sizes".into(),
        ));
    }
    Ok(())
}

/// `crystal_orbitals=`: `"k-space"` or `"real-space"`.
pub fn crystal_orbitals(value: &Value) -> Result<&'static str, RequestError> {
    match value.as_str() {
        Some("k-space") => Ok("k-space"),
        Some("real-space") => Ok("real-space"),
        _ => Err(RequestError::Value(format!(
            "crystal_orbitals must be 'k-space' or 'real-space', got {}",
            value.repr()
        ))),
    }
}

/// The crystal eigensolvers.
pub const EIGENSOLVERS: [&str; 6] = ["auto", "direct", "davidson", "rmm-diis", "mixed", "pexsi"];

/// `eigensolver=` canonicalized (`text`: its `str`, case and underscores free; `given`: the
/// value, for the message).
pub fn eigensolver(text: &str, given: &Value) -> Result<&'static str, RequestError> {
    let canonical = text.trim().to_lowercase().replace('_', "-");
    EIGENSOLVERS
        .iter()
        .copied()
        .find(|e| *e == canonical)
        .ok_or_else(|| {
            RequestError::Value(format!(
                "unknown eigensolver {}; supported options are 'auto', 'direct', 'davidson', \
                 'rmm-diis', 'mixed', 'pexsi'",
                given.repr()
            ))
        })
}

/// `save_state=` and `load_state=` (the converged state of a crystal's SCF, written or read): two
/// directions of one file, and a state that is read replaces the SCF a checkpoint or a resume
/// belongs to.
pub fn state_files(
    save: bool,
    load: bool,
    checkpoint: bool,
    resume: bool,
) -> Result<(), RequestError> {
    if save && load {
        return Err(RequestError::Value(
            "save_state and load_state are two directions of one file: give one".into(),
        ));
    }
    if load && (checkpoint || resume) {
        return Err(RequestError::Value(
            "load_state reads a converged state instead of running the SCF: it cannot be \
             combined with checkpoint or resume"
                .into(),
        ));
    }
    Ok(())
}

/// `integration=` and `irreducible=` of a density of states: `"gaussian"` or `"tetrahedron"`; the
/// irreducible zone belongs to the tetrahedron method.
pub fn dos_integration(integration: &str, irreducible: bool) -> Result<(), RequestError> {
    if !matches!(integration, "gaussian" | "tetrahedron") {
        return Err(RequestError::Value(
            "integration must be 'gaussian' or 'tetrahedron'".into(),
        ));
    }
    if irreducible && integration != "tetrahedron" {
        return Err(RequestError::Value(
            "irreducible needs integration='tetrahedron'".into(),
        ));
    }
    Ok(())
}

/// `grid_spacing=`: positive and finite (a bool counts as its number, as NumPy read it).
pub fn grid_spacing(value: &Value) -> Result<f64, RequestError> {
    let x = match value {
        Value::Bool(b) => f64::from(u8::from(*b)),
        other => other.number().ok_or_else(|| {
            RequestError::Type(format!(
                "grid_spacing must be a number, not {}",
                other.repr()
            ))
        })?,
    };
    if !x.is_finite() || x <= 0. {
        return Err(RequestError::Value(
            "grid_spacing must be positive and finite".into(),
        ));
    }
    Ok(x)
}

/// `charge=`: exactly an integer.
pub fn charge(value: &Value) -> Result<i64, RequestError> {
    match value {
        Value::Int(i) => Ok(*i),
        _ => Err(RequestError::Type("charge must be an integer".into())),
    }
}

/// `checkpoint_every=`: left out, or a positive integer together with `checkpoint=`.
pub fn checkpoint_every(
    every: &Value,
    checkpoint_given: bool,
) -> Result<Option<i64>, RequestError> {
    match every {
        Value::None => Ok(None),
        Value::Int(i) if *i >= 1 && checkpoint_given => Ok(Some(*i)),
        _ => Err(RequestError::Value(
            "checkpoint_every must be a positive integer, together with checkpoint=".into(),
        )),
    }
}

/// The state weights of a subspace objective: `num_states` exactly a positive integer; the
/// weights `n, n - 1, ..., 1` when left out, otherwise one positive finite value per state.
pub fn state_weights(
    num_states: &Value,
    weights: Option<&[f64]>,
) -> Result<Vec<f64>, RequestError> {
    let n = match num_states {
        Value::Int(i) if *i >= 1 => *i as usize,
        _ => {
            return Err(RequestError::Value(
                "num_states must be a positive integer".into(),
            ))
        }
    };
    let weights = match weights {
        None => mandacaru_math::derived::descending_weights(n)?,
        Some(w) => w.to_vec(),
    };
    if weights.len() != n || weights.iter().any(|w| !w.is_finite() || *w <= 0.) {
        return Err(RequestError::Value(
            "weights must contain one positive finite value per requested state".into(),
        ));
    }
    Ok(weights)
}

/// The Born-von Karman supercell mesh of a quantum method on a crystal: a Gamma-centered mesh
/// (`gamma`, or every size odd), with one point along every axis that is not periodic.
pub fn supercell_mesh(
    gamma: bool,
    size: [usize; 3],
    periodic: [bool; 3],
) -> Result<[usize; 3], RequestError> {
    if !(gamma || size.iter().all(|n| n % 2 == 1)) {
        return Err(RequestError::Value(
            "a quantum method on a crystal solves the Born-von Karman supercell of a \
             Gamma-centered mesh: pass kpts={'size': (n1, n2, n3), 'gamma': True}"
                .into(),
        ));
    }
    for (axis, (p, n)) in periodic.iter().zip(size).enumerate() {
        if !p && n != 1 {
            return Err(RequestError::Value(format!(
                "kpts has {n} points along lattice vector {}, which is not periodic: use 1 there",
                ['a', 'b', 'c'][axis]
            )));
        }
    }
    Ok(size)
}

/// The smearing width in Hartree of a width in eV.
pub fn smearing_width_ha(width_ev: f64) -> f64 {
    to_hartree(width_ev)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crystal_controls_check_their_values() {
        assert!(kpts_size(&[Value::Int(2), Value::Int(2), Value::Int(1)]).is_ok());
        assert!(kpts_size(&[Value::Int(2), Value::Int(0), Value::Int(1)]).is_err());
        assert!(kpts_size(&[Value::Int(2), Value::Bool(true), Value::Int(1)]).is_err());
        assert_eq!(
            crystal_orbitals(&Value::Str("k-space".into())).unwrap(),
            "k-space"
        );
        assert_eq!(
            crystal_orbitals(&Value::Str("bloch".into()))
                .unwrap_err()
                .to_string(),
            "crystal_orbitals must be 'k-space' or 'real-space', got 'bloch'"
        );
        assert_eq!(
            eigensolver(" RMM_DIIS ", &Value::Str(" RMM_DIIS ".into())).unwrap(),
            "rmm-diis"
        );
    }

    #[test]
    fn the_sector_option_resolves_to_the_two_flags_of_the_problem() {
        let (none, symmetry) = (Value::None, Value::Str("symmetry".into()));
        let resolve =
            |sector: &Value, pool: &str, hva: bool, shots: f64, transfer: bool, spinor: bool| {
                resolve_sector(sector, Some(pool), hva, shots, transfer, Some(spinor))
            };
        let plain = |sector: &Value, pool: &str| resolve(sector, pool, false, 0., false, false);
        assert_eq!(plain(&none, "fermionic").unwrap(), (true, false));
        assert_eq!(plain(&Value::Bool(true), "qubit").unwrap(), (true, false));
        assert_eq!(plain(&Value::Bool(false), "ceo").unwrap(), (false, false));
        assert_eq!(plain(&symmetry, "ceo").unwrap(), (true, true));
        // A spinor model's spin-orbit pool conserves the electron count: the sector holds it.
        assert_eq!(
            resolve(&symmetry, "spin-orbit", false, 0., false, true).unwrap(),
            (true, true)
        );
        // The default leaves the number sector where the pool or the ansatz do. The tapering is
        // not an input: a tapered register keeps the number sector (its image), and so does the
        // symmetry sector.
        assert_eq!(plain(&none, "qubit").unwrap(), (false, false));
        assert_eq!(plain(&none, "spin-orbit").unwrap(), (false, false));
        assert_eq!(
            resolve(&none, "spin-orbit", false, 0., false, true).unwrap(),
            (true, false)
        );
        assert_eq!(
            resolve(&none, "qubit", false, 0., false, true).unwrap(),
            (false, false)
        );
        assert_eq!(
            resolve(&none, "fermionic", true, 0., false, false).unwrap(),
            (false, false)
        );
        assert_eq!(
            resolve(&Value::Bool(false), "fermionic", true, 0., false, false).unwrap(),
            (false, false)
        );
        // An explicit number sector with the ansatz is named.
        let error = resolve(&Value::Bool(true), "fermionic", true, 0., false, false).unwrap_err();
        assert!(error.to_string().contains("ansatz='hva'"), "{error}");
        // The symmetry sector names what it cannot hold.
        for (word, args) in [
            ("shot-based", ("fermionic", false, 100., false)),
            ("hva", ("fermionic", true, 0., false)),
            ("qubit", ("qubit", false, 0., false)),
            ("spin-orbit", ("spin-orbit", false, 0., false)),
            ("transfer=True", ("fermionic", false, 0., true)),
        ] {
            let (pool, hva, shots, transfer) = args;
            let error = resolve(&symmetry, pool, hva, shots, transfer, false).unwrap_err();
            assert!(error.to_string().contains(word), "{word}: {error}");
        }
        // The same pool on a collinear model is refused only once the model is known: the
        // calculator's constructor asks with `None` (no model yet) and must not refuse what a
        // spin-orbit dataset accepts, while every refusal that does not read the model stays.
        let before_the_model = |sector: &Value, pool: &str, hva: bool| {
            resolve_sector(sector, Some(pool), hva, 0., false, None)
        };
        assert_eq!(
            before_the_model(&symmetry, "spin-orbit", false).unwrap(),
            (true, true)
        );
        assert_eq!(
            before_the_model(&none, "spin-orbit", false).unwrap(),
            (false, false)
        );
        assert!(before_the_model(&symmetry, "qubit", false).is_err());
        assert!(before_the_model(&symmetry, "fermionic", true).is_err());
        assert!(matches!(
            before_the_model(&Value::Str("full".into()), "fermionic", false),
            Err(RequestError::Type(_))
        ));
        assert!(matches!(
            plain(&Value::Str("full".into()), "fermionic"),
            Err(RequestError::Type(_))
        ));
    }

    #[test]
    fn a_pool_that_keeps_the_spin_is_refused_by_every_subspace_method_and_only_by_them() {
        let spec: Entries = vec![("name".to_string(), Value::Str("uccsd".into()))];
        let ask = |method: &str, pool: &str| {
            ansatz(
                crate::methods::resolve(method).unwrap(),
                &Value::None,
                &Value::Str(pool.into()),
                &spec,
                &Value::None,
                &Value::Bool(false),
            )
        };
        for name in mandacaru_quantum::pools::names() {
            let excited = mandacaru_quantum::pools::reaches_excited_levels(name).unwrap();
            for method in crate::methods::METHODS.iter().filter(|m| m.quantum) {
                let asked = ask(method.name, name);
                if method.objective == "subspace" && !excited {
                    let error = asked.unwrap_err().to_string();
                    assert!(
                        error.contains(method.name) && error.contains(name),
                        "{error}"
                    );
                } else {
                    assert!(asked.is_ok(), "{} with {name}", method.name);
                }
            }
        }
        assert!(ask("subspace-vqe", "singlet").is_err());
        assert!(ask("adapt-vqe", "singlet").is_ok());
    }

    #[test]
    fn float_repr_is_pythons() {
        for (x, want) in [
            (1e-12, "1e-12"),
            (0.001, "0.001"),
            (2.0, "2.0"),
            (1e16, "1e+16"),
            (0.1, "0.1"),
            (5e-5, "5e-05"),
        ] {
            assert_eq!(Value::Float(x).repr(), want);
        }
    }

    #[test]
    fn the_divergence_treatment_resolves_and_contradictions_raise() {
        assert_eq!(
            exchange_divergence(&Value::None, &Value::None, &[]).unwrap(),
            "none"
        );
        assert_eq!(
            exchange_divergence(&Value::None, &Value::Bool(true), &[]).unwrap(),
            "gygi-baldereschi"
        );
        let e = exchange_divergence(&Value::Str("none".into()), &Value::Bool(true), &[])
            .unwrap_err()
            .to_string();
        assert_eq!(
            e,
            "gygi_baldereschi=True contradicts exxdiv_treatment='none'; give one of them"
        );
        let e = exchange_divergence(&Value::Int(3), &Value::None, &[]).unwrap_err();
        assert!(e.to_string().starts_with("unknown exxdiv_treatment 3;"));
        assert!(matches!(
            exchange_divergence(&Value::None, &Value::Int(1), &[]),
            Err(RequestError::Type(_))
        ));
    }

    #[test]
    fn an_inapplicable_option_names_the_methods_it_acts_for() {
        let e = refuse_inapplicable("mp2", &["kpts".into(), "pool".into()])
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("method='mp2' does not use: kpts (for rhf, uhf, ghf, dft,"));
        assert!(e.contains("; pool (for vqe, adapt-vqe"));
        assert!(refuse_inapplicable("dft", &["kpts".into()]).is_ok());
        assert!(refuse_inapplicable("rhf", &["kpts".into()]).is_ok());
    }

    #[test]
    fn the_optimizer_defaults_follow_the_run_and_noise_intolerant_methods_raise_on_shots() {
        let convergence: Entries = vec![
            ("gradient".into(), Value::Float(1e-3)),
            ("energy".into(), Value::Float(1e-3)),
        ];
        let config = optimizer(OptimizerRequest {
            requested: vec![],
            shots: 0.,
            convergence: &convergence,
        })
        .unwrap();
        assert_eq!(config[0].1, Value::Str("SLSQP".into()));
        let shot = optimizer(OptimizerRequest {
            requested: vec![],
            shots: 100.,
            convergence: &convergence,
        })
        .unwrap();
        assert_eq!(shot[0].1, Value::Str("SPSA".into()));
        let e = optimizer(OptimizerRequest {
            requested: vec![("method".into(), Value::Str("BFGS".into()))],
            shots: 100.,
            convergence: &convergence,
        })
        .unwrap_err()
        .to_string();
        assert!(e.starts_with("optimizer 'BFGS' differences the energy"));
    }

    #[test]
    fn two_body_parses_and_refuses_by_name() {
        let dense = two_body(None).unwrap();
        assert_eq!(dense.representation, "dense");
        let e = two_body(Some(&vec![("bogus".into(), Value::Int(1))]))
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("two_body accepts Cholesky factors"));
        let e = two_body(Some(&vec![("tolerance".into(), Value::Float(-1.))]))
            .unwrap_err()
            .to_string();
        assert_eq!(
            e,
            "two_body tolerance must be a finite positive energy in eV"
        );
    }

    #[test]
    fn mbd_options_validate_and_require_beta_for_unparametrized_xc() {
        let ok = validate_mbd_options(MbdOptionsRequest {
            xc: Some("pbe"),
            vdw: Some("mbd"),
            mbd_beta: None,
            mbd_gradients: true,
            mbd_expansion: Some(3),
            mbd_eigenvalue_remapping: true,
            mbd_kpts: Some([2, 2, 2]),
            mbd_r_sr_cut: Some(120.0),
            mbd_n_freq: 15,
            mbd_volume_ratios: Some(&[0.9, 1.1]),
        })
        .unwrap();
        assert_eq!(ok.beta, Some(0.83));
        assert_eq!(ok.expansion, Some(3));
        assert_eq!(ok.n_freq, 15);

        let r2scan_ok = validate_mbd_options(MbdOptionsRequest {
            xc: Some("r2scan"),
            vdw: Some("mbd"),
            mbd_beta: None,
            mbd_gradients: true,
            mbd_expansion: None,
            mbd_eigenvalue_remapping: true,
            mbd_kpts: None,
            mbd_r_sr_cut: None,
            mbd_n_freq: 15,
            mbd_volume_ratios: None,
        })
        .unwrap();
        assert_eq!(r2scan_ok.beta, Some(1.0));

        let unparam = validate_mbd_options(MbdOptionsRequest {
            xc: Some("lda"),
            vdw: Some("mbd"),
            mbd_beta: None,
            mbd_gradients: true,
            mbd_expansion: None,
            mbd_eigenvalue_remapping: true,
            mbd_kpts: None,
            mbd_r_sr_cut: None,
            mbd_n_freq: 15,
            mbd_volume_ratios: None,
        })
        .unwrap_err();
        assert!(matches!(
            unparam,
            RequestError::Engine(mandacaru_math::Error::Unsupported(_))
        ));

        let with_override = validate_mbd_options(MbdOptionsRequest {
            xc: Some("r2scan"),
            vdw: Some("mbd"),
            mbd_beta: Some(0.85),
            mbd_gradients: true,
            mbd_expansion: None,
            mbd_eigenvalue_remapping: true,
            mbd_kpts: None,
            mbd_r_sr_cut: None,
            mbd_n_freq: 15,
            mbd_volume_ratios: None,
        })
        .unwrap();
        assert_eq!(with_override.beta, Some(0.85));

        let bad_exp = validate_mbd_options(MbdOptionsRequest {
            xc: Some("pbe"),
            vdw: Some("mbd"),
            mbd_beta: None,
            mbd_gradients: true,
            mbd_expansion: Some(7),
            mbd_eigenvalue_remapping: true,
            mbd_kpts: None,
            mbd_r_sr_cut: None,
            mbd_n_freq: 15,
            mbd_volume_ratios: None,
        })
        .unwrap_err();
        assert!(bad_exp.to_string().contains("between 2 and 6"));
    }
}
