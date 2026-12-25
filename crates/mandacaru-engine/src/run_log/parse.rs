//! Reference parser for the `output.txt` structured run-log protocol (`parse_output`).

use std::path::Path;

use mandacaru_math::{
    units::{self, EnergyConversion},
    Error, Result,
};

use super::render::{INDENT, MARKED, MARKER};

/// An ordered key-value mapping preserving insertion order (like Python's `dict`).
pub type LogMap = Vec<(String, LogValue)>;

/// A dynamically typed value produced by [`parse_output_str`].
#[derive(Clone, Debug, PartialEq)]
pub enum LogValue {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<LogValue>),
    Map(LogMap),
}

fn map_set(map: &mut LogMap, key: impl Into<String>, value: LogValue) {
    let key = key.into();
    if let Some((_, slot)) = map.iter_mut().find(|(k, _)| *k == key) {
        *slot = value;
    } else {
        map.push((key, value));
    }
}

fn map_get_mut<'a>(map: &'a mut LogMap, key: &str) -> Option<&'a mut LogValue> {
    map.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn map_get_or_insert_list<'a>(map: &'a mut LogMap, key: &str) -> &'a mut Vec<LogValue> {
    let idx = if let Some(pos) = map.iter().position(|(k, _)| k == key) {
        pos
    } else {
        map.push((key.to_string(), LogValue::List(Vec::new())));
        map.len() - 1
    };
    if !matches!(map[idx].1, LogValue::List(_)) {
        map[idx].1 = LogValue::List(Vec::new());
    }
    match &mut map[idx].1 {
        LogValue::List(list) => list,
        _ => unreachable!(),
    }
}

fn map_get_or_insert_map<'a>(map: &'a mut LogMap, key: &str) -> &'a mut LogMap {
    let idx = if let Some(pos) = map.iter().position(|(k, _)| k == key) {
        pos
    } else {
        map.push((key.to_string(), LogValue::Map(Vec::new())));
        map.len() - 1
    };
    if !matches!(map[idx].1, LogValue::Map(_)) {
        map[idx].1 = LogValue::Map(Vec::new());
    }
    match &mut map[idx].1 {
        LogValue::Map(inner) => inner,
        _ => unreachable!(),
    }
}

fn map_merge(dst: &mut LogMap, src: &LogMap) {
    for (k, v) in src {
        map_set(dst, k.clone(), v.clone());
    }
}

fn section_name(marker: &str) -> Option<&'static str> {
    match marker {
        "[BASIS]" => Some("basis"),
        "[ACTIVE SPACE]" => Some("active_space"),
        "[EMBEDDING]" => Some("embedding"),
        "[SYMMETRY]" => Some("symmetry"),
        "[ANSATZ]" => Some("ansatz"),
        "[NESTED OTOC]" => Some("nested_otoc"),
        "[QUANTUM ECHOES]" => Some("quantum_echoes"),
        "[ELECTRONS]" => Some("electrons"),
        "[MEASUREMENT]" => Some("measurement"),
        "[ENERGY MEASUREMENT]" => Some("energy_measurement"),
        "[GRADIENT MEASUREMENT]" => Some("gradient_measurement"),
        "[OPTIMIZATION SETUP]" | "[SCF SETUP]" => Some("setup"),
        "[ITERATIONS]" => Some("iterations"),
        "[SCF SUMMARY]" | "[VARIATIONAL QUANTUM SUMMARY]" => Some("summary"),
        "[SCF ITERATIONS]" => Some("scf_iterations"),
        "[HUBBARD RESPONSE]" => Some("hubbard_response"),
        "[MARKOV CHAIN]" => Some("markov_chain"),
        "[FORCES]" => Some("forces"),
        "[STRESS]" => Some("stress"),
        "[BORN EFFECTIVE CHARGES]" => Some("born_charges"),
        "[ELASTIC CONSTANTS]" => Some("elastic_constants"),
        "[IR / RAMAN SPECTRUM]" => Some("ir_raman"),
        "[LDOS]" => Some("ldos"),
        "[STM]" => Some("stm"),
        "[PERFORMANCE]" => Some("performance"),
        "[EXCITED STATES]" => Some("excited_states"),
        "[REAL TIME]" => Some("real_time"),
        "[DIELECTRIC FUNCTION]" => Some("dielectric_function"),
        "[SECOND-HARMONIC GENERATION]" => Some("second_harmonic_generation"),
        "[HYPERPOLARIZABILITY]" => Some("hyperpolarizability"),
        "[G0W0 QUASIPARTICLE ENERGIES]" => Some("g0w0_quasiparticle_energies"),
        "[XAS / XANES]" => Some("xas"),
        "[GEOMETRY OPTIMIZATION SUMMARY]" => Some("optimization"),
        "[RELAXATION COMPLETE]" => Some("completion"),
        "[EXTERNAL ELECTRIC FIELD]" => Some("electric_field"),
        "[ATOMIC PARTIAL CHARGES]" => Some("partial_charges"),
        "[STOPPED]" => Some("stopped"),
        "[OPTIMIZER EVALUATIONS]" => Some("optimizer_evaluations"),
        "[LIVE PROGRESS]" => Some("live"),
        _ => None,
    }
}

fn setup_alias(key: &str) -> &str {
    match key {
        "screening_gradient" => "gradient_method",
        other => other,
    }
}

fn is_performance_count(key: &str) -> bool {
    matches!(
        key,
        "step" | "cpu_count" | "workers_peak" | "qpu_jobs" | "qpu_submissions"
    )
}

fn is_echo_int_key(key: &str) -> bool {
    matches!(
        key,
        "order"
            | "trotter_order"
            | "spectrum_otoc_order"
            | "steps"
            | "kick_steps"
            | "spectrum_num_samples"
            | "spectrum_steps_per_sample"
    )
}

fn parse_number(text: &str) -> Option<f64> {
    text.trim().parse::<f64>().ok()
}

fn parse_typed_cell(cell: &str) -> LogValue {
    let digits = cell.trim_start_matches(['+', '-']);
    if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
        if let Ok(n) = cell.parse::<i64>() {
            return LogValue::Int(n);
        }
    }
    if let Some(v) = parse_number(cell) {
        return LogValue::Float(v);
    }
    LogValue::Str(cell.to_string())
}

fn is_rule_line(s: &str, ch: char) -> bool {
    !s.is_empty() && s.chars().all(|c| c == ch)
}

/// Split `s` on ASCII whitespace into at most `max_parts` pieces, leaving the final piece
/// unsplit (matching Python's `s.split(None, max_parts - 1)`).
fn split_ws_max(s: &str, max_parts: usize) -> Vec<&str> {
    if max_parts == 0 {
        return Vec::new();
    }
    let mut parts = Vec::with_capacity(max_parts);
    let mut rest = s.trim_start();
    while !rest.is_empty() {
        if parts.len() + 1 == max_parts {
            parts.push(rest);
            break;
        }
        match rest.find(char::is_whitespace) {
            Some(pos) => {
                parts.push(&rest[..pos]);
                rest = rest[pos..].trim_start();
            }
            None => {
                parts.push(rest);
                break;
            }
        }
    }
    parts
}

/// Replace `(\S+) \([^)]+\)` with `\1` (when `keep_unit` is false) or `\1_\2` (when true),
/// then split on whitespace.
fn parse_header_columns(head: &str, keep_unit: bool) -> Vec<String> {
    let mut out = String::with_capacity(head.len());
    let mut rest = head;
    while let Some(open) = rest.find(" (") {
        let before = &rest[..open];
        let after_open = &rest[open + 2..];
        let Some(close) = after_open.find(')') else {
            out.push_str(rest);
            rest = "";
            break;
        };
        // Only match when ` (` is immediately preceded by a non-whitespace character.
        if before.chars().last().is_some_and(|c| !c.is_whitespace()) {
            out.push_str(before);
            if keep_unit {
                out.push('_');
                out.push_str(&after_open[..close]);
            }
            rest = &after_open[close + 1..];
        } else {
            out.push_str(&rest[..open + 2]);
            rest = after_open;
        }
    }
    out.push_str(rest);
    out.split_whitespace().map(str::to_string).collect()
}

fn new_step() -> LogMap {
    vec![
        ("system".to_string(), LogValue::Map(Vec::new())),
        ("setup".to_string(), LogValue::Map(Vec::new())),
        ("iterations".to_string(), LogValue::List(Vec::new())),
    ]
}

/// Parse an `output.txt` run log from a file on disk.
pub fn parse_output_file(path: &Path) -> Result<LogMap> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::Invalid(format!("failed to read run log {}: {e}", path.display())))?;
    parse_output_str(&text)
}

/// Parse an `output.txt` run log from its UTF-8 text.
pub fn parse_output_str(text: &str) -> Result<LogMap> {
    let mut steps: Vec<LogMap> = Vec::new();
    let mut relaxation: LogMap = Vec::new();
    let mut section: Option<&'static str> = None;
    let mut columns: Vec<String> = Vec::new();
    let mut energy_unit = String::from("eV");
    let mut gradient_unit = String::from("Ha");
    let mut table: Option<String> = None;
    let mut basis_columns: Option<Vec<String>> = None;
    let mut echo_columns: Option<Vec<String>> = None;
    let deep_indent = INDENT.len() * 2;

    for raw in text.lines() {
        let stripped = raw.trim();
        let indent = raw.len().saturating_sub(raw.trim_start().len());

        if stripped == "[SYSTEM]" {
            columns.clear();
            steps.push(new_step());
            section = Some("system");
            continue;
        }
        // The live rows of a step that stopped before its record open that step.
        if stripped == super::LIVE_SECTION {
            columns.clear();
            steps.push(new_step());
            section = Some("live");
            continue;
        }

        if let Some(sec) = section_name(stripped) {
            if steps.is_empty() {
                columns.clear();
                steps.push(new_step());
            }
            section = Some(sec);
            if let Some(step) = steps.last_mut() {
                match sec {
                    "iterations" => {
                        columns.clear();
                        map_set(step, "iterations", LogValue::List(Vec::new()));
                    }
                    "scf_iterations" => {
                        columns.clear();
                        map_set(step, "scf_iterations", LogValue::List(Vec::new()));
                    }
                    "markov_chain" => {
                        columns.clear();
                        map_set(step, "markov_chain", LogValue::List(Vec::new()));
                    }
                    "optimizer_evaluations" => {
                        columns.clear();
                        map_set(step, "optimizer_evaluations", LogValue::List(Vec::new()));
                    }
                    "summary" => {
                        map_set(step, "summary", LogValue::Map(Vec::new()));
                    }
                    "forces" => {
                        table = None;
                        map_set(
                            step,
                            "forces",
                            LogValue::Map(vec![(
                                "symbols".to_string(),
                                LogValue::List(Vec::new()),
                            )]),
                        );
                    }
                    "performance" => {
                        table = None;
                        map_set(
                            step,
                            "performance",
                            LogValue::Map(vec![(
                                "stages_s".to_string(),
                                LogValue::Map(Vec::new()),
                            )]),
                        );
                    }
                    "electrons"
                    | "symmetry"
                    | "ansatz"
                    | "measurement"
                    | "energy_measurement"
                    | "gradient_measurement"
                    | "electric_field"
                    | "partial_charges"
                    | "stopped"
                    | "real_time"
                    | "dielectric_function"
                    | "second_harmonic_generation"
                    | "hyperpolarizability"
                    | "g0w0_quasiparticle_energies"
                    | "xas"
                    | "hubbard_response" => {
                        map_set(step, sec, LogValue::Map(Vec::new()));
                    }
                    "basis" | "active_space" | "excited_states" | "embedding" => {
                        table = None;
                        basis_columns = None;
                        map_set(step, sec, LogValue::Map(Vec::new()));
                    }
                    "quantum_echoes" | "nested_otoc" => {
                        table = None;
                        echo_columns = None;
                        map_set(step, sec, LogValue::Map(Vec::new()));
                    }
                    "optimization" | "completion" => {
                        table = None;
                        map_set(&mut relaxation, sec, LogValue::Map(Vec::new()));
                    }
                    _ => {}
                }
            }
            continue;
        }

        let Some(step) = steps.last_mut() else {
            continue;
        };
        if stripped.is_empty() || is_rule_line(stripped, '-') || is_rule_line(stripped, '=') {
            continue;
        }

        let Some(sec) = section else {
            continue;
        };

        match sec {
            "optimization" | "completion" => {
                let block = map_get_or_insert_map(&mut relaxation, sec);
                let fields: Vec<&str> = stripped.split_whitespace().collect();
                if let Some(name) = stripped.strip_suffix(':') {
                    table = Some(name.to_string());
                    map_set(block, name, LogValue::List(Vec::new()));
                } else if let Some(ref tbl) = table {
                    if indent >= deep_indent {
                        if fields.first() == Some(&"step") {
                            continue;
                        }
                        if tbl == "convergence" && fields.len() >= 4 {
                            let step_num = fields[0].parse::<i64>().unwrap_or(0);
                            let row = vec![
                                ("step".to_string(), LogValue::Int(step_num)),
                                (
                                    "energy".to_string(),
                                    parse_number(fields[1]).map_or(LogValue::None, LogValue::Float),
                                ),
                                (
                                    "max_force".to_string(),
                                    parse_number(fields[2]).map_or(LogValue::None, LogValue::Float),
                                ),
                                (
                                    "net_force".to_string(),
                                    parse_number(fields[3]).map_or(LogValue::None, LogValue::Float),
                                ),
                            ];
                            map_get_or_insert_list(block, tbl).push(LogValue::Map(row));
                        } else if tbl == "cell_vectors"
                            && (stripped.starts_with("a1 =")
                                || stripped.starts_with("a2 =")
                                || stripped.starts_with("a3 ="))
                        {
                            if let Some((_, vec_str)) = stripped.split_once('=') {
                                let coords: Vec<LogValue> = vec_str
                                    .trim_matches(|c: char| {
                                        c.is_whitespace() || c == '[' || c == ']'
                                    })
                                    .split_whitespace()
                                    .map(|tok| {
                                        parse_number(tok).map_or(LogValue::None, LogValue::Float)
                                    })
                                    .collect();
                                map_get_or_insert_list(block, tbl).push(LogValue::List(coords));
                            }
                        } else if !fields.is_empty() {
                            let mut row = vec![LogValue::Str(fields[0].to_string())];
                            for f in fields.iter().skip(1).take(3) {
                                row.push(parse_number(f).map_or(LogValue::None, LogValue::Float));
                            }
                            map_get_or_insert_list(block, tbl).push(LogValue::List(row));
                        }
                    } else if let Some((k, v)) = stripped.split_once(':') {
                        let (k, v) = (k.trim(), v.trim());
                        let val = match parse_number(v) {
                            None if v == "true" || v == "false" => LogValue::Bool(v == "true"),
                            None => LogValue::Str(v.to_string()),
                            Some(n) if k == "geometry_steps" => LogValue::Int(n as i64),
                            Some(n) => LogValue::Float(n),
                        };
                        map_set(block, k, val);
                    }
                } else if let Some((k, v)) = stripped.split_once(':') {
                    let (k, v) = (k.trim(), v.trim());
                    let val = match parse_number(v) {
                        None if v == "true" || v == "false" => LogValue::Bool(v == "true"),
                        None => LogValue::Str(v.to_string()),
                        Some(n) if k == "geometry_steps" => LogValue::Int(n as i64),
                        Some(n) => LogValue::Float(n),
                    };
                    map_set(block, k, val);
                }
            }
            "quantum_echoes" | "nested_otoc" => {
                let block = map_get_or_insert_map(step, sec);
                if matches!(stripped, "samples:" | "peaks:" | "spectrum:") {
                    let name = &stripped[..stripped.len() - 1];
                    table = Some(name.to_string());
                    echo_columns = None;
                    map_set(block, name, LogValue::List(Vec::new()));
                } else if table.is_some() && indent >= deep_indent {
                    let cells: Vec<&str> = stripped.split_whitespace().collect();
                    if echo_columns.is_none() {
                        echo_columns = Some(cells.into_iter().map(str::to_string).collect());
                    } else if let (Some(ref tbl), Some(ref cols)) = (&table, &echo_columns) {
                        let mut row = LogMap::with_capacity(cols.len());
                        for (name, cell) in cols.iter().zip(cells.iter()) {
                            let val = cell.parse::<f64>().map_err(|e| {
                                Error::Invalid(format!("invalid float {cell:?} in {sec}: {e}"))
                            })?;
                            row.push((name.clone(), LogValue::Float(val)));
                        }
                        map_get_or_insert_list(block, tbl).push(LogValue::Map(row));
                    }
                } else if let Some((k, v)) = stripped.split_once(':') {
                    let (k, v) = (k.trim(), v.trim());
                    let val = if is_echo_int_key(k) {
                        let n = v.parse::<i64>().map_err(|e| {
                            Error::Invalid(format!("invalid integer {v:?} for {k}: {e}"))
                        })?;
                        LogValue::Int(n)
                    } else if matches!(k, "field_au" | "field_direction") {
                        let vec = v
                            .split_whitespace()
                            .map(|tok| {
                                tok.parse::<f64>().map(LogValue::Float).map_err(|e| {
                                    Error::Invalid(format!("invalid float {tok:?} for {k}: {e}"))
                                })
                            })
                            .collect::<Result<Vec<_>>>()?;
                        LogValue::List(vec)
                    } else {
                        match parse_number(v) {
                            Some(n) => LogValue::Float(n),
                            None => LogValue::Str(v.to_string()),
                        }
                    };
                    map_set(block, k, val);
                }
            }
            "basis" | "active_space" | "excited_states" | "embedding" => {
                let block = map_get_or_insert_map(step, sec);
                if stripped.ends_with(':') && indent < deep_indent {
                    let name = &stripped[..stripped.len() - 1];
                    table = Some(name.to_string());
                    basis_columns = None;
                    map_set(block, name, LogValue::List(Vec::new()));
                } else if table.is_some() && indent >= deep_indent {
                    let cells: Vec<&str> = stripped.split_whitespace().collect();
                    if basis_columns.is_none() {
                        basis_columns = Some(cells.into_iter().map(str::to_string).collect());
                    } else if let (Some(ref tbl), Some(ref cols)) = (&table, &basis_columns) {
                        let row: LogMap = cols
                            .iter()
                            .zip(cells.iter())
                            .map(|(name, cell)| (name.clone(), parse_typed_cell(cell)))
                            .collect();
                        map_get_or_insert_list(block, tbl).push(LogValue::Map(row));
                    }
                } else if let Some((k, v)) = stripped.split_once(':') {
                    table = None;
                    map_set(block, k.trim(), LogValue::Str(v.trim().to_string()));
                }
            }
            "system"
                if stripped.starts_with("a1 =")
                    || stripped.starts_with("a2 =")
                    || stripped.starts_with("a3 =") =>
            {
                if let Some((_, vec_str)) = stripped.split_once('=') {
                    let coords: Vec<LogValue> = vec_str
                        .trim_matches(|c: char| c.is_whitespace() || c == '[' || c == ']')
                        .split_whitespace()
                        .map(|tok| parse_number(tok).map_or(LogValue::None, LogValue::Float))
                        .collect();
                    let sys = map_get_or_insert_map(step, "system");
                    map_get_or_insert_list(sys, "cell_vectors").push(LogValue::List(coords));
                }
            }
            "system" if indent >= deep_indent && !stripped.contains(':') => {
                let fields: Vec<&str> = stripped.split_whitespace().collect();
                if fields.len() >= 4 {
                    let mut row = vec![LogValue::Str(fields[0].to_string())];
                    for f in &fields[1..4] {
                        row.push(parse_number(f).map_or(LogValue::None, LogValue::Float));
                    }
                    let sys = map_get_or_insert_map(step, "system");
                    map_get_or_insert_list(sys, "geometry").push(LogValue::List(row));
                }
            }
            "system"
            | "setup"
            | "electrons"
            | "symmetry"
            | "ansatz"
            | "measurement"
            | "energy_measurement"
            | "gradient_measurement"
            | "electric_field"
            | "partial_charges"
            | "stress"
            | "born_charges"
            | "elastic_constants"
            | "ir_raman"
            | "ldos"
            | "stm"
            | "stopped"
            | "real_time"
            | "dielectric_function"
            | "second_harmonic_generation"
            | "hyperpolarizability"
            | "g0w0_quasiparticle_energies"
            | "xas"
            | "hubbard_response" => {
                if let Some((k, v)) = stripped.split_once(':') {
                    let key = k.trim();
                    let val = v.trim();
                    let key = if sec == "setup" {
                        setup_alias(key)
                    } else {
                        key
                    };
                    if !(matches!(key, "geometry" | "cell_vectors") && val.is_empty()) {
                        let block = map_get_or_insert_map(step, sec);
                        map_set(block, key, LogValue::Str(val.to_string()));
                    }
                }
            }
            "summary" => {
                if let Some((k, v)) = stripped.split_once(':') {
                    let key = k.trim();
                    let mut val = v.trim();
                    let block = map_get_or_insert_map(step, "summary");
                    if key == "final_max_gradient" {
                        map_set(block, "gradient_met", LogValue::Bool(val.ends_with(MARKER)));
                        val = val.trim_end_matches(MARKER).trim_end();
                    }
                    map_set(block, key, LogValue::Str(val.to_string()));
                }
            }
            "forces" => {
                let forces = map_get_or_insert_map(step, "forces");
                let fields: Vec<&str> = stripped.split_whitespace().collect();
                if let Some(name) = stripped.strip_suffix(':') {
                    table = Some(name.to_string());
                    map_set(forces, name, LogValue::List(Vec::new()));
                } else if fields.first() == Some(&"atom") {
                    continue;
                } else if let Some(ref tbl) = table {
                    if fields
                        .first()
                        .is_some_and(|f| !f.is_empty() && f.chars().all(|c| c.is_ascii_digit()))
                        && fields.len() >= 5
                    {
                        let index = fields[0].parse::<usize>().unwrap_or(0);
                        let symbol = fields[1].to_string();
                        let vec = fields[2..5]
                            .iter()
                            .map(|x| {
                                x.parse::<f64>().map(LogValue::Float).map_err(|e| {
                                    Error::Invalid(format!("invalid force {x:?}: {e}"))
                                })
                            })
                            .collect::<Result<Vec<_>>>()?;
                        map_get_or_insert_list(forces, tbl).push(LogValue::List(vec));
                        let symbols = map_get_or_insert_list(forces, "symbols");
                        if symbols.len() < index {
                            symbols.push(LogValue::Str(symbol));
                        }
                    } else if let Some((k, v)) = stripped.split_once(':') {
                        let (k, v) = (k.trim(), v.trim());
                        let val = match parse_number(v) {
                            None => LogValue::Str(v.to_string()),
                            Some(n) if k == "step" => LogValue::Int(n as i64),
                            Some(n) => LogValue::Float(n),
                        };
                        map_set(forces, k, val);
                    }
                } else if let Some((k, v)) = stripped.split_once(':') {
                    let (k, v) = (k.trim(), v.trim());
                    let val = match parse_number(v) {
                        None => LogValue::Str(v.to_string()),
                        Some(n) if k == "step" => LogValue::Int(n as i64),
                        Some(n) => LogValue::Float(n),
                    };
                    map_set(forces, k, val);
                }
            }
            "performance" => {
                let perf = map_get_or_insert_map(step, "performance");
                if stripped.ends_with(':') {
                    // The stages the Python calculator timed, then the phases the native engine
                    // timed inside them: two tables under their own keys.
                    table = Some(
                        if stripped.starts_with("native stages") {
                            "native_stages_s"
                        } else {
                            "stages_s"
                        }
                        .to_string(),
                    );
                } else if table.is_some() && indent >= deep_indent {
                    if let Some((name, seconds)) = stripped.rsplit_once(' ') {
                        let name = name.trim();
                        if let Some(value) = parse_number(seconds) {
                            if !name.is_empty() {
                                if name == "sum of timed stages" {
                                    map_set(perf, "total_s", LogValue::Float(value));
                                } else {
                                    let key = table.as_deref().unwrap_or("stages_s");
                                    let stages = map_get_or_insert_map(perf, key);
                                    map_set(stages, name, LogValue::Float(value));
                                }
                            }
                        }
                    }
                } else if let Some((k, v)) = stripped.split_once(':') {
                    let (k, v) = (k.trim(), v.trim());
                    let val = match parse_number(v) {
                        None => LogValue::Str(v.to_string()),
                        Some(n) if is_performance_count(k) => LogValue::Int(n as i64),
                        Some(n) => LogValue::Float(n),
                    };
                    map_set(perf, k, val);
                }
            }
            "markov_chain" => {
                if columns.is_empty() {
                    for unit in ["eV", "Ha"] {
                        for name in ["energy", "dE", "current"] {
                            if stripped.contains(&format!("{name} ({unit})")) {
                                energy_unit = unit.to_string();
                            }
                        }
                    }
                    columns = parse_header_columns(stripped, false);
                    continue;
                }
                let parts = split_ws_max(stripped, columns.len());
                let mut entry = LogMap::with_capacity(columns.len() + 2);
                let mut accepted = false;
                for (name, value) in columns.iter().zip(parts.iter()) {
                    if name == "acc" {
                        accepted = *value == "yes";
                    }
                    let val = if matches!(name.as_str(), "time" | "acc" | "action") {
                        LogValue::Str((*value).to_string())
                    } else {
                        match parse_number(value) {
                            None => LogValue::None,
                            Some(n) if matches!(name.as_str(), "step" | "L") => {
                                LogValue::Int(n as i64)
                            }
                            Some(n) => LogValue::Float(n),
                        }
                    };
                    entry.push((name.clone(), val));
                }
                entry.push(("accepted".to_string(), LogValue::Bool(accepted)));
                entry.push((
                    "energy_unit".to_string(),
                    LogValue::Str(energy_unit.clone()),
                ));
                map_get_or_insert_list(step, "markov_chain").push(LogValue::Map(entry));
            }
            "scf_iterations" => {
                if columns.is_empty() {
                    let head = stripped.replace("time (HH:MM:SS)", "time");
                    columns = parse_header_columns(&head, true);
                    continue;
                }
                let mut row = LogMap::with_capacity(columns.len());
                for (name, value) in columns.iter().zip(stripped.split_whitespace()) {
                    let val = if name == "time" {
                        LogValue::Str(value.to_string())
                    } else if name == "iter" {
                        let n = value.parse::<i64>().map_err(|e| {
                            Error::Invalid(format!("invalid SCF iter {value:?}: {e}"))
                        })?;
                        LogValue::Int(n)
                    } else if value == "-" {
                        LogValue::None
                    } else {
                        let v = value.parse::<f64>().map_err(|e| {
                            Error::Invalid(format!("invalid SCF float {value:?}: {e}"))
                        })?;
                        LogValue::Float(v)
                    };
                    row.push((name.clone(), val));
                }
                map_get_or_insert_list(step, "scf_iterations").push(LogValue::Map(row));
            }
            "optimizer_evaluations" => {
                if columns.is_empty() {
                    let head = stripped.replace("time (HH:MM:SS)", "time");
                    columns = parse_header_columns(&head, true);
                    continue;
                }
                let mut row = LogMap::with_capacity(columns.len());
                for (name, value) in columns.iter().zip(stripped.split_whitespace()) {
                    let val = if name == "time" {
                        LogValue::Str(value.to_string())
                    } else if value == "-" {
                        LogValue::None
                    } else {
                        parse_typed_cell(value)
                    };
                    row.push((name.clone(), val));
                }
                map_get_or_insert_list(step, "optimizer_evaluations").push(LogValue::Map(row));
            }
            "iterations" => {
                if stripped.starts_with("operator_pool:") || stripped.starts_with('[') {
                    continue;
                }
                let raw_fields: Vec<&str> = stripped.split_whitespace().collect();
                if columns.is_empty() {
                    gradient_unit = if stripped.contains("|grad| (eV)") {
                        "eV".to_string()
                    } else {
                        "Ha".to_string()
                    };
                    for unit in ["eV", "Ha"] {
                        if stripped.contains(&format!("energy ({unit})")) {
                            energy_unit = unit.to_string();
                        }
                    }
                    columns = parse_header_columns(stripped, false);
                    continue;
                }
                if !raw_fields
                    .first()
                    .is_some_and(|f| !f.is_empty() && f.chars().all(|c| c.is_ascii_digit()))
                {
                    continue;
                }
                let mut joined = stripped.replace(&format!("{MARKED} "), &format!("{MARKER} "));
                if let Some(prefix) = joined.strip_suffix(MARKED) {
                    joined = format!("{prefix}{MARKER}");
                }
                let fields = split_ws_max(&joined, columns.len());
                let find = |col: &str| -> Option<&str> {
                    columns
                        .iter()
                        .zip(fields.iter())
                        .find(|(c, _)| c.as_str() == col)
                        .map(|(_, v)| *v)
                };
                let index = find("iter")
                    .and_then(|s| s.parse::<i64>().ok())
                    .ok_or_else(|| Error::Invalid("missing iteration index".into()))?;
                let grad_str = find("|grad|").unwrap_or("");
                let grad_val = parse_number(grad_str.trim_end_matches(MARKER));
                let max_gradient = match grad_val {
                    None => LogValue::None,
                    Some(g) => {
                        let factor = units::energy_factor(&gradient_unit)?;
                        LogValue::Float(EnergyConversion::ToHartree(factor).apply(g))
                    }
                };
                let de_str = find("dE").unwrap_or("");
                let delta_energy = parse_number(de_str.trim_end_matches(MARKER))
                    .map_or(LogValue::None, LogValue::Float);
                let energy = find("energy")
                    .and_then(parse_number)
                    .map_or(LogValue::None, LogValue::Float);
                let col_list: Vec<LogValue> = columns.iter().cloned().map(LogValue::Str).collect();
                let entry = vec![
                    ("index".to_string(), LogValue::Int(index)),
                    (
                        "selected_operator".to_string(),
                        LogValue::Str(find("operator").unwrap_or("").to_string()),
                    ),
                    (
                        "operator_kind".to_string(),
                        LogValue::Str(find("type").unwrap_or("").to_string()),
                    ),
                    (
                        "time".to_string(),
                        find("time").map_or(LogValue::None, |s| LogValue::Str(s.to_string())),
                    ),
                    ("energy".to_string(), energy),
                    ("delta_energy".to_string(), delta_energy),
                    (
                        "energy_met".to_string(),
                        LogValue::Bool(de_str.ends_with(MARKER)),
                    ),
                    (
                        "energy_unit".to_string(),
                        LogValue::Str(energy_unit.clone()),
                    ),
                    (
                        "expressivity_E".to_string(),
                        LogValue::Str(find("expr").unwrap_or("-").to_string()),
                    ),
                    ("max_gradient".to_string(), max_gradient),
                    (
                        "gradient_met".to_string(),
                        LogValue::Bool(grad_str.ends_with(MARKER)),
                    ),
                    (
                        "num_parameters".to_string(),
                        find("npar").map_or(LogValue::None, |s| LogValue::Str(s.to_string())),
                    ),
                    (
                        "cnot_count".to_string(),
                        LogValue::Str(find("cnot").unwrap_or("-").to_string()),
                    ),
                    (
                        "circuit_depth".to_string(),
                        LogValue::Str(find("depth").unwrap_or("-").to_string()),
                    ),
                    (
                        "one_qubit_gates".to_string(),
                        LogValue::Str(find("1q").unwrap_or("-").to_string()),
                    ),
                    (
                        "optimizer_steps".to_string(),
                        LogValue::Str(find("steps").unwrap_or("-").to_string()),
                    ),
                    (
                        "sigma".to_string(),
                        find("sigma")
                            .and_then(parse_number)
                            .map_or(LogValue::None, LogValue::Float),
                    ),
                    ("columns".to_string(), LogValue::List(col_list)),
                ];
                if let Some(LogValue::List(iters)) = map_get_mut(step, "iterations") {
                    iters.push(LogValue::Map(entry));
                }
            }
            _ => {}
        }
    }

    let mut result = new_step();
    if let Some(last) = steps.last() {
        map_merge(&mut result, last);
    }
    let step_values: Vec<LogValue> = steps.into_iter().map(LogValue::Map).collect();
    map_set(&mut result, "steps", LogValue::List(step_values));
    map_merge(&mut result, &relaxation);
    Ok(result)
}
