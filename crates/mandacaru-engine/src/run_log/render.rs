//! Block layout, table alignment and text renderers for the `output.txt` run-log protocol.
//!
//! Every function here returns plain un-terminated lines (`Vec<String>`); Python's `Logger`
//! owns only the file handles, stdout routing and per-path step registry.

use crate::format::{boolean, exponential, fixed, float, g, general};
use mandacaru_math::{
    derived,
    units::{self, EnergyConversion, Quantity},
    Result,
};

use super::{from_hartree, Fields, Table};

/// 72-character section divider rule.
pub const BANNER: &str = "========================================================================";
/// One level of indentation inside a block.
pub const INDENT: &str = "    ";
/// Widest register whose log lists the operator pool and the selected operator.
pub const DETAILED_LOG_MAX_QUBITS: usize = 20;
/// Marker written one space after a converged `|grad|` or `dE` cell.
pub const MARKER: &str = "*";
/// Marked slot (`" *"`).
pub const MARKED: &str = " *";
/// Unmarked slot (`"  "`), same width as [`MARKED`].
pub const UNMARKED: &str = "  ";
/// Maximum printed length of an operator/action label before falling back to its index.
pub const ITERATION_OPERATOR_MAX_CHARS: usize = 80;

fn indent_lines(lines: impl IntoIterator<Item = String>, level: usize) -> Vec<String> {
    let pad = INDENT.repeat(level);
    lines
        .into_iter()
        .map(|line| {
            if line.is_empty() {
                line
            } else {
                format!("{pad}{line}")
            }
        })
        .collect()
}

/// A signed number as printed, with a zero given a `+` (avoiding `-0.0000000000`).
pub fn signed_zero(text: &str) -> String {
    if text
        .trim_start_matches([' ', '+', '-'])
        .trim_matches(['0', '.'])
        .is_empty()
    {
        text.replace('-', "+")
    } else {
        text.to_string()
    }
}

fn signed_fixed(x: f64, decimals: usize) -> String {
    if x.is_nan() {
        "nan".into()
    } else if x.is_infinite() {
        if x > 0. { "+inf" } else { "-inf" }.into()
    } else {
        format!("{x:+.decimals$}")
    }
}

fn rjust(s: &str, width: usize) -> String {
    format!("{s:>width$}")
}

fn ljust(s: &str, width: usize) -> String {
    format!("{s:<width$}")
}

/// The `pbc:` value: one flag per lattice direction, plus what they mean.
pub fn pbc_text(pbc: Option<&[bool]>) -> String {
    let Some(raw) = pbc else {
        return "(not provided)".into();
    };
    let flags: Vec<bool> = if raw.len() == 1 {
        vec![raw[0]; 3]
    } else {
        raw.to_vec()
    };
    let names = ['a', 'b', 'c'];
    let cells = names
        .iter()
        .zip(flags.iter())
        .map(|(&name, &flag)| format!("{name}={}", boolean(flag)))
        .collect::<Vec<_>>()
        .join(" ");
    let periodic: Vec<String> = names
        .iter()
        .zip(flags.iter())
        .filter(|&(_, &flag)| flag)
        .map(|(&name, _)| name.to_string())
        .collect();
    if periodic.is_empty() {
        format!("{cells} (non-periodic)")
    } else {
        format!(
            "{cells} ({}-D, periodic along {})",
            periodic.len(),
            periodic.join(", ")
        )
    }
}

/// Initial magnetic moments, either collinear `(N,)` or vector `(N, 3)`.
#[derive(Clone, Debug)]
pub enum Magmoms {
    Collinear(Vec<f64>),
    Vectors(Vec<[f64; 3]>),
}

/// The `initial_magnetic_moments:` value: a Python-literal list in atom order.
pub fn magmom_text(magmoms: Option<&Magmoms>) -> String {
    match magmoms {
        None => "(not provided)".into(),
        Some(Magmoms::Collinear(values)) => {
            let items = values.iter().map(|&v| float(v)).collect::<Vec<_>>();
            format!("[{}]", items.join(", "))
        }
        Some(Magmoms::Vectors(vecs)) => {
            let items = vecs
                .iter()
                .map(|v| format!("[{}, {}, {}]", float(v[0]), float(v[1]), float(v[2])))
                .collect::<Vec<_>>();
            format!("[{}]", items.join(", "))
        }
    }
}

/// One `symbol x y z` row per atom, unindented.
pub fn geometry_rows(symbols: &[String], positions: &[[f64; 3]]) -> Vec<String> {
    symbols
        .iter()
        .zip(positions.iter())
        .map(|(sym, p)| {
            format!(
                "{:<3} {:>16} {:>16} {:>16}",
                sym,
                fixed(p[0], 10),
                fixed(p[1], 10),
                fixed(p[2], 10)
            )
        })
        .collect()
}

/// Inputs for rendering a `[SYSTEM]` block.
#[derive(Clone, Debug)]
pub struct SystemBlock<'a> {
    pub step: usize,
    pub title: &'a str,
    pub units: &'a str,
    pub symbols: Option<&'a [String]>,
    pub positions: Option<&'a [[f64; 3]]>,
    pub cell: Option<[[f64; 3]; 3]>,
    pub pbc: Option<&'a [bool]>,
    pub magmoms: Option<&'a Magmoms>,
    pub extra: &'a [(String, String)],
}

/// Render the `[SYSTEM]` block.
pub fn render_system(s: &SystemBlock<'_>) -> Result<Vec<String>> {
    let heading = if s.step <= 1 {
        s.title.to_string()
    } else {
        format!("{} -- geometry step {}", s.title, s.step)
    };
    let mut out = vec![
        BANNER.to_string(),
        format!("{INDENT}{heading}"),
        BANNER.to_string(),
        String::new(),
        "[SYSTEM]".to_string(),
    ];
    let mut body = vec![format!("step: {}", s.step)];
    for (k, v) in s.extra {
        body.push(format!("{k}: {v}"));
    }
    body.push(format!("units: {}", s.units));
    if let (Some(symbols), Some(positions)) = (s.symbols, s.positions) {
        body.push(format!("n_atoms: {}", symbols.len()));
        body.push("geometry:".to_string());
        out.extend(indent_lines(body, 1));
        out.extend(indent_lines(geometry_rows(symbols, positions), 2));
        body = Vec::new();
    } else {
        body.push("geometry: (not provided)".to_string());
    }

    if let Some(cell) = s.cell.filter(|c| c.iter().flatten().any(|&v| v != 0.0)) {
        body.push("cell_present: True".to_string());
        body.push("cell_vectors:".to_string());
        out.extend(indent_lines(body, 1));
        out.extend(indent_lines(cell_vector_lines(cell), 2));
        let [a, b, c, alpha, beta, gamma] = derived::cell_parameters(cell)?;
        body = vec![
            format!(
                "cell_lengths: a={} b={} c={}",
                fixed(a, 10),
                fixed(b, 10),
                fixed(c, 10)
            ),
            format!(
                "cell_angles: alpha={} beta={} gamma={}",
                fixed(alpha, 6),
                fixed(beta, 6),
                fixed(gamma, 6)
            ),
        ];
    } else {
        body.push("cell_present: False".to_string());
        body.push("cell_vectors: (non-periodic)".to_string());
    }
    body.push(format!("pbc: {}", pbc_text(s.pbc)));
    body.push(format!(
        "initial_magnetic_moments: {}",
        magmom_text(s.magmoms)
    ));
    out.extend(indent_lines(body, 1));
    out.push(String::new());
    Ok(out)
}

/// Render a block of keyed lines followed by aligned tables (`[BASIS]`, `[ACTIVE SPACE]`).
pub fn render_fields_and_tables(section: &str, fields: &Fields, tables: &[Table]) -> Vec<String> {
    let mut out = vec![format!("[{}]", section.trim_matches(&['[', ']'][..]))];
    let key_lines: Vec<String> = fields.iter().map(|(k, v)| format!("{k}: {v}")).collect();
    out.extend(indent_lines(key_lines, 1));
    for (name, rows) in tables {
        if rows.len() < 2 {
            continue;
        }
        let ncols = rows[0].len();
        let widths: Vec<usize> = (0..ncols)
            .map(|i| {
                rows.iter()
                    .map(|r| r.get(i).map_or(0, String::len))
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        out.extend(indent_lines([format!("{name}:")], 1));
        let mut tbl_lines = Vec::with_capacity(rows.len() + 1);
        for (idx, row) in rows.iter().enumerate() {
            let line = row
                .iter()
                .zip(widths.iter())
                .map(|(cell, &w)| ljust(cell, w))
                .collect::<Vec<_>>()
                .join("  ");
            tbl_lines.push(line.trim_end().to_string());
            if idx == 0 {
                let rule_len = widths.iter().sum::<usize>() + 2 * ncols.saturating_sub(1);
                tbl_lines.push("-".repeat(rule_len));
            }
        }
        out.extend(indent_lines(tbl_lines, 2));
    }
    out.push(String::new());
    out
}

/// Render `[ELECTRONS]` with the optional `operator_details` omission line.
pub fn render_electrons_block(
    fields: &Fields,
    n_qubits: Option<usize>,
    detailed: bool,
) -> Vec<String> {
    let mut out = vec!["[ELECTRONS]".to_string()];
    let mut body: Vec<String> = fields.iter().map(|(k, v)| format!("{k}: {v}")).collect();
    if !detailed {
        let q = n_qubits.map_or_else(|| "None".to_string(), |n| n.to_string());
        body.push(format!(
            "operator_details: omitted ({q} qubits > {DETAILED_LOG_MAX_QUBITS})"
        ));
    }
    out.extend(indent_lines(body, 1));
    out.push(String::new());
    out
}

/// Render a flat `[SECTION]` block, optionally framed with [`BANNER`] rules.
pub fn render_block(section: &str, fields: &Fields, framed: bool) -> Vec<String> {
    let mut out = Vec::new();
    if framed {
        out.push(BANNER.to_string());
    }
    out.push(format!("[{}]", section.trim_matches(&['[', ']'][..])));
    let body: Vec<String> = fields.iter().map(|(k, v)| format!("{k}: {v}")).collect();
    out.extend(indent_lines(body, 1));
    out.push(if framed {
        BANNER.to_string()
    } else {
        String::new()
    });
    out
}

/// Render an appended standalone block (`["", title, ...indented, BANNER]`).
pub fn render_append_block(title: &str, fields: &Fields) -> Vec<String> {
    let mut out = vec![String::new(), title.to_string()];
    let body: Vec<String> = fields.iter().map(|(k, v)| format!("{k}: {v}")).collect();
    out.extend(indent_lines(body, 1));
    out.push(BANNER.to_string());
    out
}

/// Inputs for rendering `[OPTIMIZATION SETUP]`.
#[derive(Clone, Debug)]
pub struct OptimizerSetupBlock<'a> {
    pub optimizer_method: &'a str,
    pub reference_energy: f64,
    pub energy_unit: &'a str,
    pub has_convergence: bool,
    pub convergence_gradient: Option<f64>,
    pub convergence_energy_ev: Option<f64>,
    pub max_iterations: Option<i64>,
    pub extra: &'a [(String, String)],
    pub gradient_method: Option<&'a str>,
    pub gradient_formula: Option<&'a str>,
    pub gradient_units: Option<&'a str>,
    pub lineage: &'a [(String, String)],
}

/// Render `[OPTIMIZATION SETUP]` and return `(lines, grad_threshold, de_threshold_in_unit)`.
pub fn render_optimizer_setup(
    s: &OptimizerSetupBlock<'_>,
) -> Result<(Vec<String>, Option<f64>, Option<f64>)> {
    let mut body = vec![format!("classical_optimizer: {}", s.optimizer_method)];
    if let Some(max_it) = s.max_iterations {
        body.push(format!("max_iterations: {max_it}"));
    }
    let mut grad_threshold = None;
    let mut de_threshold = None;
    if s.has_convergence {
        let mut used = Vec::new();
        if s.convergence_gradient.is_some() {
            used.push("gradient");
        }
        if s.convergence_energy_ev.is_some() {
            used.push("energy");
        }
        let suffix = if used.len() > 1 {
            " (both required)"
        } else {
            ""
        };
        body.push(format!("convergence: {}{suffix}", used.join(" and ")));
        grad_threshold = s.convergence_gradient;
        de_threshold = match s.convergence_energy_ev {
            None => None,
            Some(ev) => {
                let ha = EnergyConversion::ToHartree(units::energy_factor("eV")?).apply(ev);
                Some(from_hartree(ha, s.energy_unit)?)
            }
        };
        let mut marked = Vec::new();
        if grad_threshold.is_some() {
            marked.push("|grad|");
        }
        if de_threshold.is_some() {
            marked.push("dE");
        }
        body.push(format!(
            "convergence_marker: {MARKER} after a {} that meets its threshold",
            marked.join(" or ")
        ));
    }
    if let Some(m) = s.gradient_method {
        body.push(format!("gradient_method: {m}"));
    }
    if let Some(f) = s.gradient_formula {
        body.push(format!("gradient_formula: {f}"));
    }
    if let Some(gt) = grad_threshold {
        body.push(format!("convergence_gradient: {}", g(gt)));
    }
    if let Some(u) = s.gradient_units {
        body.push(format!("gradient_units: {u}"));
    }
    for (k, v) in s.extra {
        body.push(format!("{k}: {v}"));
    }
    body.push(format!("energy_unit: {}", s.energy_unit));
    if let Some(de) = de_threshold {
        body.push(format!("convergence_energy_{}: {}", s.energy_unit, g(de)));
    }
    body.push(format!(
        "reference_energy_{}: {}",
        s.energy_unit,
        fixed(s.reference_energy, 10)
    ));
    for (k, v) in s.lineage {
        body.push(format!("{k}: {v}"));
    }
    let mut out = vec!["[OPTIMIZATION SETUP]".to_string()];
    out.extend(indent_lines(body, 1));
    out.push(String::new());
    Ok((out, grad_threshold, de_threshold))
}

const ITERATION_COLUMNS: &[(&str, &str, usize)] = &[
    ("iter", "iter", 4),
    ("time", "time (HH:MM:SS)", 8),
    ("energy", "energy", 18),
    ("sigma", "sigma", 12),
    ("expr", "expr", 10),
    ("dE", "dE", 15),
    ("grad", "|grad| (eV)", 13),
    ("steps", "steps", 7),
    ("1q", "1q", 7),
    ("cnot", "cnot", 7),
    ("depth", "depth", 7),
    ("operator", "operator", 0),
];

fn iteration_label(key: &str, heading: &str, energy_unit: &str) -> String {
    if matches!(key, "energy" | "sigma" | "dE") {
        format!("{heading} ({energy_unit})")
    } else {
        heading.to_string()
    }
}

/// Render the `[ITERATIONS]` section marker, heading and rule.
pub fn render_iteration_heading(
    energy_unit: &str,
    has_expr: bool,
    has_sigma: bool,
    grad_threshold: Option<f64>,
    de_threshold: Option<f64>,
) -> Vec<String> {
    let mut cells = Vec::new();
    for &(key, heading, width) in ITERATION_COLUMNS {
        if (key == "expr" && !has_expr) || (key == "sigma" && !has_sigma) {
            continue;
        }
        let label = iteration_label(key, heading, energy_unit);
        let mut cell = if key == "operator" {
            label
        } else {
            rjust(&label, width.max(label.len()))
        };
        if (key == "grad" && grad_threshold.is_some()) || (key == "dE" && de_threshold.is_some()) {
            cell.push_str(UNMARKED);
        }
        cells.push(cell);
    }
    let heading = cells.join("    ").trim_end().to_string();
    let rule = "-".repeat(heading.len());
    let mut out = vec!["[ITERATIONS]".to_string()];
    out.extend(indent_lines([heading, rule], 1));
    out
}

/// Inputs for rendering one `[ITERATIONS]` row (plus optional `operator_pool:` listing).
#[derive(Clone, Debug)]
pub struct IterationRowInput<'a> {
    pub iteration: i64,
    pub clock_time: &'a str,
    pub energy: f64,
    pub previous_energy: Option<f64>,
    pub selected_gradient_ha: f64,
    pub grad_threshold: Option<f64>,
    pub de_threshold: Option<f64>,
    pub energy_unit: &'a str,
    pub has_expr: bool,
    pub has_sigma: bool,
    pub expressivity: Option<f64>,
    pub energy_error: Option<f64>,
    pub optimizer_steps: Option<i64>,
    pub cnot_count: Option<i64>,
    pub depth: Option<i64>,
    pub num_1q_gates: Option<i64>,
    pub operator_label: &'a str,
    pub detailed: bool,
    pub fallback_pool_index: usize,
    pub log_pool: bool,
    pub pool_entries: &'a [(String, f64)],
    pub selected_index: usize,
}

/// Render one `[ITERATIONS]` row (and optional `operator_pool:` lines).
pub fn render_iteration_row(input: &IterationRowInput<'_>) -> Result<Vec<String>> {
    let operator = if !input.detailed {
        "(omitted)".to_string()
    } else if input.operator_label.chars().count() > ITERATION_OPERATOR_MAX_CHARS
        || input.operator_label.chars().any(char::is_control)
    {
        format!("pool[{}]", input.fallback_pool_index)
    } else {
        input.operator_label.to_string()
    };

    let row = derived::iteration_values(
        input.energy,
        input.previous_energy,
        input.selected_gradient_ha,
        input.grad_threshold,
        input.de_threshold,
    )?;

    let count = |v: Option<i64>| v.map_or_else(|| "-".to_string(), |n| n.to_string());
    let mut cells = Vec::new();
    for &(key, heading, width) in ITERATION_COLUMNS {
        if (key == "expr" && !input.has_expr) || (key == "sigma" && !input.has_sigma) {
            continue;
        }
        let label = iteration_label(key, heading, input.energy_unit);
        let w = width.max(label.len());
        let mut cell = match key {
            "iter" => rjust(&input.iteration.to_string(), w),
            "time" => rjust(input.clock_time, w),
            "energy" => rjust(&fixed(input.energy, 10), w),
            "sigma" => match input.energy_error {
                Some(e) => rjust(&exponential(e, 6), w),
                None => rjust("-", w),
            },
            "expr" => match input.expressivity {
                Some(e) => rjust(&fixed(e, 6), w),
                None => rjust("-", w),
            },
            "dE" => match row.delta {
                Some(d) => signed_zero(&rjust(&signed_fixed(d, 10), w)),
                None => rjust("-", w),
            },
            "grad" => rjust(&fixed(row.gradient_ev, 6), w),
            "steps" => rjust(&count(input.optimizer_steps), w),
            "1q" => rjust(&count(input.num_1q_gates), w),
            "cnot" => rjust(&count(input.cnot_count), w),
            "depth" => rjust(&count(input.depth), w),
            "operator" => operator.clone(),
            _ => String::new(),
        };
        let met = match key {
            "grad" => row.gradient_met,
            "dE" => row.energy_met,
            _ => None,
        };
        if let Some(is_met) = met {
            cell.push_str(if is_met { MARKED } else { UNMARKED });
        }
        cells.push(cell);
    }

    let mut out = indent_lines([cells.join("    ").trim_end().to_string()], 1);
    if input.log_pool {
        out.extend(indent_lines(["operator_pool:".to_string()], 1));
        let pool_lines: Vec<String> = input
            .pool_entries
            .iter()
            .enumerate()
            .map(|(i, (lbl, gval))| {
                let marker = if i == input.selected_index {
                    " (selected)"
                } else {
                    ""
                };
                format!(
                    "[{i:3}] {lbl}  |grad|={}{marker}",
                    exponential(gval.abs(), 6)
                )
            })
            .collect();
        out.extend(indent_lines(pool_lines, 2));
    }
    Ok(out)
}

/// The `[MARKOV CHAIN]` columns: key, heading and least width. A row fits in 100 characters with
/// its indent (a five-digit step, `ln(a)` of -155.899 and `replace@19` measured 93): the edit
/// is the `action` alone (its move is the word before `@`), and the temperature, which the
/// schedule of `[OPTIMIZATION SETUP]` fixes for every step, is not repeated on each row.
const CHAIN_COLUMNS: &[(&str, &str, usize)] = &[
    ("step", "step", 5),
    ("time", "time", 8),
    ("L", "L", 3),
    ("energy", "energy", 12),
    ("dE", "dE", 10),
    ("current", "current", 12),
    ("lna", "ln(a)", 8),
    ("acc", "acc", 3),
    ("action", "action", 0),
];

/// The gap between two `[MARKOV CHAIN]` columns.
const CHAIN_GAP: &str = "  ";

fn chain_label(key: &str, heading: &str, energy_unit: &str) -> String {
    if matches!(key, "energy" | "dE" | "current") {
        format!("{heading} ({energy_unit})")
    } else {
        heading.to_string()
    }
}

/// Render the `[MARKOV CHAIN]` section marker, heading and rule.
pub fn render_chain_heading(energy_unit: &str) -> Vec<String> {
    let cells: Vec<String> = CHAIN_COLUMNS
        .iter()
        .map(|&(key, head, width)| {
            let label = chain_label(key, head, energy_unit);
            if key == "action" {
                label
            } else {
                rjust(&label, width.max(label.len()))
            }
        })
        .collect();
    let heading = cells.join(CHAIN_GAP).trim_end().to_string();
    let rule = "-".repeat(heading.len());
    let mut out = vec!["[MARKOV CHAIN]".to_string()];
    out.extend(indent_lines([heading, rule], 1));
    out
}

/// Inputs for rendering one `[MARKOV CHAIN]` row.
#[derive(Clone, Debug)]
pub struct ChainStepInput<'a> {
    pub step: i64,
    pub clock_time: &'a str,
    pub length: i64,
    pub energy: f64,
    pub delta_energy: f64,
    pub current_energy: f64,
    pub log_acceptance: f64,
    pub accepted: bool,
    pub energy_unit: &'a str,
    pub action: &'a str,
}

/// Render one `[MARKOV CHAIN]` row.
pub fn render_chain_row(input: &ChainStepInput<'_>) -> Vec<String> {
    let action = if input.action.chars().count() > ITERATION_OPERATOR_MAX_CHARS
        || input.action.chars().any(char::is_control)
    {
        format!("step[{}]", input.step)
    } else {
        input.action.to_string()
    };
    let de_str = signed_zero(&signed_fixed(input.delta_energy, 6));
    let cells: Vec<String> = CHAIN_COLUMNS
        .iter()
        .map(|&(key, head, width)| {
            let w = width.max(chain_label(key, head, input.energy_unit).len());
            match key {
                "step" => rjust(&input.step.to_string(), w),
                "time" => rjust(input.clock_time, w),
                "L" => rjust(&input.length.to_string(), w),
                "energy" => rjust(&fixed(input.energy, 6), w),
                "dE" => rjust(&de_str, w),
                "current" => rjust(&fixed(input.current_energy, 6), w),
                "lna" => rjust(&signed_fixed(input.log_acceptance, 3), w),
                "acc" => rjust(if input.accepted { "yes" } else { "no" }, w),
                "action" => action.clone(),
                _ => String::new(),
            }
        })
        .collect();
    indent_lines([cells.join(CHAIN_GAP).trim_end().to_string()], 1)
}

/// The section marker of a step's live rows ([`render_live_banner`]).
pub const LIVE_SECTION: &str = "[LIVE PROGRESS]";
/// The section marker of the reason a step stopped ([`render_live_stop`]).
pub const STOPPED_SECTION: &str = "[STOPPED]";
/// The section marker of a fixed ansatz's optimizer evaluations ([`render_evaluation_heading`]).
pub const EVALUATIONS_SECTION: &str = "[OPTIMIZER EVALUATIONS]";

/// The lines that open a running step's live rows: the solvers' tables as each row completes,
/// replaced by the step's record when it ends.
pub fn render_live_banner() -> Vec<String> {
    let mut out = vec![LIVE_SECTION.to_string()];
    out.extend(indent_lines(
        [
            "the running step's rows, written as each iteration completes; when the step ends its \
             record follows (in a file, it replaces them)"
                .to_string(),
        ],
        1,
    ));
    out.push(String::new());
    out
}

/// The lines that end the live rows of a step that stopped: the reason, after which the rows stay.
pub fn render_live_stop(reason: &str) -> Vec<String> {
    let reason: String = reason
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let mut out = vec![STOPPED_SECTION.to_string()];
    out.extend(indent_lines([format!("reason: {reason}")], 1));
    out
}

/// The `[OPTIMIZER EVALUATIONS]` marker, heading and rule of a fixed ansatz's live rows.
pub fn render_evaluation_heading(energy_unit: &str) -> Vec<String> {
    let heading = format!(
        "{}  {}  {}  {}",
        rjust("eval", 6),
        rjust("time", 8),
        rjust(&format!("energy ({energy_unit})"), 18),
        rjust(&format!("lowest ({energy_unit})"), 18)
    );
    let rule = "-".repeat(heading.len());
    let mut out = vec![EVALUATIONS_SECTION.to_string()];
    out.extend(indent_lines([heading, rule], 1));
    out
}

/// One `[OPTIMIZER EVALUATIONS]` row: the evaluation, its clock time, its energy and the lowest
/// energy evaluated so far.
pub fn render_evaluation_row(
    evaluation: i64,
    clock_time: &str,
    energy: f64,
    lowest: f64,
    energy_unit: &str,
) -> Vec<String> {
    let energy_width = 18.max(format!("energy ({energy_unit})").len());
    let lowest_width = 18.max(format!("lowest ({energy_unit})").len());
    indent_lines(
        [format!(
            "{}  {}  {}  {}",
            rjust(&evaluation.to_string(), 6),
            rjust(clock_time, 8),
            rjust(&fixed(energy, 10), energy_width),
            rjust(&fixed(lowest, 10), lowest_width)
        )],
        1,
    )
}

/// Inputs for rendering `[VARIATIONAL QUANTUM SUMMARY]`.
#[derive(Clone, Debug)]
pub struct SummaryBlock<'a> {
    pub converged: Option<bool>,
    pub optimal_energy: f64,
    pub num_operators: Option<i64>,
    pub energy_unit: &'a str,
    pub correlation_energy: Option<f64>,
    pub num_parameters: Option<i64>,
    pub final_max_gradient: Option<f64>,
    pub grad_threshold: Option<f64>,
    pub expressivity: Option<f64>,
    pub num_evaluations: Option<i64>,
    pub optimizer_steps: Option<i64>,
    pub cnot_count: Option<i64>,
    pub circuit_depth: Option<i64>,
    pub one_qubit_gates: Option<i64>,
    pub total_gates: Option<i64>,
    pub extra: &'a [(String, String)],
    pub energy_error: Option<f64>,
    pub energy_error_reason: Option<&'a str>,
}

/// Render `[VARIATIONAL QUANTUM SUMMARY]`.
pub fn render_summary(s: &SummaryBlock<'_>) -> Vec<String> {
    let mut body = Vec::new();
    if let Some(conv) = s.converged {
        body.push(format!("converged: {}", boolean(conv)));
    }
    body.push(format!(
        "optimal_energy_{}: {}",
        s.energy_unit,
        fixed(s.optimal_energy, 10)
    ));
    if let Some(err) = s.energy_error {
        body.push(format!(
            "energy_standard_error_{}: {}",
            s.energy_unit,
            exponential(err, 6)
        ));
    } else if let Some(reason) = s.energy_error_reason {
        body.push(format!("energy_standard_error_{}: {reason}", s.energy_unit));
    }
    if let Some(corr) = s.correlation_energy {
        body.push(format!(
            "correlation_energy_{}: {}",
            s.energy_unit,
            fixed(corr, 10)
        ));
    }
    if let Some(n) = s.num_operators {
        body.push(format!("num_operators: {n}"));
    }
    if let Some(n) = s.num_parameters {
        body.push(format!("num_parameters: {n}"));
    }
    if let Some(e) = s.expressivity {
        body.push(format!("final_expressivity_E: {}", fixed(e, 6)));
    }
    if let Some(gval) = s.final_max_gradient {
        let met = gval.is_finite()
            && derived::iteration_values(0.0, None, gval, s.grad_threshold, None)
                .ok()
                .and_then(|r| r.gradient_met)
                == Some(true);
        body.push(format!(
            "final_max_gradient: {}{}",
            exponential(gval, 6),
            if met { MARKED } else { "" }
        ));
    }
    if let Some(n) = s.num_evaluations {
        body.push(format!("cost_evaluations: {n}"));
    }
    if let Some(n) = s.optimizer_steps {
        body.push(format!("optimizer_steps: {n}"));
    }
    if let Some(cnot) = s.cnot_count {
        body.push(format!("cnot_count: {cnot}"));
        if let Some(depth) = s.circuit_depth {
            body.push(format!("circuit_depth: {depth}"));
        }
        if let Some(total) = s.total_gates {
            let g1 = s
                .one_qubit_gates
                .map_or_else(|| "None".to_string(), |n| n.to_string());
            body.push(format!("one_qubit_gates: {g1}"));
            body.push(format!("total_gates: {total}"));
        }
    }
    for (k, v) in s.extra {
        body.push(format!("{k}: {v}"));
    }
    let mut out = vec![
        BANNER.to_string(),
        "[VARIATIONAL QUANTUM SUMMARY]".to_string(),
    ];
    out.extend(indent_lines(body, 1));
    out.push(BANNER.to_string());
    out
}

/// Render the `[SCF ITERATIONS]` header and rule, returning `(lines, column_widths)`.
pub fn render_scf_heading(
    energy_unit: &str,
    spin: bool,
    energy_name: &str,
    timed: bool,
) -> (Vec<String>, Vec<usize>) {
    let mut cols: Vec<(String, usize)> = vec![("iter".to_string(), 5)];
    if timed {
        cols.push(("time (HH:MM:SS)".to_string(), 14));
    }
    cols.push((format!("{energy_name} ({energy_unit})"), 20));
    cols.push((format!("dE ({energy_unit})"), 18));
    cols.push(("residual".to_string(), 12));
    if spin {
        cols.push(("moment (muB)".to_string(), 11));
    }
    let widths: Vec<usize> = cols.iter().map(|(n, w)| (*w).max(n.len())).collect();
    let heading = cols
        .iter()
        .zip(widths.iter())
        .map(|((n, _), &w)| rjust(n, w))
        .collect::<Vec<_>>()
        .join("    ");
    let rule = "-".repeat(heading.len());
    let mut out = vec!["[SCF ITERATIONS]".to_string()];
    out.extend(indent_lines([heading, rule], 1));
    (out, widths)
}

/// Render one `[SCF ITERATIONS]` row using the widths returned by [`render_scf_heading`].
pub fn render_scf_row(
    widths: &[usize],
    iteration: i64,
    clock_time: Option<&str>,
    energy: f64,
    delta: Option<f64>,
    residual: f64,
    moment: Option<f64>,
) -> Vec<String> {
    let mut cells = vec![iteration.to_string()];
    if let Some(t) = clock_time {
        cells.push(t.to_string());
    }
    cells.push(fixed(energy, 10));
    cells.push(delta.map_or_else(|| "-".to_string(), |d| signed_fixed(d, 10)));
    cells.push(exponential(residual, 3));
    if let Some(m) = moment {
        cells.push(fixed(m, 6));
    }
    let line = cells
        .iter()
        .zip(widths.iter())
        .map(|(v, &w)| rjust(v, w))
        .collect::<Vec<_>>()
        .join("    ");
    indent_lines([line], 1)
}

fn force_table(symbols: &[String], vectors: &[[f64; 3]], magnitude: &str) -> Result<Vec<String>> {
    let heading = format!(
        "{:>5} {:<6} {:>16} {:>16} {:>16} {:>14}",
        "atom", "symbol", "x", "y", "z", magnitude
    );
    let mut rows = vec!["-".repeat(heading.len())];
    rows.insert(0, heading);
    let summary = derived::force_summary(vectors)?;
    for (idx, ((sym, vec), &norm)) in symbols
        .iter()
        .zip(vectors.iter())
        .zip(summary.norms.iter())
        .enumerate()
    {
        rows.push(format!(
            "{:5} {:<6} {:>16} {:>16} {:>16} {:>14}",
            idx + 1,
            sym,
            fixed(vec[0], 8),
            fixed(vec[1], 8),
            fixed(vec[2], 8),
            fixed(norm, 8)
        ));
    }
    Ok(rows)
}

/// Inputs for rendering a `[FORCES]` block.
#[derive(Clone, Debug)]
pub struct ForcesBlock<'a> {
    pub symbols: &'a [String],
    pub forces: &'a [[f64; 3]],
    pub hellmann_feynman: Option<&'a [[f64; 3]]>,
    pub pulay: Option<&'a [[f64; 3]]>,
    pub unprojected: Option<&'a [[f64; 3]]>,
    pub units: &'a str,
    pub extra: &'a [(String, String)],
    pub step: Option<i64>,
    pub convention: Option<&'a str>,
}

/// Render a `[FORCES]` block.
pub fn render_forces(f: &ForcesBlock<'_>) -> Result<Vec<String>> {
    let mut keys = Vec::new();
    if let Some(step) = f.step {
        keys.push(format!("step: {step}"));
    }
    keys.push(format!("units: {}", f.units));
    for (k, v) in f.extra {
        keys.push(format!("{k}: {v}"));
    }

    let mut out = vec![String::new(), "[FORCES]".to_string()];
    out.extend(indent_lines(keys, 1));
    out.extend(indent_lines(["forces:".to_string()], 1));
    out.extend(indent_lines(force_table(f.symbols, f.forces, "|F|")?, 2));
    if let Some(unproj) = f.unprojected {
        out.extend(indent_lines(["forces_unprojected:".to_string()], 1));
        out.extend(indent_lines(force_table(f.symbols, unproj, "|F|")?, 2));
    }
    if let Some(hf) = f.hellmann_feynman {
        out.extend(indent_lines(["hellmann_feynman:".to_string()], 1));
        out.extend(indent_lines(force_table(f.symbols, hf, "|dE/dR|")?, 2));
    }
    if let Some(pulay) = f.pulay {
        out.extend(indent_lines(["pulay:".to_string()], 1));
        out.extend(indent_lines(force_table(f.symbols, pulay, "|dE/dR|")?, 2));
    }

    let summary = derived::force_summary(f.forces)?;
    let mut norm_keys = vec![
        format!("max_force: {}", fixed(summary.max, 8)),
        format!("rms_force: {}", fixed(summary.rms, 8)),
    ];
    if f.forces.len() > 1 {
        norm_keys.push(format!("net_force: {}", fixed(summary.net, 8)));
    }
    out.extend(indent_lines(norm_keys, 1));
    out.push(BANNER.to_string());
    Ok(out)
}

/// A typed value in `[PERFORMANCE]` (`resources` / `extra`).
#[derive(Clone, Debug)]
pub enum PerfValue {
    None,
    Float(f64),
    Text(String),
}

fn performance_value(key: &str, value: &PerfValue) -> String {
    match value {
        PerfValue::None => "n/a".into(),
        PerfValue::Float(v) => {
            if v.is_nan() {
                "n/a".into()
            } else if key.ends_with("_MiB") {
                fixed(*v, 1)
            } else if key.ends_with("_s") {
                fixed(*v, 4)
            } else {
                g(*v)
            }
        }
        PerfValue::Text(s) => s.clone(),
    }
}

/// The heading of the table of native stages in `[PERFORMANCE]` (the parser reads it by its
/// first words).
const NATIVE_STAGES_HEADER: &str = "native stages (exclusive wall-clock seconds):";

fn printed_seconds(seconds: f64) -> f64 {
    fixed(seconds, 4).parse::<f64>().unwrap_or(seconds)
}

/// Render a `[PERFORMANCE]` block. `native_stages` are the exclusive seconds of the phases the
/// native engine timed during the call (a breakdown of the time, not an addition to the sum of
/// the `stages`, which hold them).
pub fn render_performance(
    stages: &[(String, f64)],
    native_stages: &[(String, f64)],
    wall_time_s: Option<f64>,
    resources: &[(String, PerfValue)],
    step: Option<i64>,
    extra: &[(String, PerfValue)],
) -> Vec<String> {
    let mut out = vec![String::new(), "[PERFORMANCE]".to_string()];
    if let Some(s) = step {
        out.extend(indent_lines([format!("step: {s}")], 1));
    }
    if !stages.is_empty() {
        let width = stages
            .iter()
            .map(|(n, _)| n.len())
            .max()
            .unwrap_or(0)
            .max("sum of timed stages".len());
        let printed: Vec<(&str, f64)> = stages
            .iter()
            .map(|(n, s)| (n.as_str(), printed_seconds(*s)))
            .collect();
        let mut rows: Vec<String> = printed
            .iter()
            .map(|(n, s)| format!("{:<width$} {:>12}", n, fixed(*s, 4)))
            .collect();
        let total = printed_seconds(printed.iter().map(|(_, s)| *s).sum());
        rows.push("-".repeat(width + 13));
        rows.push(format!(
            "{:<width$} {:>12}",
            "sum of timed stages",
            fixed(total, 4)
        ));
        out.extend(indent_lines(
            ["stages (wall-clock seconds):".to_string()],
            1,
        ));
        out.extend(indent_lines(rows, 2));
        if let Some(wt) = wall_time_s {
            out.extend(indent_lines(
                [format!(
                    "untimed_s: {}",
                    fixed(printed_seconds(wt) - total, 4)
                )],
                1,
            ));
        }
    }
    if !native_stages.is_empty() {
        let width = native_stages
            .iter()
            .map(|(n, _)| n.len())
            .max()
            .unwrap_or(0);
        let rows: Vec<String> = native_stages
            .iter()
            .map(|(n, s)| format!("{:<width$} {:>12}", n, fixed(*s, 4)))
            .collect();
        out.extend(indent_lines([NATIVE_STAGES_HEADER.to_string()], 1));
        out.extend(indent_lines(rows, 2));
    }
    if let Some(wt) = wall_time_s {
        out.extend(indent_lines([format!("wall_time_s: {}", fixed(wt, 4))], 1));
    }
    let mut remaining_extra = Vec::new();
    for (k, v) in extra {
        if k == "solver_wall_time_s" {
            out.extend(indent_lines(
                [format!("solver_wall_time_s: {}", performance_value(k, v))],
                1,
            ));
        } else {
            remaining_extra.push((k, v));
        }
    }
    if !resources.is_empty() {
        let lines: Vec<String> = resources
            .iter()
            .map(|(k, v)| format!("{k}: {}", performance_value(k, v)))
            .collect();
        out.extend(indent_lines(lines, 1));
    }
    if !remaining_extra.is_empty() {
        let lines: Vec<String> = remaining_extra
            .iter()
            .map(|(k, v)| format!("{k}: {}", performance_value(k, v)))
            .collect();
        out.extend(indent_lines(lines, 1));
    }
    out.push(BANNER.to_string());
    out
}

/// One step in a geometry optimization trajectory.
#[derive(Clone, Debug)]
pub struct OptStep {
    pub energy: f64,
    pub max_force: f64,
    pub net_force: f64,
    pub wall_time_s: Option<f64>,
    pub com: Option<Vec<f64>>,
}

/// Format the three unit cell vectors `a1`, `a2`, `a3` cleanly matching `[SYSTEM]`.
fn cell_vector_lines(cell: [[f64; 3]; 3]) -> Vec<String> {
    cell.iter()
        .enumerate()
        .map(|(i, v)| {
            format!(
                "a{} = [{:>14} {:>14} {:>14}]",
                i + 1,
                fixed(v[0], 10),
                fixed(v[1], 10),
                fixed(v[2], 10)
            )
        })
        .collect()
}

/// Inputs for rendering `[GEOMETRY OPTIMIZATION SUMMARY]` and `[RELAXATION COMPLETE]`.
#[derive(Clone, Debug)]
pub struct OptSummaryBlock<'a> {
    pub history: &'a [OptStep],
    pub symbols: Option<&'a [String]>,
    pub positions: Option<&'a [[f64; 3]]>,
    pub cell: Option<[[f64; 3]; 3]>,
    pub units: &'a str,
    pub energy_unit: &'a str,
    pub fmax: Option<f64>,
    pub converged: Option<bool>,
    pub status: Option<&'a str>,
    pub extra: &'a [(String, String)],
}

/// Render `[GEOMETRY OPTIMIZATION SUMMARY]` and `[RELAXATION COMPLETE]`.
pub fn render_optimization_summary(s: &OptSummaryBlock<'_>) -> Result<Vec<String>> {
    let (Some(first), Some(last)) = (s.history.first(), s.history.last()) else {
        return Ok(Vec::new());
    };
    let steps = s.history.len();
    let delta_e = derived::difference_to_user(last.energy, first.energy, Quantity::Energy, true)?;

    let mut keys: Fields = vec![
        ("geometry_steps".into(), steps.to_string()),
        ("units".into(), s.units.to_string()),
        (
            format!("initial_energy_{}", s.energy_unit),
            fixed(first.energy, 10),
        ),
        (
            format!("final_energy_{}", s.energy_unit),
            fixed(last.energy, 10),
        ),
        (
            format!("energy_change_{}", s.energy_unit),
            signed_fixed(delta_e, 10),
        ),
        ("initial_max_force".into(), fixed(first.max_force, 8)),
        ("final_max_force".into(), fixed(last.max_force, 8)),
        ("final_net_force".into(), fixed(last.net_force, 8)),
    ];
    if let (Some(c0), Some(c1)) = (&first.com, &last.com) {
        let drift = derived::distance(c1, c0)?;
        keys.push(("center_of_mass_drift".into(), fixed(drift, 8)));
    }
    let wall_times: Vec<f64> = s
        .history
        .iter()
        .map(|h| h.wall_time_s.unwrap_or(0.0))
        .collect();
    let total = derived::total(&wall_times);
    if total != 0.0 {
        keys.push(("total_wall_time_s".into(), fixed(total, 4)));
    }
    for (k, v) in s.extra {
        if let Some((_, slot)) = keys.iter_mut().find(|(ek, _)| ek == k) {
            *slot = v.clone();
        } else {
            keys.push((k.clone(), v.clone()));
        }
    }

    let mut out = vec![String::new(), "[GEOMETRY OPTIMIZATION SUMMARY]".to_string()];
    out.extend(indent_lines(
        keys.iter().map(|(k, v)| format!("{k}: {v}")),
        1,
    ));

    let e_head = format!("energy ({})", s.energy_unit);
    let heading = format!(
        "{:>5} {:>20} {:>16} {:>16}",
        "step", e_head, "max force", "net force"
    );
    let mut rows = vec!["-".repeat(heading.len())];
    rows.insert(0, heading);
    for (idx, entry) in s.history.iter().enumerate() {
        rows.push(format!(
            "{:5} {:>20} {:>16} {:>16}",
            idx + 1,
            fixed(entry.energy, 10),
            fixed(entry.max_force, 8),
            fixed(entry.net_force, 8)
        ));
    }
    out.extend(indent_lines(["convergence:".to_string()], 1));
    out.extend(indent_lines(rows, 2));

    if let (Some(symbols), Some(positions)) = (s.symbols, s.positions) {
        out.extend(indent_lines(["relaxed_geometry:".to_string()], 1));
        out.extend(indent_lines(geometry_rows(symbols, positions), 2));
    }
    if let Some(cell) = s.cell.filter(|c| c.iter().flatten().any(|&v| v != 0.0)) {
        out.extend(indent_lines(["cell_vectors:".to_string()], 1));
        out.extend(indent_lines(cell_vector_lines(cell), 2));
    }
    out.push(BANNER.to_string());

    let threshold = s
        .fmax
        .map_or_else(String::new, |fm| format!(", threshold {}", fixed(fm, 6)));
    let status = match s.status {
        Some(st) => st.to_string(),
        None => match (s.converged, s.fmax) {
            (Some(conv), _) => {
                let verdict = if conv { "converged" } else { "NOT converged" };
                format!(
                    "{verdict} after {steps} geometry steps (max force {}{threshold} eV/Angstrom)",
                    fixed(last.max_force, 6)
                )
            }
            (None, Some(fm)) => {
                let ok = derived::at_most(last.max_force, fm);
                let verdict = if ok { "converged" } else { "NOT converged" };
                let op = if ok { "<=" } else { ">" };
                format!(
                    "{verdict} after {steps} geometry steps (max force {} {op} {} eV/Angstrom)",
                    fixed(last.max_force, 6),
                    fixed(fm, 6)
                )
            }
            (None, None) => format!(
                "finished after {steps} geometry steps (final max force {} eV/Angstrom)",
                fixed(last.max_force, 6)
            ),
        },
    };
    let conv_flag = match (s.converged, s.fmax) {
        (Some(conv), _) => Some(conv),
        (None, Some(fm)) => Some(derived::at_most(last.max_force, fm)),
        (None, None) => None,
    };
    let mut complete_fields = vec![format!("status: {status}")];
    if let Some(conv) = conv_flag {
        complete_fields.push(format!("converged: {conv}"));
    }
    complete_fields.extend([
        format!("geometry_steps: {steps}"),
        format!("final_energy_{}: {}", s.energy_unit, fixed(last.energy, 10)),
        format!(
            "energy_change_{}: {}",
            s.energy_unit,
            signed_fixed(delta_e, 10)
        ),
        format!("final_max_force: {}", fixed(last.max_force, 8)),
        format!("final_net_force: {}", fixed(last.net_force, 8)),
    ]);
    if total != 0.0 {
        complete_fields.push(format!("total_wall_time_s: {}", fixed(total, 4)));
    }
    out.push(String::new());
    out.push("[RELAXATION COMPLETE]".to_string());
    out.extend(indent_lines(complete_fields, 1));
    out.push(BANNER.to_string());
    Ok(out)
}

/// Render left-aligned headings and right-aligned cells with fixed widths.
pub fn ascii_table(headers: &[&str], rows: &[Vec<String>]) -> Vec<String> {
    let widths: Vec<usize> = headers
        .iter()
        .enumerate()
        .map(|(i, h)| {
            rows.iter()
                .map(|r| r.get(i).map_or(0, String::len))
                .max()
                .unwrap_or(0)
                .max(h.len())
        })
        .collect();
    let heading = headers
        .iter()
        .zip(widths.iter())
        .map(|(h, &w)| ljust(h, w))
        .collect::<Vec<_>>()
        .join("  ");
    let mut out = Vec::with_capacity(rows.len() + 2);
    out.push(heading.clone());
    out.push("-".repeat(heading.len()));
    for row in rows {
        let line = row
            .iter()
            .zip(widths.iter())
            .map(|(c, &w)| rjust(c, w))
            .collect::<Vec<_>>()
            .join("  ");
        out.push(line);
    }
    out
}

mod workflows;
pub use workflows::*;
