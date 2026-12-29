//! The rows of a running step, rendered as each iteration completes.
//!
//! The solvers report every completed SCF iteration, optimizer evaluation, ADAPT growth step and
//! Markov-chain proposal through [`mandacaru_math::Context::report`]. [`LiveLog`] turns each
//! [`Progress`] row directly into the canonical log blocks and tables — with timestamps, without
//! a scratch-pad wrapper — so the live output on disk and stdout is the single authoritative log.
use super::from_hartree;
use super::render::{
    render_block, render_chain_heading, render_chain_row, render_evaluation_heading,
    render_evaluation_row, render_iteration_heading, render_iteration_row, render_live_stop,
    render_scf_heading, render_scf_row, ChainStepInput, IterationRowInput,
};
use super::Fields;
use mandacaru_math::progress::{Progress, Value};
use mandacaru_math::{Error, Result};
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

/// The table state of a running step's rows: which table is open, its column widths, the
/// last growth energy (the `dE` of the next row), and the canonical section names already emitted.
#[derive(Debug)]
pub struct LiveLog {
    unit: String,
    table: Option<&'static str>,
    last_was_block: bool,
    widths: Vec<usize>,
    previous: Option<f64>,
    /// Whether the open growth table has the `sigma` column (its first row carried an error).
    sigma: bool,
    started: bool,
    emitted: Vec<String>,
    scf_clock_times: Vec<String>,
}

impl LiveLog {
    /// A log of no rows yet, its energies in `unit` (`"eV"` or `"Ha"`).
    pub fn new(unit: &str) -> Result<Self> {
        from_hartree(0.0, unit)?;
        Ok(Self {
            unit: unit.to_string(),
            table: None,
            last_was_block: false,
            widths: Vec::new(),
            previous: None,
            sigma: false,
            started: false,
            emitted: Vec::new(),
            scf_clock_times: Vec::new(),
        })
    }

    /// Whether a row has been rendered.
    pub fn started(&self) -> bool {
        self.started
    }

    /// Canonical section names already streamed live during this step (e.g. `"BASIS"`,
    /// `"SCF SETUP"`, `"SCF ITERATIONS"`).
    pub fn emitted(&self) -> &[String] {
        &self.emitted
    }

    /// Clock timestamps (`HH:MM:SS`) recorded for live SCF iterations.
    pub fn scf_clock_times(&self) -> &[String] {
        &self.scf_clock_times
    }

    fn record_emitted(&mut self, section: &str) {
        if !self.emitted.iter().any(|s| s == section) {
            self.emitted.push(section.to_string());
        }
    }

    fn energy(&self, row: &Progress, name: &str) -> Option<f64> {
        match row.value(name)? {
            Value::Energy(ha) => from_hartree(*ha, &self.unit).ok(),
            Value::Number(v) => Some(*v),
            _ => None,
        }
    }

    fn count(row: &Progress, name: &str) -> i64 {
        match row.value(name) {
            Some(Value::Count(n)) => i64::try_from(*n).unwrap_or(i64::MAX),
            _ => 0,
        }
    }

    fn text<'a>(row: &'a Progress, name: &str) -> &'a str {
        match row.value(name) {
            Some(Value::Text(t)) => t,
            _ => "",
        }
    }

    /// The lines of `row`, written at `clock` (HH:MM:SS): the heading of its table when the table
    /// opens (or an SCF restarts at iteration 1), then the row. A row of an unknown table renders
    /// nothing.
    pub fn lines(&mut self, row: &Progress, clock: &str) -> Result<Vec<String>> {
        let table = row.table;
        if !matches!(
            table,
            "setup" | "scf" | "crystal_scf" | "evaluation" | "growth" | "chain"
        ) {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        self.started = true;
        if table == "setup" {
            if self.table.is_some() && !self.last_was_block {
                out.push(String::new());
            }
            let section = match row.value("section") {
                Some(Value::Text(s)) => s.as_str(),
                _ => "SCF SETUP",
            };
            let mut fields: Fields = Vec::new();
            for (name, value) in &row.values {
                if *name == "section" {
                    continue;
                }
                let text = match value {
                    Value::Energy(ha) => {
                        format!("{:.6} {}", from_hartree(*ha, &self.unit)?, self.unit)
                    }
                    Value::Number(v) => format!("{v:.3}"),
                    Value::Count(n) => n.to_string(),
                    Value::Flag(b) => if *b { "true" } else { "false" }.to_string(),
                    Value::Text(s) => s.clone(),
                };
                fields.push(((*name).to_string(), text));
            }
            out.extend(render_block(section, &fields, false));
            self.record_emitted(section);
            self.table = Some("setup");
            self.last_was_block = true;
            return Ok(out);
        }
        let restart = matches!(table, "scf" | "crystal_scf")
            && self.table == Some(table)
            && Self::count(row, "iteration") == 1;
        if self.table != Some(table) || restart {
            if self.table.is_some() && !self.last_was_block {
                out.push(String::new());
            }
            out.extend(self.heading(row));
        }
        self.table = Some(table);
        self.last_was_block = false;
        let nan = f64::NAN;
        let unit = self.unit.clone();
        match table {
            "scf" | "crystal_scf" => {
                self.record_emitted("SCF ITERATIONS");
                self.scf_clock_times.push(clock.to_string());
                out.extend(render_scf_row(
                    &self.widths,
                    Self::count(row, "iteration"),
                    Some(clock),
                    self.energy(row, "energy").unwrap_or(nan),
                    self.energy(row, "delta"),
                    self.energy(row, "residual").unwrap_or(nan),
                    self.energy(row, "moment"),
                ));
            }
            "evaluation" => {
                self.record_emitted("OPTIMIZER EVALUATIONS");
                out.extend(render_evaluation_row(
                    Self::count(row, "evaluation"),
                    clock,
                    self.energy(row, "energy").unwrap_or(nan),
                    self.energy(row, "best").unwrap_or(nan),
                    &unit,
                ));
            }
            "growth" => {
                self.record_emitted("ITERATIONS");
                let energy = self.energy(row, "energy").unwrap_or(nan);
                out.extend(render_iteration_row(&IterationRowInput {
                    iteration: Self::count(row, "iteration"),
                    clock_time: clock,
                    energy,
                    previous_energy: self.previous,
                    selected_gradient_ha: self.energy(row, "gradient_ha").unwrap_or(nan),
                    grad_threshold: None,
                    de_threshold: None,
                    energy_unit: &unit,
                    has_expr: false,
                    has_sigma: self.sigma,
                    expressivity: None,
                    energy_error: self.energy(row, "energy_error"),
                    optimizer_steps: Some(Self::count(row, "optimizer_steps")),
                    cnot_count: None,
                    depth: None,
                    num_1q_gates: None,
                    operator_label: Self::text(row, "operator"),
                    detailed: true,
                    fallback_pool_index: usize::try_from(Self::count(row, "pool_index"))
                        .unwrap_or(0),
                    log_pool: false,
                    pool_entries: &[],
                    selected_index: 0,
                })?);
                self.previous = Some(energy);
            }
            _ => {
                self.record_emitted("MARKOV CHAIN");
                out.extend(render_chain_row(&ChainStepInput {
                    step: Self::count(row, "step"),
                    clock_time: clock,
                    length: Self::count(row, "length"),
                    energy: self.energy(row, "energy").unwrap_or(nan),
                    delta_energy: self.energy(row, "delta").unwrap_or(nan),
                    current_energy: self.energy(row, "current").unwrap_or(nan),
                    log_acceptance: self.energy(row, "log_acceptance").unwrap_or(nan),
                    accepted: matches!(row.value("accepted"), Some(Value::Flag(true))),
                    energy_unit: &unit,
                    action: Self::text(row, "action"),
                }));
            }
        }
        Ok(out)
    }

    fn heading(&mut self, row: &Progress) -> Vec<String> {
        match row.table {
            "scf" | "crystal_scf" => {
                let name = if row.table == "crystal_scf" {
                    "free_energy"
                } else {
                    "electronic_energy"
                };
                let spin = row.value("moment").is_some();
                let (heading, widths) = render_scf_heading(&self.unit, spin, name, true);
                self.widths = widths;
                heading
            }
            "evaluation" => render_evaluation_heading(&self.unit),
            "growth" => {
                self.previous = self.energy(row, "reference");
                self.sigma = row.value("energy_error").is_some();
                render_iteration_heading(&self.unit, false, self.sigma, None, None)
            }
            _ => render_chain_heading(&self.unit),
        }
    }

    /// Trailing blank line after an open row table so the following summary/post-solve block
    /// starts cleanly; nothing when no row table is open.
    pub fn finish(&mut self) -> Vec<String> {
        if self.table.is_some() && !self.last_was_block {
            self.last_was_block = true;
            vec![String::new()]
        } else {
            Vec::new()
        }
    }

    /// The lines that end the rows of a step that raised: a blank line, `[STOPPED]` and the
    /// reason; nothing when no row was written.
    pub fn stopped(&self, reason: &str) -> Vec<String> {
        if !self.started {
            return Vec::new();
        }
        let mut out = if self.last_was_block {
            Vec::new()
        } else {
            vec![String::new()]
        };
        out.extend(render_live_stop(reason));
        out
    }
}

/// A log file a running step appends its rows to, flushed after each write.
#[derive(Debug)]
pub struct LiveFile {
    file: File,
    start: u64,
}

impl LiveFile {
    /// Opens `path` for the rows, creating its folder: appended to when `append` (a later step
    /// of the file), emptied otherwise (the first step's record replaces the file). A target
    /// that is not a regular file (the null device) takes no rows: `None`.
    pub fn open(path: &Path, append: bool) -> Result<Option<Self>> {
        if path.exists() && !path.is_file() {
            return Ok(None);
        }
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|e| io(path, &e))?;
        }
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .append(append)
            .truncate(!append)
            .open(path)
            .map_err(|e| io(path, &e))?;
        let start = file.seek(SeekFrom::End(0)).map_err(|e| io(path, &e))?;
        Ok(Some(Self { file, start }))
    }

    /// Appends `lines`, each ended by a newline, and flushes them to the file.
    pub fn write(&mut self, lines: &[String]) -> Result<()> {
        let mut text = String::new();
        for line in lines {
            text.push_str(line);
            text.push('\n');
        }
        self.file
            .write_all(text.as_bytes())
            .and_then(|()| self.file.flush())
            .map_err(|e| Error::Invalid(format!("the live rows could not be written: {e}")))
    }

    /// Cuts the file back to where the step began: the rows are dropped for the step's record.
    pub fn discard(self) -> Result<()> {
        self.file
            .set_len(self.start)
            .map_err(|e| Error::Invalid(format!("the live rows could not be removed: {e}")))
    }
}

fn io(path: &Path, error: &std::io::Error) -> Error {
    Error::Invalid(format!("{}: {error}", path.display()))
}
