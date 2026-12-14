//! Rows of a running iterative solver, handed out as each one completes.
//!
//! A solver reports a finished iteration (an SCF cycle, an optimizer evaluation, a growth step, a
//! chain proposal) through [`crate::Context::report`]; the caller that wants to watch the run
//! installs a [`ProgressSink`] with [`crate::Context::set_progress`] (the interface writes and
//! flushes each row of its run log). Without a sink a report costs one lock test and builds
//! nothing, and a report never changes a number of the calculation: it reads values the solver
//! has already formed.
use std::sync::{Arc, Mutex};

/// One value of a progress row.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// An energy in Hartree, which the sink converts to its unit.
    Energy(f64),
    /// A plain number (a residual, a moment, a log-probability).
    Number(f64),
    /// A count (an iteration, an evaluation, a length, an index).
    Count(u64),
    Flag(bool),
    Text(String),
}

/// One completed row: the table it belongs to (`"scf"`, `"crystal_scf"`, `"evaluation"`,
/// `"growth"`, `"chain"`) and its named values in order.
#[derive(Clone, Debug, PartialEq)]
pub struct Progress {
    pub table: &'static str,
    pub values: Vec<(&'static str, Value)>,
}

impl Progress {
    pub fn new(table: &'static str) -> Self {
        Self {
            table,
            values: Vec::new(),
        }
    }
    pub fn energy(mut self, name: &'static str, hartree: f64) -> Self {
        self.values.push((name, Value::Energy(hartree)));
        self
    }
    pub fn number(mut self, name: &'static str, value: f64) -> Self {
        self.values.push((name, Value::Number(value)));
        self
    }
    pub fn count(mut self, name: &'static str, value: usize) -> Self {
        self.values.push((name, Value::Count(value as u64)));
        self
    }
    pub fn flag(mut self, name: &'static str, value: bool) -> Self {
        self.values.push((name, Value::Flag(value)));
        self
    }
    pub fn text(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.values.push((name, Value::Text(value.into())));
        self
    }
    /// The value named `name`, if the row carries it.
    pub fn value(&self, name: &str) -> Option<&Value> {
        self.values.iter().find(|(n, _)| *n == name).map(|(_, v)| v)
    }
    /// `name` as an energy when `hartree` is `Some`, left out otherwise (the first row's change).
    pub fn energy_if(self, name: &'static str, hartree: Option<f64>) -> Self {
        match hartree {
            Some(value) => self.energy(name, value),
            None => self,
        }
    }
}

/// What receives the rows: called on the calculation's driving thread, one row at a time.
pub type ProgressSink = Arc<dyn Fn(&Progress) + Send + Sync>;

/// The sink a context and every clone of it share.
#[derive(Clone, Default)]
pub(crate) struct ProgressSlot(Arc<Mutex<Option<ProgressSink>>>);

impl std::fmt::Debug for ProgressSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let installed = self.0.lock().map(|s| s.is_some()).unwrap_or(false);
        f.debug_struct("ProgressSlot")
            .field("installed", &installed)
            .finish()
    }
}

impl ProgressSlot {
    pub(crate) fn set(&self, sink: Option<ProgressSink>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = sink;
    }
    pub(crate) fn get(&self) -> Option<ProgressSink> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn a_report_reaches_the_installed_sink_of_every_clone_and_builds_nothing_without_one() {
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        let mut built = false;
        ctx.report(|| {
            built = true;
            Progress::new("scf")
        });
        assert!(!built, "a row is built only for a sink");
        let rows: Arc<Mutex<Vec<Progress>>> = Arc::default();
        let seen = rows.clone();
        ctx.clone()
            .set_progress(Some(Arc::new(move |row: &Progress| {
                seen.lock().unwrap().push(row.clone());
            })));
        ctx.report(|| {
            Progress::new("scf")
                .count("iteration", 1)
                .energy("energy", -1.5)
                .energy_if("delta", None)
        });
        ctx.clone()
            .run(|| ctx.report(|| Progress::new("scf").count("iteration", 2)));
        ctx.set_progress(None);
        ctx.report(|| Progress::new("scf").count("iteration", 3));
        let rows = rows.lock().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0].values,
            [
                ("iteration", Value::Count(1)),
                ("energy", Value::Energy(-1.5))
            ]
        );
        assert_eq!(rows[1].values, [("iteration", Value::Count(2))]);
    }
}
