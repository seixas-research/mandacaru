//! The checkpoint of a Hartree-Fock SCF: the state after a completed step, written every few
//! steps and read back to continue from it.
//!
//! **What the SCF is.** The driver runs `iterate` once per start, per restart and per settling
//! pass, each from a start the earlier ones decided, and keeps the best candidate. The driver is
//! deterministic, so a checkpoint does not describe it: it numbers the `iterate` calls, keeps the
//! candidate each finished call returned, and keeps the loop state of the call it was written in
//! (the density, the previous energy, the level shift, the iteration record and the Pulay
//! window). A resume runs the driver again from the top: a call before the checkpointed one
//! returns its stored candidate, the checkpointed one continues from its stored loop state, and
//! everything after runs as it always does, so the final bits are the uninterrupted run's.
//!
//! **Layout (decided by the sizes, `DECISIONS.md`).** The state after a step is the same on
//! every rank (the Coulomb and exchange matrices are folded over the Cholesky vectors, and the
//! rest is computed alike), so one file is written, by rank 0, and no rank sends anything. The
//! share of Cholesky vectors of a rank is not SCF state: it is formed again. The file names no
//! rank count, so it is read on any number of ranks, every one of which reads it.
//!
//! **Precision.** A float64 run writes the float64 file it always wrote; a float32 run writes
//! float32 numbers and records the precision in the file. A file of either precision resumes a
//! run of either: its numbers are converted once, as they are read, and the identity check of the
//! system (a digest of the one-body matrix, which differs between the precisions) is replaced by
//! the check of the sizes of what is read.
use super::*;
use mandacaru_communications::Ranks;
use mandacaru_math::checkpoint::{file_precision, write_as, Reader, Schedule};
use mandacaru_math::sha256::{sha256, Hasher};
use mandacaru_math::Error;
use std::cell::RefCell;

/// The kind of calculation the file belongs to.
const KIND: &str = "molecular-scf";

/// What `iterate` is told when it is entered.
pub(super) enum Entry<R: MolecularReal = f64> {
    /// A call no checkpoint covers: it runs from its start.
    Fresh,
    /// A call that finished before the checkpoint: its candidate.
    Done(Candidate<R>),
    /// The call the checkpoint was written in: its loop state after a completed step.
    Resumed(Box<LoopState<R>>),
}

/// The loop of one `iterate` call after a completed step.
pub(super) struct LoopState<R: MolecularReal = f64> {
    pub(super) iteration: usize,
    pub(super) d: Vec<Matrix<R>>,
    pub(super) previous: Option<R>,
    pub(super) shift: R,
    pub(super) history: Vec<Iteration<R>>,
    pub(super) mixer: Diis<R>,
}

/// What a checkpoint file brought: the finished calls and the loop of the next one, encoded.
struct Brought<R> {
    iteration: usize,
    finished: Vec<Vec<R>>,
    current: Vec<R>,
}

struct Replay<R> {
    /// The `iterate` calls entered so far.
    calls: usize,
    /// The candidates of the finished calls, encoded, in the order of the calls.
    finished: Vec<Vec<R>>,
    resumed: Option<Brought<R>>,
}

/// The writes and the resume of one SCF.
pub(crate) struct Session<'a, R: MolecularReal = f64> {
    ranks: Ranks<'a>,
    schedule: Schedule,
    /// The system, the method and the option set the file is checked against.
    identity: [String; 3],
    max_iterations: usize,
    /// The orbitals of the system: the size every matrix of a resumed state must have.
    orbitals: usize,
    replay: RefCell<Replay<R>>,
}

/// The numbers of a record, appended.
struct Pack<R>(Vec<R>);

impl<R: MolecularReal> Pack<R> {
    fn count(&mut self, n: usize) {
        self.0.push(R::constant(n as f64));
    }

    fn real(&mut self, value: R) {
        self.0.push(value);
    }

    fn flag(&mut self, yes: bool) {
        self.0.push(R::constant(f64::from(u8::from(yes))));
    }

    fn option(&mut self, value: Option<R>) {
        self.flag(value.is_some());
        self.0.push(value.unwrap_or(R::ZERO));
    }

    fn reals(&mut self, values: &[R]) {
        self.count(values.len());
        self.0.extend_from_slice(values);
    }

    fn matrix(&mut self, m: &Matrix<R>) {
        self.count(m.nrows());
        self.count(m.ncols());
        for z in m.iter() {
            self.0.push(z.re);
            self.0.push(z.im);
        }
    }

    fn matrices(&mut self, list: &[Matrix<R>]) {
        self.count(list.len());
        for m in list {
            self.matrix(m);
        }
    }

    fn records(&mut self, history: &[Iteration<R>]) {
        self.count(history.len());
        for it in history {
            self.count(it.iteration);
            self.real(it.energy);
            self.option(it.delta);
            self.real(it.residual);
        }
    }

    fn window(&mut self, window: &[Vec<Matrix<R>>]) {
        self.count(window.len());
        for entry in window {
            self.matrices(entry);
        }
    }
}

/// The numbers of a record, read back: no count is believed beyond what is left.
struct Unpack<'a, R> {
    values: &'a [R],
    at: usize,
}

impl<R: MolecularReal> Unpack<'_, R> {
    fn left(&self) -> usize {
        self.values.len() - self.at
    }

    fn cut() -> Error {
        invalid("the SCF checkpoint holds a record that ends before its content")
    }

    fn real(&mut self) -> Result<R> {
        let value = *self.values.get(self.at).ok_or_else(Self::cut)?;
        self.at += 1;
        Ok(value)
    }

    fn whole(&mut self, bound: usize) -> Result<usize> {
        let value = self.real()?.widen();
        if !(value >= 0. && value.fract() == 0. && value <= bound as f64) {
            return Err(Self::cut());
        }
        Ok(value as usize)
    }

    /// The length of a list, each item of which takes at least one number.
    fn count(&mut self) -> Result<usize> {
        let bound = self.left();
        self.whole(bound)
    }

    /// A size or an index, not a length of what follows.
    fn dimension(&mut self) -> Result<usize> {
        self.whole(1 << 31)
    }

    fn flag(&mut self) -> Result<bool> {
        Ok(self.real()? == R::ONE)
    }

    fn option(&mut self) -> Result<Option<R>> {
        let present = self.flag()?;
        let value = self.real()?;
        Ok(present.then_some(value))
    }

    fn reals(&mut self) -> Result<Vec<R>> {
        let n = self.count()?;
        if n > self.left() {
            return Err(Self::cut());
        }
        let out = self.values[self.at..self.at + n].to_vec();
        self.at += n;
        Ok(out)
    }

    fn matrix(&mut self) -> Result<Matrix<R>> {
        let rows = self.dimension()?;
        let columns = self.dimension()?;
        let numbers = rows
            .checked_mul(columns)
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::Overflow)?;
        if numbers > self.left() {
            return Err(Self::cut());
        }
        let data = self.values[self.at..self.at + numbers]
            .chunks_exact(2)
            .map(|pair| Complex::new(pair[0], pair[1]))
            .collect();
        self.at += numbers;
        Ok(Matrix::from_vec(rows, columns, data))
    }

    fn matrices(&mut self) -> Result<Vec<Matrix<R>>> {
        let n = self.count()?;
        (0..n).map(|_| self.matrix()).collect()
    }

    fn records(&mut self) -> Result<Vec<Iteration<R>>> {
        let n = self.count()?;
        (0..n)
            .map(|_| {
                Ok(Iteration {
                    iteration: self.dimension()?,
                    energy: self.real()?,
                    delta: self.option()?,
                    residual: self.real()?,
                })
            })
            .collect()
    }

    fn window(&mut self) -> Result<Vec<Vec<Matrix<R>>>> {
        let n = self.count()?;
        (0..n).map(|_| self.matrices()).collect()
    }
}

fn encode_candidate<R: MolecularReal>(c: &Candidate<R>) -> Vec<R> {
    let mut pack = Pack(Vec::new());
    pack.real(c.energy);
    pack.flag(c.converged);
    pack.records(&c.history);
    pack.matrices(&c.coefficients);
    pack.matrices(&c.densities);
    pack.count(c.energies.len());
    for levels in &c.energies {
        pack.reals(levels);
    }
    let (occupied, empty) = c.unstable_pair.unwrap_or((0, 0));
    pack.flag(c.unstable_pair.is_some());
    pack.count(occupied);
    pack.count(empty);
    pack.flag(c.occupations.is_some());
    if let Some(occupations) = &c.occupations {
        pack.count(occupations.len());
        for channel in occupations {
            pack.reals(channel);
        }
    }
    pack.option(c.aufbau_inversion);
    pack.real(c.entropy);
    pack.0
}

fn decode_candidate<R: MolecularReal>(values: &[R]) -> Result<Candidate<R>> {
    let mut read = Unpack { values, at: 0 };
    let energy = read.real()?;
    let converged = read.flag()?;
    let history = read.records()?;
    let coefficients = read.matrices()?;
    let densities = read.matrices()?;
    let channels = read.count()?;
    let energies = (0..channels)
        .map(|_| read.reals())
        .collect::<Result<Vec<_>>>()?;
    let has_pair = read.flag()?;
    let (occupied, empty) = (read.dimension()?, read.dimension()?);
    let occupations = if read.flag()? {
        let n = read.count()?;
        Some((0..n).map(|_| read.reals()).collect::<Result<Vec<_>>>()?)
    } else {
        None
    };
    Ok(Candidate {
        energy,
        converged,
        history,
        coefficients,
        densities,
        energies,
        unstable_pair: has_pair.then_some((occupied, empty)),
        occupations,
        aufbau_inversion: read.option()?,
        entropy: read.real()?,
    })
}

fn encode_loop<R: MolecularReal>(
    d: &[Matrix<R>],
    previous: Option<R>,
    shift: R,
    history: &[Iteration<R>],
    mixer: &Diis<R>,
) -> Vec<R> {
    let mut pack = Pack(Vec::new());
    pack.matrices(d);
    pack.option(previous);
    pack.real(shift);
    pack.records(history);
    pack.window(&mixer.focks);
    pack.window(&mixer.errors);
    pack.0
}

fn decode_loop<R: MolecularReal>(values: &[R], iteration: usize) -> Result<LoopState<R>> {
    let mut read = Unpack { values, at: 0 };
    let d = read.matrices()?;
    let previous = read.option()?;
    let shift = read.real()?;
    let history = read.records()?;
    let focks = read.window()?;
    let errors = read.window()?;
    if history.len() != iteration {
        return Err(invalid(
            "the SCF checkpoint holds an iteration record of another length than its step",
        ));
    }
    Ok(LoopState {
        iteration,
        d,
        previous,
        shift,
        history,
        mixer: Diis { focks, errors },
    })
}

fn read_file<R: MolecularReal>(
    context: &mandacaru_math::Context,
    path: &std::path::Path,
    identity: &[(&str, &str)],
    first_format: &[(&str, &str)],
) -> Result<Brought<R>> {
    // A file of the first format (no trailer) is read as it always was.
    let mut reader = Reader::open_either(context, path, KIND, identity, Some(first_format))?;
    let step = reader.get_as::<R>("step")?;
    let calls = reader.get_as::<R>("calls")?;
    if step.len() != 1 || calls.len() != 1 {
        return Err(invalid(format!(
            "{} has no step or no call count",
            path.display()
        )));
    }
    let count = calls[0].widen() as usize;
    let mut finished = Vec::new();
    for call in 0..count {
        finished.push(reader.get_as::<R>(&format!("call{call}"))?.to_vec());
    }
    Ok(Brought {
        iteration: step[0].widen() as usize,
        finished,
        current: reader.get_as::<R>("loop")?.to_vec(),
    })
}

/// The digest of the system a file belongs to: the orbital count, the nuclear energy, the
/// particles and the one-body matrix of the run's own precision.
fn system_digest<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    particles: [usize; 2],
) -> String {
    let mut hash = Hasher::new();
    for value in [
        integrals.m() as f64,
        integrals.nuclear.widen(),
        particles[0] as f64,
        particles[1] as f64,
    ] {
        hash.update(&value.to_le_bytes());
    }
    for value in integrals.one.as_slice() {
        hash.update(&value.widen().to_le_bytes());
    }
    hash.finish()
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The identity a checkpoint of the first format (`MNDSCF01`, no trailer) carried for an SCF
    /// of `method` with `particles` and `options`: the system, the method and the option set (the
    /// iteration limit included), as three pairs. A file of that format resumes under it; a test
    /// writes one from it.
    pub fn first_format_checkpoint_identity(
        &self,
        method: &str,
        particles: [usize; 2],
        options: &ScfOptions,
    ) -> Result<Vec<(String, String)>> {
        let method = SpinRep::parse(method)
            .ok_or_else(|| invalid("an SCF checkpoint names the method 'rhf', 'uhf' or 'ghf'"))?;
        Ok(vec![
            ("system".to_string(), system_digest(self, particles)),
            ("method".to_string(), method.name().to_string()),
            (
                "options".to_string(),
                sha256(format!("{options:?}").as_bytes()),
            ),
        ])
    }
}

impl<'a, R: MolecularReal> Session<'a, R> {
    /// The session of `schedule` for the SCF of `method` on `integrals`, on the group `ranks`
    /// (every rank calls it); reads the file to resume, when there is one. A method or an SCF
    /// this file does not carry is refused by name.
    pub(super) fn new(
        integrals: &MolecularIntegrals<R>,
        ranks: Ranks<'a>,
        schedule: &Schedule,
        method: SpinRep,
        particles: [usize; 2],
        options: &ScfOptions,
    ) -> Result<Self> {
        if method == SpinRep::Spinor {
            return Err(mandacaru_math::Error::Unsupported(
                "generalized Hartree-Fock is not checkpointed: only 'rhf' and 'uhf' write and \
                 resume an SCF checkpoint"
                    .into(),
            ));
        }
        if options.symmetrize {
            return Err(mandacaru_math::Error::Unsupported(
                "an SCF symmetrized onto the point group is not checkpointed".into(),
            ));
        }
        let identity = [
            system_digest(integrals, particles),
            method.name().to_string(),
            // The iteration limit steers when a run stops, not which state it reaches: a run that
            // stopped at its limit resumes with a larger one. A candidate that already finished is
            // replayed as it ended (under the limit it ran with).
            sha256(
                format!(
                    "{:?}",
                    ScfOptions {
                        max_iterations: 0,
                        ..options.clone()
                    }
                )
                .as_bytes(),
            ),
        ];
        let resumed = match schedule.resume() {
            Some(path) => {
                // The digest of the system holds the one-body matrix of the run's own precision,
                // so a file of the other precision is checked by the method and the options, and
                // by the sizes of what it holds.
                let all = [
                    ("system", identity[0].as_str()),
                    ("method", identity[1].as_str()),
                    ("options", identity[2].as_str()),
                ];
                // The first format took the options whole, the iteration limit included.
                let first_options = sha256(format!("{options:?}").as_bytes());
                let first = [
                    ("system", identity[0].as_str()),
                    ("method", identity[1].as_str()),
                    ("options", first_options.as_str()),
                ];
                let same = file_precision(&integrals.context, path)? == R::precision();
                let (named, first_named) = if same {
                    (&all[..], &first[..])
                } else {
                    (&all[1..], &first[1..])
                };
                Some(ranks.together(read_file(&integrals.context, path, named, first_named))?)
            }
            None => None,
        };
        Ok(Self {
            ranks,
            schedule: schedule.clone(),
            identity,
            max_iterations: options.max_iterations,
            orbitals: integrals.m() * if method == SpinRep::Spinor { 2 } else { 1 },
            replay: RefCell::new(Replay {
                calls: 0,
                finished: Vec::new(),
                resumed,
            }),
        })
    }

    fn identity(&self) -> [(&str, &str); 3] {
        [
            ("system", &self.identity[0]),
            ("method", &self.identity[1]),
            ("options", &self.identity[2]),
        ]
    }

    /// Whether every matrix is the size of the system: a file written for another system, or
    /// another precision of the same one, is told apart from this one by it.
    fn fits(&self, matrices: &[Matrix<R>]) -> bool {
        matrices
            .iter()
            .all(|m| m.nrows() == self.orbitals && m.ncols() == self.orbitals)
    }

    /// Called when `iterate` starts: what the checkpoint says of this call.
    pub(super) fn enter(&self) -> Result<Entry<R>> {
        let mut replay = self.replay.borrow_mut();
        let call = replay.calls;
        replay.calls += 1;
        let Some(brought) = replay.resumed.as_ref() else {
            return Ok(Entry::Fresh);
        };
        let wrong =
            || invalid("the SCF checkpoint holds matrices of another size than this system");
        if call < brought.finished.len() {
            let stored = brought.finished[call].clone();
            let candidate = decode_candidate(&stored)?;
            if !self.fits(&candidate.densities) {
                return Err(wrong());
            }
            replay.finished.push(stored);
            return Ok(Entry::Done(candidate));
        }
        if call == brought.finished.len() {
            if brought.iteration >= self.max_iterations {
                return Err(invalid(format!(
                    "the SCF checkpoint holds the state after step {}, and this run stops at \
                     step {}: there is nothing left to resume",
                    brought.iteration, self.max_iterations
                )));
            }
            let state = decode_loop(&brought.current, brought.iteration)?;
            if !self.fits(&state.d) {
                return Err(wrong());
            }
            return Ok(Entry::Resumed(Box::new(state)));
        }
        Ok(Entry::Fresh)
    }

    /// Called when a call that ran (from its start or from a checkpoint) returns its candidate.
    pub(super) fn exit(&self, candidate: &Candidate<R>) {
        self.replay
            .borrow_mut()
            .finished
            .push(encode_candidate(candidate));
    }

    /// Called after the completed step `iteration` of a call that did not converge: the file is
    /// written by rank 0 if one is due.
    pub(super) fn step(
        &self,
        iteration: usize,
        (d, previous, shift, history, mixer): (
            &[Matrix<R>],
            Option<R>,
            R,
            &[Iteration<R>],
            &Diis<R>,
        ),
    ) -> Result<()> {
        let Some(path) = self.schedule.due(iteration) else {
            return Ok(());
        };
        if self.ranks.rank() != 0 {
            return Ok(());
        }
        let replay = self.replay.borrow();
        let current = encode_loop(d, previous, shift, history, mixer);
        let sections = 3 + replay.finished.len();
        write_as(
            path,
            KIND,
            &self.identity(),
            R::precision(),
            sections,
            |file| {
                file.put_as("step", &[R::constant(iteration as f64)])?;
                file.put_as("calls", &[R::constant(replay.finished.len() as f64)])?;
                for (call, stored) in replay.finished.iter().enumerate() {
                    file.put_as(&format!("call{call}"), stored)?;
                }
                file.put_as("loop", &current)
            },
        )
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// [`MolecularIntegrals::mean_field`] that writes a checkpoint every few steps and, when the
    /// schedule names one, continues from a checkpoint: the continued run ends with the bits of
    /// the run that was never stopped. Restricted and unrestricted Hartree-Fock only.
    pub fn mean_field_checkpointed(
        &self,
        method: &str,
        particles: [usize; 2],
        options: &ScfOptions,
        schedule: &Schedule,
    ) -> Result<MeanField<R>> {
        self.mean_field_with(method, particles, options, Some(schedule))
    }

    /// [`MolecularIntegrals::mean_field_on`] with a checkpoint schedule
    /// ([`MolecularIntegrals::mean_field_checkpointed`]): rank 0 writes the file, every rank
    /// reads the one it resumes from, whatever the rank count that wrote it.
    pub fn mean_field_checkpointed_on(
        &self,
        shared: &crate::SharedCholesky<R>,
        ranks: Ranks<'_>,
        method: &str,
        particles: [usize; 2],
        options: &ScfOptions,
        schedule: &Schedule,
    ) -> Result<MeanField<R>> {
        self.mean_field_on_with(shared, ranks, method, particles, options, Some(schedule))
    }
}
