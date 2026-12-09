//! The checkpoint of a crystal's self-consistent field: what the next iteration reads, written
//! after a completed iteration and read back to continue from it.
//!
//! **What is saved.** Everything the loop carries from one iteration to the next: the mixed
//! density and moments, the iteration record (the `Mixed` eigensolver and the stopping rule read
//! its last residual), the mixer's history (the stored inputs and residuals and their Gram
//! matrix), and for every `(spin, k-point)` task the eigenvectors the next eigensolve starts
//! from. The first three are the same on every rank. The eigenvectors belong to the rank that
//! owns the point.
//!
//! **Layout (decided by the sizes, `DECISIONS.md`).** One file, written by rank 0 alone: the
//! replicated part from rank 0's own state, the eigenvectors of every point under the name of the
//! point (`y<spin * points + k>`), those of the other ranks sent to rank 0 one point at a time
//! and written as they arrive, so no rank ever holds another's points. The file does not name a
//! rank count, so a checkpoint written on `N` ranks is read on `M`: each rank reads the points it
//! owns, and the replicated part whole. Every rank reads the file: its path must be visible to
//! all of them, and a rank that cannot read it fails every rank alike.
//!
//! The file holds only the first run of [`Crystal::solve_with`]: a repeat of an unconverged
//! run starts again, and an SCF that resumes repeats exactly as the uninterrupted one does.
use super::*;
use mandacaru_math::checkpoint::{write, Reader, Schedule, Section};
use mandacaru_math::sha256::{sha256, Hasher};
use mandacaru_math::Real;

/// The kind of calculation the file belongs to.
const KIND: &str = "crystal-scf";
/// The tag of the messages that carry eigenvectors to rank 0.
const TAG: u32 = 11;
/// Numbers per iteration of the record.
const RECORD: usize = 10;

/// The writes and the resume of one SCF, and the identity it checks the file against.
pub(super) struct Plan<'a> {
    schedule: &'a Schedule,
    system: String,
    method: String,
    options: String,
}

fn feed(hash: &mut Hasher, values: &[f64]) {
    for value in values {
        hash.update(&value.to_le_bytes());
    }
}

/// The words of the file are float64, the format of every checkpoint: a value of the scalar of the
/// run is widened exactly on the way out (`Real::report`) and rounded back on the way in, where
/// it is again the value it was (a float32 value has the same float32 after the round trip).
fn flat<'a, R: Real + 'a>(values: impl Iterator<Item = &'a Complex<R>>) -> Vec<f64> {
    values
        .flat_map(|z| [z.re.report(), z.im.report()])
        .collect()
}

fn reals<R: Real>(values: &[R]) -> Vec<f64> {
    values.iter().map(|v| v.report()).collect()
}

fn complex<R: Real>(values: &[f64]) -> Vec<Complex<R>> {
    values
        .chunks_exact(2)
        .map(|pair| Complex::new(R::constant(pair[0]), R::constant(pair[1])))
        .collect()
}

/// A refusal of a feature the checkpoint does not carry.
fn refusal(what: &str) -> Error {
    Error::Unsupported(format!(
        "{what} is not checkpointed: only the scalar semilocal SCF of a crystal writes and \
         resumes a checkpoint"
    ))
}

impl<'a> Plan<'a> {
    /// The plan of `schedule` for the SCF of `c` with `options`. A crystal with a feature the
    /// loop state of this file does not carry (`features`), or a run that starts from a given
    /// state (`custom_start`), is refused by name.
    pub(super) fn new<R: Scf>(
        c: &Crystal<R>,
        options: &Options,
        schedule: &'a Schedule,
        features: Features,
        custom_start: bool,
    ) -> Result<Self> {
        for (present, what) in [
            (features.spinor, "a spin-orbit crystal"),
            (features.hubbard, "DFT+U"),
            (features.hybrid, "a hybrid functional"),
            (features.meta_gga, "a meta-GGA"),
            (features.shifts, "shift operators"),
            (custom_start, "an SCF started from a given state"),
        ] {
            if present {
                return Err(refusal(what));
            }
        }
        let mut hash = Hasher::new();
        feed(
            &mut hash,
            &[
                c.grid.index.points() as f64,
                c.points.len() as f64,
                c.spins as f64,
                c.m as f64,
                c.p as f64,
                c.channels as f64,
                c.reference.report(),
                c.electrons.report(),
                c.constant.report(),
                c.eion.report(),
            ],
        );
        feed(&mut hash, &reals(c.initial.as_slice()));
        feed(&mut hash, &reals(c.initial_m.as_slice()));
        feed(&mut hash, &flat(c.initial_q.as_slice().iter()));
        feed(&mut hash, &reals(c.kerker.as_slice()));
        for point in &c.points {
            feed(&mut hash, &point.k);
            feed(&mut hash, &point.fractional);
            feed(&mut hash, &[point.weight.report()]);
        }
        Ok(Self {
            schedule,
            system: hash.finish(),
            method: format!("{} at {}", c.functional, c.precision.name()),
            options: sha256(format!("{options:?}").as_bytes()),
        })
    }

    fn identity(&self) -> [(&str, &str); 3] {
        [
            ("system", &self.system),
            ("method", &self.method),
            ("options", &self.options),
        ]
    }

    /// The checkpoint after the completed iteration `iteration`, if one is due: a collective, in
    /// which every rank takes part. Rank 0 writes the file; the others send it the eigenvectors
    /// of their points, one point after another, and write nothing.
    pub(super) fn step<R: Scf>(
        &self,
        c: &Crystal<R>,
        ranks: Ranks<'_>,
        iteration: usize,
        (rho, q, history, mixer): (&[R], &[Complex<R>], &[Iteration], &Mixer<R>),
        owned_tasks: &[usize],
        previous_y: &[Option<DMatrix<Complex<R>>>],
    ) -> Result<()>
    where
        Complex<R>: mandacaru_math::archive::Scalar,
    {
        let Some(path) = self.schedule.due(iteration) else {
            return Ok(());
        };
        let held_by = |idx: usize| {
            previous_y[idx].as_ref().ok_or_else(|| {
                invalid("a checkpoint is written after an iteration that left no eigenvectors")
            })
        };
        if ranks.rank() != 0 {
            for &idx in owned_tasks {
                let y = held_by(idx)?;
                let _held = ranks.hold(2 * y.len())?;
                let data = flat(y.iter());
                ranks.send(0, TAG, &[y.nrows() as f64, y.ncols() as f64])?;
                ranks.send(0, TAG, &data)?;
            }
            return Ok(());
        }
        let ctx = &c.context;
        let nk = c.points.len();
        let pairs = mixer.history.len();
        if mixer.gram.len() != pairs || mixer.gram.iter().any(|row| row.len() != pairs) {
            return Err(invalid(
                "the mixer's Gram matrix does not match its history",
            ));
        }
        let sections = 5 + 2 * pairs + c.spins * nk;
        let record: Vec<f64> = history
            .iter()
            .flat_map(|it| {
                [
                    it.iteration as f64,
                    it.free_energy,
                    f64::from(u8::from(it.delta.is_some())),
                    it.delta.unwrap_or(0.),
                    it.residual,
                    it.moment_residual,
                    it.magnetization,
                    it.kinetic_residual,
                    f64::from(u8::from(it.exchange_residual.is_some())),
                    it.exchange_residual.unwrap_or(0.),
                ]
            })
            .collect();
        let gram: Vec<f64> = std::iter::once(pairs as f64)
            .chain(mixer.gram.iter().flatten().map(|g| g.report()))
            .collect();
        write(path, KIND, &self.identity(), sections, |file| {
            file.put("step", &[iteration as f64])?;
            file.put("rho", &reals(rho))?;
            file.put("q", &flat(q.iter()))?;
            file.put("record", &record)?;
            file.put("gram", &gram)?;
            for (i, (input, residual)) in mixer.history.iter().enumerate() {
                for (name, stored) in [("mx", input), ("mr", residual)] {
                    let vector = stored.matrix(ctx)?;
                    let _held = ctx.reserve(product(&[vector.len(), 16])?)?;
                    file.put(&format!("{name}{i}"), &flat(vector.iter()))?;
                }
            }
            // The points in the order of the whole crystal (`spin * nk + k`), whichever rank
            // holds them, so that the file is the same bytes at every rank count: every other
            // rank sent its points in this order.
            for spin in 0..c.spins {
                for rank in 0..ranks.size() {
                    for k in ranks.block_of(0..nk, rank) {
                        let name = format!("y{}", spin * nk + k);
                        if rank == 0 {
                            let y = held_by(spin * nk + k)?;
                            let _held = ctx.reserve(product(&[y.len(), 16])?)?;
                            let mut values = vec![y.nrows() as f64, y.ncols() as f64];
                            values.extend(flat(y.iter()));
                            file.put(&name, &values)?;
                            continue;
                        }
                        let shape = ranks.receive(rank, TAG, 2)?;
                        let header = shape.payload();
                        let (rows, columns) = (header[0] as usize, header[1] as usize);
                        let count = product(&[rows, columns, 2])?;
                        let body = ranks.receive(rank, TAG, count)?;
                        let mut values = Vec::with_capacity(count + 2);
                        values.extend_from_slice(shape.payload());
                        values.extend_from_slice(body.payload());
                        file.put(&name, &values)?;
                    }
                }
            }
            Ok(())
        })
    }

    /// The state to continue from, when the schedule names a file to resume: read by every rank
    /// (the eigenvectors of the points it owns and the replicated part whole), and a failure on
    /// any rank is a failure on all.
    pub(super) fn resume<R: Scf>(
        &self,
        c: &Crystal<R>,
        ranks: Ranks<'_>,
        options: &Options,
        owned_tasks: &[usize],
    ) -> Result<Option<Resumed>> {
        let Some(path) = self.schedule.resume() else {
            return Ok(None);
        };
        let local = self.read(c, path, options, owned_tasks);
        ranks.together(local).map(Some)
    }

    fn read<R: Scf>(
        &self,
        c: &Crystal<R>,
        path: &std::path::Path,
        options: &Options,
        owned_tasks: &[usize],
    ) -> Result<Resumed> {
        let shown = path.display();
        let mut reader = Reader::open(&c.context, path, KIND, &self.identity())?;
        let step = reader.get("step")?;
        if step.len() != 1 {
            return Err(invalid(format!("{shown} has no iteration number")));
        }
        let iteration = step[0] as usize;
        if iteration == 0 || iteration >= options.max_iterations {
            return Err(invalid(format!(
                "{shown} holds the state after iteration {iteration}, and this run stops at \
                 iteration {}: there is nothing left to resume",
                options.max_iterations
            )));
        }
        let n = c.grid.index.points();
        let rho = reader.get("rho")?;
        let q = reader.get("q")?;
        if rho.len() != c.field_channels() * n || q.len() != 2 * c.channels {
            return Err(invalid(format!(
                "{shown} holds a density of another size than this crystal's"
            )));
        }
        let record = reader.get("record")?;
        if record.len() != iteration * RECORD {
            return Err(invalid(format!(
                "{shown} holds {} numbers of iteration record for {iteration} iterations",
                record.len()
            )));
        }
        let history = record
            .chunks_exact(RECORD)
            .map(|r| Iteration {
                iteration: r[0] as usize,
                free_energy: r[1],
                delta: (r[2] == 1.).then_some(r[3]),
                residual: r[4],
                moment_residual: r[5],
                magnetization: r[6],
                kinetic_residual: r[7],
                exchange_residual: (r[8] == 1.).then_some(r[9]),
            })
            .collect();
        let gram = reader.get("gram")?;
        let pairs = gram.first().map_or(0., |h| *h) as usize;
        if gram.len() != 1 + pairs * pairs || pairs > options.history {
            return Err(invalid(format!(
                "{shown} holds a mixer history that does not fit this run's"
            )));
        }
        let mut stored = Vec::with_capacity(pairs);
        for i in 0..pairs {
            let input = reader.get(&format!("mx{i}"))?;
            let residual = reader.get(&format!("mr{i}"))?;
            let expected = 2 * (c.field_channels() * n + c.channels);
            if input.len() != expected || residual.len() != expected {
                return Err(invalid(format!(
                    "{shown} holds a mixer vector of another size than this crystal's"
                )));
            }
            stored.push((input, residual));
        }
        let mut tasks = Vec::with_capacity(owned_tasks.len());
        for &idx in owned_tasks {
            let y = reader.get(&format!("y{idx}"))?;
            if y.len() < 2 || y.len() != 2 + 2 * (y[0] as usize) * (y[1] as usize) {
                return Err(invalid(format!(
                    "{shown} holds eigenvectors of the wrong shape for task {idx}"
                )));
            }
            tasks.push((idx, y));
        }
        Ok(Resumed {
            iteration,
            rho,
            q,
            history,
            gram: gram[1..]
                .chunks(pairs.max(1))
                .take(pairs)
                .map(<[f64]>::to_vec)
                .collect(),
            mixer: stored,
            tasks,
        })
    }
}

/// The loop state read from a checkpoint.
pub(super) struct Resumed {
    iteration: usize,
    rho: Section,
    q: Section,
    history: Vec<Iteration>,
    gram: Vec<Vec<f64>>,
    mixer: Vec<(Section, Section)>,
    tasks: Vec<(usize, Section)>,
}

impl Resumed {
    /// Puts the state into the loop's variables; the completed iteration and the record of the
    /// iterations come back.
    pub(super) fn apply<R: Scf>(
        self,
        c: &Crystal<R>,
        options: &Options,
        rho: &mut [R],
        q: &mut [Complex<R>],
        mixer: &mut Mixer<R>,
        previous_y: &mut [Option<DMatrix<Complex<R>>>],
    ) -> Result<(usize, Vec<Iteration>)>
    where
        Complex<R>: mandacaru_math::archive::Scalar,
    {
        let ctx = &c.context;
        for (to, from) in rho.iter_mut().zip(self.rho.iter()) {
            *to = R::constant(*from);
        }
        for (to, from) in q.iter_mut().zip(complex::<R>(&self.q)) {
            *to = from;
        }
        let length = c.field_channels() * c.grid.index.points() + c.channels;
        let archive = ctx.offloads(product(&[length, 16, 2, options.history])?);
        let mut history = Vec::with_capacity(self.mixer.len());
        for (input, residual) in &self.mixer {
            let column = |values: &[f64]| DMatrix::from_vec(length, 1, complex::<R>(values));
            history.push((
                StoredMatrix::<R>::new(ctx, column(input), archive)?,
                StoredMatrix::<R>::new(ctx, column(residual), archive)?,
            ));
        }
        mixer.history = history;
        mixer.gram = self
            .gram
            .iter()
            .map(|row| row.iter().map(|g| R::constant(*g)).collect())
            .collect();
        for (idx, y) in &self.tasks {
            let (rows, columns) = (y[0] as usize, y[1] as usize);
            previous_y[*idx] = Some(DMatrix::from_vec(rows, columns, complex::<R>(&y[2..])));
        }
        Ok((self.iteration, self.history))
    }
}
