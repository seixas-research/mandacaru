//! Symmetry verification of measured bit strings: post-selection on the known Z2 signs.
//!
//! A Hamiltonian's Z-type symmetries (the particle-number parities and the spatial Z2s, found by
//! [`Taper::find`]) have a definite eigenvalue on the reference determinant, and an ansatz built
//! from Pauli rotations that all commute with a generator keeps it. A bit string read off such a
//! state therefore has a known parity under that generator, and a string with the other parity
//! is a readout or gate error: it is discarded before any expectation is formed.
//!
//! * **When a generator applies.** A generator `tau` (a Z string) is checked on a read exactly
//!   when it is diagonal in the measured frame: it commutes with every Pauli rotation of the
//!   circuit that prepared the measured state (the ansatz and the basis rotation the executor
//!   appended, both in the circuit's labels) and with the measured basis letters (`X` or `Y` on
//!   a qubit of `tau` does not). A string `P` commutes with a Z string exactly when the Z string
//!   overlaps the `X` part of `P` in an even number of qubits. Every other generator is left
//!   unchecked on that read, and the read is counted as untouched with its reason; counts are
//!   never mixed with a filter that does not apply. The generators found are a basis of a
//!   group, so what applies is the subgroup of their products that is diagonal in the frame
//!   ([`Verifier::applicable`]), not the generators one by one.
//! * **Statistics.** The expectations and their standard errors are those of the kept shots
//!   ([`measurement::count_statistics`] of the kept counts), so the error of a string follows
//!   the smaller sample. The shots kept by a read in the rotated `Z` frame (the frame of an
//!   energy measurement) are remembered by circuit, so the executor divides the covariance of
//!   each basis by the shots that basis kept ([`Verifier::settle`]). A read that discards every
//!   shot is refused by name.
//! * **Cost.** One pass over the counts per read, `O(counts * generators)`; the generators
//!   come from the operator's X masks, `O(terms)` plus a GF(2) elimination, so nothing here
//!   grows with the register's dimension.
use super::measurement::count_statistics;
use super::{
    tapering::{kernel, Taper},
    QuantumProblem,
};
use mandacaru_math::{product, Context, Error, Result};
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}
fn bit(n: usize, j: usize) -> u64 {
    1 << (n - 1 - j)
}

/// One Z2 symmetry: the qubits of its Z string (qubit zero the most significant bit, as the
/// operators' masks) and the eigenvalue sign (`1` or `-1`) the reference determinant gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Check {
    pub mask: u64,
    pub sign: i8,
}

/// What a run's reads did, summed (see [`Verifier::report`]).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// The Z2 generators the reference fixes.
    pub generators: usize,
    /// Bases read, and how many of them had at least one generator checked.
    pub reads: u64,
    pub verified: u64,
    /// Shots read and kept.
    pub shots: f64,
    pub kept: f64,
    /// The reads left untouched, by reason.
    pub untouched: Vec<(String, u64)>,
}

impl Report {
    /// The fraction of the shots kept (1 when nothing was read).
    pub fn fraction(&self) -> f64 {
        if self.shots > 0. {
            self.kept / self.shots
        } else {
            1.
        }
    }

    /// The run log's one line.
    pub fn text(&self) -> String {
        let mut text = format!(
            "{} Z2 generator(s); kept {} of {} shots ({:.2} %) in {} of {} bases read",
            self.generators,
            self.kept,
            self.shots,
            100. * self.fraction(),
            self.verified,
            self.reads
        );
        for (reason, reads) in &self.untouched {
            text.push_str(&format!("; {reads} bases left untouched: {reason}"));
        }
        text
    }
}

#[derive(Default)]
struct Tally {
    reads: u64,
    verified: u64,
    shots: f64,
    kept: f64,
    untouched: BTreeMap<String, u64>,
    /// The batch being read (see [`Verifier::begin_batch`]).
    batch: u64,
    /// The shots the latest read of a circuit counted, with the batch that last used it.
    circuits: HashMap<u64, (f64, u64)>,
}

/// The Z2 symmetries of a measured problem and the tally of what checking them did.
pub struct Verifier {
    n: usize,
    checks: Vec<Check>,
    tally: Mutex<Tally>,
}

/// The identity of a circuit: its rotation labels and angles.
fn key(circuit: &[String], angles: &[f64]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    circuit.hash(&mut hasher);
    for angle in angles {
        angle.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

/// The X part (`X` and `Y` letters) of a Pauli label of `n` qubits.
fn x_part(label: &str, n: usize) -> Result<u64> {
    if label.len() != n || label.bytes().any(|c| !b"IXYZ".contains(&c)) {
        return Err(invalid(format!(
            "symmetry verification needs Pauli labels of {n} qubits, got {label:?}"
        )));
    }
    Ok(label
        .bytes()
        .enumerate()
        .filter(|(_, c)| matches!(c, b'X' | b'Y'))
        .fold(0, |mask, (q, _)| mask | bit(n, q)))
}

impl Verifier {
    /// A verifier of the given generators (Z masks) on `n` qubits, with the signs the
    /// `reference` determinant (occupation bits, qubit zero the most significant) gives them.
    pub fn from_generators(n: usize, generators: &[u64], reference: u64) -> Self {
        let checks = generators
            .iter()
            .map(|&mask| Check {
                mask,
                sign: if (reference & mask).count_ones() % 2 == 0 {
                    1
                } else {
                    -1
                },
            })
            .collect();
        Self::new(n, checks)
    }

    pub fn new(n: usize, checks: Vec<Check>) -> Self {
        Self {
            n,
            checks,
            tally: Mutex::new(Tally::default()),
        }
    }

    /// The Z2 symmetries of `problem`'s Hamiltonian and the signs of its reference determinant,
    /// found as the tapering finds them ([`Taper::find`]: the same cut, the same bound). A
    /// tapered problem has removed them from its register, so there is nothing to verify and it
    /// is refused by name.
    pub fn find<T: crate::Scalar>(ctx: &Context, problem: &QuantumProblem<T>) -> Result<Self> {
        if problem.taper.is_some() {
            return Err(Error::Unsupported(
                "symmetry verification needs the untapered register: tapering removed the qubits \
                 the symmetries act on, so no measured bit string can violate them"
                    .into(),
            ));
        }
        let n = problem.hamiltonian.n;
        Ok(
            match Taper::find(ctx, &problem.hamiltonian, problem.register_reference())? {
                Some(taper) => {
                    Self::from_generators(n, &taper.generators, problem.register_reference())
                }
                None => Self::new(n, Vec::new()),
            },
        )
    }

    pub fn checks(&self) -> &[Check] {
        &self.checks
    }

    fn lock(&self) -> Result<std::sync::MutexGuard<'_, Tally>> {
        self.tally
            .lock()
            .map_err(|_| invalid("the symmetry verification tally was poisoned"))
    }

    /// The checks that apply to a read of `basis` after `circuit`: a basis of the products of
    /// the generators that commute with every rotation and are diagonal in the measured
    /// letters. The generators are a basis of a group (the reduced echelon form mixes the
    /// symmetries), so a rotation that breaks two of them can leave their product intact; the
    /// products are found as the null space, over GF(2), of the conditions a rotation (one
    /// parity) and a measured `X` or `Y` letter (one qubit) put on the coefficients of the
    /// product.
    pub fn applicable(&self, circuit: &[String], basis: &str) -> Result<Vec<Check>> {
        let k = self.checks.len();
        let measured = x_part(basis, self.n)?;
        let mut conditions: Vec<u64> = Vec::new();
        // Column `j` of a condition is the coefficient of generator `j` (qubit order, as `kernel`).
        let condition = |holds: &dyn Fn(u64) -> bool| -> u64 {
            self.checks
                .iter()
                .enumerate()
                .filter(|(_, check)| holds(check.mask))
                .fold(0, |row, (j, _)| row | bit(k, j))
        };
        for label in circuit {
            let x = x_part(label, self.n)?;
            conditions.push(condition(&|mask| (mask & x).count_ones() % 2 == 1));
        }
        for q in (0..self.n).filter(|&q| measured & bit(self.n, q) != 0) {
            conditions.push(condition(&|mask| mask & bit(self.n, q) != 0));
        }
        conditions.retain(|&row| row != 0);
        conditions.sort_unstable();
        conditions.dedup();
        Ok(kernel(k, conditions)
            .into_iter()
            .map(|product| {
                self.checks
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| product & bit(k, *j) != 0)
                    .fold(Check { mask: 0, sign: 1 }, |total, (_, check)| Check {
                        mask: total.mask ^ check.mask,
                        sign: total.sign * check.sign,
                    })
            })
            .collect())
    }

    /// `(values, standard errors)` of `labels` read off the bit-string `counts` of `basis`
    /// measured after the rotations `circuit` at `angles`: the counts that violate an applicable
    /// generator are discarded first, and the statistics are those of the kept shots.
    ///
    /// Refuses, by basis, a read whose every shot violates a generator.
    pub fn read(
        &self,
        ctx: &Context,
        circuit: &[String],
        angles: &[f64],
        basis: &str,
        labels: &[String],
        counts: &[(String, f64)],
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let applicable = self.applicable(circuit, basis)?;
        // The kept counts are a copy of the histogram, which has at most one entry per shot.
        let _memory = ctx.reserve(product(&[
            counts.len(),
            self.n.checked_add(48).ok_or(Error::Overflow)?,
        ])?)?;
        let total: f64 = counts.iter().map(|(_, c)| c).sum();
        let mut parsed = Vec::with_capacity(counts.len());
        for (bits, count) in counts {
            if bits.len() != self.n
                || bits.bytes().any(|b| b != b'0' && b != b'1')
                || !count.is_finite()
                || *count < 0.
            {
                return Err(invalid(
                    "counts require matching binary strings and finite nonnegative frequencies",
                ));
            }
            let word = bits
                .bytes()
                .enumerate()
                .filter(|(_, b)| *b == b'1')
                .fold(0u64, |word, (q, _)| word | bit(self.n, q));
            parsed.push(word);
        }
        let kept: Vec<(String, f64)> = counts
            .iter()
            .zip(&parsed)
            .filter(|(_, &word)| {
                applicable.iter().all(|check| {
                    let odd = (word & check.mask).count_ones() % 2 == 1;
                    odd == (check.sign == -1)
                })
            })
            .map(|(entry, _)| entry.clone())
            .collect();
        let kept_total: f64 = kept.iter().map(|(_, c)| c).sum();
        if !applicable.is_empty() && total > 0. && kept_total <= 0. {
            return Err(invalid(format!(
                "symmetry verification discarded every one of the {total} shots of the basis \
                 {basis:?}: each violates one of the {} Z2 generator(s) checked there, so the \
                 state this circuit prepared is not in the reference's symmetry sector or the \
                 device is too noisy to measure it; run without symmetry_verification to read \
                 the raw counts",
                applicable.len()
            )));
        }
        let values = count_statistics(ctx, labels, &kept)?;
        {
            let mut tally = self.lock()?;
            tally.reads += 1;
            tally.shots += total;
            tally.kept += kept_total;
            if applicable.is_empty() {
                let reason = if self.checks.is_empty() {
                    "the Hamiltonian has no Z2 symmetry to check"
                } else {
                    "no generator is diagonal in the measured frame (the basis letters and the circuit's rotations anticommute with each)"
                };
                *tally.untouched.entry(reason.into()).or_default() += 1;
            } else {
                tally.verified += 1;
            }
            // The shots of a read in the rotated Z frame are what an energy basis counts.
            if basis.bytes().all(|c| c == b'I' || c == b'Z') {
                let batch = tally.batch;
                tally
                    .circuits
                    .insert(key(circuit, angles), (kept_total, batch));
            }
        }
        Ok(values)
    }

    /// Open the next batch of reads (one call of the executor). Reads of the batch are
    /// remembered until the batch after the next one has looked them up ([`Self::settle`]).
    pub fn begin_batch(&self) -> Result<()> {
        self.lock()?.batch += 1;
        Ok(())
    }

    /// The shots each circuit of the batch counted (`None` for a circuit read in no `Z` frame),
    /// and the forgetting of every circuit the batch did not use: a measured point the executor
    /// asks for again at the next call is answered from its earlier reading, with the shots of
    /// that reading. A `None` is never filled in here: the executor refuses to price an energy
    /// basis it has no count for (`CircuitExecution`), because the device's nominal shots are
    /// more than the basis kept.
    pub fn settle(&self, circuits: &[(&[String], &[f64])]) -> Result<Vec<Option<f64>>> {
        let mut tally = self.lock()?;
        let batch = tally.batch;
        let shots = circuits
            .iter()
            .map(|(labels, angles)| {
                tally.circuits.get_mut(&key(labels, angles)).map(|entry| {
                    entry.1 = batch;
                    entry.0
                })
            })
            .collect();
        tally.circuits.retain(|_, entry| entry.1 >= batch);
        Ok(shots)
    }

    /// What every read so far did.
    pub fn report(&self) -> Result<Report> {
        let tally = self.lock()?;
        Ok(Report {
            generators: self.checks.len(),
            reads: tally.reads,
            verified: tally.verified,
            shots: tally.shots,
            kept: tally.kept,
            untouched: tally
                .untouched
                .iter()
                .map(|(reason, reads)| (reason.clone(), *reads))
                .collect(),
        })
    }
}
