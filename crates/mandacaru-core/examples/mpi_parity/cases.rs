//! The three distributed algorithms, each as one case that runs on any [`Transport`]: the
//! systems are those of the rank-count tests (the two-atom carbon cell on four k-points with its
//! force and stress, the four-atom hydrogen chain's Cholesky vectors and restricted SCF, the
//! four-qubit ADAPT-VQE run with its pool gradients), taken from the same support modules.
//!
//! A case returns named lists of numbers; two runs are equal when every list is equal bit for
//! bit. A list the ranks hold alike is also compared with the one-process run; a list each rank
//! holds its own share of (its Cholesky vectors) is compared with the same rank of the
//! in-process group only.

use crate::molecular_ranks_support as molecular;
use crate::periodic_ranks_support as periodic;
use crate::shared_state_support as quantum;
use mandacaru_communications::{InProcess, Ranks, Transport};
use mandacaru_math::checkpoint::Schedule;
use mandacaru_math::{Context, Error, Result};
use mandacaru_molecular::MeanField;
use mandacaru_quantum::shared::SharedProblem;

pub use crate::periodic_ranks_support::Item;

/// The algorithms a launch checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Case {
    /// Crystal k-points across ranks: the SCF state, every term of the force, the stress.
    Crystal,
    /// Cholesky vectors across ranks: pivots, vectors, and the restricted Fock build of the SCF.
    Molecular,
    /// State-vector slices across ranks: ADAPT-VQE energies, the pool gradients, the state.
    Quantum,
    /// The crystal case with a checkpoint written every second iteration to the file named by
    /// [`CHECKPOINT_ENV`]; the lists include the digest of the file written.
    CrystalWrite,
    /// The crystal case continued from the file named by [`CHECKPOINT_ENV`], whatever the rank
    /// count that wrote it: the lists are those of the run that was never stopped.
    CrystalResume,
    /// The restricted SCF of the hydrogen chain with a checkpoint written every second step.
    MolecularWrite,
    /// The restricted SCF of the hydrogen chain continued from a checkpoint.
    MolecularResume,
}

/// The environment variable that names the file the checkpoint cases write or resume.
pub const CHECKPOINT_ENV: &str = "MANDACARU_SCF_CHECKPOINT";

impl Case {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "crystal" => Some(Self::Crystal),
            "molecular" => Some(Self::Molecular),
            "quantum" => Some(Self::Quantum),
            "crystal-write" => Some(Self::CrystalWrite),
            "crystal-resume" => Some(Self::CrystalResume),
            "molecular-write" => Some(Self::MolecularWrite),
            "molecular-resume" => Some(Self::MolecularResume),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Crystal => "crystal",
            Self::Molecular => "molecular",
            Self::Quantum => "quantum",
            Self::CrystalWrite => "crystal-write",
            Self::CrystalResume => "crystal-resume",
            Self::MolecularWrite => "molecular-write",
            Self::MolecularResume => "molecular-resume",
        }
    }

    /// This rank's lists.
    pub fn on(self, group: &dyn Transport) -> Result<Vec<Item>> {
        match self {
            Self::Crystal => crystal(group),
            Self::Molecular => molecular_chain(group),
            Self::Quantum => state_vector(group),
            Self::CrystalWrite => crystal_checkpointed(group, true),
            Self::CrystalResume => crystal_checkpointed(group, false),
            Self::MolecularWrite => molecular_checkpointed(group, true),
            Self::MolecularResume => molecular_checkpointed(group, false),
        }
    }

    /// The lists of one process, which has no group to disagree with.
    pub fn whole(self) -> Result<Vec<Item>> {
        match self {
            Self::Crystal | Self::CrystalWrite | Self::CrystalResume => {
                let (state, derivatives) = periodic::reference();
                Ok(state.iter().chain(derivatives).cloned().collect())
            }
            Self::Molecular | Self::MolecularWrite | Self::MolecularResume => whole_chain(),
            Self::Quantum => Ok(whole_state_vector()),
        }
    }
}

/// The checkpoint of a run that writes (every second step to the file of [`CHECKPOINT_ENV`]) or
/// of one that resumes from it.
fn schedule(write: bool) -> Result<Schedule> {
    let path = std::env::var(CHECKPOINT_ENV).map_err(|_| {
        Error::Invalid(format!(
            "the checkpoint cases need {CHECKPOINT_ENV}, the file to write or resume"
        ))
    })?;
    let schedule = if write {
        Schedule::new(Some(&path), Some(2), None)?
    } else {
        Schedule::new(None, None, Some(&path))?
    };
    schedule.ok_or_else(|| Error::Invalid("the checkpoint schedule is empty".into()))
}

/// The bytes of the file just written, as numbers (eight bytes each, the last padded), so that
/// the file is compared by its bits like every other list.
fn file_words() -> Result<Item> {
    let path = std::env::var(CHECKPOINT_ENV)
        .map_err(|_| Error::Invalid(format!("{CHECKPOINT_ENV} is unset")))?;
    let bytes = std::fs::read(&path)
        .map_err(|e| Error::Invalid(format!("the checkpoint {path} cannot be read: {e}")))?;
    let words = bytes
        .chunks(8)
        .map(|chunk| {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            f64::from_bits(u64::from_le_bytes(word))
        })
        .collect();
    Ok(("checkpoint file".into(), words))
}

fn crystal_checkpointed(group: &dyn Transport, write: bool) -> Result<Vec<Item>> {
    let ranks = Ranks::on(group);
    let cell = periodic::setup(group.context()).build_on(ranks)?;
    let state = cell.solve_checkpointed_on(ranks, &periodic::options(), &schedule(write)?)?;
    if !state.converged() {
        return Err(Error::Invalid("the SCF did not converge".into()));
    }
    let mut items = periodic::shared_items(&state);
    items.extend(periodic::derivative_items_on(ranks, &cell, &state)?);
    if write {
        items.push(file_words()?);
    }
    Ok(items)
}

fn molecular_checkpointed(group: &dyn Transport, write: bool) -> Result<Vec<Item>> {
    let ranks = Ranks::on(group);
    let integrals = molecular::chain(group.context(), 4, 2);
    let shared = integrals.cholesky_on(ranks)?;
    let state = integrals.mean_field_checkpointed_on(
        &shared,
        ranks,
        "rhf",
        [2, 2],
        &molecular::scf(),
        &schedule(write)?,
    )?;
    let mut items = vec![("rhf state".into(), numbers(&state)?)];
    if write {
        items.push(file_words()?);
    }
    Ok(items)
}

/// The memory of the one node a launch of this program runs on.
pub const NODE_BYTES: usize = 2 << 30;

/// `ranks` simulated ranks on one simulated node of [`NODE_BYTES`], one thread each: the budget
/// of each is what a rank of a launch of `ranks` processes on one node holds, so the algorithms
/// (which size their chunks by the budget) make the same choices and send the same messages.
pub fn simulated(ranks: usize) -> Result<InProcess> {
    Ok(InProcess::new(ranks, NODE_BYTES)?
        .with_ranks_per_node(ranks)?
        .with_threads_per_rank(1))
}

fn crystal(group: &dyn Transport) -> Result<Vec<Item>> {
    let ranks = Ranks::on(group);
    let cell = periodic::setup(group.context()).build_on(ranks)?;
    let state = cell.solve_on(ranks, &periodic::options())?;
    if !state.converged() {
        return Err(Error::Invalid("the SCF did not converge".into()));
    }
    let mut items = periodic::shared_items(&state);
    items.extend(periodic::derivative_items_on(ranks, &cell, &state)?);
    Ok(items)
}

/// Every number of a converged mean-field state: the energies, the history, the levels, the
/// densities and the orbitals.
fn numbers(state: &MeanField) -> Result<Vec<f64>> {
    if !state.converged {
        return Err(Error::Invalid("the SCF did not converge".into()));
    }
    let mut out = vec![
        state.electronic_energy,
        state.reference_energy,
        state.hartree_energy,
        state.xc_energy,
    ];
    for i in &state.iterations {
        out.extend([
            i.iteration as f64,
            i.energy,
            i.delta.unwrap_or(0.),
            i.residual,
        ]);
    }
    for levels in &state.energies {
        out.extend(levels);
    }
    for d in &state.densities {
        out.extend(d.iter().flat_map(|v| [v.re, v.im]));
    }
    for c in &state.coefficients {
        out.extend(c.iter().flat_map(|v| [v.re, v.im]));
    }
    Ok(out)
}

fn molecular_chain(group: &dyn Transport) -> Result<Vec<Item>> {
    let ranks = Ranks::on(group);
    let integrals = molecular::chain(group.context(), 4, 2);
    let shared = integrals.cholesky_on(ranks)?;
    let mut own = Vec::new();
    for column in shared.columns() {
        let vector = shared.factor(column).ok_or_else(|| {
            Error::Invalid(format!(
                "molecular case: rank {} holds no vector for its column {column}",
                group.rank()
            ))
        })?;
        own.extend_from_slice(vector.as_slice());
    }
    let state = integrals.mean_field_on(&shared, ranks, "rhf", [2, 2], &molecular::scf())?;
    Ok(vec![
        (
            "pivots".into(),
            shared.pivots().iter().map(|&p| p as f64).collect(),
        ),
        ("residual".into(), vec![shared.residual().unwrap_or(-1.)]),
        ("own vectors".into(), own),
        ("rhf state".into(), numbers(&state)?),
    ])
}

fn whole_chain() -> Result<Vec<Item>> {
    let ctx = Context::new(Some(1), 1 << 30)?;
    let integrals = molecular::chain(&ctx, 4, 2);
    let eri = integrals.eri()?;
    let pivots = eri
        .pivots()
        .ok_or_else(|| Error::Invalid("molecular case: the one-process run has no pivots".into()))?
        .iter()
        .map(|&p| p as f64)
        .collect();
    let (_, residual) = eri.report().cholesky.ok_or_else(|| {
        Error::Invalid("molecular case: the one-process run has no Cholesky report".into())
    })?;
    let residual = residual.unwrap_or(-1.);
    let state = integrals.mean_field("rhf", [2, 2], &molecular::scf())?;
    Ok(vec![
        ("pivots".into(), pivots),
        ("residual".into(), vec![residual]),
        ("rhf state".into(), numbers(&state)?),
    ])
}

/// The register-free ADAPT-VQE run on four qubits (the H2-sized model). A rank count the
/// register cannot be split by is refused on every rank before any message, and the refusal is
/// the list.
fn state_vector(group: &dyn Transport) -> Result<Vec<Item>> {
    let built = quantum::problem(group.context(), 2, [1, 1], quantum::FREE);
    let shared = match SharedProblem::new(&built, Ranks::on(group)) {
        Ok(shared) => shared,
        Err(refusal) => {
            let words = refusal.to_string().bytes().map(f64::from).collect();
            return Ok(vec![("refusal".into(), words)]);
        }
    };
    let run = shared.solve(&quantum::adapt(6))?;
    let forward = shared.forward(&run.indices, &run.parameters)?;
    let pool = shared.pool_gradients(forward.state(), forward.centered_hpsi())?;
    let slice: Vec<f64> = run
        .state
        .amplitudes()
        .iter()
        .flat_map(|a| [a.re, a.im])
        .collect();
    let amplitudes = group.all_gather(&slice)?.concat();
    Ok(state_items(
        run.energy,
        &run.parameters,
        &run.indices,
        &run.history,
        &pool,
        amplitudes,
    ))
}

fn whole_state_vector() -> Vec<Item> {
    let whole = quantum::solve_whole(2, [1, 1], &quantum::adapt(6));
    let amplitudes = whole.state.iter().flat_map(|a| [a.re, a.im]).collect();
    state_items(
        whole.energy,
        &whole.parameters,
        &whole.indices,
        &whole.history,
        &whole.pool_gradients,
        amplitudes,
    )
}

fn state_items(
    energy: f64,
    parameters: &[f64],
    indices: &[usize],
    history: &[f64],
    pool_gradients: &[f64],
    amplitudes: Vec<f64>,
) -> Vec<Item> {
    vec![
        ("energy".into(), vec![energy]),
        (
            "operator choices".into(),
            indices.iter().map(|&i| i as f64).collect(),
        ),
        ("parameters".into(), parameters.to_vec()),
        ("energies of the optimizer".into(), history.to_vec()),
        ("pool gradients".into(), pool_gradients.to_vec()),
        ("amplitudes".into(), amplitudes),
    ]
}
