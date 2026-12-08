//! A calculation on the ranks of a launch: what a launch is, and which calculations have a
//! distributed route.
//!
//! The ranks come from the launcher (`mpiexec`, a batch scheduler), never from an option of the
//! calculation. A build without the MPI backend serves one process only, so a launch of more
//! ranks is refused by name ([`refuse_unserved_launch`]); a build with it asks every calculation
//! which routes run on the group ([`refuse_unrouted`]). Both are pure functions of plain values,
//! decided identically on every rank before any communication, so a refusal is an ordinary
//! exception on every rank and no peer is left waiting.

use crate::format::repr;
use crate::session::lifecycle::RunRoute;
use crate::RequestError;
use mandacaru_math::Error;

/// The environment variables of the launchers that tell a process the size of its launch, each
/// with the library that sets it.
const SIZE_VARIABLES: [(&str, &str); 2] = [
    ("OMPI_COMM_WORLD_SIZE", "Open MPI"),
    ("PMI_SIZE", "MPICH and Slurm"),
];

/// The rank variable of a PMIx launch, which carries no size.
const PMIX_RANK: &str = "PMIX_RANK";

/// What the launcher says of this process.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Launch {
    /// The ranks of the launch, when the launcher states them.
    pub size: Option<usize>,
    /// This process's rank when the launcher states it and no size (a PMIx launch).
    pub rank: Option<usize>,
    /// The variable the numbers came from.
    pub source: Option<&'static str>,
}

impl Launch {
    /// What `lookup` (the process environment, read at the call and never cached) says of the
    /// launch: the size when a variable states it, else the rank of a PMIx launch.
    pub fn read(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let number = |name: &str| lookup(name).and_then(|v| v.trim().parse::<usize>().ok());
        for (name, _) in SIZE_VARIABLES {
            if let Some(size) = number(name) {
                return Self {
                    size: Some(size),
                    rank: None,
                    source: Some(name),
                };
            }
        }
        match number(PMIX_RANK) {
            Some(rank) => Self {
                size: None,
                rank: Some(rank),
                source: Some(PMIX_RANK),
            },
            None => Self::default(),
        }
    }

    /// Whether the launch is known to hold more than one rank: a stated size above one, or a
    /// PMIx rank above zero (a rank above zero proves a peer; rank zero of a PMIx launch of
    /// unknown size may be alone).
    pub fn is_group(&self) -> bool {
        self.size.is_some_and(|size| size > 1) || self.rank.is_some_and(|rank| rank > 0)
    }
}

/// A launch of more than one rank on a build without the MPI backend: refused, naming the
/// rebuild. A process that was not launched, or a launch of one rank, passes.
pub fn refuse_unserved_launch(launch: &Launch) -> Result<(), RequestError> {
    if !launch.is_group() {
        return Ok(());
    }
    let seen = match (launch.size, launch.rank, launch.source) {
        (Some(size), _, Some(source)) => format!("{source} says {size} ranks"),
        (_, Some(rank), Some(source)) => format!("{source} says this is rank {rank}"),
        _ => "the launcher says more than one rank".to_string(),
    };
    Err(RequestError::Engine(Error::Unsupported(format!(
        "this process was launched as part of a group of ranks ({seen}), and this build of \
         Mandacaru has no MPI backend: it would compute the same calculation on every rank. \
         Rebuild the extension with the MPI feature (set MANDACARU_MPI=1 and run \
         `pip install -e '.[dev]'`, which needs Open MPI 4 or 5 and its `mpicc`), or launch one \
         process"
    ))))
}

/// What one run asks of a group.
#[derive(Clone, Copy, Debug)]
pub struct RankRoute<'a> {
    /// The ranks of the group (one when there is no group).
    pub ranks: usize,
    pub route: RunRoute,
    /// The method of the calculation (`"rhf"`, `"dft"`, `"adapt-vqe"`, ...).
    pub method: &'a str,
    /// The solver family of the method (`Capability::solver`).
    pub solver: &'a str,
    /// The method grows a state with a quantum solver.
    pub quantum: bool,
    /// `"single"` (one state) or `"subspace"` (`Capability::objective`).
    pub objective: &'a str,
    pub kpts_workers: usize,
    pub bands_workers: usize,
    /// Shots per measurement (`0` for the exact state vector).
    pub shots: f64,
}

/// The routes that run on a group, as the user reads them.
pub const DISTRIBUTED_ROUTES: &str = "a crystal's scalar semilocal self-consistent field with \
     its forces and stress (the k-points are split), a molecule's Hartree-Fock ('rhf' or 'uhf', \
     the Cholesky vectors are split) and the exact state-vector 'vqe' and 'adapt-vqe' (the \
     amplitudes are split)";

/// Refuses a run no distributed route serves, by name, listing the routes that exist. A group of
/// one rank passes everything.
pub fn refuse_unrouted(run: &RankRoute<'_>) -> Result<(), RequestError> {
    if run.ranks <= 1 {
        return Ok(());
    }
    for (level, count) in [("kpts", run.kpts_workers), ("bands", run.bands_workers)] {
        if count > 1 {
            return Err(refusal(
                run,
                &format!(
                    "parallelization {level}={count}: the ranks of the launch are the \
                     distribution; set the workers of a rank with parallelization={{'threads': N}}"
                ),
            ));
        }
    }
    let served = match run.route {
        RunRoute::PeriodicDft => run.method == "dft",
        RunRoute::MolecularMeanField => matches!(run.method, "rhf" | "uhf"),
        RunRoute::MolecularQuantum | RunRoute::SuppliedQuantum => {
            run.quantum
                && run.objective == "single"
                && matches!(run.solver, "vqe" | "adapt")
                && run.shots <= 0.0
        }
        RunRoute::PeriodicQuantum => false,
    };
    if served {
        return Ok(());
    }
    Err(refusal(
        run,
        &format!("{} has no route on a group of ranks", describe(run)),
    ))
}

/// Refuses the forces or the stress of a run on a group when its route differentiates on one
/// process only: the crystal's analytic forces and stress are split, nothing else is.
pub fn refuse_unrouted_derivatives(
    ranks: usize,
    crystal: bool,
    method: &str,
    forces: bool,
    stress: bool,
) -> Result<(), RequestError> {
    if ranks <= 1 || !(forces || stress) || (crystal && method == "dft") {
        return Ok(());
    }
    let what = match (forces, stress) {
        (true, true) => "forces and stress",
        (true, false) => "forces",
        _ => "stress",
    };
    Err(RequestError::Engine(Error::Unsupported(format!(
        "this calculation runs on {ranks} ranks, and the {what} of method={} {} are not computed \
         on a group of ranks (only a crystal's analytic forces and stress are split over the \
         k-points); launch one process for them",
        repr(method),
        if crystal {
            "on a crystal"
        } else {
            "on a molecule"
        },
    ))))
}

fn describe(run: &RankRoute<'_>) -> String {
    let what = match run.route {
        RunRoute::PeriodicDft => "a crystal",
        RunRoute::PeriodicQuantum => "a crystal's supercell",
        RunRoute::MolecularMeanField | RunRoute::MolecularQuantum => "a molecule",
        RunRoute::SuppliedQuantum => "a supplied Hamiltonian",
    };
    let shots = if run.shots > 0.0 { " with shots" } else { "" };
    format!("method={} on {what}{shots}", repr(run.method))
}

fn refusal(run: &RankRoute<'_>, why: &str) -> RequestError {
    RequestError::Engine(Error::Unsupported(format!(
        "this calculation runs on {} ranks, and {why}. The routes that run on a group are \
         {DISTRIBUTED_ROUTES}; every other calculation is launched as one process, and a rank \
         never repeats a calculation another rank makes",
        run.ranks
    )))
}
