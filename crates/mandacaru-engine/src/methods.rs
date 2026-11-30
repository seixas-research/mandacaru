//! The methods a calculation can run and what each can do: the one table the interface reads
//! (`Mandacaru(method=...)`).

use crate::{format::repr, RequestError};

/// What a method can do. `default_pool` is the operator pool a quantum method uses when `pool=`
/// is left out (`None` for a classical method, which has no pool): the growing ADAPT methods
/// default to `"ceo"`, every other quantum method keeps `"fermionic"`, because a fixed ansatz and
/// the search methods are built on the fermionic excitations. A spinor model (its spin slots are
/// not spins) takes their spin-orbit counterparts: `"spin-orbit-generalized"` for the growing
/// ADAPT methods, `"spin-orbit"` (the excitations of the reference) for the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capability {
    pub name: &'static str,
    pub quantum: bool,
    pub forces: bool,
    pub periodic: bool,
    pub default_pool: Option<&'static str>,
    /// `"single"` or `"subspace"`.
    pub objective: &'static str,
    /// `"mean-field"`, `"vqe"`, `"adapt"` or `"search"`.
    pub solver: &'static str,
    pub learned: bool,
}

/// Why a molecule's point group leaves the pool of a subspace method or of `vqe` whole.
pub const WHOLE_POOL_EXCITED: &str =
    "the method can look for excited states, so every irrep must be reachable";
/// Why it leaves the pool of an architecture-search method whole.
pub const WHOLE_POOL_LEARNED: &str =
    "learned-proposal method: its trained model reads the whole pool";

/// Why any other method keeps it whole: it has not declared that the point group may prune it.
pub const WHOLE_POOL_UNDECLARED: &str = "the method does not declare a point-group pool";

/// The methods whose operator pool a molecule's point group prunes: an explicit allowlist, so a
/// method added to the table keeps its whole pool until it is named here.
const POINT_GROUP_POOL: &[&str] = &["adapt-vqe"];

impl Capability {
    /// The one owner of which methods keep the whole operator pool on a molecule with
    /// `symmetry` on (`ProblemOptions::whole_pool`), and the reason the run log states; `None`
    /// only for a method in [`POINT_GROUP_POOL`], whose pool the point group prunes. Every other
    /// method keeps the pool whole, for the first reason that applies:
    /// - A run that looks for more than the lowest state: a subspace method
    ///   (`objective == "subspace"`) and the fixed ansatz of `vqe`, whose states
    ///   `Mandacaru.energy_levels` deflates after the run. A pruned pool stays in the reference's
    ///   irrep and would report another state in place of a lower one.
    /// - The search methods (`vasqa`, `valsqa`): their proposal graph has the pool as nodes, and
    ///   the trained model and the shared proposal store were built on the whole pool.
    /// - Any other method, a classical one included: it has not declared a point-group pool.
    pub fn whole_pool_reason(&self) -> Option<&'static str> {
        if POINT_GROUP_POOL.contains(&self.name) {
            None
        } else if self.quantum && (self.objective == "subspace" || self.solver == "vqe") {
            Some(WHOLE_POOL_EXCITED)
        } else if self.quantum && self.solver == "search" {
            Some(WHOLE_POOL_LEARNED)
        } else {
            Some(WHOLE_POOL_UNDECLARED)
        }
    }
}

const fn classical(name: &'static str, periodic: bool) -> Capability {
    Capability {
        name,
        quantum: false,
        forces: true,
        periodic,
        default_pool: None,
        objective: "single",
        solver: "mean-field",
        learned: false,
    }
}

const fn quantum(
    name: &'static str,
    periodic: bool,
    default_pool: &'static str,
    objective: &'static str,
    solver: &'static str,
    learned: bool,
) -> Capability {
    Capability {
        name,
        quantum: true,
        forces: true,
        periodic,
        default_pool: Some(default_pool),
        objective,
        solver,
        learned,
    }
}

/// Every method, in the order the interface lists them.
pub const METHODS: &[Capability] = &[
    classical("rhf", false),
    classical("uhf", false),
    classical("ghf", false),
    classical("dft", true),
    quantum("vqe", true, "fermionic", "single", "vqe", false),
    quantum("adapt-vqe", true, "ceo", "single", "adapt", false),
    quantum("subspace-vqe", false, "fermionic", "subspace", "vqe", false),
    quantum(
        "subspace-adapt-vqe",
        false,
        "ceo",
        "subspace",
        "adapt",
        false,
    ),
    quantum("vasqa", true, "fermionic", "single", "search", false),
    quantum("valsqa", true, "fermionic", "single", "search", true),
    quantum(
        "subspace-vasqa",
        true,
        "fermionic",
        "subspace",
        "search",
        false,
    ),
    quantum(
        "subspace-valsqa",
        true,
        "fermionic",
        "subspace",
        "search",
        true,
    ),
];

/// The capability of `name`, or the refusal naming the methods.
pub fn resolve(name: &str) -> Result<Capability, RequestError> {
    if let Some(base) = name.strip_prefix("bloch-") {
        if find(base).is_some() {
            return Err(RequestError::Value(format!(
                "{} is not a method name: use method={}, which solves a crystal (any periodic \
                 axis in atoms.pbc) as the Born-von Karman supercell of kpts",
                repr(name),
                repr(base)
            )));
        }
    }
    find(name).ok_or_else(|| {
        RequestError::Value(format!(
            "unsupported native method {}; available: {}",
            repr(name),
            METHODS
                .iter()
                .map(|m| m.name)
                .collect::<Vec<_>>()
                .join(", ")
        ))
    })
}

fn find(name: &str) -> Option<Capability> {
    METHODS.iter().copied().find(|m| m.name == name)
}

/// The methods matching `keep`, by name.
pub fn names(keep: impl Fn(&Capability) -> bool) -> Vec<&'static str> {
    METHODS.iter().filter(|m| keep(m)).map(|m| m.name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_method_resolves_and_an_unknown_one_names_the_methods() {
        let adapt = resolve("adapt-vqe").unwrap();
        assert!(adapt.quantum && adapt.solver == "adapt" && adapt.default_pool == Some("ceo"));
        assert!(!resolve("dft").unwrap().quantum && resolve("dft").unwrap().periodic);
        // Only `adapt-vqe` lets a molecule's point group prune the pool; the others keep it whole,
        // for the excited states they can reach or (the search methods) the proposal graph.
        let kept = |reason: &'static str| names(|m| m.whole_pool_reason() == Some(reason));
        assert_eq!(
            kept(WHOLE_POOL_EXCITED),
            [
                "vqe",
                "subspace-vqe",
                "subspace-adapt-vqe",
                "subspace-vasqa",
                "subspace-valsqa"
            ]
        );
        assert_eq!(kept(WHOLE_POOL_LEARNED), ["vasqa", "valsqa"]);
        // The two texts the run log shows after `none dropped:` read as plain facts.
        assert_eq!(
            WHOLE_POOL_LEARNED,
            "learned-proposal method: its trained model reads the whole pool"
        );
        assert_eq!(
            WHOLE_POOL_EXCITED,
            "the method can look for excited states, so every irrep must be reachable"
        );
        // The allowlist fails closed: the only method that prunes is `adapt-vqe`, by name, and
        // every other one (a classical method included) keeps the whole pool.
        assert_eq!(names(|m| m.whole_pool_reason().is_none()), ["adapt-vqe"]);
        assert_eq!(
            kept(WHOLE_POOL_UNDECLARED),
            ["rhf", "uhf", "ghf", "dft"],
            "a method with no declared pool keeps it whole"
        );
        assert_eq!(
            WHOLE_POOL_UNDECLARED,
            "the method does not declare a point-group pool"
        );
        // A method that shares the solver of `adapt-vqe` under another name is not pruned: the
        // table prunes by name, not by what the method looks like.
        let unlisted = Capability {
            name: "adapt-vqe-variant",
            ..adapt
        };
        assert_eq!(unlisted.solver, "adapt");
        assert_eq!(unlisted.whole_pool_reason(), Some(WHOLE_POOL_UNDECLARED));
        let error = resolve("ccsd").unwrap_err().to_string();
        assert!(error.starts_with("unsupported native method 'ccsd'; available: rhf, uhf"));
        let error = resolve("bloch-vqe").unwrap_err().to_string();
        assert!(error.starts_with("'bloch-vqe' is not a method name: use method='vqe'"));
    }
}
