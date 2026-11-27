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
        let error = resolve("ccsd").unwrap_err().to_string();
        assert!(error.starts_with("unsupported native method 'ccsd'; available: rhf, uhf"));
        let error = resolve("bloch-vqe").unwrap_err().to_string();
        assert!(error.starts_with("'bloch-vqe' is not a method name: use method='vqe'"));
    }
}
