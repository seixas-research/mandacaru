//! What the plane-wave basis of `Mandacaru(method="dft", basis={"name": "planewave", ...})` is
//! built for, and what it refuses by name before any calculation: the keys of the basis option,
//! its dataset families and functionals, the options of the calculator it cannot carry, and the
//! cell it solves (a crystal, or one molecule alone in a box). The interface passes what the user
//! gave; the policy and the messages are these.

use crate::RequestError;
use mandacaru_math::Error;

/// The keys of the basis dict besides its name.
pub const KEYS: [&str; 3] = ["cutoff_energy", "paw_dataset", "family"];
/// The dataset families of the route: the PAW-LCAO libraries.
pub const FAMILIES: [&str; 1] = ["paw-lcao"];
/// The functionals of the route: the semilocal ones (the meta-GGA's kinetic-energy density with
/// its operator), the rVV10 correlation on the grid and the screened hybrid HSE06, alone or with
/// rVV10.
pub const FUNCTIONALS: [&str; 7] = [
    "lda",
    "pbe",
    "r2scan",
    "pbe+rvv10",
    "r2scan+rvv10",
    "hse06",
    "hse06+rvv10",
];
/// The keys of `periodic_scf_options` the plane-wave self-consistency reads.
pub const SCF_KEYS: [&str; 11] = [
    "max_iterations",
    "tolerance",
    "density_tolerance",
    "smearing",
    "width_ha",
    "mixing",
    "history",
    "algorithm",
    "spin_mixing",
    "eigensolver",
    "switch_tolerance",
];
/// The band solvers of the route (the dense `"direct"` is not one; `"auto"` selects `"davidson"`).
pub const EIGENSOLVERS: [&str; 4] = ["auto", "davidson", "rmm-diis", "mixed"];
/// The options of the calculator whose mere presence the route refuses.
pub const REFUSED_OPTIONS: [&str; 14] = [
    "load_crystal",
    "save_crystal",
    "checkpoint",
    "resume",
    "active_space",
    "save_hamiltonian",
    "load_hamiltonian",
    "hamiltonian",
    "native_model",
    "two_body",
    "scf_options",
    "mapping",
    "charge_analysis",
    "excited_state",
];

/// The refusal of a basis dict that names no cutoff (a bare name has none).
pub fn bare_name() -> RequestError {
    RequestError::Value(
        "the plane-wave basis needs a kinetic-energy cutoff: basis={'name': 'planewave', \
         'cutoff_energy': <eV>}"
            .into(),
    )
}

/// The refusal of a basis dict without `cutoff_energy`.
pub fn missing_cutoff() -> RequestError {
    RequestError::Value(
        "the plane-wave basis needs cutoff_energy (eV): basis={'name': 'planewave', \
         'cutoff_energy': <eV>}"
            .into(),
    )
}

/// The refusal of keys beyond [`KEYS`] (`unknown`: their Python list, as the user reads it).
pub fn unknown_keys(unknown: &str) -> RequestError {
    RequestError::Type(format!(
        "planewave accepts cutoff_energy, paw_dataset and family, not {unknown}"
    ))
}

/// The canonical family name (`canonical`: what the family registry resolved `given` to, `None`
/// when it knows none) when the route reads its datasets, else the refusal (`given`: the user's
/// value as its repr).
pub fn family(canonical: Option<&str>, given: &str) -> Result<String, RequestError> {
    canonical
        .filter(|name| FAMILIES.contains(name))
        .map(str::to_owned)
        .ok_or_else(|| {
            RequestError::Value(format!(
                "the plane-wave basis reads the datasets of {}, not family={given}",
                FAMILIES.join(" or ")
            ))
        })
}

/// What the calculator was given, as far as the route cares.
pub struct Options<'a> {
    pub method: &'a str,
    pub xc: &'a str,
    /// The van der Waals option; the rVV10 correlation is the one the route builds.
    pub vdw: Option<&'a str>,
    pub solvent: bool,
    pub electric_field: bool,
    /// `n_electrons` or a nonzero `charge`.
    pub charged: bool,
    pub eigensolver: Option<&'a str>,
    /// The names of the options of [`REFUSED_OPTIONS`] that were given.
    pub given: Vec<&'a str>,
    /// The keys of `periodic_scf_options`.
    pub scf_keys: Vec<&'a str>,
}

/// Every option the route does not build, named together; `Ok` when it builds them all.
pub fn refusals(options: &Options) -> Result<(), RequestError> {
    let mut refused: Vec<String> = Vec::new();
    if options.method != "dft" {
        refused.push(format!(
            "method='{}' (the plane-wave basis solves the Kohn-Sham problem: method='dft')",
            options.method
        ));
    }
    if !FUNCTIONALS.contains(&options.xc) {
        refused.push(format!(
            "xc='{}' (the plane-wave Hamiltonian is built for {})",
            options.xc,
            FUNCTIONALS.join(", ")
        ));
    }
    let named = [
        ("vdw", options.vdw.is_some_and(|vdw| vdw != "rvv10")),
        ("solvent", options.solvent),
        ("electric_field", options.electric_field),
        ("n_electrons and charge", options.charged),
    ];
    refused.extend(
        named
            .iter()
            .filter(|(_, given)| *given)
            .map(|(name, _)| (*name).to_owned()),
    );
    if let Some(given) = options.eigensolver {
        let canonical = given.to_lowercase().replace('_', "-");
        if !EIGENSOLVERS.contains(&canonical.as_str()) {
            refused.push(format!(
                "eigensolver='{given}' (the plane-wave bands are solved by davidson, rmm-diis or \
                 mixed)"
            ));
        }
    }
    refused.extend(
        REFUSED_OPTIONS
            .iter()
            .filter(|key| options.given.contains(key))
            .map(|key| (*key).to_owned()),
    );
    let other: Vec<String> = options
        .scf_keys
        .iter()
        .filter(|key| !SCF_KEYS.contains(key))
        .map(|key| format!("'{key}'"))
        .collect();
    if !other.is_empty() {
        refused.push(format!(
            "periodic_scf_options [{}] (the plane-wave SCF reads {})",
            other.join(", "),
            SCF_KEYS.join(", ")
        ));
    }
    if refused.is_empty() {
        return Ok(());
    }
    Err(RequestError::Engine(Error::Unsupported(format!(
        "the plane-wave basis is not built for {}",
        refused.join("; ")
    ))))
}

/// Whether the structure is solved as one cluster in its box (`true`) or as a crystal (`false`):
/// periodic along all three axes is a crystal; along none, in a cell of its own, an isolated
/// molecule (the Coulomb kernel is truncated: Gamma only, no stress). Any other boundary, or no
/// cell, is refused. `cell` is `None` for no structure, else the boundary flags and whether the
/// cell has any extent.
pub fn cluster(cell: Option<([bool; 3], bool)>) -> Result<bool, RequestError> {
    let unsupported = |text: &str| RequestError::Engine(Error::Unsupported(text.to_owned()));
    let Some((pbc, extent)) = cell else {
        return Err(unsupported(
            "the plane-wave basis needs a structure in a cell",
        ));
    };
    if pbc.iter().all(|&flag| flag) {
        Ok(false)
    } else if pbc.iter().any(|&flag| flag) {
        Err(unsupported(
            "the plane-wave basis is built for a structure periodic along all three axes or along \
             none (a molecule in a box)",
        ))
    } else if !extent {
        Err(unsupported(
            "a molecule in the plane-wave basis needs a cell: the box that holds it",
        ))
    } else {
        Ok(true)
    }
}
