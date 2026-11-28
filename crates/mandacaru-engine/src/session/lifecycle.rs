//! Calculation lifecycle orchestration (`Session`): route resolution, option consistency,
//! derivative/property validation, unit conversion, and result/checkpoint assembly.
//!
//! Moving these decisions into `mandacaru-engine` keeps `src/mandacaru/calculation.py` a thin
//! ASE adapter while guaranteeing one source of truth for validation messages and routes.

use crate::format::repr;
use crate::methods::Capability;
use crate::request;
use crate::RequestError;
use mandacaru_math::units::{self, energy_factor, EnergyConversion, Quantity};
use mandacaru_math::Error;

/// The execution route resolved by [`validate_run`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunRoute {
    PeriodicDft,
    PeriodicQuantum,
    MolecularMeanField,
    MolecularQuantum,
    SuppliedQuantum,
}

impl RunRoute {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PeriodicDft => "periodic_dft",
            Self::PeriodicQuantum => "periodic_quantum",
            Self::MolecularMeanField => "molecular_mean_field",
            Self::MolecularQuantum => "molecular_quantum",
            Self::SuppliedQuantum => "supplied_quantum",
        }
    }
}

/// The mean-field SCF dispatch route resolved by [`resolve_mean_field_route`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeanFieldRoute {
    SpinorNoncollinear,
    SpinorKohnSham,
    KohnSham { unrestricted: bool },
    HartreeFock(&'static str),
}

/// Inputs to [`validate_run`].
pub struct RunValidation<'a> {
    pub capability: Capability,
    pub log_expressivity: bool,
    pub shots: f64,
    pub taper: bool,
    pub has_geometry: bool,
    pub is_periodic: bool,
    pub has_load_crystal: bool,
    pub has_supplied_quantum: bool,
    pub crystal_orbitals: &'a str,
    pub kpts_workers: usize,
    pub bands_workers: usize,
    pub exxdiv_treatment: &'a str,
    pub xc: &'a str,
}

/// Validates `run()` preconditions and resolves the execution route.
pub fn validate_run(v: &RunValidation<'_>) -> Result<RunRoute, RequestError> {
    if v.log_expressivity && (v.capability.name != "adapt-vqe" || v.shots > 0.0) {
        return Err(RequestError::Value(
            "log_expressivity samples the state fidelities of the grown ansatz: it needs \
             method='adapt-vqe' without shots"
                .into(),
        ));
    }
    if v.log_expressivity && v.taper {
        return Err(RequestError::Value(
            "log_expressivity compares with the Haar dimension of the particle-number \
             sector, which a tapered register does not have: use taper=False"
                .into(),
        ));
    }
    if (!v.has_geometry || !v.is_periodic) && v.crystal_orbitals != "k-space" {
        return Err(RequestError::Value(
            "crystal_orbitals applies to a crystal; this structure has no periodic \
             axis: remove the option"
                .into(),
        ));
    }
    if ((v.has_geometry && v.is_periodic) || v.has_load_crystal) && v.capability.name == "dft" {
        return Ok(RunRoute::PeriodicDft);
    }
    if v.has_geometry && v.is_periodic && v.capability.quantum {
        return Ok(RunRoute::PeriodicQuantum);
    }
    if v.has_geometry && v.is_periodic && !v.capability.quantum {
        return Ok(RunRoute::PeriodicDft);
    }
    if v.has_geometry {
        for (level, count) in [("kpts", v.kpts_workers), ("bands", v.bands_workers)] {
            if count > 1 {
                return Err(RequestError::Value(format!(
                    "parallelization {level}={count} distributes the k-points and \
                     the exchange states of a crystal; this structure has no periodic \
                     axis: use parallelization={{'threads': N}}"
                )));
            }
        }
        request::refuse_exchange_divergence_without_hybrid(v.exxdiv_treatment, v.xc, false)?;
        return Ok(if v.capability.quantum {
            RunRoute::MolecularQuantum
        } else {
            RunRoute::MolecularMeanField
        });
    }
    if v.capability.quantum && v.has_supplied_quantum {
        return Ok(RunRoute::SuppliedQuantum);
    }
    Err(RequestError::Value(
        "provide a geometry, cached Hamiltonian, or cached crystal".into(),
    ))
}

/// Validates mutual exclusion and completeness of supplied models, Hamiltonians, and caches.
/// Flags describing supplied models, Hamiltonians, and resource overrides.
#[derive(Clone, Copy, Debug)]
pub struct SuppliedSources {
    pub quantum: bool,
    pub has_native_model: bool,
    pub has_resources: bool,
    pub has_parallelization: bool,
    pub has_load_hamiltonian: bool,
    pub has_load_crystal: bool,
    pub has_hamiltonian: bool,
    pub has_hamiltonian_orbitals: bool,
    pub has_hamiltonian_particles: bool,
}

pub fn validate_supplied_sources(sources: SuppliedSources) -> Result<(), RequestError> {
    let SuppliedSources {
        quantum,
        has_native_model,
        has_resources,
        has_parallelization,
        has_load_hamiltonian,
        has_load_crystal,
        has_hamiltonian,
        has_hamiltonian_orbitals,
        has_hamiltonian_particles,
    } = sources;
    if has_native_model && (has_resources || has_parallelization) {
        return Err(RequestError::Value(
            "a supplied model retains its context; configure resources and \
             parallelization on its originating calculation"
                .into(),
        ));
    }
    let cached_count = usize::from(has_native_model)
        + usize::from(has_load_hamiltonian)
        + usize::from(has_load_crystal);
    if cached_count > 1 {
        return Err(RequestError::Value(
            "supply only one native model or cached problem".into(),
        ));
    }
    if has_hamiltonian {
        if has_load_hamiltonian || has_native_model || has_load_crystal {
            return Err(RequestError::Value(
                "supply one Hamiltonian, native model, or cached problem".into(),
            ));
        }
        if !has_hamiltonian_orbitals || !has_hamiltonian_particles {
            return Err(RequestError::Value(
                "a supplied Hamiltonian needs n_spatial_orbitals and num_particles".into(),
            ));
        }
    }
    if !quantum && (has_load_hamiltonian || has_native_model || has_hamiltonian) {
        return Err(RequestError::Value(
            "mean-field calculations require a geometry or cached crystal".into(),
        ));
    }
    Ok(())
}

/// Returns the ASE `implemented_properties` list for a calculator configuration.
pub fn implemented_properties(
    capability: Capability,
    taper: bool,
    kinetic: &str,
) -> Vec<&'static str> {
    let mut values = vec!["energy", "free_energy"];
    if capability.name == "dft" || capability.quantum {
        values.push("stress");
    }
    if capability.name == "dft" {
        values.push("magmom");
    }
    if capability.forces && !taper && kinetic == "spectral" {
        values.push("forces");
    }
    values
}

/// Resolves the molecular mean-field SCF route and checks noncollinear/smearing compatibility.
pub fn resolve_mean_field_route(
    method: &str,
    has_moment_vectors: bool,
    has_molecular_smearing: bool,
    has_spin_orbit: bool,
    particles: (usize, usize),
    unrestricted: bool,
) -> Result<MeanFieldRoute, RequestError> {
    if has_moment_vectors && method != "dft" {
        return Err(RequestError::Engine(Error::Unsupported(format!(
            "noncollinear initial moments (one vector per atom) start spinor Kohn-Sham: \
             they need method='dft', not {}",
            repr(method)
        ))));
    }
    if has_molecular_smearing && has_moment_vectors {
        return Err(RequestError::Engine(Error::Unsupported(
            "smearing is not available from a noncollinear start (one moment vector \
             per atom): that route fills integer spinor occupations"
                .into(),
        )));
    }
    if method == "dft" && has_moment_vectors {
        Ok(MeanFieldRoute::SpinorNoncollinear)
    } else if method == "dft" && has_spin_orbit {
        Ok(MeanFieldRoute::SpinorKohnSham)
    } else if method == "dft" {
        Ok(MeanFieldRoute::KohnSham {
            unrestricted: unrestricted || particles.0 != particles.1,
        })
    } else {
        let kind = match method {
            "rhf" => "rhf",
            "uhf" => "uhf",
            "ghf" => "ghf",
            _ if has_spin_orbit => "ghf",
            _ if particles.0 == particles.1 => "rhf",
            _ => "uhf",
        };
        Ok(MeanFieldRoute::HartreeFock(kind))
    }
}

/// Resolved derivative plan returned by [`validate_calculate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalculatePlan {
    pub want_forces: bool,
    pub want_stress: bool,
    pub stress_nonperiodic: bool,
    pub need_force_grid: bool,
    pub project_translation: bool,
    pub internal_forces: bool,
}

/// Validates requested ASE properties (`forces`, `stress`) and computes derivative flags.
/// Inputs for validating requested ASE properties (`forces`, `stress`).
#[derive(Clone, Copy, Debug)]
pub struct CalculateSpec<'a> {
    pub capability: Capability,
    pub properties: &'a [String],
    pub is_periodic: bool,
    pub precision: &'a str,
    pub taper: bool,
    pub kinetic: &'a str,
    pub project_translation_false: bool,
    pub n_atoms: usize,
    pub is_paw_basis: bool,
}

pub fn validate_calculate(spec: CalculateSpec<'_>) -> Result<CalculatePlan, RequestError> {
    let CalculateSpec {
        capability,
        properties,
        is_periodic,
        precision,
        taper,
        kinetic,
        project_translation_false,
        n_atoms,
        is_paw_basis,
    } = spec;
    let want_forces = properties.iter().any(|p| p == "forces");
    let want_stress = properties.iter().any(|p| p == "stress");
    if want_forces && (!capability.forces || taper || (!is_periodic && kinetic != "spectral")) {
        return Err(RequestError::Engine(Error::Unsupported(
            "forces require a supported native calculation with spectral kinetic energy".into(),
        )));
    }
    if want_stress && !is_periodic {
        return Ok(CalculatePlan {
            want_forces,
            want_stress,
            stress_nonperiodic: true,
            need_force_grid: false,
            project_translation: false,
            internal_forces: false,
        });
    }
    if (want_forces || want_stress) && precision == "float32" && is_periodic {
        return Err(RequestError::Value(
            "precision='float32' does not support crystal forces or stress: the \
             analytic derivative engines read float64 data only (the float32 energy \
             is unaffected); use precision='float64'"
                .into(),
        ));
    }
    if want_forces && precision == "float32" && !is_periodic && capability.quantum {
        return Err(RequestError::Value(
            "precision='float32' does not support quantum-method forces: the \
             analytic variational force (orbital response and Z-vector \
             correction) is implemented in float64 only; use precision='float64'"
                .into(),
        ));
    }
    let project_translation = !project_translation_false && n_atoms > 1 && !is_periodic;
    let internal_forces = project_translation && capability.quantum && is_paw_basis;
    Ok(CalculatePlan {
        want_forces,
        want_stress,
        stress_nonperiodic: false,
        need_force_grid: want_forces && !is_periodic,
        project_translation,
        internal_forces,
    })
}

/// Validates periodic DFT pre-solve preconditions (method, excited_state, functional, loaded file).
pub fn validate_periodic_entry(
    method: &str,
    has_excited_state: bool,
    xc: &str,
) -> Result<(), RequestError> {
    if method != "dft" {
        return Err(RequestError::Engine(Error::Unsupported(
            "periodic geometry calculations currently provide native DFT".into(),
        )));
    }
    if has_excited_state {
        return Err(RequestError::Engine(Error::Unsupported(
            "excited_state follows one excited state of a molecule; a crystal's excitations \
             are get_excitations()"
                .into(),
        )));
    }
    if !matches!(
        xc,
        "lda" | "pbe" | "r2scan" | "pbe+rvv10" | "r2scan+rvv10" | "hse06"
    ) {
        return Err(RequestError::Engine(Error::Unsupported(format!(
            "periodic calculation does not support functional {}",
            repr(xc)
        ))));
    }
    Ok(())
}

/// Validates a loaded/configured crystal's precision, functional, and exchange divergence treatment.
pub fn validate_periodic_post_load(
    requested_xc: Option<&str>,
    xc: &str,
    precision: &str,
    loaded_crystal_path: Option<&str>,
    loaded_precision: Option<&str>,
    crystal_functional: &str,
    exxdiv_treatment: &str,
) -> Result<(), RequestError> {
    if let (Some(path), Some(stored)) = (loaded_crystal_path, loaded_precision) {
        if stored != precision {
            return Err(RequestError::Value(format!(
                "crystal file {} stores {stored}; construct Mandacaru(precision={}) \
                 (this calculator has precision={})",
                repr(path),
                repr(stored),
                repr(precision)
            )));
        }
    }
    if requested_xc.is_some() && xc != crystal_functional {
        return Err(RequestError::Value(
            "xc disagrees with the crystal functional".into(),
        ));
    }
    request::refuse_exchange_divergence_without_hybrid(exxdiv_treatment, crystal_functional, true)
}

/// Validates finite-size correction inputs and returns the canonical scheme name.
pub fn validate_finite_size(
    scheme: &str,
    method: &str,
    is_periodic: bool,
    has_spin_orbit: bool,
) -> Result<&'static str, RequestError> {
    let canonical = match scheme.trim().to_lowercase().as_str() {
        "mpc" => "mpc",
        "ccmh" => "ccmh",
        "kzk" => "kzk",
        other => {
            return Err(RequestError::Value(format!(
                "unknown finite-size scheme {}; choose 'mpc' (model periodic Coulomb), \
                 'ccmh' (Chiesa-Ceperley-Martin-Holzmann) or 'kzk' (Kwee-Zhang-Krakauer).",
                repr(other)
            )))
        }
    };
    if !is_periodic {
        return Err(RequestError::Value(format!(
            "method {} is not periodic, so its electrons have no images and there is no \
             exchange-correlation hole self-interaction to remove. The correction is defined \
             against the periodic Coulomb kernel; a molecule is already computed with the \
             isolated one.",
            repr(method)
        )));
    }
    if method == "dft" {
        return Err(RequestError::Value(
            "finite-size corrections are diagnostics for many-body states and are not \
             supported for method='dft' (whose supercell error is k-point sampling)."
                .into(),
        ));
    }
    if has_spin_orbit {
        return Err(RequestError::Engine(Error::Unsupported(
            "finite-size corrections read spin-free density matrices: a spin-orbit \
             crystal's spinor model has none"
                .into(),
        )));
    }
    Ok(canonical)
}

/// Converts Hubbard linear-response shift amplitudes and tolerances to Hartree.
pub struct HubbardResponseUnits {
    pub unit: &'static str,
    pub energy_scale: f64,
    pub alphas_ha: Vec<f64>,
    pub tolerance_ha: Option<f64>,
    pub spread_tolerance_ha: Option<f64>,
}

pub fn hubbard_response_units(
    alphas: &[f64],
    tolerance: Option<f64>,
    spread_tolerance: Option<f64>,
    atomic_units: bool,
) -> HubbardResponseUnits {
    let unit = if atomic_units { "Ha" } else { "eV" };
    let factor = energy_factor(unit).unwrap_or(1.0);
    let to_ha = EnergyConversion::ToHartree(factor);
    let energy_scale = if atomic_units {
        1.0
    } else {
        units::HARTREE_TO_EV
    };
    HubbardResponseUnits {
        unit,
        energy_scale,
        alphas_ha: alphas.iter().map(|&a| to_ha.apply(a)).collect(),
        tolerance_ha: tolerance.map(|t| to_ha.apply(t)),
        spread_tolerance_ha: spread_tolerance.map(|s| to_ha.apply(s)),
    }
}

/// Computes the ASE `results` dictionary values (`energy`, `free_energy`, optional `magmom`).
pub fn run_results(
    energy_ha: f64,
    free_energy_ha: f64,
    cells: usize,
    is_dft: bool,
    periodic_magmom: Option<f64>,
    particles: Option<(usize, usize)>,
) -> Result<(f64, f64, Option<f64>), RequestError> {
    let converted = units::to_user(
        &[energy_ha, free_energy_ha],
        Quantity::Energy,
        false,
        cells as u64,
    )?;
    let energy = converted.first().copied().unwrap_or(0.0);
    let free_energy = converted.get(1).copied().unwrap_or(0.0);
    let magmom = if is_dft {
        if let Some(m) = periodic_magmom {
            Some(m)
        } else {
            particles.map(|(alpha, beta)| {
                let (unpaired, _, _) =
                    mandacaru_math::derived::spin_summary(alpha as u64, beta as u64);
                unpaired
            })
        }
    } else {
        None
    };
    Ok((energy, free_energy, magmom))
}

/// Returns the checkpoint method label for a quantum calculation.
pub fn checkpoint_method_name(capability: Capability) -> &'static str {
    match capability.solver {
        "adapt" => "adapt-vqe",
        "vqe" => "vqe",
        _ => capability.name,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::methods;

    fn cap(name: &str) -> Capability {
        methods::resolve(name).expect("known method")
    }

    #[test]
    fn validate_run_routes_and_refusals() {
        let base = RunValidation {
            capability: cap("dft"),
            log_expressivity: false,
            shots: 0.0,
            taper: false,
            has_geometry: true,
            is_periodic: false,
            has_load_crystal: false,
            has_supplied_quantum: false,
            crystal_orbitals: "k-space",
            kpts_workers: 1,
            bands_workers: 1,
            exxdiv_treatment: "none",
            xc: "pbe",
        };
        assert_eq!(validate_run(&base), Ok(RunRoute::MolecularMeanField));

        let periodic_dft = RunValidation {
            is_periodic: true,
            ..base
        };
        assert_eq!(validate_run(&periodic_dft), Ok(RunRoute::PeriodicDft));

        let periodic_q = RunValidation {
            capability: cap("adapt-vqe"),
            is_periodic: true,
            ..base
        };
        assert_eq!(validate_run(&periodic_q), Ok(RunRoute::PeriodicQuantum));

        let supplied_q = RunValidation {
            capability: cap("vqe"),
            has_geometry: false,
            has_supplied_quantum: true,
            ..base
        };
        assert_eq!(validate_run(&supplied_q), Ok(RunRoute::SuppliedQuantum));

        let bad_expr = RunValidation {
            capability: cap("vqe"),
            log_expressivity: true,
            ..base
        };
        assert!(matches!(
            validate_run(&bad_expr),
            Err(RequestError::Value(_))
        ));

        let bad_kpts = RunValidation {
            kpts_workers: 2,
            ..base
        };
        assert!(matches!(
            validate_run(&bad_kpts),
            Err(RequestError::Value(_))
        ));
    }

    #[test]
    fn resolve_mean_field_routes_and_noncollinear_refusals() {
        assert_eq!(
            resolve_mean_field_route("dft", true, false, false, (1, 1), false),
            Ok(MeanFieldRoute::SpinorNoncollinear)
        );
        assert!(matches!(
            resolve_mean_field_route("rhf", true, false, false, (1, 1), false),
            Err(RequestError::Engine(Error::Unsupported(_)))
        ));
        assert!(matches!(
            resolve_mean_field_route("dft", true, true, false, (1, 1), false),
            Err(RequestError::Engine(Error::Unsupported(_)))
        ));
        assert_eq!(
            resolve_mean_field_route("dft", false, false, true, (1, 1), false),
            Ok(MeanFieldRoute::SpinorKohnSham)
        );
        assert_eq!(
            resolve_mean_field_route("dft", false, false, false, (2, 1), false),
            Ok(MeanFieldRoute::KohnSham { unrestricted: true })
        );
        assert_eq!(
            resolve_mean_field_route("adapt-vqe", false, false, false, (1, 1), false),
            Ok(MeanFieldRoute::HartreeFock("rhf"))
        );
        assert_eq!(
            resolve_mean_field_route("adapt-vqe", false, false, true, (1, 1), false),
            Ok(MeanFieldRoute::HartreeFock("ghf"))
        );
    }

    #[test]
    fn validate_calculate_checks_precision_and_projection() {
        let props = vec!["forces".to_string()];
        let plan = validate_calculate(CalculateSpec {
            capability: cap("adapt-vqe"),
            properties: &props,
            is_periodic: false,
            precision: "float64",
            taper: false,
            kinetic: "spectral",
            project_translation_false: false,
            n_atoms: 2,
            is_paw_basis: true,
        })
        .expect("valid forces");
        assert!(plan.want_forces);
        assert!(plan.need_force_grid);
        assert!(plan.project_translation);
        assert!(plan.internal_forces);

        let f32_err = validate_calculate(CalculateSpec {
            capability: cap("adapt-vqe"),
            properties: &props,
            is_periodic: false,
            precision: "float32",
            taper: false,
            kinetic: "spectral",
            project_translation_false: false,
            n_atoms: 2,
            is_paw_basis: false,
        });
        assert!(matches!(f32_err, Err(RequestError::Value(_))));

        let stress_mol = validate_calculate(CalculateSpec {
            capability: cap("dft"),
            properties: &["stress".to_string()],
            is_periodic: false,
            precision: "float64",
            taper: false,
            kinetic: "spectral",
            project_translation_false: false,
            n_atoms: 2,
            is_paw_basis: true,
        })
        .expect("nonperiodic stress returns flag");
        assert!(stress_mol.stress_nonperiodic);
    }

    #[test]
    fn validate_finite_size_and_units() {
        assert_eq!(validate_finite_size(" MPC ", "vqe", true, false), Ok("mpc"));
        assert!(matches!(
            validate_finite_size("mpc", "dft", true, false),
            Err(RequestError::Value(_))
        ));
        assert!(matches!(
            validate_finite_size("mpc", "vqe", true, true),
            Err(RequestError::Engine(Error::Unsupported(_)))
        ));
        let u = hubbard_response_units(&[0.05, 0.1], Some(0.01), None, false);
        assert_eq!(u.unit, "eV");
        assert_eq!(u.alphas_ha.len(), 2);
        assert!(u.tolerance_ha.is_some());
        assert!(u.spread_tolerance_ha.is_none());
    }

    #[test]
    fn run_results_converts_energy_and_magmom() {
        let (e, fe, mag) =
            run_results(-1.0, -1.0, 2, true, None, Some((3, 1))).expect("valid cells");
        assert!((e - (-0.5 * mandacaru_math::units::HARTREE_TO_EV)).abs() < 1e-12);
        assert!((fe - e).abs() < 1e-12);
        assert_eq!(mag, Some(2.0));
    }
}
