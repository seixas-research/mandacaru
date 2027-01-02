//! Single-source-of-truth SCF policy, option parsing, defaults, and human-readable log labels
//! shared across molecules, all-electron NAO crystals, PAW-NAO crystals, and periodic solvers.
//!
//! Having ONE parser and ONE resolution function guarantees that every solver and every
//! `[SCF SETUP]` log block agree identically on the resolved algorithm, eigensolver, initial
//! guess, preconditioner, mixing parameters, and level shift.
use mandacaru_math::{Error, Result};

fn invalid(msg: impl Into<String>) -> Error {
    Error::Invalid(msg.into())
}

/// SCF update algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ScfAlgorithm {
    #[default]
    Diis,
    Linear,
    Damped,
}

impl ScfAlgorithm {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "diis" | "pulay" | "pulay-diis" => Ok(Self::Diis),
            "linear" => Ok(Self::Linear),
            "damped" | "damping" => Ok(Self::Damped),
            other => Err(invalid(format!(
                "unknown SCF algorithm {other:?}; use 'diis', 'pulay', 'linear' or 'damped'"
            ))),
        }
    }

    pub fn log_label(self) -> &'static str {
        match self {
            Self::Diis => "pulay-diis",
            Self::Linear => "linear",
            Self::Damped => "damped",
        }
    }
}

/// Initial Hamiltonian guess for SCF.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum InitialGuess {
    #[default]
    Auto,
    HCore,
    Sap,
}

impl InitialGuess {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "auto" => Ok(Self::Auto),
            "hcore" | "core" => Ok(Self::HCore),
            "sap" => Ok(Self::Sap),
            other => Err(invalid(format!(
                "unknown SCF initial_guess {other:?}; use 'auto', 'sap' or 'hcore'"
            ))),
        }
    }

    /// Resolves `self` into whether SAP should be used (`true` = SAP, `false` = HCore).
    pub fn resolve_use_sap(self, is_f64: bool, has_sap: bool) -> Result<bool> {
        match self {
            Self::Auto => Ok(is_f64 && has_sap),
            Self::HCore => Ok(false),
            Self::Sap => {
                if !is_f64 {
                    return Err(Error::Unsupported(
                        "initial_guess='sap' is built at float64 only".into(),
                    ));
                }
                Ok(has_sap)
            }
        }
    }
}

/// SCF eigensolver choice.
///
/// Note: `Auto` always resolves to `Direct` for NAO crystals. `Pexsi` is only ever used when
/// explicitly selected by the user.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum EigensolverKind {
    #[default]
    Auto,
    Direct,
    Davidson,
    RmmDiis,
    Mixed,
    Pexsi,
}

impl EigensolverKind {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "auto" => Ok(Self::Auto),
            "direct" | "dense" | "lapack" => Ok(Self::Direct),
            "davidson" => Ok(Self::Davidson),
            "rmm-diis" | "rmmdiis" => Ok(Self::RmmDiis),
            "mixed" => Ok(Self::Mixed),
            "pexsi" => Ok(Self::Pexsi),
            other => Err(invalid(format!(
                "unknown SCF eigensolver {other:?}; use 'auto', 'direct', 'davidson', 'rmm-diis', 'mixed' or 'pexsi'"
            ))),
        }
    }

    pub fn resolve_nao(self) -> Self {
        match self {
            Self::Auto => Self::Direct,
            other => other,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Direct => "direct",
            Self::Davidson => "davidson",
            Self::RmmDiis => "rmm-diis",
            Self::Mixed => "mixed",
            Self::Pexsi => "pexsi",
        }
    }

    pub fn is_iterative(self) -> bool {
        matches!(self, Self::Davidson | Self::RmmDiis | Self::Mixed)
    }
}

/// Resolved charge-channel SCF preconditioner (shared by all periodic NAO and PAW-NAO solvers).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PreconditionerSpec {
    None,
    Kerker { q0: f64 },
    Resta { q0: f64, eps0: f64 },
    ThomasFermi { q_max: f64 },
    HerbstLevitt { eps_r: f64 },
}

impl PreconditionerSpec {
    /// Parses and resolves `(preconditioner, kerker_q0, resta_eps0)` using the single canonical
    /// Mandacaru defaults.
    pub fn parse_and_resolve(
        name: Option<&str>,
        kerker_q0_raw: Option<f64>,
        resta_eps0_raw: Option<f64>,
        is_f64: bool,
        has_exact_exchange: bool,
    ) -> Result<Self> {
        if let Some(q0) = kerker_q0_raw {
            if !(q0.is_finite() && q0 >= 0.0) {
                return Err(invalid(format!(
                    "kerker_q0 must be finite and non-negative, got {q0}"
                )));
            }
        }
        let kerker_q0 = kerker_q0_raw.filter(|&q| q > 0.0);
        let default_precond = || -> Result<Self> {
            match kerker_q0 {
                Some(q0) => Ok(Self::Kerker { q0 }),
                None if is_f64 && !has_exact_exchange => {
                    let eps0 = resta_eps0_raw.unwrap_or(10.0);
                    if !(eps0.is_finite() && eps0 > 1.0) {
                        return Err(invalid(format!(
                            "resta_eps0 must be finite and > 1.0, got {eps0}"
                        )));
                    }
                    Ok(Self::Resta { q0: 0.68, eps0 })
                }
                None => Ok(Self::None),
            }
        };
        let resolved = match name {
            None => default_precond()?,
            Some(raw) => match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
                "auto" => default_precond()?,
                "none" | "off" => Self::None,
                "kerker" => Self::Kerker {
                    q0: kerker_q0.unwrap_or(0.6),
                },
                "resta" => {
                    let eps0 = resta_eps0_raw.unwrap_or(10.0);
                    if !(eps0.is_finite() && eps0 > 1.0) {
                        return Err(invalid(format!(
                            "resta_eps0 must be finite and > 1.0, got {eps0}"
                        )));
                    }
                    Self::Resta {
                        q0: kerker_q0.unwrap_or(0.68),
                        eps0,
                    }
                }
                "thomas-fermi" | "tf" | "inhomogeneous-kerker" => Self::ThomasFermi {
                    q_max: kerker_q0.unwrap_or(1.5),
                },
                "herbst-levitt" | "hl" | "ldos" => {
                    let eps_r = resta_eps0_raw.unwrap_or(1.0);
                    if !(eps_r.is_finite() && eps_r >= 1.0) {
                        return Err(invalid(format!(
                            "resta_eps0 for herbst-levitt must be finite and >= 1.0, got {eps_r}"
                        )));
                    }
                    Self::HerbstLevitt { eps_r }
                }
                "herbst-levitt-hybrid" | "hl-hybrid" | "hybrid-ldos" => {
                    let eps_r = resta_eps0_raw.unwrap_or(10.0);
                    if !(eps_r.is_finite() && eps_r > 1.0) {
                        return Err(invalid(format!(
                            "resta_eps0 for herbst-levitt-hybrid must be finite and > 1.0, got {eps_r}"
                        )));
                    }
                    Self::HerbstLevitt { eps_r }
                }
                other => {
                    return Err(invalid(format!(
                        "unknown SCF preconditioner {other:?}; use 'auto', 'none', 'kerker', 'resta', 'thomas-fermi', 'herbst-levitt' or 'herbst-levitt-hybrid'"
                    )));
                }
            },
        };
        if !is_f64 && !matches!(resolved, Self::None) {
            return Err(Error::Unsupported(
                "charge-channel SCF preconditioning (kerker/resta/thomas-fermi/herbst-levitt) is built at float64 only".into(),
            ));
        }
        Ok(resolved)
    }

    pub fn is_active(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Canonical human-readable description for `[SCF SETUP]` logs.
    pub fn describe(self) -> String {
        match self {
            Self::None => "none".to_string(),
            Self::Kerker { q0 } => format!("kerker (q0={q0:.2})"),
            Self::Resta { q0, eps0 } => format!("resta (q0={q0:.2}, eps0={eps0:.1})"),
            Self::ThomasFermi { q_max } => format!("thomas-fermi (q_max={q_max:.2})"),
            Self::HerbstLevitt { eps_r } if (eps_r - 1.0).abs() < 1e-12 => {
                "herbst-levitt (eps_r=1.0)".to_string()
            }
            Self::HerbstLevitt { eps_r } => format!("herbst-levitt-hybrid (eps_r={eps_r:.1})"),
        }
    }
}

/// Domain-specific default SCF parameters: molecules and crystals share the exact same
/// algorithms (`ScfAlgorithm`, `EigensolverKind`, `PreconditionerSpec`, `FockBlockMixer`), while
/// keeping empirically tuned defaults per material class.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScfDefaults {
    pub algorithm: ScfAlgorithm,
    pub eigensolver: EigensolverKind,
    pub initial_guess: InitialGuess,
    pub preconditioner: PreconditionerSpec,
    pub history: usize,
    pub mixing_closed_shell: f64,
    pub mixing_open_shell: f64,
    pub mixing_no_precond_non_diis: f64,
}

impl ScfDefaults {
    /// Empirically tuned defaults for periodic crystals (metals, semiconductors, insulators).
    pub const fn crystal(is_f64: bool, has_exact_exchange: bool) -> Self {
        let preconditioner = if is_f64 && !has_exact_exchange {
            PreconditionerSpec::Resta {
                q0: 0.68,
                eps0: 10.0,
            }
        } else {
            PreconditionerSpec::None
        };
        Self {
            algorithm: ScfAlgorithm::Diis,
            eigensolver: EigensolverKind::Direct,
            initial_guess: InitialGuess::Auto,
            preconditioner,
            history: 8,
            mixing_closed_shell: 0.5,
            mixing_open_shell: 0.3,
            mixing_no_precond_non_diis: 0.35,
        }
    }

    /// Empirically tuned defaults for isolated molecules (no periodic charge sloshing).
    pub const fn molecular() -> Self {
        Self {
            algorithm: ScfAlgorithm::Diis,
            eigensolver: EigensolverKind::Direct,
            initial_guess: InitialGuess::Auto,
            preconditioner: PreconditionerSpec::None,
            history: 8,
            mixing_closed_shell: 1.0,
            mixing_open_shell: 1.0,
            mixing_no_precond_non_diis: 0.35,
        }
    }
}

/// Raw optional SCF inputs passed to [`ResolvedCrystalScfPolicy::resolve`].
#[derive(Clone, Debug, Default)]
pub struct CrystalScfPolicyInput<'a> {
    pub algorithm: Option<&'a str>,
    pub eigensolver: Option<&'a str>,
    pub initial_guess: Option<&'a str>,
    pub preconditioner: Option<&'a str>,
    pub kerker_q0: Option<f64>,
    pub resta_eps0: Option<f64>,
    pub mixing: Option<f64>,
    pub spin_mixing: Option<f64>,
    pub history: Option<usize>,
    pub level_shift: Option<f64>,
}

/// Fully validated and resolved SCF policy shared by both execution and `[SCF SETUP]` logging.
#[derive(Clone, Debug)]
pub struct ResolvedCrystalScfPolicy {
    pub algorithm: ScfAlgorithm,
    pub eigensolver: EigensolverKind,
    pub use_sap: bool,
    pub warm_started: bool,
    pub preconditioner: PreconditionerSpec,
    pub kerker_q0_pos: Option<f64>,
    pub beta_charge: f64,
    pub beta_spin: f64,
    pub history: usize,
    pub level_shift: Option<f64>,
    /// True when mixing / preconditioning / level-shift / non-DIIS algorithm is active, selecting
    /// the orthonormal Fock fixed-point residual for Pulay weights.
    pub has_explicit_beta: bool,
    /// Explicit mixing value to report in `[SCF SETUP]` (`None` only for unpreconditioned plain
    /// DIIS with default `beta = 1.0`).
    pub reported_mixing: Option<f64>,
    pub reported_spin_mixing: Option<f64>,
}

impl ResolvedCrystalScfPolicy {
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        input: &CrystalScfPolicyInput<'_>,
        is_f64: bool,
        has_exact_exchange: bool,
        has_sap_potentials: bool,
        warm_started: bool,
        spin_polarized: bool,
    ) -> Result<Self> {
        let defaults = ScfDefaults::crystal(is_f64, has_exact_exchange);
        let algorithm = match input.algorithm {
            Some(s) => ScfAlgorithm::parse(s)?,
            None => defaults.algorithm,
        };
        let eigensolver = match input.eigensolver {
            Some(s) => EigensolverKind::parse(s)?.resolve_nao(),
            None => defaults.eigensolver,
        };
        if !is_f64 && (eigensolver == EigensolverKind::Pexsi || eigensolver.is_iterative()) {
            return Err(Error::Unsupported(format!(
                "eigensolver='{}' for a NAO crystal is built at float64 only",
                eigensolver.as_str()
            )));
        }
        let guess_spec = match input.initial_guess {
            Some(s) => InitialGuess::parse(s)?,
            None => defaults.initial_guess,
        };
        let use_sap = guess_spec.resolve_use_sap(is_f64, has_sap_potentials)?;
        let preconditioner = PreconditionerSpec::parse_and_resolve(
            input.preconditioner,
            input.kerker_q0,
            input.resta_eps0,
            is_f64,
            has_exact_exchange,
        )?;
        if let Some(shift) = input.level_shift {
            if !is_f64 && shift > 0.0 {
                return Err(Error::Unsupported(
                    "level_shift for a NAO crystal is built at float64 only".into(),
                ));
            }
            if !(shift.is_finite() && shift >= 0.0) {
                return Err(invalid(format!(
                    "level_shift must be finite and non-negative, got {shift}"
                )));
            }
        }
        let level_shift = input.level_shift.filter(|&s| s > 0.0);
        if let Some(beta) = input.mixing {
            if !(beta.is_finite() && beta > 0.0 && beta <= 1.0) {
                return Err(invalid(format!("mixing must lie in (0, 1], got {beta}")));
            }
        }
        if let Some(sbeta) = input.spin_mixing {
            if !(sbeta.is_finite() && sbeta > 0.0 && sbeta <= 1.0) {
                return Err(invalid(format!(
                    "spin_mixing must lie in (0, 1], got {sbeta}"
                )));
            }
        }
        let has_precond = preconditioner.is_active();
        let use_diis = algorithm == ScfAlgorithm::Diis;
        let default_beta = if has_precond {
            if spin_polarized {
                defaults.mixing_open_shell
            } else {
                defaults.mixing_closed_shell
            }
        } else if !use_diis {
            defaults.mixing_no_precond_non_diis
        } else {
            1.0
        };
        let beta_charge = input.mixing.unwrap_or(default_beta);
        let beta_spin = input.spin_mixing.unwrap_or(beta_charge);
        let has_explicit_beta = input.mixing.is_some()
            || input.spin_mixing.is_some()
            || has_precond
            || !use_diis
            || level_shift.is_some();
        let history = input.history.unwrap_or(defaults.history).max(2);
        let reported_mixing = input
            .mixing
            .or((has_precond || !use_diis).then_some(default_beta));
        let reported_spin_mixing = input
            .spin_mixing
            .or(spin_polarized.then_some(reported_mixing).flatten());
        Ok(Self {
            algorithm,
            eigensolver,
            use_sap,
            warm_started,
            preconditioner,
            kerker_q0_pos: input.kerker_q0.filter(|&q| q > 0.0),
            beta_charge,
            beta_spin,
            history,
            level_shift,
            has_explicit_beta,
            reported_mixing,
            reported_spin_mixing,
        })
    }

    pub fn initial_guess_label(&self) -> &'static str {
        if self.warm_started {
            "warm-start"
        } else if self.use_sap {
            "sap"
        } else {
            "hcore"
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_matches_canonical_crystal_defaults() {
        let p = ResolvedCrystalScfPolicy::resolve(
            &CrystalScfPolicyInput::default(),
            true,
            false,
            true,
            false,
            false,
        )
        .unwrap();
        assert_eq!(p.algorithm, ScfAlgorithm::Diis);
        assert_eq!(p.eigensolver, EigensolverKind::Direct);
        assert!(p.use_sap);
        assert_eq!(
            p.preconditioner,
            PreconditionerSpec::Resta {
                q0: 0.68,
                eps0: 10.0
            }
        );
        assert_eq!(p.preconditioner.describe(), "resta (q0=0.68, eps0=10.0)");
        assert!((p.beta_charge - 0.5).abs() < 1e-12);
        assert_eq!(p.reported_mixing, Some(0.5));
        assert_eq!(p.initial_guess_label(), "sap");
    }

    #[test]
    fn kerker_zero_falls_back_to_canonical_default_and_matches_log_label() {
        let inp = CrystalScfPolicyInput {
            preconditioner: Some("kerker"),
            kerker_q0: Some(0.0),
            ..Default::default()
        };
        let p = ResolvedCrystalScfPolicy::resolve(&inp, true, false, true, false, false).unwrap();
        assert_eq!(p.preconditioner, PreconditionerSpec::Kerker { q0: 0.6 });
        assert_eq!(p.preconditioner.describe(), "kerker (q0=0.60)");
    }

    #[test]
    fn auto_eigensolver_never_selects_pexsi() {
        let inp = CrystalScfPolicyInput {
            eigensolver: Some("auto"),
            ..Default::default()
        };
        let p = ResolvedCrystalScfPolicy::resolve(&inp, true, false, true, false, false).unwrap();
        assert_eq!(p.eigensolver, EigensolverKind::Direct);
        let inp_pexsi = CrystalScfPolicyInput {
            eigensolver: Some("pexsi"),
            ..Default::default()
        };
        let p2 =
            ResolvedCrystalScfPolicy::resolve(&inp_pexsi, true, false, true, false, false).unwrap();
        assert_eq!(p2.eigensolver, EigensolverKind::Pexsi);
    }
}
