//! The capability census: every combination of a method feature with a system and a property
//! that the engine refuses, and the error it raises. Each refusal site raises through
//! [`check`] or [`Refusal::error`], so this table is the one owner of the message, and the
//! generated sections of `docs/source/reference/not_yet_available.md` are read from
//! [`REFUSALS`]. A combination absent from the table is supported (or refused by a site not yet
//! migrated here; `dev_plan/REFACTOR.md` lists those).
use mandacaru_math::{Error, Result};

/// The part of a method a refusal is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feature {
    /// Nonlocal rVV10 correlation (`pbe+rvv10`, `r2scan+rvv10`).
    Rvv10,
    /// Screened exact exchange (`hse06`).
    Hybrid,
    /// A meta-GGA (`r2scan`) on a spinor state.
    SpinorMeta,
    /// The Tkatchenko-Scheffler pairwise dispersion (`vdw="ts"`).
    Ts,
    /// `vdw="ts"` on a functional that already carries nonlocal correlation.
    TsWithRvv10,
    /// `vdw="ts"` on a functional without a damping range `s_R`.
    TsUnparametrized,
    /// The relativistic exchange correction on a functional other than LDA or PBE.
    RelativisticExchange,
}

/// The system a refusal applies to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum System {
    Molecule,
    Crystal,
    /// Both systems.
    Any,
}

/// The property a refusal blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Property {
    /// The options themselves: the method is refused before anything runs.
    Options,
    Energy,
    Stress,
    LinearResponse,
    RealTime,
}

/// The error class of a refusal: an inconsistent request (`ValueError` in Python) or a
/// combination not implemented (`NotImplementedError`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Invalid,
    Unsupported,
}

/// One refused cell. `message` may hold `{xc}` (the functional name) or `{xc:?}` (it quoted).
#[derive(Clone, Copy, Debug)]
pub struct Refusal {
    pub feature: Feature,
    pub system: System,
    pub property: Property,
    pub class: Class,
    pub message: &'static str,
}

/// A cell of the census.
#[derive(Clone, Copy, Debug)]
pub enum Support {
    Yes,
    No(&'static Refusal),
}

impl Refusal {
    /// The message with the functional name filled in.
    pub fn render(&self, xc: &str) -> String {
        self.message
            .replace("{xc:?}", &format!("{xc:?}"))
            .replace("{xc}", xc)
    }

    /// The error this refusal raises.
    pub fn error(&self, xc: &str) -> Error {
        let message = self.render(xc);
        match self.class {
            Class::Invalid => Error::Invalid(message),
            Class::Unsupported => Error::Unsupported(message),
        }
    }
}

const fn row(
    feature: Feature,
    system: System,
    property: Property,
    class: Class,
    message: &'static str,
) -> Refusal {
    Refusal {
        feature,
        system,
        property,
        class,
        message,
    }
}

use Class::{Invalid, Unsupported};
use Feature::*;
use Property::*;

pub const REFUSALS: &[Refusal] = &[
    row(
        Rvv10,
        System::Molecule,
        LinearResponse,
        Unsupported,
        "linear response with xc='{xc}' on a spinor reference needs the nonlocal (rVV10) kernel \
         in the two-component response, which carries none (a collinear reference has it, \
         semilocal or meta-GGA); neglecting it would run a different calculation",
    ),
    row(
        Rvv10,
        System::Crystal,
        RealTime,
        Unsupported,
        "real-time propagation with rVV10 is not offered in v1 (Q28)",
    ),
    row(
        Hybrid,
        System::Crystal,
        RealTime,
        Unsupported,
        "real-time propagation of a hybrid crystal is not offered (one hybrid iteration per \
         step; owner decision Q24)",
    ),
    row(
        SpinorMeta,
        System::Crystal,
        RealTime,
        Unsupported,
        "real-time propagation of a spinor meta-GGA crystal is not offered (noncollinear \
         current tau is not implemented)",
    ),
    row(
        SpinorMeta,
        System::Molecule,
        LinearResponse,
        Unsupported,
        "the spinor response of a meta-GGA (r2SCAN) needs the paramagnetic spin-current term of \
         the gauge-invariant kinetic density, which the spinor functional does not carry (the \
         unrestricted response does: without it the roots of H2 with three electrons differ by \
         1.8e-2 Ha)",
    ),
    row(
        TsWithRvv10,
        System::Any,
        Options,
        Invalid,
        "cannot combine vdw='ts' with an rvv10 functional",
    ),
    row(
        TsUnparametrized,
        System::Any,
        Energy,
        Unsupported,
        "Tkatchenko-Scheffler dispersion correction is not parametrized for XC functional {xc:?}",
    ),
    row(
        RelativisticExchange,
        System::Any,
        Options,
        Invalid,
        "relativistic exchange is defined for lda and pbe",
    ),
];

/// The census cell of `feature` on `system` for `property`.
pub fn capability(feature: Feature, system: System, property: Property) -> Support {
    REFUSALS
        .iter()
        .find(|r| {
            r.feature == feature
                && r.property == property
                && (r.system == System::Any || r.system == system)
        })
        .map_or(Support::Yes, Support::No)
}

/// `Ok` where the census supports the cell, else its refusal for functional `xc`.
pub fn check(feature: Feature, system: System, property: Property, xc: &str) -> Result<()> {
    match capability(feature, system, property) {
        Support::Yes => Ok(()),
        Support::No(refusal) => Err(refusal.error(xc)),
    }
}

impl Feature {
    pub const fn name(self) -> &'static str {
        match self {
            Rvv10 => "rVV10 nonlocal correlation",
            Hybrid => "hybrid exchange (hse06)",
            SpinorMeta => "spinor meta-GGA (r2scan)",
            Ts => "Tkatchenko-Scheffler dispersion (vdw='ts')",
            TsWithRvv10 => "vdw='ts' with an rvv10 functional",
            TsUnparametrized => "vdw='ts' with a functional without s_R",
            RelativisticExchange => "relativistic exchange beyond lda and pbe",
        }
    }
}

impl System {
    pub const fn name(self) -> &'static str {
        match self {
            System::Molecule => "molecule",
            System::Crystal => "crystal",
            System::Any => "molecule and crystal",
        }
    }
}

impl Property {
    pub const fn name(self) -> &'static str {
        match self {
            Options => "options",
            Energy => "energy",
            Stress => "stress",
            LinearResponse => "linear response",
            RealTime => "real-time propagation",
        }
    }
}

/// The census keys the bindings name a cell by (`feature`, `system`, `property`).
macro_rules! keyed {
    ($ty:ident { $($variant:path => $key:literal),+ $(,)? }) => {
        impl $ty {
            pub const ALL: &'static [$ty] = &[$($variant),+];
            pub const fn key(self) -> &'static str {
                match self { $($variant => $key),+ }
            }
            pub fn parse(key: &str) -> Result<Self> {
                Self::ALL.iter().copied().find(|v| v.key() == key).ok_or_else(|| {
                    let keys: Vec<&str> = Self::ALL.iter().map(|v| v.key()).collect();
                    Error::Invalid(format!(
                        concat!("unknown census ", stringify!($ty), " {:?}; expected one of {:?}"),
                        key, keys
                    ))
                })
            }
        }
    };
}
keyed!(Feature {
    Rvv10 => "rvv10",
    Hybrid => "hybrid",
    SpinorMeta => "spinor_meta",
    Ts => "ts",
    TsWithRvv10 => "ts_with_rvv10",
    TsUnparametrized => "ts_unparametrized",
    RelativisticExchange => "relativistic_exchange",
});
keyed!(System {
    System::Molecule => "molecule",
    System::Crystal => "crystal",
    System::Any => "any",
});
keyed!(Property {
    Options => "options",
    Energy => "energy",
    Stress => "stress",
    LinearResponse => "linear_response",
    RealTime => "real_time",
});

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_refused_cell_is_unique_and_raises_its_message() {
        for (i, a) in REFUSALS.iter().enumerate() {
            assert!(!a.message.trim().is_empty());
            assert!(!a.message.contains("  "), "{}", a.message);
            for b in &REFUSALS[i + 1..] {
                let overlap =
                    a.system == System::Any || b.system == System::Any || a.system == b.system;
                assert!(
                    !(a.feature == b.feature && a.property == b.property && overlap),
                    "two rows own {:?} {:?}",
                    a.feature,
                    a.property
                );
            }
        }
        let refused = |f, s, p| matches!(capability(f, s, p), Support::No(_));
        assert!(refused(Rvv10, System::Molecule, LinearResponse));
        assert!(refused(Hybrid, System::Crystal, RealTime));
        assert!(!refused(Hybrid, System::Molecule, RealTime));
        assert!(!refused(Ts, System::Molecule, Energy));
        assert!(!refused(Ts, System::Crystal, Stress));
        assert!(refused(TsWithRvv10, System::Crystal, Options));
        assert!(!refused(Rvv10, System::Molecule, RealTime));
        assert!(refused(Rvv10, System::Crystal, RealTime));
        let error = check(Rvv10, System::Molecule, LinearResponse, "r2scan+rvv10").unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)));
        assert!(
            error
                .to_string()
                .starts_with("linear response with xc='r2scan+rvv10' on a spinor reference"),
            "{error}"
        );
        let quoted = check(TsUnparametrized, System::Any, Energy, "hse06").unwrap_err();
        assert!(quoted.to_string().ends_with("XC functional \"hse06\""));
        let invalid = check(TsWithRvv10, System::Any, Options, "pbe+rvv10").unwrap_err();
        assert!(matches!(invalid, Error::Invalid(_)));
    }
}
