//! Scientific definitions shared by solvers and language bindings.
pub mod atom;
pub mod capability;
pub mod configuration;
pub mod elements;
mod frame_clamp;
pub mod grid_xc;
pub mod hubbard;
pub mod hubbard_liechtenstein;
pub mod hubbard_request;
pub mod hubbard_response;
pub mod hubbard_slater;
pub mod hubbard_spinor;
pub mod mbd;
pub mod mbd_periodic;
pub mod method;
pub mod mixing;
pub mod noncollinear;
pub mod noncollinear_gga;
pub mod noncollinear_meta;
pub mod noncollinear_xc;
pub mod nonlocal;
pub mod numerov;
pub mod realtime;
pub mod relativity;
pub mod selection;
pub mod spectrum;
pub mod spherical;
pub mod spin;
pub mod spin_orbit;
pub mod term;
pub mod time_spectrum;
pub mod ts;
pub mod xc;
pub mod xc_kernel;
fn invalid(message: impl Into<String>) -> mandacaru_math::Error {
    mandacaru_math::Error::Invalid(message.into())
}

use mandacaru_math::{Error, Result};

/// Range-separation parameter of HSE06 (Bohr^-1): the one definition every screened-exchange
/// path reads, through the `screened_exchange` entry of the functional registry.
pub const HSE06_OMEGA: f64 = 0.11;
/// Fraction of short-range exact exchange in HSE06, which the semilocal part gives up.
pub const HSE06_EXACT_FRACTION: f64 = 0.25;

/// The semilocal point function of a functional: the one fact the drivers branch on, as a type,
/// so no solver compares a functional's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Semilocal {
    Lda,
    Pbe,
    RegPbe,
    R2scan,
    Hse06,
}

impl Semilocal {
    /// The point function named `name` (`lda`, `pbe`, `reg-pbe`, `r2scan`, `hse06`): the one place a
    /// point-function name is read. A registry functional reaches its point function through
    /// [`functional`] instead.
    pub fn parse(name: &str) -> Option<Self> {
        [
            Self::Lda,
            Self::Pbe,
            Self::RegPbe,
            Self::R2scan,
            Self::Hse06,
        ]
        .into_iter()
        .find(|k| k.name() == name)
    }
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lda => "lda",
            Self::Pbe => "pbe",
            Self::RegPbe => "reg-pbe",
            Self::R2scan => "r2scan",
            Self::Hse06 => "hse06",
        }
    }
    /// Depends on the density gradient (every point function but LDA's).
    pub const fn gradient(self) -> bool {
        !matches!(self, Self::Lda)
    }
    /// Uses a smooth spin-polarization regularization at `|zeta| = 1`.
    pub const fn smooth_polarization(self) -> bool {
        matches!(self, Self::RegPbe)
    }
    /// Depends on the kinetic-energy density (the meta-GGA).
    pub const fn meta(self) -> bool {
        matches!(self, Self::R2scan)
    }
    /// Has the noncollinear (Pauli) point function of a spinor state.
    pub const fn noncollinear(self) -> bool {
        matches!(self, Self::Lda | Self::Pbe | Self::RegPbe | Self::Hse06)
    }
    /// Has the relativistic exchange correction (defined for LDA, PBE, and r2SCAN exchange).
    pub const fn relativistic_exchange(self) -> bool {
        matches!(self, Self::Lda | Self::Pbe | Self::RegPbe | Self::R2scan)
    }
}

#[derive(Debug)]
pub struct Functional {
    pub name: &'static str,
    pub semilocal: Semilocal,
    pub requires_tau: bool,
    pub screened_exchange: Option<(f64, f64)>,
    pub nonlocal_b: Option<f64>,
    /// The Tkatchenko-Scheffler damping range `s_R` (`vdw="ts"`); `None` where it is not
    /// parametrized (the hybrid, and a functional that already carries nonlocal correlation).
    pub ts_range: Option<f64>,
    /// The MBD@rsSCS range-separation parameter `\beta` (`vdw="mbd"`); `None` where it is not
    /// parametrized (requires explicit `mbd_beta`).
    pub mbd_beta: Option<f64>,
}

pub const FUNCTIONALS: &[Functional] = &[
    Functional {
        name: "lda",
        semilocal: Semilocal::Lda,
        requires_tau: false,
        screened_exchange: None,
        nonlocal_b: None,
        ts_range: Some(1.000),
        mbd_beta: None,
    },
    Functional {
        name: "pbe",
        semilocal: Semilocal::Pbe,
        requires_tau: false,
        screened_exchange: None,
        nonlocal_b: None,
        ts_range: Some(0.940),
        mbd_beta: Some(0.83),
    },
    Functional {
        name: "reg-pbe",
        semilocal: Semilocal::RegPbe,
        requires_tau: false,
        screened_exchange: None,
        nonlocal_b: None,
        ts_range: Some(0.940),
        mbd_beta: Some(0.83),
    },
    Functional {
        name: "r2scan",
        semilocal: Semilocal::R2scan,
        requires_tau: true,
        screened_exchange: None,
        nonlocal_b: None,
        ts_range: Some(1.000),
        mbd_beta: None,
    },
    Functional {
        name: "hse06",
        semilocal: Semilocal::Hse06,
        requires_tau: false,
        screened_exchange: Some((HSE06_OMEGA, HSE06_EXACT_FRACTION)),
        nonlocal_b: None,
        ts_range: None,
        mbd_beta: None,
    },
    Functional {
        name: "pbe+rvv10",
        semilocal: Semilocal::Pbe,
        requires_tau: false,
        screened_exchange: None,
        nonlocal_b: Some(6.3),
        ts_range: None,
        mbd_beta: None,
    },
    Functional {
        name: "r2scan+rvv10",
        semilocal: Semilocal::R2scan,
        requires_tau: true,
        screened_exchange: None,
        nonlocal_b: Some(11.95),
        ts_range: None,
        mbd_beta: None,
    },
];

pub fn functional(name: &str) -> Result<&'static Functional> {
    FUNCTIONALS
        .iter()
        .find(|f| f.name == name)
        .ok_or_else(|| Error::Invalid(format!("unknown canonical XC functional {name:?}")))
}
