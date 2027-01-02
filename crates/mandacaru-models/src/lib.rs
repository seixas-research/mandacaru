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
pub mod mbd_nl;
pub mod mbd_periodic;
pub mod meta_atom;
pub mod method;
pub mod mixing;
pub mod noncollinear;
pub mod noncollinear_gga;
pub mod noncollinear_meta;
pub mod noncollinear_xc;
pub mod nonlocal;
pub mod numerov;
pub mod radial_grid;
pub mod realtime;
pub mod relativity;
pub mod scf_policy;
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
/// Fraction of full-range exact exchange in B3LYP.
pub const B3LYP_EXACT_FRACTION: f64 = 0.20;
/// Fraction of full-range exact exchange in PBE0 (Adamo & Barone 1999).
pub const PBE0_EXACT_FRACTION: f64 = 0.25;
/// Fraction of full-range exact exchange in B2PLYP (Grimme 2006).
pub const B2PLYP_EXACT_FRACTION: f64 = 0.53;
/// Fraction of MP2 correlation in B2PLYP (Grimme 2006).
pub const B2PLYP_MP2_FRACTION: f64 = 0.27;
/// Fraction of full-range exact exchange in PBE0-DH (Bremond & Adamo 2011).
pub const PBE0_DH_EXACT_FRACTION: f64 = 0.50;
/// Fraction of MP2 correlation in PBE0-DH (Bremond & Adamo 2011).
pub const PBE0_DH_MP2_FRACTION: f64 = 0.125;
/// Fraction of short-range exact exchange in HSE06-DH.
pub const HSE06_DH_EXACT_FRACTION: f64 = 0.50;
/// Fraction of MP2 correlation in HSE06-DH.
pub const HSE06_DH_MP2_FRACTION: f64 = 0.125;

/// The semilocal point function of a functional: the one fact the drivers branch on, as a type,
/// so no solver compares a functional's name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Semilocal {
    Lda,
    Pbe,
    RegPbe,
    Rpbe,
    Pbesol,
    R2scan,
    Hse06,
    B3lyp,
    Pbe0,
    B2plyp,
    Pbe0Dh,
    Hse06Dh,
    Hf,
}

impl Semilocal {
    /// The point function named `name` (`lda`, `pbe`, `reg-pbe`, `rpbe`, `pbesol`, `r2scan`,
    /// `hse06`, `b3lyp`, `pbe0`, `b2plyp`, `pbe0-dh`, `hse06-dh`): the one place a point-function
    /// name is read. A registry functional reaches its point function through [`functional`] instead.
    pub fn parse(name: &str) -> Option<Self> {
        [
            Self::Lda,
            Self::Pbe,
            Self::RegPbe,
            Self::Rpbe,
            Self::Pbesol,
            Self::R2scan,
            Self::Hse06,
            Self::B3lyp,
            Self::Pbe0,
            Self::B2plyp,
            Self::Pbe0Dh,
            Self::Hse06Dh,
            Self::Hf,
        ]
        .into_iter()
        .find(|k| k.name() == name)
    }
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lda => "lda",
            Self::Pbe => "pbe",
            Self::RegPbe => "reg-pbe",
            Self::Rpbe => "rpbe",
            Self::Pbesol => "pbesol",
            Self::R2scan => "r2scan",
            Self::Hse06 => "hse06",
            Self::B3lyp => "b3lyp",
            Self::Pbe0 => "pbe0",
            Self::B2plyp => "b2plyp",
            Self::Pbe0Dh => "pbe0-dh",
            Self::Hse06Dh => "hse06-dh",
            Self::Hf => "hf",
        }
    }
    /// Depends on the density gradient (every point function but LDA and pure HF).
    pub const fn gradient(self) -> bool {
        !matches!(self, Self::Lda | Self::Hf)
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
        matches!(
            self,
            Self::Lda
                | Self::Pbe
                | Self::RegPbe
                | Self::Rpbe
                | Self::Pbesol
                | Self::Hse06
                | Self::B3lyp
                | Self::Pbe0
                | Self::Hf
        )
    }
    /// Has the relativistic exchange correction (defined for LDA, PBE, RPBE, PBEsol, and r2SCAN exchange).
    pub const fn relativistic_exchange(self) -> bool {
        matches!(
            self,
            Self::Lda
                | Self::Pbe
                | Self::RegPbe
                | Self::Rpbe
                | Self::Pbesol
                | Self::R2scan
                | Self::Hse06
                | Self::Hf
        )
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
    /// The MBD-NL range-separation parameter `\beta` (`vdw="mbd-nl"`, Hermann & Tkatchenko 2020);
    /// `None` where it is not parametrized (requires explicit `mbd_beta`).
    pub mbd_nl_beta: Option<f64>,
    /// Post-SCF MP2 correlation fraction `a_c` for double-hybrid functionals; `None` otherwise.
    pub double_hybrid: Option<f64>,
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
        mbd_nl_beta: None,
        double_hybrid: None,
    },
    Functional {
        name: "pbe",
        semilocal: Semilocal::Pbe,
        requires_tau: false,
        screened_exchange: None,
        nonlocal_b: None,
        ts_range: Some(0.940), // Tkatchenko & Scheffler, PRL 102, 073005 (2009)
        mbd_beta: Some(0.83),  // Ambrosetti et al., JCP 140, 18A508 (2014)
        mbd_nl_beta: Some(0.81), // Hermann & Tkatchenko, PRL 124, 146401 (2020)
        double_hybrid: None,
    },
    Functional {
        name: "reg-pbe",
        semilocal: Semilocal::RegPbe,
        requires_tau: false,
        screened_exchange: None,
        nonlocal_b: None,
        ts_range: Some(0.940),
        mbd_beta: Some(0.83),
        mbd_nl_beta: Some(0.81),
        double_hybrid: None,
    },
    Functional {
        name: "rpbe",
        semilocal: Semilocal::Rpbe,
        requires_tau: false,
        screened_exchange: None,
        nonlocal_b: None,
        ts_range: Some(0.60), // TS damping range for RPBE (Marom et al. / Q-Chem TS)
        mbd_beta: None,
        mbd_nl_beta: None,
        double_hybrid: None,
    },
    Functional {
        name: "pbesol",
        semilocal: Semilocal::Pbesol,
        requires_tau: false,
        screened_exchange: None,
        nonlocal_b: None,
        ts_range: Some(0.81),    // TS damping range for PBEsol
        mbd_beta: Some(0.76),    // MBD@rsSCS range parameter for PBEsol
        mbd_nl_beta: Some(0.81), // MBD-NL range parameter for PBEsol
        double_hybrid: None,
    },
    Functional {
        name: "r2scan",
        semilocal: Semilocal::R2scan,
        requires_tau: true,
        screened_exchange: None,
        nonlocal_b: None,
        ts_range: Some(1.000),
        mbd_beta: Some(1.0),    // libMBD default for r2SCAN+MBD
        mbd_nl_beta: Some(1.0), // MBD-NL range parameter for r2SCAN
        double_hybrid: None,
    },
    Functional {
        name: "hse06",
        semilocal: Semilocal::Hse06,
        requires_tau: false,
        screened_exchange: Some((HSE06_OMEGA, HSE06_EXACT_FRACTION)),
        nonlocal_b: None,
        ts_range: Some(0.96),    // Marom et al., JCTC 7, 3944 (2011)
        mbd_beta: Some(0.85),    // Ambrosetti et al., JCP 140, 18A508 (2014)
        mbd_nl_beta: Some(0.83), // Hermann & Tkatchenko, PRL 124, 146401 (2020)
        double_hybrid: None,
    },
    Functional {
        name: "b3lyp",
        semilocal: Semilocal::B3lyp,
        requires_tau: false,
        screened_exchange: Some((0.0, B3LYP_EXACT_FRACTION)),
        nonlocal_b: None,
        ts_range: Some(0.84),    // Tkatchenko & Scheffler (2009)
        mbd_beta: Some(0.72),    // MBD@rsSCS for B3LYP
        mbd_nl_beta: Some(0.84), // MBD-NL for B3LYP
        double_hybrid: None,
    },
    Functional {
        name: "pbe0",
        semilocal: Semilocal::Pbe0,
        requires_tau: false,
        screened_exchange: Some((0.0, PBE0_EXACT_FRACTION)),
        nonlocal_b: None,
        ts_range: Some(0.96), // Tkatchenko & Scheffler, PRL 102, 073005 (2009)
        mbd_beta: Some(0.85), // Ambrosetti et al. (2014) / Bucko et al. (2016)
        mbd_nl_beta: Some(0.83), // Hermann & Tkatchenko, PRL 124, 146401 (2020)
        double_hybrid: None,
    },
    Functional {
        name: "b2plyp",
        semilocal: Semilocal::B2plyp,
        requires_tau: false,
        screened_exchange: Some((0.0, B2PLYP_EXACT_FRACTION)),
        nonlocal_b: None,
        ts_range: None,
        mbd_beta: None,
        mbd_nl_beta: None,
        double_hybrid: Some(B2PLYP_MP2_FRACTION),
    },
    Functional {
        name: "pbe0-dh",
        semilocal: Semilocal::Pbe0Dh,
        requires_tau: false,
        screened_exchange: Some((0.0, PBE0_DH_EXACT_FRACTION)),
        nonlocal_b: None,
        ts_range: None,
        mbd_beta: None,
        mbd_nl_beta: None,
        double_hybrid: Some(PBE0_DH_MP2_FRACTION),
    },
    Functional {
        name: "hse06-dh",
        semilocal: Semilocal::Hse06Dh,
        requires_tau: false,
        screened_exchange: Some((HSE06_OMEGA, HSE06_DH_EXACT_FRACTION)),
        nonlocal_b: None,
        ts_range: None,
        mbd_beta: None,
        mbd_nl_beta: None,
        double_hybrid: Some(HSE06_DH_MP2_FRACTION),
    },
    Functional {
        name: "pbe+rvv10",
        semilocal: Semilocal::Pbe,
        requires_tau: false,
        screened_exchange: None,
        nonlocal_b: Some(6.3),
        ts_range: None,
        mbd_beta: None,
        mbd_nl_beta: None,
        double_hybrid: None,
    },
    Functional {
        name: "r2scan+rvv10",
        semilocal: Semilocal::R2scan,
        requires_tau: true,
        screened_exchange: None,
        nonlocal_b: Some(11.95),
        ts_range: None,
        mbd_beta: None,
        mbd_nl_beta: None,
        double_hybrid: None,
    },
    Functional {
        name: "hse06+rvv10",
        semilocal: Semilocal::Hse06,
        requires_tau: false,
        screened_exchange: Some((HSE06_OMEGA, HSE06_EXACT_FRACTION)),
        nonlocal_b: Some(6.3),
        ts_range: None,
        mbd_beta: None,
        mbd_nl_beta: None,
        double_hybrid: None,
    },
    Functional {
        name: "hf",
        semilocal: Semilocal::Hf,
        requires_tau: false,
        screened_exchange: Some((0.0, 1.0)),
        nonlocal_b: None,
        ts_range: None,
        mbd_beta: None,
        mbd_nl_beta: None,
        double_hybrid: None,
    },
];

pub fn functional(name: &str) -> Result<&'static Functional> {
    FUNCTIONALS
        .iter()
        .find(|f| f.name == name)
        .ok_or_else(|| Error::Invalid(format!("unknown canonical XC functional {name:?}")))
}
