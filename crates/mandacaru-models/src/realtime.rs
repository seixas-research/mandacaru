//! The request of a real-time run (the kick, its gauge, the time step), shared by the
//! molecular and the crystal propagators.
use mandacaru_math::{propagator::Scheme, Error, Result};

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

/// The default kick, 0.002 / Angstrom in Bohr^-1 (the value the user interface defaults to),
/// against which [`Request::corrector_tolerance`] is scaled.
pub fn default_strength() -> f64 {
    mandacaru_math::units::from_user(0.002, mandacaru_math::units::Quantity::Wavenumber, false)
}

/// The corrector tolerance a run of `request` applies: [`Request::corrector_tolerance`] times
/// `abs(strength) / default_strength()`.
pub fn effective_corrector_tolerance(request: &Request) -> f64 {
    request.corrector_tolerance * (request.strength.abs() / default_strength())
}

/// What the kick perturbs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kick {
    Density,
    Spin,
}
impl Kick {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "density" => Ok(Self::Density),
            "spin" => Ok(Self::Spin),
            _ => Err(invalid(format!(
                "unknown kick {name:?}; expected 'density' or 'spin'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Density => "density",
            Self::Spin => "spin",
        }
    }
}

/// What responds to the field: a mask on the terms of the Fock builder, one type for a molecule
/// and a crystal, in real time and in linear response (REFACTOR P4). `Hartree` masks the
/// exchange-correlation term; the `+U` term stays adiabatic in a crystal's propagation, is dropped
/// by the molecular linear response and refused by the molecular propagation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// The functional's own adiabatic Hamiltonian, rebuilt from the propagated density.
    Adiabatic,
    /// `H` frozen at the ground state: independent particles (the oracle of R8 and R10).
    Independent,
    /// The exchange-correlation potential frozen at the ground state, the Hartree potential
    /// rebuilt: TD-Hartree, the random-phase approximation with local fields (R13).
    Hartree,
}
impl Kernel {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "adiabatic" => Ok(Self::Adiabatic),
            "independent" => Ok(Self::Independent),
            "hartree" => Ok(Self::Hartree),
            _ => Err(invalid(format!(
                "unknown kernel {name:?}; expected 'adiabatic', 'hartree' or 'independent'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Adiabatic => "adiabatic",
            Self::Independent => "independent",
            Self::Hartree => "hartree",
        }
    }
}

/// How the kick enters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gauge {
    Length,
    Velocity,
}
impl Gauge {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "length" => Ok(Self::Length),
            "velocity" => Ok(Self::Velocity),
            _ => Err(invalid(format!(
                "unknown gauge {name:?}; expected 'length' or 'velocity'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Length => "length",
            Self::Velocity => "velocity",
        }
    }
}

/// A real-time run: a kick of `strength` (Bohr^-1) along `direction`, then `steps` steps of
/// `time_step` (atomic units).
#[derive(Clone, Debug)]
pub struct Request {
    pub direction: [f64; 3],
    pub strength: f64,
    pub kick: Kick,
    pub gauge: Gauge,
    pub kernel: Kernel,
    pub scheme: Scheme,
    pub time_step: f64,
    pub steps: usize,
    /// The ETRS corrector's bound on the change of any density element **at the default kick**
    /// ([`default_strength`]); the run applies it scaled by `abs(strength) / default_strength()`,
    /// because the induced density scales with the kick (owner decision Q18c, 2026-11-12). 1e-6
    /// was measured on water to keep the trace within 5e-5 of the 1e-10 run at half the builds;
    /// the absolute 1e-6 at a kick of 1e-4 / Bohr cost 1.1e-3.
    pub corrector_tolerance: f64,
    pub max_corrector_iterations: usize,
    /// The largest energy deviation from its value after the kick, in units of the kick energy;
    /// `None` checks nothing.
    pub max_energy_drift: Option<f64>,
}
impl Request {
    /// The defaults of owner decision Q18b (2026-11-12): ETRS, corrector tolerance 1e-6, at most
    /// 8 corrector iterations, an energy drift of at most 0.05 kick energies. Every run is also
    /// held to the scheme's `dt W` bound ([`Scheme::step_width_bound`]).
    pub fn new(direction: [f64; 3], strength: f64, time_step: f64, steps: usize) -> Self {
        Self {
            direction,
            strength,
            kick: Kick::Density,
            gauge: Gauge::Length,
            kernel: Kernel::Adiabatic,
            scheme: Scheme::Etrs,
            time_step,
            steps,
            corrector_tolerance: 1e-6,
            max_corrector_iterations: 8,
            max_energy_drift: Some(0.05),
        }
    }
    /// [`Request::new`] from user units (`atomic`: already atomic): `strength` in 1/Angstrom,
    /// `time_step` and `duration` in femtoseconds; the step count is `duration / time_step`
    /// rounded, and a duration shorter than one step is refused.
    pub fn from_user_units(
        direction: [f64; 3],
        strength: f64,
        time_step: f64,
        duration: f64,
        atomic: bool,
    ) -> Result<Self> {
        use mandacaru_math::{units::from_user, units::Quantity};
        let strength = from_user(strength, Quantity::Wavenumber, atomic);
        let time_step = from_user(time_step, Quantity::Time, atomic);
        let duration = from_user(duration, Quantity::Time, atomic);
        if !(time_step.is_finite() && time_step > 0. && duration.is_finite()) {
            return Err(invalid(
                "time_step must be positive and finite, and duration finite",
            ));
        }
        let steps = (duration / time_step).round();
        if !(steps >= 1.) || steps > 1e9 {
            return Err(invalid(format!(
                "duration must hold at least one time_step (and at most 1e9 steps); it holds {steps}"
            )));
        }
        Ok(Self::new(direction, strength, time_step, steps as usize))
    }
}
