//! Workflow orchestration helpers for QPE, Quantum Echoes, Nested OTOC, and
//! energy-level result views.
//!
//! These entry points assemble multi-step workflow operations and derived
//! quantities in Rust so Python workflow modules remain thin facades.

use mandacaru_algebra::Amplitude;
use mandacaru_math::{derived, numpy_rules, units, Buffer, Context, Error, Result, C64};
use mandacaru_quantum::dynamics::{self, Propagator};

/// Result of a Fourier spectrum transform of a uniformly sampled correlation series.
#[derive(Clone, Debug)]
pub struct SpectrumView {
    pub energies: Vec<f64>,
    pub amplitudes: Vec<C64>,
    pub intensities: Vec<f64>,
    pub times: Vec<f64>,
    pub resolution: f64,
    pub nyquist: f64,
}

/// Transform uniformly sampled `signal` into a complete spectrum view with times,
/// Fourier magnitudes, bin spacing, and Nyquist frequency.
pub fn fourier_spectrum_view(
    ctx: &Context,
    signal: &[C64],
    dt: f64,
    elastic: f64,
    hann: bool,
) -> Result<SpectrumView> {
    let (energies, amplitudes) = dynamics::fourier_spectrum(ctx, signal, dt, elastic, hann)?;
    let intensities = derived::magnitudes(&amplitudes);
    let times = derived::sample_times(signal.len(), dt);
    let resolution = derived::fourier_bin_spacing(signal.len(), dt);
    let nyquist = derived::nyquist_frequency(dt);
    Ok(SpectrumView {
        energies,
        amplitudes,
        intensities,
        times,
        resolution,
        nyquist,
    })
}

/// Result of a single dipole-kicked quantum echo experiment.
#[derive(Debug)]
pub struct EchoRunResult<T: Amplitude> {
    pub state: Buffer<T>,
    pub amplitude: C64,
    pub fidelity: f64,
    pub response: f64,
    pub correlation: C64,
    pub perturbation_bound: f64,
}

/// Validate the pulse bound and execute a single dipole-kicked forward/backward echo:
/// `|echo(t)> = U(t)† exp(-i tau_p V) U(t) |psi>`.
/// Parameters for a single quantum-echo evolution run.
#[derive(Clone, Copy, Debug)]
pub struct EchoParams {
    pub time: f64,
    pub tau_p: f64,
    pub steps: usize,
    pub kick_steps: usize,
    pub max_perturbation: f64,
    pub kick_norm_bound: f64,
}

/// Parameters for an echo-spectrum time-series run.
#[derive(Clone, Copy, Debug)]
pub struct EchoSpectrumParams {
    pub dt: f64,
    pub samples: usize,
    pub steps: usize,
    pub remove_elastic: bool,
    pub hann: bool,
}

/// Parameters for a nested-OTOC spectrum time-series run.
#[derive(Clone, Copy, Debug)]
pub struct OtocSpectrumParams {
    pub dt: f64,
    pub samples: usize,
    pub steps: usize,
    pub order: usize,
    pub tolerance: f64,
    pub hann: bool,
}

pub fn run_quantum_echo<T: Amplitude>(
    ctx: &Context,
    evolution: &Propagator,
    kick: &Propagator,
    psi: &[T],
    params: EchoParams,
) -> Result<EchoRunResult<T>> {
    let EchoParams {
        time,
        tau_p,
        steps,
        kick_steps,
        max_perturbation,
        kick_norm_bound,
    } = params;
    let bound = derived::pulse_bound(tau_p, kick_norm_bound);
    if bound > max_perturbation {
        let allowed = derived::ratio(max_perturbation, kick_norm_bound)?;
        return Err(Error::Invalid(format!(
            "pulse is not small: |tau_p| sum|v_P| = {bound} > {max_perturbation}; use |tau_p| <= {allowed}"
        )));
    }
    let forward = evolution.evolve(ctx, psi, time, steps, false, false)?;
    let kicked = kick.evolve(ctx, forward.as_slice(), tau_p, kick_steps, false, false)?;
    let echo = evolution.evolve(ctx, kicked.as_slice(), time, steps, true, false)?;
    let v_psi = kick.apply(ctx, psi)?;
    let v_forward = kick.apply(ctx, forward.as_slice())?;
    let vt_psi = evolution.evolve(ctx, v_forward.as_slice(), time, steps, true, false)?;
    let v_echo = kick.apply(ctx, echo.as_slice())?;

    let amplitude = inner_product(psi, echo.as_slice());
    let fidelity = derived::modulus_squared(amplitude.re, amplitude.im);
    let response = inner_product(echo.as_slice(), v_echo.as_slice()).re
        - inner_product(psi, v_psi.as_slice()).re;
    let correlation = inner_product(v_psi.as_slice(), vt_psi.as_slice());

    Ok(EchoRunResult {
        state: echo,
        amplitude,
        fidelity,
        response,
        correlation,
        perturbation_bound: bound,
    })
}

/// Sample the echo correlation `C(t) = <U(t) V psi | V U(t) psi>` and compute its
/// Fourier spectrum view in one engine call.
pub fn run_echo_spectrum<T: Amplitude>(
    ctx: &Context,
    evolution: &Propagator,
    kick: &Propagator,
    psi: &[T],
    params: EchoSpectrumParams,
) -> Result<(Vec<C64>, f64, SpectrumView)> {
    let EchoSpectrumParams {
        dt,
        samples,
        steps,
        remove_elastic,
        hann,
    } = params;
    let elastic = if remove_elastic {
        let perturbed = kick.apply(ctx, psi)?;
        derived::squared(inner_product(psi, perturbed.as_slice()).re)
    } else {
        0.0
    };
    let correlation = evolution.echo_correlation(ctx, kick, psi, dt, samples, steps)?;
    let spectrum = fourier_spectrum_view(ctx, &correlation, dt, elastic, hann)?;
    Ok((correlation, elastic, spectrum))
}

/// Sample the nested OTOC correlator `C^(2k)(j dt)` and compute its Fourier spectrum view.
pub fn run_nested_otoc_spectrum<T: Amplitude>(
    ctx: &Context,
    evolution: &Propagator,
    butterfly: &Propagator,
    measurement: &Propagator,
    psi: &[T],
    params: OtocSpectrumParams,
) -> Result<(Vec<C64>, SpectrumView)> {
    let OtocSpectrumParams {
        dt,
        samples,
        steps,
        order,
        tolerance,
        hann,
    } = params;
    let correlation = evolution.nested_otoc_series(
        ctx,
        (butterfly, measurement),
        psi,
        (dt, samples, steps),
        (order, tolerance),
    )?;
    let spectrum = fourier_spectrum_view(ctx, &correlation, dt, 0.0, hann)?;
    Ok((correlation, spectrum))
}

/// Select the QPE evaluation bin (`index` or the argmax of `probabilities`),
/// returning the resolved index.
pub fn qpe_select_bin(probabilities: &[f64], index: Option<usize>) -> Result<usize> {
    match index {
        Some(i) => Ok(i),
        None => numpy_rules::argmax(probabilities)
            .ok_or_else(|| Error::Invalid("the argmax of no values".into())),
    }
}

/// Exact ground energy and QPE reading error `(e0, energy - e0)` from `exact_energies`.
pub fn qpe_exact_comparison(exact_energies: &[f64], energy: f64) -> Result<(f64, f64)> {
    let e0 = numpy_rules::minimum(exact_energies)
        .ok_or_else(|| Error::Invalid("the minimum of no values".into()))?;
    Ok((e0, energy - e0))
}

/// Relative excitation energies (`E - E[0]`) and consecutive gaps (`E[i+1] - E[i]`),
/// optionally converting from `from_unit` to `to_unit` first.
pub fn energy_level_differences(
    energies: &[f64],
    from_unit: Option<&str>,
    to_unit: Option<&str>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let converted: Vec<f64> = match (from_unit, to_unit) {
        (Some(from), Some(to)) if from != to => {
            let conv = units::EnergyConversion::between(from, to)?;
            energies.iter().map(|&e| conv.apply(e)).collect()
        }
        _ => energies.to_vec(),
    };
    Ok((
        derived::relative_to_first(&converted),
        derived::gaps(&converted),
    ))
}

/// Inner product `<a | b>` accumulated in `f64` precision.
fn inner_product<T: Amplitude>(a: &[T], b: &[T]) -> C64 {
    a.iter()
        .zip(b.iter())
        .fold(C64::new(0.0, 0.0), |acc, (&x, &y)| {
            acc + x.widen().conj() * y.widen()
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_level_differences_matches_relative_and_gaps() {
        let energies = [-1.5, -1.0, -0.25];
        let (rel, gaps) =
            energy_level_differences(&energies, None, None).expect("differences succeed");
        assert_eq!(rel, vec![0.0, 0.5, 1.25]);
        assert_eq!(gaps, vec![0.5, 0.75]);
    }

    #[test]
    fn energy_level_differences_converts_units() {
        let energies = [-1.0, -0.5];
        let (rel, gaps) =
            energy_level_differences(&energies, Some("Ha"), Some("eV")).expect("conversion");
        let expected = 0.5 * units::HARTREE_TO_EV;
        assert!((rel[1] - expected).abs() < 1e-12);
        assert!((gaps[0] - expected).abs() < 1e-12);
    }

    #[test]
    fn qpe_select_bin_picks_argmax_or_explicit() {
        let probs = [0.1, 0.7, 0.2];
        assert_eq!(qpe_select_bin(&probs, None).expect("argmax"), 1);
        assert_eq!(qpe_select_bin(&probs, Some(2)).expect("explicit"), 2);
        assert!(qpe_select_bin(&[], None).is_err());
    }

    #[test]
    fn qpe_exact_comparison_returns_min_and_error() {
        let (e0, err) = qpe_exact_comparison(&[-0.5, -1.2, -0.8], -1.15).expect("min");
        assert_eq!(e0, -1.2);
        assert!((err - 0.05).abs() < 1e-15);
        assert!(qpe_exact_comparison(&[], 0.0).is_err());
    }

    #[test]
    fn fourier_spectrum_view_computes_consistent_axes() {
        let ctx = Context::new(Some(1), 64 << 20).expect("context");
        let dt = 0.5;
        let n = 8;
        let signal: Vec<C64> = (0..n)
            .map(|k| C64::from_polar(1.0, 0.4 * (k as f64) * dt))
            .collect();
        let view = fourier_spectrum_view(&ctx, &signal, dt, 0.0, true).expect("spectrum");
        assert_eq!(view.energies.len(), n);
        assert_eq!(view.amplitudes.len(), n);
        assert_eq!(view.intensities.len(), n);
        assert_eq!(view.times.len(), n);
        assert!((view.times[3] - 1.5).abs() < 1e-15);
        assert!((view.resolution - 2.0 * std::f64::consts::PI / (n as f64 * dt)).abs() < 1e-15);
        assert!((view.nyquist - std::f64::consts::PI / dt).abs() < 1e-15);
    }
}
