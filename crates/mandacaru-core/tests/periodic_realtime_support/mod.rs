//! The real-time spectrum of a kick pair, shared by the DFT+U and the spinor crystal real-time
//! gates (`periodic_realtime_hubbard.rs`, `periodic_realtime_spinor.rs`).
#![allow(dead_code)]
use mandacaru_math::{linalg::eigen, C64};
use mandacaru_models::{time_spectrum::dielectric_function, time_spectrum::Window};
use mandacaru_periodic::{
    bloch_mesh::Sampler, optics::realtime::propagate, optics::realtime::CrystalRealTime,
    optics::realtime::Prepared, optics::realtime::Request,
};
use nalgebra::DMatrix;

/// `eps_ee(omega + i damping)` of a kick pair along `e` and what the plus run reports.
pub struct Spectrum {
    pub values: Vec<C64>,
    /// The part of the transform the run's window leaves out (the tail of `exp(-damping t)`).
    pub tail: f64,
    /// The run with `+A_0`.
    pub plus: CrystalRealTime,
    /// `-Omega mean(j_odd) / A_0` over the second half of the run: the static deficit the
    /// corrected odd current still carries.
    pub residual: f64,
}

/// The odd part `(j(+A_0) - j(-A_0)) / 2` of the corrected current of `request` (a kick, `A_0 =
/// request.strength`), transformed with the exponential window at `omega + i damping`. A kernel
/// that measures its static response by self-consistency (DFT+U) measures it once, in the plus
/// run, and the minus run takes it as given.
pub fn kick_pair_spectrum(
    sampler: &Sampler<'_>,
    request: &Request,
    frequencies: &[f64],
    damping: f64,
) -> Spectrum {
    let plus = propagate(sampler, request).unwrap();
    let mut minus = request.clone();
    minus.strength = -request.strength;
    if plus.self_consistent {
        minus.statics = Some(plus.diamagnetic_vector);
    }
    let minus = propagate(sampler, &minus).unwrap();
    let odd: Vec<f64> = plus
        .corrected
        .iter()
        .zip(&minus.corrected)
        .map(|(a, b)| 0.5 * (a - b))
        .collect();
    let late = &odd[odd.len() / 2..];
    let residual = -plus.volume * late.iter().sum::<f64>() / late.len() as f64 / request.strength;
    let transform = dielectric_function(
        &sampler.crystal.context,
        &odd,
        request.time_step,
        request.strength,
        frequencies,
        damping,
        Window::Exponential,
    )
    .unwrap();
    Spectrum {
        values: transform.values.as_slice().to_vec(),
        tail: transform.tail,
        plus,
        residual,
    }
}

/// The largest `|time - frequency| / |frequency|` over the frequencies: the parity of
/// `periodic_dielectric.rs`, read at each frequency's own magnitude.
pub fn worst_relative(time: &[C64], frequency: &[C64]) -> f64 {
    time.iter()
        .zip(frequency)
        .map(|(t, f)| (t - f).norm() / f.norm())
        .fold(0f64, f64::max)
}

/// A deterministic Hermitian `m x m` matrix (`seed` varies it), for the derivative gates (the
/// helper of `periodic_realtime.rs`, which keeps its own copy).
pub fn hermitian(m: usize, seed: f64) -> DMatrix<C64> {
    DMatrix::from_fn(m, m, |a, b| {
        let (i, j) = (a.min(b) as f64, a.max(b) as f64);
        let real = ((i + 1.) * 0.37 + (j + 1.) * 0.91 + seed).sin() / (1. + i + j);
        let imaginary = ((i + 2.) * 0.53 - (j + 1.) * 0.29 + seed).cos() / (1. + i + j);
        C64::new(
            real,
            if a < b {
                imaginary
            } else if a > b {
                -imaginary
            } else {
                0.
            },
        )
    })
}

/// `exp(i e X) D exp(-i e X)` of every channel of `prepared`'s start, `X` [`hermitian`] per
/// channel: an idempotent state that carries a current.
pub fn rotated_start(prepared: &Prepared, e: f64) -> Vec<DMatrix<C64>> {
    prepared
        .channels
        .iter()
        .enumerate()
        .map(|(idx, channel)| {
            let m = channel.orbitals.nrows();
            let (values, vectors) = eigen(hermitian(m, 0.1 * idx as f64)).unwrap();
            let phases = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                m,
                values.iter().map(|v| C64::from_polar(1., e * v)),
            ));
            let u = &vectors * phases * vectors.adjoint();
            &u * channel.density() * u.adjoint()
        })
        .collect()
}
