//! DFT+U in the real-time propagation of a crystal (`periodic::optics::realtime`;
//! `DFTU_CRPA_PLAN.md` Wave F4, item F4-2, RD2.3), on Zn + H2 in a cubic cell (a closed 3d shell
//! with U = 3 eV, off every inversion center, integer occupations; the fixture of
//! `periodic_dielectric_hubbard.rs`):
//!
//! - `kernel="independent"`: the weak-kick spectrum with the +U operator in the frozen Hamiltonian
//!   and the velocity `i [V_U, r]` in `P` is the independent-particle tensor of
//!   `periodic::optics::dielectric`, at the `1e-3` of the collinear gate
//!   (`periodic_dielectric.rs`, `the_independent_tensor_is_the_real_time_spectrum`);
//! - `kernel="hartree"`: the kicked crystal, whose +U kernel (the shell occupations rebuilt from
//!   the propagated density matrix) responds to `Im D`, measures its static response by
//!   self-consistency and conserves its norm and energy at the three-kernel gate's `1e-3`
//!   (`periodic_realtime.rs`). Its spectrum against the frequency-domain RPA with local fields
//!   (`kernel="hartree"`, the Dyson tensor of RD2.1) is **not** a pass at the collinear `1e-3`
//!   at the damping of the plain gates: at `0.15` the mismatch is 2.6e-3 with U and 3.6e-3
//!   without (cutoff 3), and it converges with the local-field cutoff to 4.6e-3, so it is not
//!   a truncation of the vectors; it is the plain crystal's gap, independent of U. The gate is a
//!   regression bound at damping `0.3`, where the gap is 6.8e-4 (cutoff 3, the default; gate
//!   `1e-3`) and the +U cell's mismatch stays within `2e-4` of the plain cell's (a bound set from
//!   the measured +8.8e-5 and -1.5e-4). **That parity cannot see the +U kernel**: its share of
//!   `eps - 1` is about `1e-4` (the first moment's `N_U / N`, `periodic_dielectric_hubbard.rs`),
//!   below the gap. The real-time +U kernel is pinned by the Fock-derivative gate below;
//! - the Fock matrix and current of the +U cell are the derivatives of its energy at a rotated
//!   (current-carrying, complex) density, as `periodic_realtime.rs` gates for r2SCAN;
//! - `formulation="moved"`: with the adiabatic +U kernel a kick conserves its energy and shares
//!   the poles of the fixed basis, as the plain gate of `periodic_realtime.rs` does without it.
//!
//! Needs `MANDACARU_PAW_PATH`.
mod berry_support;
mod periodic_realtime_support;
mod setup_shells_support;

use berry_support::*;
use mandacaru_core::periodic::{
    bloch_mesh::MeshIndex,
    optics::{
        dielectric::{dielectric, Kernel as Linear, Request as Frequency},
        realtime::{prepare, scf_mesh, Formulation, Kernel, Request},
    },
};
use mandacaru_core::quantum::C64;
use nalgebra::DMatrix;
use periodic_realtime_support::*;

/// The real-time kick pair of `kernel` on `sampler`'s crystal and its mismatch with the
/// frequency-domain tensor of `linear` at each local-field `cutoff`, the largest relative
/// difference over the frequencies (one entry per cutoff, the independent tensor has none).
fn against_linear_response(
    solved: &Solved,
    kernel: Kernel,
    linear: Linear,
    cutoffs: &[f64],
    label: &str,
) -> (Spectrum, Vec<f64>) {
    let sampler = solved.sampler();
    let mesh = MeshIndex::new(scf_mesh(&solved.setup).unwrap(), [0.; 3]).unwrap();
    // 105 a.u. at gamma = 0.3 leaves a tail of e^-31; the onset is 0.29 Ha.
    let (damping, frequencies) = (0.3, vec![0.02, 0.1, 0.2, 0.3, 0.5]);
    let mut request = Request::new([1., 0., 0.], 1e-3, 0.1, 1050);
    request.kernel = kernel;
    let started = std::time::Instant::now();
    let time = kick_pair_spectrum(&sampler, &request, &frequencies, damping);
    eprintln!(
        "{label} {}: tail {:.1e}, drift {:.3e} kick energies, norm {:.1e}, N_dia {:.6} (band sum \
         {:.6}, self-consistent {}), residual deficit {:+.3e}, {:.0} s",
        kernel.name(),
        time.tail,
        time.plus.energy_drift,
        time.plus.worst_norm_error,
        time.plus.diamagnetic,
        time.plus.band_sum,
        time.plus.self_consistent,
        time.residual,
        started.elapsed().as_secs_f64()
    );
    let mut mismatches = vec![];
    for &cutoff in cutoffs {
        let mut frequency = Frequency::new(frequencies.clone(), damping, linear);
        frequency.cutoff = cutoff;
        let reference = dielectric(&sampler, &mesh, &frequency).unwrap();
        let tensor: Vec<C64> = reference.tensor.iter().map(|t| t[0][0]).collect();
        let worst = worst_relative(&time.values, &tensor);
        eprintln!(
            "{label} {}, cutoff {cutoff} ({} vectors): worst relative difference {worst:.3e}; \
             real time {:?}; frequency {:?}; onset {:.4} Ha, static eps_xx {:.6}",
            kernel.name(),
            reference.vectors,
            time.values
                .iter()
                .map(|v| format!("{v:.5}"))
                .collect::<Vec<_>>(),
            tensor.iter().map(|v| format!("{v:.5}")).collect::<Vec<_>>(),
            reference.onset,
            reference.static_tensor[0][0],
        );
        mismatches.push(worst);
    }
    (time, mismatches)
}

#[test]
#[ignore = "slow: 381 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test periodic_realtime_hubbard -- --ignored --exact the_hubbard_kick_is_the_linear_response_tensor"]
fn the_hubbard_kick_is_the_linear_response_tensor() {
    let solved = solve(&zinc_dihydrogen());
    assert!(solved.state.hubbard_energy.is_some(), "the +U term is on");
    let (_, independent) = against_linear_response(
        &solved,
        Kernel::Independent,
        Linear::Independent,
        &[3.],
        "Zn + H2 +U",
    );
    assert!(independent[0] < 1e-3, "{independent:?}");

    // Local fields and the +U kernel, against the same cell without U.
    let cutoffs = [3., 4.];
    let (hartree, with_u) = against_linear_response(
        &solved,
        Kernel::Hartree,
        Linear::Hartree,
        &cutoffs,
        "Zn + H2 +U",
    );
    assert!(
        hartree.plus.self_consistent,
        "the +U static response is measured"
    );
    assert!(
        hartree.plus.energy_drift < 1e-3,
        "{:e}",
        hartree.plus.energy_drift
    );
    assert!(hartree.plus.worst_norm_error < 1e-8);
    let mut plain = zinc_dihydrogen();
    plain.hubbard = None;
    let (control, without_u) = against_linear_response(
        &solve(&plain),
        Kernel::Hartree,
        Linear::Hartree,
        &cutoffs,
        "Zn + H2 without U",
    );
    assert!(control.plus.energy_drift < 1e-3);
    for ((u, plain), cutoff) in with_u.iter().zip(&without_u).zip(cutoffs) {
        eprintln!(
            "cutoff {cutoff}: Hartree mismatch {u:.3e} with U, {plain:.3e} without U (U adds {:+.3e})",
            u - plain
        );
        assert!(
            (u - plain).abs() < 2e-4,
            "cutoff {cutoff}: {u:e} with U, {plain:e} without"
        );
    }
    // The default local-field cutoff (3 Bohr^-1), at the collinear gate's 1e-3.
    assert!(with_u[0] < 1e-3, "{with_u:?}");
}

#[test]
#[ignore = "slow: 369 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test periodic_realtime_hubbard -- --ignored --exact the_hubbard_moved_basis_conserves_energy_and_shares_the_fixed_poles"]
fn the_hubbard_moved_basis_conserves_energy_and_shares_the_fixed_poles() {
    let solved = solve(&zinc_dihydrogen());
    let sampler = solved.sampler();
    let frequencies: Vec<f64> = (1..=400).map(|i| 0.005 * i as f64).collect();
    let mut spectra = vec![];
    let mut peaks = vec![];
    for formulation in [Formulation::Fixed, Formulation::Moved] {
        let mut request = Request::new([1., 0., 0.], 1e-3, 0.2, 1500);
        request.formulation = formulation;
        let started = std::time::Instant::now();
        let time = kick_pair_spectrum(&sampler, &request, &frequencies, 0.02);
        let values: Vec<f64> = time.values.iter().map(|e| e.im).collect();
        let peak = (0..values.len())
            .max_by(|a, b| values[*a].total_cmp(&values[*b]))
            .unwrap();
        let moment: f64 = frequencies
            .iter()
            .zip(&values)
            .map(|(w, e)| w * e * 0.005)
            .sum::<f64>()
            * time.plus.volume
            / (2. * std::f64::consts::PI.powi(2));
        eprintln!(
            "Zn + H2 +U {}: drift {:.3e} kick energies, kick energy {:.4e}, norm {:.1e}, peak of \
             Im epsilon at {:.3} Ha ({:.4}), f-sum to 2 Ha {moment:.4} (N_dia {:.4}, N {}), \
             self-consistent {}, static current {:.3e}, tail {:.1e}, {:.0} s",
            formulation.name(),
            time.plus.energy_drift,
            time.plus.kick_energy,
            time.plus.worst_norm_error,
            frequencies[peak],
            values[peak],
            time.plus.diamagnetic,
            time.plus.electrons,
            time.plus.self_consistent,
            time.plus.static_current,
            time.tail,
            started.elapsed().as_secs_f64()
        );
        assert!(
            time.plus.energy_drift < 1e-2,
            "{:e}",
            time.plus.energy_drift
        );
        assert!(time.plus.worst_norm_error < 1e-8);
        peaks.push(frequencies[peak]);
        spectra.push(values);
    }
    let scale = spectra[0].iter().fold(0f64, |t, v| t.max(v.abs()));
    let worst = spectra[0]
        .iter()
        .zip(&spectra[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max);
    eprintln!(
        "Zn + H2 +U: peaks {peaks:?}; Im epsilon of moved against fixed, largest difference \
         {worst:.3e} of {scale:.3e} (the length-form weights differ, as without U)"
    );
    assert!((peaks[0] - peaks[1]).abs() < 0.011, "{peaks:?}");
}

/// The `tau~`-free twin of `periodic_realtime.rs`, `the_crystal_fock_matrix_and_current_are_the_derivatives_of_its_energy_in_a_field`
/// (which runs it on Si r2SCAN), on the +U cell: at a rotated start `exp(i e X) D exp(-i e X)`
/// that carries a current (so the shell occupations have an imaginary part), at `A = 0` and two
/// nonzero fields, (1) `dE / de` along the tangent `dD = i [Y, D]` equals `sum w Re tr(F dD)`, the
/// Fock matrix of the run being the derivative of its energy with the `+U` potential and energy
/// inside, and (2) `dE / dA` at fixed `D` equals the run's current, both by central differences at
/// 4e-2 and 2e-2 (Richardson), at `1e-6` for (1) (the plain gate's `1e-7` is below this cell's
/// noise floor, see the comment in the body) and the plain `1e-8` for (2). A wrong sign or factor of
/// the `+U` potential, or a shell occupation without its imaginary part, breaks (1): this is the
/// gate that pins the real-time `+U` kernel (the Hartree kernel freezes only the exchange-
/// correlation potential and keeps this same `+U` term), which the spectrum parity cannot, the
/// kernel's share of `eps - 1` being about 1e-4.
#[test]
#[ignore = "slow: 29 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test periodic_realtime_hubbard -- --ignored --exact the_hubbard_fock_matrix_and_current_are_the_derivatives_of_the_energy_in_a_field"]
fn the_hubbard_fock_matrix_and_current_are_the_derivatives_of_the_energy_in_a_field() {
    let solved = solve(&zinc_dihydrogen());
    assert!(solved.state.hubbard_energy.is_some(), "the +U term is on");
    let sampler = solved.sampler();
    let request = Request::new([1., 0., 0.], 1e-3, 0.2, 1);
    let prepared = prepare(&sampler, &request).unwrap();
    let nk = prepared.crystal.points.len();
    // A large rotation (e = 1) and large steps: the total energy is 228 Ha, so a central
    // difference carries a rounding noise of about 1e-10 to 1e-9 in `dE / de` (measured: the same
    // for the cell without U and at steps from 1e-3 to 4e-2, where the miss falls from 4e-9 to
    // 4e-11 as the energy change over a step grows), against a derivative of 3e-3.
    let d = rotated_start(&prepared, 1.);
    let tangent: Vec<DMatrix<C64>> = d
        .iter()
        .enumerate()
        .map(|(idx, x)| {
            let y = hermitian(x.nrows(), 1.3 + 0.2 * idx as f64);
            (&y * x - x * &y) * C64::new(0., 1.)
        })
        .collect();
    let weight = |idx: usize| prepared.crystal.points[idx % nk].weight;
    let richardson = |slope: &dyn Fn(f64) -> f64| (4. * slope(2e-2) - slope(4e-2)) / 3.;
    let mut worst = [0f64; 2];
    for field in [[0.; 3], [0.05, 0., 0.], [0.02, -0.03, 0.04]] {
        let (focks, _, current) = prepared.evaluate(&d, field).unwrap();
        let energy_along = |h: f64| {
            let moved: Vec<DMatrix<C64>> = d
                .iter()
                .zip(&tangent)
                .map(|(x, t)| x + t * C64::new(h, 0.))
                .collect();
            prepared.evaluate(&moved, field).unwrap().1
        };
        let numeric = richardson(&|h| (energy_along(h) - energy_along(-h)) / (2. * h));
        let analytic: f64 = focks
            .iter()
            .zip(&tangent)
            .enumerate()
            .map(|(idx, (f, t))| weight(idx) * (f * t).trace().re)
            .sum();
        let fock_miss = (numeric - analytic).abs() / analytic.abs();
        worst[0] = worst[0].max(fock_miss);
        for axis in 0..3 {
            let energy_in = |h: f64| {
                let mut a = field;
                a[axis] += h;
                prepared.evaluate(&d, a).unwrap().1
            };
            let slope = richardson(&|h| (energy_in(h) - energy_in(-h)) / (2. * h));
            let miss = (slope - current[axis]).abs();
            worst[1] = worst[1].max(miss / current[axis].abs().max(1.));
            eprintln!(
                "Zn + H2 +U, A {field:?}: dE/de {numeric:.12e} against sum w Re tr(F dD) \
                 {analytic:.12e} ({fock_miss:.2e}); axis {axis}: dE/dA {slope:.12e} against the \
                 current {:.12e} (miss {miss:.2e})",
                current[axis]
            );
            assert!(
                miss < 1e-8 * current[axis].abs().max(1.),
                "{field:?} {axis}"
            );
        }
        assert!(fock_miss < 1e-6, "{field:?}: {fock_miss:e}");
    }
    eprintln!(
        "worst: Fock {:.2e}, current {:.2e} (relative)",
        worst[0], worst[1]
    );
}
