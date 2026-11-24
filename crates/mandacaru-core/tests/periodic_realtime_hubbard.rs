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
//!   (`kernel="hartree"`, the Dyson tensor of RD2.1) is a parity only between like models
//!   (DECISIONS.md 2026-11-22, RD2.3b): the real-time run propagates the functional the SCF
//!   minimizes (the one-center terms frozen at the reference atoms), while the frequency tensor
//!   adds the on-site remainder of the PAW augmentation to every pair density. With that remainder
//!   (the production tensor, recorded, not gated) the two differ by `3.6e-3` (cutoff 3) rising to
//!   `6.0e-3` (cutoff 6) without U and `2.6e-3` to `4.6e-3` with U, at damping `0.15`; without it
//!   (`dielectric_without_remainders`, a test seam) the gap is the truncation of the local-field
//!   sphere and falls with the cutoff (`3.6e-3`, `9.3e-4`, `2.3e-4`, `7.3e-5` at 3, 4, 5, 6
//!   Bohr^-1 without U; with U `3.5e-3`, `8.4e-4`, `2.0e-4`, `1.04e-4`), so the gate is at cutoff 6,
//!   damping `0.15` and `1e-3`, with the +U cell's mismatch within `1e-4` of the plain cell's
//!   (measured `+3.0e-5`; the step to the plain cell is `-1.3e-4` at cutoff 3, where the truncation
//!   dominates). With U the fall slows at cutoff 6 (2.0e-4 to 1.04e-4, against 2.3e-4 to 7.3e-5
//!   without), to a floor of the size of the +U kernel's share of `eps - 1`; that is not isolated. **That parity
//!   cannot see the +U kernel**: its share of `eps - 1` is about `1e-4` (the first moment's
//!   `N_U / N`, `periodic_dielectric_hubbard.rs`), the size of the cell's own scatter. The real-time
//!   +U kernel is pinned by the Fock-derivative gate below;
//! - the Fock matrix and current of the +U cell are the derivatives of its energy at a rotated
//!   (current-carrying, complex) density, as `periodic_realtime.rs` gates for r2SCAN;
//! - `formulation="moved"`: with the adiabatic +U kernel a kick conserves its energy and shares
//!   the poles of the fixed basis, as the plain gate of `periodic_realtime.rs` does without it. The
//!   amplitude is not gated as `moved = fixed`: in a finite basis the moved formulation's first
//!   moment is about 1.48 times the fixed one, with or without U (RD2.3c). It is gated on what the
//!   basis cannot change: the moment is independent of the kick strength `A` (`3e-4`) and the
//!   moved / fixed ratio is independent of U (`1e-4`), **blind to the +U terms themselves** (about
//!   `1e-4` of the moment: dropping `i [V_U, r]` from the moved `P` moves it by `-4.2e-5`).
//!
//! Needs `MANDACARU_PAW_PATH`.
mod berry_support;
mod periodic_realtime_support;
mod setup_shells_support;

use berry_support::*;
use mandacaru_core::periodic::{
    bloch_mesh::{MeshIndex, Sampler},
    optics::{
        dielectric::{
            dielectric, dielectric_without_remainders, Kernel as Linear, Request as Frequency,
        },
        realtime::{prepare, propagate, scf_mesh, Formulation, Kernel, Request},
    },
};
use mandacaru_core::quantum::C64;
use nalgebra::DMatrix;
use periodic_realtime_support::*;

/// The frequencies of the spectrum parity (Hartree).
const FREQUENCIES: [f64; 5] = [0.02, 0.1, 0.2, 0.3, 0.5];

/// The real-time kick pair of `kernel` on `solved`'s crystal at `damping`, over `steps` steps of
/// `time_step`: `eps_xx` at [`FREQUENCIES`] and what the run reports.
fn real_time(
    solved: &Solved,
    kernel: Kernel,
    (damping, time_step, steps): (f64, f64, usize),
    label: &str,
) -> Spectrum {
    let sampler = solved.sampler();
    let mut request = Request::new([1., 0., 0.], 1e-3, time_step, steps);
    request.kernel = kernel;
    let started = std::time::Instant::now();
    let time = kick_pair_spectrum(&sampler, &request, &FREQUENCIES, damping);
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
    time
}

/// The largest relative difference of `time` from the frequency-domain `eps_xx` of `linear` at
/// the local-field `cutoff` and `damping`, with the pair densities of the self-consistent field
/// when `remainders` is false (the complete PAW augmentation of the production tensor when true).
fn mismatch(
    solved: &Solved,
    time: &Spectrum,
    linear: Linear,
    damping: f64,
    cutoff: f64,
    remainders: bool,
    label: &str,
) -> f64 {
    let sampler = solved.sampler();
    let mesh = MeshIndex::new(scf_mesh(&solved.setup).unwrap(), [0.; 3]).unwrap();
    let mut frequency = Frequency::new(FREQUENCIES.to_vec(), damping, linear);
    frequency.cutoff = cutoff;
    let reference = if remainders {
        dielectric(&sampler, &mesh, &frequency)
    } else {
        dielectric_without_remainders(&sampler, &mesh, &frequency)
    }
    .unwrap();
    let tensor: Vec<C64> = reference.tensor.iter().map(|t| t[0][0]).collect();
    let worst = worst_relative(&time.values, &tensor);
    eprintln!(
        "{label} {}, cutoff {cutoff} ({} vectors, remainder {}): worst relative difference \
         {worst:.3e}; real time {:?}; frequency {:?}; onset {:.4} Ha, static eps_xx {:.6}",
        linear.name(),
        reference.vectors,
        if remainders { "on" } else { "off" },
        time.values
            .iter()
            .map(|v| format!("{v:.5}"))
            .collect::<Vec<_>>(),
        tensor.iter().map(|v| format!("{v:.5}")).collect::<Vec<_>>(),
        reference.onset,
        reference.static_tensor[0][0],
    );
    worst
}

/// The local-field cutoffs of the Hartree parity (Bohr^-1): the series that shows the truncation
/// converging, of which only the last is gated (`GATED_CUTOFF`).
const CUTOFFS: [f64; 4] = [3., 4., 5., 6.];
const GATED_CUTOFF: f64 = 6.;

/// The Hartree run of `solved` at the damping of the plain gates (`0.15`, 210 a.u. with a tail
/// of `e^-31`) and its mismatch with the linear-response tensor of the self-consistent pair
/// density at each cutoff, then with the production tensor at the first and last (recorded, not
/// gated: the model difference of `DECISIONS.md` 2026-11-22). One mismatch per cutoff of
/// [`CUTOFFS`].
fn hartree_against_linear_response(solved: &Solved, label: &str) -> (Spectrum, Vec<f64>) {
    let run = (0.15, 0.1, 2100);
    let time = real_time(solved, Kernel::Hartree, run, label);
    let consistent: Vec<f64> = CUTOFFS
        .iter()
        .map(|&cutoff| mismatch(solved, &time, Linear::Hartree, run.0, cutoff, false, label))
        .collect();
    for cutoff in [CUTOFFS[0], GATED_CUTOFF] {
        mismatch(solved, &time, Linear::Hartree, run.0, cutoff, true, label);
    }
    (time, consistent)
}

#[test]
#[ignore = "slow: 966 s (measured 2026-11-24, 0.92 GB peak: damping 0.15, 2,100 steps, two cells); run: cargo test --profile release-test -p mandacaru-core --test periodic_realtime_hubbard -- --ignored --exact the_hubbard_kick_is_the_linear_response_tensor"]
fn the_hubbard_kick_is_the_linear_response_tensor() {
    let solved = solve(&zinc_dihydrogen());
    assert!(solved.state.hubbard_energy.is_some(), "the +U term is on");
    // 105 a.u. at gamma = 0.3 leaves a tail of e^-31; the onset is 0.29 Ha.
    let independent = real_time(&solved, Kernel::Independent, (0.3, 0.1, 1050), "Zn + H2 +U");
    let worst = mismatch(
        &solved,
        &independent,
        Linear::Independent,
        0.3,
        3.,
        true,
        "Zn + H2 +U",
    );
    assert!(worst < 1e-3, "{worst:e}");

    // Local fields and the +U kernel, against the same cell without U, at the damping of the plain
    // gates and the converged local-field cutoff.
    let (hartree, with_u) = hartree_against_linear_response(&solved, "Zn + H2 +U");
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
    let (control, without_u) = hartree_against_linear_response(&solve(&plain), "Zn + H2 without U");
    assert!(control.plus.energy_drift < 1e-3);
    for ((u, plain), cutoff) in with_u.iter().zip(&without_u).zip(CUTOFFS) {
        eprintln!(
            "cutoff {cutoff}: Hartree mismatch {u:.3e} with U, {plain:.3e} without U (U adds {:+.3e})",
            u - plain
        );
    }
    let at = CUTOFFS.len() - 1;
    assert!(with_u[at] < 1e-3, "{with_u:?}");
    assert!(without_u[at] < 1e-3, "{without_u:?}");
    assert!(
        (with_u[at] - without_u[at]).abs() < 1e-4,
        "{:e} with U, {:e} without",
        with_u[at],
        without_u[at]
    );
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

/// The untruncated first moment `-Omega j_corr(0) / A` of a one-step kick (the diamagnetic and
/// paramagnetic terms of the formulation's current at `t = 0`, no spectrum) and the kick energy in
/// units of `A^2 / 2`.
fn first_moment(sampler: &Sampler<'_>, formulation: Formulation, strength: f64) -> (f64, f64) {
    let mut request = Request::new([1., 0., 0.], strength, 0.2, 1);
    request.formulation = formulation;
    let run = propagate(sampler, &request).unwrap();
    (
        -run.volume * run.corrected[0] / strength,
        2. * run.kick_energy / (strength * strength),
    )
}

/// RD2.3c: the amplitude gate of `formulation="moved"`. In a finite basis the moved formulation's
/// first moment is not the fixed one's (3.18994 against 2.15352 on this cell, a ratio of 1.4813;
/// without U 3.16823 against 2.13881, 1.4813; the plain LiH ratio is 1.55): the transferred
/// amplitude times `P` is the mixed length-velocity sum of the basis. So `moved = fixed` is not a
/// gate. The gate is what the basis cannot change:
///
/// - the moved first moment and kick energy (`2 E / A^2`, a basis constant) do not depend on the
///   kick strength `A` (5e-4 to 4e-3: measured 6.6e-5 and 2.0e-5 of themselves; bound 3e-4 and 1e-4);
/// - the moved / fixed ratio does not depend on U (measured 2.5e-5 to 2.6e-5 at each of the four strengths; bound 1e-4).
///
/// **Blind at the scale of the +U terms**: they are about `1e-4` of the first moment (`N_U =
/// -2.1e-4`), and dropping `i [V_U, r]` from the moved `P(k + A)` moves the moment by `-4.2e-5`
/// (scratch mutant, RD2.3c), under the bound. The gate rules out a gross +U error in the moved
/// formulation, not an inconsistency at the +U kernel's own size. One-step runs, no propagation.
#[test]
#[ignore = "slow: 131 s (measured 2026-11-24: two SCFs and ten one-step runs); run: cargo test --profile release-test -p mandacaru-core --test periodic_realtime_hubbard -- --ignored --exact the_moved_first_moment_does_not_depend_on_the_kick_and_its_ratio_not_on_u"]
fn the_moved_first_moment_does_not_depend_on_the_kick_and_its_ratio_not_on_u() {
    let strengths = [5e-4, 1e-3, 2e-3, 4e-3];
    let mut plain = zinc_dihydrogen();
    plain.hubbard = None;
    let mut ratios: Vec<(&str, Vec<f64>)> = vec![];
    for (label, cell) in [("+U", zinc_dihydrogen()), ("without U", plain)] {
        let solved = solve(&cell);
        assert_eq!(solved.state.hubbard_energy.is_some(), label == "+U");
        let sampler = solved.sampler();
        let (fixed, _) = first_moment(&sampler, Formulation::Fixed, 1e-3);
        let moved: Vec<(f64, f64)> = strengths
            .iter()
            .map(|&a| first_moment(&sampler, Formulation::Moved, a))
            .collect();
        let reference = moved[1];
        for (a, (moment, energy)) in strengths.iter().zip(&moved) {
            eprintln!(
                "Zn + H2 {label}, A {a:.1e}: moved first moment {moment:.6} (fixed {fixed:.6}, \
                 ratio {:.6}), 2 E / A^2 {energy:.6}",
                moment / fixed
            );
            assert!(
                (moment - reference.0).abs() < 3e-4 * reference.0,
                "{label} A {a:e}: moment {moment} against {}",
                reference.0
            );
            assert!(
                (energy - reference.1).abs() < 1e-4 * reference.1,
                "{label} A {a:e}: 2E/A^2 {energy} against {}",
                reference.1
            );
        }
        ratios.push((label, moved.iter().map(|(m, _)| m / fixed).collect()));
    }
    for (a, (with_u, without_u)) in strengths.iter().zip(ratios[0].1.iter().zip(&ratios[1].1)) {
        let difference = (with_u - without_u).abs() / without_u;
        eprintln!(
            "A {a:.1e}: moved / fixed {with_u:.6} with U, {without_u:.6} without (relative \
             difference {difference:.2e})"
        );
        assert!(difference < 1e-4, "A {a:e}: {with_u} against {without_u}");
    }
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
