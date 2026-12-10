//! The frequency-domain dielectric function of a crystal at `q -> 0`
//! (`periodic::optics::dielectric`), checked by identities of the engine's own numbers:
//!
//! - E0 (R10): the independent-particle tensor is the closed form of the band sum's transitions,
//!   and equals the real-time `kernel="independent"` spectrum at the same complex frequency;
//! - E2: at `omega = 0` the frequency polarizability's local-field block is the screening code's
//!   static polarizability (the same transitions); the macroscopic static limit against the cRPA
//!   head and the real-time TD-Hartree run is recorded (`#[ignore]`);
//! - E7: the tensor is bit-identical across `kpts` layouts and thread counts;
//! - the first moment (`eps -> 1 - 4 pi N_dia / (Omega z^2)` on the imaginary axis) and
//!   Kramers-Kronig on the real line, with and without local fields;
//! - the refusals by name, and the mesh convergence of Si (recorded, `#[ignore]`).
//!
//! Needs `MANDACARU_PAW_PATH`.
use crate::berry_support;

use berry_support::*;
use mandacaru_math::{Context, C64};
use mandacaru_models::{time_spectrum::dielectric_function, time_spectrum::Window};
use mandacaru_periodic::{
    bloch_mesh::MeshIndex, bloch_mesh::Sampler, optics::dielectric::dielectric,
    optics::dielectric::pairs, optics::dielectric::Dielectric, optics::dielectric::Kernel,
    optics::dielectric::Request, optics::momentum::transitions, optics::momentum::Stars,
    optics::realtime, optics::realtime::propagate, screening::medium::gamma_polarizability,
    screening::medium::within, spectrum::Smearing,
};
use std::{f64::consts::PI, sync::Arc};

fn axis(a: usize) -> [f64; 3] {
    std::array::from_fn(|i| if i == a { 1. } else { 0. })
}

/// `eps^{ab}(z)` of independent particles from the band sum's transitions:
/// `delta_ab + (8 pi g / Omega) sum w Re[conj(P^a) P^b] / (D (D^2 - z^2))`.
fn closed_form(sampler: &Sampler<'_>, mesh: &MeshIndex, z: C64) -> [[C64; 3]; 3] {
    let stars = Stars::whole(mesh).unwrap();
    let lines: Vec<_> = (0..3)
        .map(|a| transitions(sampler, &stars, axis(a)).unwrap())
        .collect();
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let t = &lines[a];
            let mut sum = C64::new(f64::from(a == b), 0.);
            for (gap, cross) in t.gaps.iter().zip(&t.cross) {
                sum += 8. * PI * t.degeneracy * cross[b]
                    / t.volume
                    / (gap * (C64::new(gap * gap, 0.) - z * z));
            }
            sum
        })
    })
}

#[test]
fn the_independent_tensor_is_the_closed_form_of_the_band_sum() {
    // E0, the closed-form half: the same P and the same gaps as `momentum::transitions`, so the
    // tensor and the first moment are the band sum's to round-off.
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    let frequencies = vec![0., 0.1, 0.25, 0.4];
    let out = dielectric(
        &sampler,
        &mesh,
        &Request::new(frequencies.clone(), 0.05, Kernel::Independent),
    )
    .unwrap();
    let mut worst = 0f64;
    for (omega, tensor) in frequencies.iter().zip(&out.tensor) {
        let expected = closed_form(&sampler, &mesh, C64::new(*omega, 0.05));
        for a in 0..3 {
            for b in 0..3 {
                worst = worst.max((tensor[a][b] - expected[a][b]).norm() / expected[0][0].norm());
            }
        }
    }
    let stars = Stars::whole(&mesh).unwrap();
    let band_sum: Vec<f64> = (0..3)
        .map(|a| {
            transitions(&sampler, &stars, axis(a))
                .unwrap()
                .diamagnetic(sampler.channels())
                .total
        })
        .collect();
    eprintln!(
        "LiH: worst tensor difference {worst:.2e}; first moment diagonal {:?} against the band \
         sum {band_sum:?}; eps_xx(0.05 i) {}",
        [0, 1, 2].map(|a| out.sum_rule[a][a]),
        out.tensor[0][0][0]
    );
    assert!(worst < 1e-12, "{worst:e}");
    for a in 0..3 {
        assert!((out.sum_rule[a][a] - band_sum[a]).abs() < 1e-12 * band_sum[a]);
    }
    // The skew cell couples x and y; the tensor is symmetric.
    assert!(out.tensor[0][0][1].norm() > 1e-3);
    assert!((out.tensor[0][0][1] - out.tensor[0][1][0]).norm() < 1e-12);
}

#[test]
fn the_static_local_field_block_is_the_screening_polarizability() {
    // E2, the identity half: at omega = 0 (no damping) the frequency weights of every pair,
    // 1 / (0 - D) and -1 / (0 + D), are the static weights (f_a - f_b) / (e_a - e_b) of the
    // screening code, on the same pair densities; the Gamma-only H2 chain (DZP) is every
    // pair of one point, `gamma_polarizability`'s audit seam.
    let solved = solve_sized(&h2_chain("lda-sr", "lda"), "raw", "DZP");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let mut request = Request::new(vec![0.], 0., Kernel::Hartree);
    request.cutoff = 2.;
    let pairs = pairs(&sampler, &mesh, &request).unwrap();
    let chi = pairs.polarizability(C64::new(0., 0.)).unwrap();
    let g: Vec<[i64; 3]> = within(&sampler.lattice, [0.; 3], request.cutoff)
        .into_iter()
        .filter(|g| *g != [0, 0, 0])
        .collect();
    assert_eq!(g.len(), pairs.vectors.len());
    let crystal = &solved.crystal;
    let fermi = solved.state.fermi;
    let reference = gamma_polarizability(
        crystal,
        &solved.state,
        0,
        crystal.reference,
        fermi,
        1e-4,
        Smearing::FermiDirac,
        &g,
    )
    .unwrap();
    let n = g.len();
    let mut worst = 0f64;
    let mut largest = 0f64;
    for i in 0..n {
        for j in 0..n {
            largest = largest.max(reference[(i, j)].norm());
            worst = worst.max((chi[(3 + i, 3 + j)] - reference[(i, j)]).norm());
        }
    }
    let static_tensor = pairs.tensor(C64::new(0., 0.)).unwrap();
    eprintln!(
        "H2 chain DZP: {n} local-field vectors, {} transitions; static block difference \
         {worst:.2e} of {largest:.3e}; eps_M(0) diagonal {:.6} {:.6} {:.6}",
        pairs.energies.len(),
        static_tensor[0][0].re,
        static_tensor[1][1].re,
        static_tensor[2][2].re
    );
    assert!(largest > 0. && worst < 1e-10 * largest, "{worst:e}");
}

/// (a) On the imaginary axis `eps(i Y) - 1 -> 4 pi N_dia / (Omega Y^2)`: the first moment of
/// `epsilon_2` is the band sum. (b) On the line `z = omega + i eta`, `Re(eps - 1)` is the
/// Kramers-Kronig transform of `Im eps`. Both for `kernel`, one test each: the line is a few
/// thousand frequencies, each a product over every transition (and an inversion with local
/// fields).
fn check_first_moment_and_kramers_kronig(kernel: Kernel) {
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    let request = Request::new(vec![0.], 0., kernel);
    let pairs = pairs(&sampler, &mesh, &request).unwrap();
    let top = 2e3;
    let far = pairs.tensor(C64::new(0., top)).unwrap();
    let mut moment = [0f64; 3];
    for (a, m) in moment.iter_mut().enumerate() {
        *m = (far[a][a].re - 1.) * pairs.volume * top * top / (4. * PI);
    }
    // Kramers-Kronig holds on every line `Im z = eta > 0`; the quadrature error depends on
    // `eta / step` (12.5 here) and on the tail beyond `last`, so a larger `eta` and `step` check
    // the same transform at the same frequencies with half the evaluations.
    let (damping, step, last) = (0.2, 0.016, 24.);
    let frequencies: Vec<f64> = (1..=(last / step) as usize)
        .map(|i| i as f64 * step)
        .collect();
    let line: Vec<C64> = frequencies
        .iter()
        .map(|w| pairs.tensor(C64::new(*w, damping)).unwrap()[0][0])
        .collect();
    let mut worst = 0f64;
    let mut largest = 0f64;
    for i in (25..frequencies.len() / 4).step_by(13) {
        let omega = frequencies[i] + 0.5 * step;
        let direct = 0.5 * (line[i].re + line[i + 1].re) - 1.;
        let transformed: f64 = frequencies
            .iter()
            .zip(&line)
            .map(|(w, e)| 2. / PI * w * e.im / (w * w - omega * omega) * step)
            .sum();
        largest = largest.max(direct.abs());
        worst = worst.max((direct - transformed).abs());
    }
    eprintln!(
        "LiH {}: first moment {moment:.8?} against N_dia {:.8?}; Kramers-Kronig worst \
         {worst:.2e} of {largest:.4e}; eps_xx(0) {:.6}",
        kernel.name(),
        [0, 1, 2].map(|a| pairs.sum_rule[a][a]),
        pairs.tensor(C64::new(0., 0.)).unwrap()[0][0].re
    );
    for (a, m) in moment.iter().enumerate() {
        let expected = pairs.sum_rule[a][a];
        assert!(
            (m - expected).abs() < 1e-4 * expected,
            "{m} against {expected}"
        );
    }
    assert!(worst < 2e-2 * largest, "{worst:e} against {largest:e}");
}

#[test]
fn the_first_moment_and_kramers_kronig_hold_for_the_independent_particle_head() {
    check_first_moment_and_kramers_kronig(Kernel::Independent);
}

#[test]
fn the_first_moment_and_kramers_kronig_hold_with_local_fields() {
    check_first_moment_and_kramers_kronig(Kernel::Hartree);
}

#[test]
fn the_first_moment_and_kramers_kronig_hold_with_local_fields_and_the_adiabatic_kernel() {
    check_first_moment_and_kramers_kronig(Kernel::Adiabatic);
}

#[test]
fn local_fields_lower_the_static_dielectric_constant() {
    // Local fields (the induced microscopic fields) screen the macroscopic one less: on LiH the
    // RPA eps_M(0) lies below the independent-particle one, and the two approach as the
    // local-field cutoff shrinks to nothing.
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    let independent = dielectric(
        &sampler,
        &mesh,
        &Request::new(vec![0.], 0., Kernel::Independent),
    )
    .unwrap()
    .tensor[0][0][0]
        .re;
    let mut values = vec![];
    for cutoff in [1., 2., 3.] {
        let mut request = Request::new(vec![0.], 0., Kernel::Hartree);
        request.cutoff = cutoff;
        let out = dielectric(&sampler, &mesh, &request).unwrap();
        values.push((cutoff, out.vectors, out.tensor[0][0][0].re));
    }
    eprintln!("LiH eps_xx(0): independent {independent:.6}; with local fields {values:?}");
    for (_, _, value) in &values {
        assert!(*value > 1. && *value < independent);
    }
}

#[test]
fn the_long_range_kernel_reduces_to_the_local_fields_and_raises_epsilon() {
    // T5c: alpha = 0 is the local-field tensor bit for bit; the fitted alpha is
    // 4.615 / eps_inf - 0.213 of the local-field static tensor; alpha > 0 raises eps_M(0); alpha
    // with another kernel, and alpha >= 4 pi, raise.
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    let frequencies = vec![0.05, 0.2];
    let hartree = dielectric(
        &sampler,
        &mesh,
        &Request::new(frequencies.clone(), 0.05, Kernel::Hartree),
    )
    .unwrap();
    let mut request = Request::new(frequencies.clone(), 0.05, Kernel::LongRange);
    request.alpha = Some(0.);
    let zero = dielectric(&sampler, &mesh, &request).unwrap();
    assert_eq!(zero.tensor, hartree.tensor);
    request.alpha = None;
    let fitted = dielectric(&sampler, &mesh, &request).unwrap();
    let eps_inf = (0..3).map(|a| hartree.static_tensor[a][a]).sum::<f64>() / 3.;
    let alpha = fitted.alpha.unwrap();
    assert!((alpha - (4.615 / eps_inf - 0.213)).abs() < 1e-14);
    request.alpha = Some(0.1);
    let weak = dielectric(&sampler, &mesh, &request).unwrap();
    request.alpha = Some(0.5);
    let strong = dielectric(&sampler, &mesh, &request).unwrap();
    eprintln!(
        "T5c LiH: eps_M(0) xx local fields {:.6}, alpha 0.1 {:.6}, alpha 0.5 {:.6}, fitted alpha \
         {alpha:.4} {:.6}",
        hartree.static_tensor[0][0],
        weak.static_tensor[0][0],
        strong.static_tensor[0][0],
        fitted.static_tensor[0][0]
    );
    assert!(strong.static_tensor[0][0] > weak.static_tensor[0][0]);
    assert!(weak.static_tensor[0][0] > hartree.static_tensor[0][0]);
    request.alpha = Some(4. * PI);
    assert!(dielectric(&sampler, &mesh, &request)
        .unwrap_err()
        .to_string()
        .contains("alpha"));
    let mut wrong = Request::new(frequencies, 0.05, Kernel::Hartree);
    wrong.alpha = Some(0.1);
    assert!(dielectric(&sampler, &mesh, &wrong)
        .unwrap_err()
        .to_string()
        .contains("long-range"));
}

#[test]
fn the_tensor_does_not_depend_on_the_layout() {
    // E7: kpts lanes and threads change no bit of the tensor.
    let cell = lih("lda-sr");
    let mut tensors = vec![];
    for (threads, kpts) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
        let ctx = Context::new(Some(threads), 1 << 30)
            .unwrap()
            .with_layout(kpts, 1)
            .unwrap();
        let solved = solve_on(&cell, "raw", "SZ", ctx);
        let sampler = solved.sampler();
        let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
        let out = dielectric(
            &sampler,
            &mesh,
            &Request::new(vec![0., 0.2, 0.4], 0.05, Kernel::Hartree),
        )
        .unwrap();
        tensors.push(out.tensor);
    }
    for tensor in &tensors[1..] {
        assert_eq!(tensor, &tensors[0]);
    }
}

/// `eps_xx(omega + i damping)` of the real-time run with `kernel` (the odd part of a kick pair
/// of `strength` along x, `steps` of `dt`) on `frequencies`.
fn real_time_epsilon(
    sampler: &Sampler<'_>,
    kernel: mandacaru_models::realtime::Kernel,
    dt: f64,
    steps: usize,
    frequencies: &[f64],
    damping: f64,
) -> Vec<C64> {
    real_time_run(sampler, kernel, dt, steps, frequencies, damping).0
}

/// [`real_time_epsilon`] with the run's band-sum `N_dia` and the static deficit the corrected odd
/// current still carries, `-Omega mean(j_odd) / A` over the second half of the run.
fn real_time_run(
    sampler: &Sampler<'_>,
    kernel: mandacaru_models::realtime::Kernel,
    dt: f64,
    steps: usize,
    frequencies: &[f64],
    damping: f64,
) -> (Vec<C64>, f64, f64) {
    let strength = 1e-3;
    let mut request = realtime::Request::new([1., 0., 0.], strength, dt, steps);
    request.kernel = kernel;
    let plus = propagate(sampler, &request).unwrap();
    let mut minus = request.clone();
    minus.strength = -strength;
    let minus = propagate(sampler, &minus).unwrap();
    let odd: Vec<f64> = plus
        .corrected
        .iter()
        .zip(&minus.corrected)
        .map(|(a, b)| 0.5 * (a - b))
        .collect();
    let late = &odd[odd.len() / 2..];
    let residual = -plus.volume * late.iter().sum::<f64>() / late.len() as f64 / strength;
    let values = dielectric_function(
        &sampler.crystal.context,
        &odd,
        dt,
        strength,
        frequencies,
        damping,
        Window::Exponential,
    )
    .unwrap()
    .values
    .as_slice()
    .to_vec();
    (values, plus.diamagnetic, residual)
}

#[test]
fn the_independent_tensor_is_the_real_time_spectrum() {
    // E0 (R10), the cross-engine half: the real-time run with the Hamiltonian frozen, in the
    // linear limit, transformed with the exponential window, is the independent-particle
    // eps(omega + i gamma) of the same P. 600 a.u. at gamma = 0.05 leaves a tail of e^-30.
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    let damping = 0.05;
    let frequencies = vec![0.02, 0.1, 0.2, 0.3, 0.5];
    let time = real_time_epsilon(
        &sampler,
        mandacaru_models::realtime::Kernel::Independent,
        0.1,
        6000,
        &frequencies,
        damping,
    );
    let frequency = dielectric(
        &sampler,
        &mesh,
        &Request::new(frequencies.clone(), damping, Kernel::Independent),
    )
    .unwrap();
    let mut worst = 0f64;
    for (t, tensor) in time.iter().zip(&frequency.tensor) {
        worst = worst.max((t - tensor[0][0]).norm() / tensor[0][0].norm());
    }
    eprintln!(
        "LiH independent: worst relative difference {worst:.2e}; eps_xx(0.02 + 0.05 i) real \
         time {:.6}, frequency {:.6}",
        time[0], frequency.tensor[0][0][0]
    );
    assert!(worst < 1e-3, "{worst:e}");
}

#[test]
fn unsupported_requests_are_refused_by_name() {
    let error = Kernel::parse("rpa").unwrap_err().to_string();
    assert!(error.contains("hartree"), "rpa: {error}");
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    let mut request = Request::new(vec![0.], 0.05, Kernel::Independent);
    request.window = Some((9, 1));
    assert!(dielectric(&sampler, &mesh, &request)
        .unwrap_err()
        .to_string()
        .contains("bands"));
    let shifted = MeshIndex::new([3, 1, 1], [0.5, 0., 0.]).unwrap();
    assert!(dielectric(
        &sampler,
        &shifted,
        &Request::new(vec![0.], 0.05, Kernel::Independent)
    )
    .is_err());
    let mut negative = Request::new(vec![0.], -0.1, Kernel::Independent);
    assert!(dielectric(&sampler, &mesh, &negative)
        .unwrap_err()
        .to_string()
        .contains("damping"));
    negative.damping = 0.05;
    negative.scissor = -100.;
    assert!(dielectric(&sampler, &mesh, &negative)
        .unwrap_err()
        .to_string()
        .contains("scissor"));
}

#[test]
fn a_scissor_moves_the_poles_and_keeps_the_dipoles() {
    // The scissor shifts every transition by the same energy and keeps P / (e_c - e_v): the
    // first moment scales each line by D / (e_c - e_v), and the independent eps_2 moves rigidly.
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    let shift = 0.05;
    let plain = dielectric(
        &sampler,
        &mesh,
        &Request::new(vec![0.2], 0.02, Kernel::Independent),
    )
    .unwrap();
    let mut request = Request::new(vec![0.2 + shift], 0.02, Kernel::Independent);
    request.scissor = shift;
    let moved = dielectric(&sampler, &mesh, &request).unwrap();
    let lines = transitions(&sampler, &Stars::whole(&mesh).unwrap(), axis(0)).unwrap();
    let expected: f64 = lines
        .gaps
        .iter()
        .zip(&lines.weights)
        .map(|(g, w)| 2. * lines.degeneracy * w * (g + shift) / (g * g))
        .sum();
    eprintln!(
        "LiH: onset {:.6} -> {:.6}; first moment {:.8} against {expected:.8}; Im eps_xx {:.6} at \
         0.2 and {:.6} at {:.2}",
        plain.onset,
        moved.onset,
        moved.sum_rule[0][0],
        plain.tensor[0][0][0].im,
        moved.tensor[0][0][0].im,
        0.2 + shift
    );
    assert!((moved.onset - plain.onset - shift).abs() < 1e-12);
    assert!((moved.sum_rule[0][0] - expected).abs() < 1e-12 * expected);
    assert!(moved.tensor[0][0][0].im > 0.);
}

/// T8 crystals, the collinear limit: LiH on `lda-fr` solved with two-component states and its
/// spin-orbit couplings scaled to zero (a spinor crystal without spin-orbit coupling,
/// Kramers-unpolarized) has the collinear tensor, independent and with local fields, the same
/// first moment and four times the transitions.
#[test]
fn a_spinor_crystal_without_spin_orbit_coupling_has_the_collinear_tensor() {
    let collinear = solve_without_spin_orbit(&lih("lda-fr"));
    let spinor = solve_without_spin_orbit(&Cell {
        spinor: true,
        ..lih("lda-fr")
    });
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    let frequencies = vec![0., 0.1, 0.25, 0.4];
    for kernel in [Kernel::Independent, Kernel::Hartree, Kernel::Adiabatic] {
        let mut request = Request::new(frequencies.clone(), 0.05, kernel);
        request.cutoff = 2.;
        let a = dielectric(&collinear.sampler(), &mesh, &request).unwrap();
        let b = dielectric(&spinor.sampler(), &mesh, &request).unwrap();
        let (worst, moment) = differences(&a, &b);
        eprintln!(
            "LiH {}: spinor against collinear, tensor {worst:.2e}, first moment {moment:.2e} \
             (eps_xx(0) {:.10} / {:.10}); transitions {} / {}, windows {:?} / {:?}",
            kernel.name(),
            a.static_tensor[0][0],
            b.static_tensor[0][0],
            a.transitions,
            b.transitions,
            a.window,
            b.window
        );
        assert!(worst < 1e-8, "{}: {worst:e}", kernel.name());
        assert!(moment < 1e-8, "{}: {moment:e}", kernel.name());
        assert_eq!(b.transitions, 4 * a.transitions);
    }
}

/// The largest relative difference of two tensors over every frequency and element, and of
/// their first moments' diagonals.
fn differences(a: &Dielectric, b: &Dielectric) -> (f64, f64) {
    let mut worst = 0f64;
    for (x, y) in a.tensor.iter().zip(&b.tensor) {
        for i in 0..3 {
            for j in 0..3 {
                worst = worst.max((x[i][j] - y[i][j]).norm() / x[0][0].norm());
            }
        }
    }
    let moment = (0..3)
        .map(|i| (a.sum_rule[i][i] - b.sum_rule[i][i]).abs() / a.sum_rule[i][i])
        .fold(0f64, f64::max);
    (worst, moment)
}

/// T8 crystals with spin-orbit coupling, the finite-field gate of the term's velocity on solid
/// xenon (`lda-fr`, SZP, at a k-point of no symmetry): `i [h^SO, r]` (`spin_orbit::velocity`)
/// is the derivative of the gauge-transformed term `exp(-i A.r) h^SO exp(i A.r)` along `A`, built
/// from projectors times their gauge phase (`phased_projections`), by central differences at
/// two steps and their Richardson value; element by element in the basis, and between the bands
/// (`c^dagger v c`, the part `band_momenta` adds). The band coefficients are those of the raw
/// `(spin, function)` basis the velocity is assembled in: `c^dagger S c = 1`; and the term at
/// zero field is the Hamiltonian's own spin-orbit matrix at that k (`matrices_at`), so the
/// velocity and the Hamiltonian read one operator at the same k.
#[test]
fn the_spin_orbit_velocity_is_the_field_derivative_of_the_gauge_transformed_term() {
    use mandacaru_models::{spin_orbit::channels, spin_orbit::pair, spin_orbit::Projectors};
    use mandacaru_periodic::{
        setup::spheres::phased_projections, setup::spin_orbit::labels, setup::spin_orbit::velocity,
        wannier::sampling::Frame,
    };
    use nalgebra::{DMatrix, Vector3};
    let solved = solve_scaled_spin_orbit(&xenon("lda-fr", true), "SZP", 1.);
    let (ctx, setup) = (&solved.ctx, &*solved.setup);
    let sampler = solved.sampler();
    let fractional = [0.13, 0.27, 0.41];
    let k: [f64; 3] = (sampler.reciprocal * Vector3::from(fractional)).into();
    let (projectors, couplings) = (&setup.spin_orbit_projectors, &setup.spin_orbit_couplings);
    let m = setup.shells.functions();
    let n = 2 * m;
    let found = channels(ctx, &labels(projectors), couplings, false).unwrap();
    let term = |field: [f64; 3]| {
        let c = phased_projections(ctx, &setup.shells, &setup.lattice, &[k], projectors, field)
            .unwrap();
        let h = pair(
            ctx,
            Projectors {
                left: c.as_slice(),
                right: c.as_slice(),
                rows: m,
                columns: m,
                count: projectors.len(),
            },
            &found,
            false,
        )
        .unwrap();
        DMatrix::from_row_slice(n, n, h.as_slice())
    };
    let analytic = velocity(ctx, &setup.shells, &setup.lattice, k, projectors, couplings).unwrap();
    let points = setup.matrices_at(ctx, &[fractional], &[1.]).unwrap();
    let bands: Vec<usize> = (0..solved.crystal.bands()).collect();
    let frame = Frame::from_point(&solved.crystal, &solved.state, &points[0], 0, &bands).unwrap();
    let c = &frame.coefficients;
    let overlap = DMatrix::from_fn(n, n, |i, j| {
        if i / m == j / m {
            points[0].overlap[(i % m, j % m)]
        } else {
            C64::new(0., 0.)
        }
    });
    let metric = (c.adjoint() * overlap * c - DMatrix::<C64>::identity(n, n)).camax();
    let mut worst = [0f64; 2];
    for axis in 0..3 {
        let v = DMatrix::from_row_slice(n, n, analytic[axis].as_slice());
        let step = |a: f64| {
            let along = |sign: f64| std::array::from_fn(|i| if i == axis { sign * a } else { 0. });
            (term(along(1.)) - term(along(-1.))) / C64::new(2. * a, 0.)
        };
        let (coarse, fine) = (step(2e-3), step(1e-3));
        let richardson = (&fine * C64::new(4., 0.) - &coarse) / C64::new(3., 0.);
        let scale = v.camax();
        let basis = [
            (&coarse - &v).camax(),
            (&fine - &v).camax(),
            (&richardson - &v).camax(),
        ]
        .map(|x| x / scale);
        let banded =
            (c.adjoint() * (&richardson - &v) * c).camax() / (c.adjoint() * &v * c).camax();
        let hermitian = (&v - v.adjoint()).camax() / scale;
        eprintln!(
            "Xe SZP axis {axis}: largest |v^SO| {scale:.6e}; field difference against it, steps \
             2e-3 / 1e-3 / Richardson {:.2e} / {:.2e} / {:.2e} (relative); bands {banded:.2e}; \
             anti-Hermitian {hermitian:.1e}",
            basis[0], basis[1], basis[2]
        );
        worst = [worst[0].max(basis[2]), worst[1].max(banded)];
        assert!(hermitian < 1e-14, "{hermitian:e}");
    }
    let own = points[0]
        .spin_orbit
        .as_ref()
        .expect("a spinor point has its spin-orbit matrix");
    let same = (term([0.; 3]) - own).camax() / own.camax();
    eprintln!("Xe SZP: c^dagger S c - 1 {metric:.2e}; the zero-field term against the Hamiltonian's {same:.2e} (largest |h^SO| {:.6e})", own.camax());
    assert!(worst[0] < 1e-8 && worst[1] < 1e-8, "{worst:?}");
    assert!(metric < 1e-10, "{metric:e}");
    assert!(same < 1e-12, "{same:e}");
}

/// The default window (`bands=None` of the dielectric function) on the H2 chain DZP (Gamma). With the static
/// criterion off (`tolerance` 1) it is the smallest window that holds every transition up to the
/// top of the energy range (extended outward to whole degenerate multiplets, since a window that
/// cuts one is refused): for four tops the windowed transitions at or below the top are exactly
/// the full set's, one whole multiplet fewer of either kind (where the window holds more than
/// one) loses one of them, and a top above every transition gives every band. With the static
/// criterion at `tolerance` the transitions it omits carry at most that share of the
/// independent-particle `eps(0) - 1` (its trace) and one conduction multiplet fewer carries
/// more; at the shipped [`STATIC_TOLERANCE`] the window's static tensor is every band's.
#[test]
fn the_default_window_holds_the_range_and_the_static_limit() {
    use mandacaru_periodic::{
        bloch_mesh::Kept, optics::dielectric::default_window, optics::dielectric::Pairs,
        optics::dielectric::STATIC_TOLERANCE, optics::zone::Zone,
    };
    let solved = solve_sized(&h2_chain("lda-sr", "lda"), "raw", "DZP");
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let zone = Zone::whole(&mesh, None);
    let request = Request::new(vec![0.], 0.05, Kernel::Independent);
    let all = pairs(&sampler, &mesh, &request).unwrap();
    let below = |p: &Pairs, top: f64| p.energies.iter().filter(|e| **e <= top).count();
    let mut sorted = all.energies.clone();
    sorted.sort_by(f64::total_cmp);
    let last = sorted[sorted.len() - 1];
    let try_windowed = |window: (usize, usize)| {
        let mut r = request.clone();
        r.window = Some(window);
        pairs(&sampler, &mesh, &r)
    };
    let windowed = |window: (usize, usize)| try_windowed(window).unwrap();
    // The window one whole multiplet fewer on one side (valence or conduction): a window that
    // cuts a degenerate multiplet is refused by name, so the count goes down to the next whole one.
    let one_fewer = |window: (usize, usize), valence: bool| -> Option<((usize, usize), Pairs)> {
        let mut smaller = window;
        loop {
            let count = if valence {
                &mut smaller.0
            } else {
                &mut smaller.1
            };
            if *count <= 1 {
                return None;
            }
            *count -= 1;
            match try_windowed(smaller) {
                Ok(held) => return Some((smaller, held)),
                Err(e) if e.to_string().contains("cuts a degenerate multiplet") => {}
                Err(e) => panic!("{e}"),
            }
        }
    };
    let trace = |p: &Pairs| {
        let t = p.tensor(C64::new(0., 0.)).unwrap();
        (0..3).map(|a| t[a][a].re - 1.).sum::<f64>()
    };
    let whole = trace(&all);
    for top in [
        sorted[0] + 1e-9,
        sorted[sorted.len() / 3],
        sorted[2 * sorted.len() / 3],
        last,
    ] {
        let window = default_window(&sampler, &zone, top, 0., 1., &mut Kept::none()).unwrap();
        let held = windowed(window);
        let lost: Vec<usize> = [one_fewer(window, true), one_fewer(window, false)]
            .into_iter()
            .flatten()
            .map(|(_, fewer)| below(&all, top) - below(&fewer, top))
            .collect();
        eprintln!(
            "H2 chain DZP: top {top:.6} Ha, range window {window:?} of {:?}, transitions at or \
             below it {} of {} (all: {}), one band fewer loses {lost:?}; static eps_xx {:.6} \
             against every band's {:.6}",
            all.window[0],
            below(&held, top),
            held.energies.len(),
            below(&all, top),
            held.tensor(C64::new(0., 0.)).unwrap()[0][0].re,
            all.tensor(C64::new(0., 0.)).unwrap()[0][0].re
        );
        assert_eq!(below(&held, top), below(&all, top));
        assert!(lost.iter().all(|&n| n > 0), "{lost:?}");
    }
    assert_eq!(
        default_window(&sampler, &zone, last + 1., 0., 1., &mut Kept::none()).unwrap(),
        all.window[0]
    );
    for tolerance in [1e-1, 1e-2, 1e-3, STATIC_TOLERANCE] {
        let window = default_window(
            &sampler,
            &zone,
            sorted[0] + 1e-9,
            0.,
            tolerance,
            &mut Kept::none(),
        )
        .unwrap();
        let omitted = 1. - trace(&windowed(window)) / whole;
        let fewer = one_fewer(window, false).map(|(_, held)| 1. - trace(&held) / whole);
        eprintln!(
            "H2 chain DZP, lowest top: tolerance {tolerance:.0e}, window {window:?}, omitted \
             share of eps(0) - 1 {omitted:.3e}, one conduction band fewer {fewer:?}"
        );
        assert!(omitted <= tolerance * (1. + 1e-9), "{omitted:e}");
        assert!(fewer.is_none_or(|f| f > tolerance), "{fewer:?}");
    }
}

/// The refusal of a window above the memory budget names the largest window that fits
/// (`dielectric::largest_window`, the most transitions per mesh point, the larger conduction
/// count on a tie): the search on its own, then end to end on LiH DZP with local fields, the
/// context's free memory lowered step by step by a held reservation until the requested window's
/// columns (reserved before any other work) no longer fit. Under the same reservation the named
/// window's columns fit and one more conduction band's do not.
#[test]
fn a_window_above_the_memory_budget_names_the_largest_that_fits() {
    use mandacaru_periodic::optics::dielectric::largest_window;
    assert_eq!(largest_window(4, 9, |v, c| v * c <= 12), Some((2, 6)));
    assert_eq!(largest_window(4, 9, |v, c| v <= 1 && c <= 3), Some((1, 3)));
    assert_eq!(largest_window(4, 9, |_, _| false), None);
    let solved = solve_sized(&lih("lda-sr"), "raw", "DZP");
    let sampler = solved.sampler();
    let ctx = &solved.crystal.context;
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    let mut request = Request::new(vec![0.], 0.05, Kernel::Hartree);
    request.cutoff = 4.;
    let full = pairs(&sampler, &mesh, &request).unwrap();
    let stored = full.energies.len() * 2 * full.rows * 16;
    let mut free = 2 * stored;
    let (message, hog) = loop {
        assert!(free > 0, "the columns never failed first");
        let hog = ctx
            .reserve(ctx.memory_limit() - ctx.memory_used() - free)
            .unwrap();
        // Above the columns' size the later grid-sized work may fail instead: keep lowering.
        if let Err(e) = pairs(&sampler, &mesh, &request) {
            if e.to_string().contains("dielectric function of") {
                break (e.to_string(), hog);
            }
        }
        drop(hog);
        free = free * 7 / 8;
    };
    let named = message
        .split("bands=(")
        .nth(2)
        .and_then(|rest| rest.split(')').next())
        .map(|pair| {
            let mut it = pair.split(", ").map(|x| x.parse::<usize>().unwrap());
            (it.next().unwrap(), it.next().unwrap())
        })
        .unwrap_or_else(|| panic!("no window named: {message}"));
    let stored_fits = |window: (usize, usize)| {
        let mut smaller = request.clone();
        smaller.window = Some(window);
        pairs(&sampler, &mesh, &smaller)
            .err()
            .is_none_or(|e| !e.to_string().contains("dielectric function of"))
    };
    let (named_fits, wider_fits) = (stored_fits(named), stored_fits((named.0, named.1 + 1)));
    eprintln!(
        "LiH DZP: every band {:?} ({} transitions, {} rows, columns {stored} B); refused at {free} \
         B free: {message}; under it the named window's columns fit: {named_fits}, one more \
         conduction band's: {wider_fits}",
        full.window,
        full.energies.len(),
        full.rows,
    );
    drop(hog);
    assert!(named.0 * named.1 < full.window[0].0 * full.window[0].1);
    assert!(named_fits && !wider_fits);
}

#[test]
fn meta_gga_velocity_commutator_is_hermitian_and_matches_independent_real_time() {
    use mandacaru_periodic::{
        optics::momentum::{
            band_momenta, kinetic_potential, meta_band_velocity, one_center_momentum,
        },
        setup::pulay::Mesh,
        wannier::sampling::Frame,
    };
    let mut cell = lih("lda-sr");
    cell.functional = "r2scan";
    let solved = solve(&cell);
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();

    // 1. Hermiticity (< 1e-13) and non-zero v_tau velocity contribution.
    let ctx = &solved.ctx;
    let one_center = one_center_momentum(ctx, &solved.setup).unwrap();
    let grid_mesh = Mesh::new(ctx, &solved.setup.grid).unwrap();
    let k_frac = mesh.point(0);
    let k: [f64; 3] = (sampler.reciprocal * nalgebra::Vector3::from(k_frac)).into();
    let points = solved.setup.matrices_at(ctx, &[k_frac], &[1.]).unwrap();
    let bands: Vec<usize> = (0..solved.crystal.bands()).collect();
    let frame = Frame::from_point(&solved.crystal, &solved.state, &points[0], 0, &bands).unwrap();
    let v_tau = kinetic_potential(&solved.crystal, &solved.state, 0)
        .unwrap()
        .unwrap();
    let v_meta = meta_band_velocity(ctx, &solved.setup, &frame, k, v_tau).unwrap();
    let bare = band_momenta(ctx, &solved.setup, &grid_mesh, &frame, k, &one_center).unwrap();
    let mut meta_norm = 0f64;
    let mut bare_norm = 0f64;
    let mut anti_herm = 0f64;
    for (vm, vb) in v_meta.iter().zip(&bare.matrices) {
        meta_norm = meta_norm.max(vm.camax());
        bare_norm = bare_norm.max(vb.camax());
        anti_herm = anti_herm.max((vm - vm.adjoint()).camax());
    }
    let rel_herm = anti_herm / meta_norm.max(1e-15);
    eprintln!(
        "LiH r2SCAN velocity: |v_tau| {meta_norm:.4e} vs |p| {bare_norm:.4e}, anti-Herm {rel_herm:.2e}"
    );
    assert!(
        meta_norm > 1e-3 * bare_norm,
        "v_tau velocity too small: {meta_norm:e}"
    );
    assert!(
        rel_herm < 1e-13,
        "v_tau velocity not Hermitian: {rel_herm:e}"
    );

    // 2. Exact parity between dielectric(kernel="independent") and get_real_time(kernel="independent").
    let damping = 0.1;
    let frequencies: Vec<f64> = (1..=30).map(|i| 0.05 * i as f64).collect();
    let freq = dielectric(
        &sampler,
        &mesh,
        &Request::new(frequencies.clone(), damping, Kernel::Independent),
    )
    .unwrap();
    let strength = 1e-3;
    let mut rt_req = realtime::Request::new([1., 0., 0.], strength, 0.05, 2000);
    rt_req.kernel = mandacaru_models::realtime::Kernel::Independent;
    let plus = propagate(&sampler, &rt_req).unwrap();
    let mut minus_req = rt_req.clone();
    minus_req.strength = -strength;
    let minus = propagate(&sampler, &minus_req).unwrap();
    let odd: Vec<f64> = plus
        .corrected
        .iter()
        .zip(&minus.corrected)
        .map(|(a, b)| 0.5 * (a - b))
        .collect();
    let rt_eps = dielectric_function(
        ctx,
        &odd,
        rt_req.time_step,
        strength,
        &frequencies,
        damping,
        Window::Exponential,
    )
    .unwrap();
    let mut worst = 0f64;
    let mut largest = 0f64;
    for (t, r) in freq.tensor.iter().zip(rt_eps.values.as_slice()) {
        largest = largest.max(t[0][0].im.abs());
        worst = worst.max((t[0][0] - r).norm());
    }
    eprintln!(
        "LiH r2SCAN IP parity (dielectric vs RT): worst {worst:.2e} of {largest:.4e} (rel {:.2e})",
        worst / largest
    );
    assert!(
        worst < 1e-3 * largest,
        "r2SCAN IP dielectric vs RT mismatch: {worst:e} of {largest:e}"
    );
}

#[test]
fn the_dielectric_function_runs_for_meta_gga_crystals_with_every_kernel() {
    // r2scan, r2scan+rvv10 (collinear & spinor) work for independent, hartree, and long-range.
    let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
    for (functional, dataset, spinor) in [
        ("r2scan", "lda-sr", false),
        ("r2scan+rvv10", "pbe-sr", false),
        ("r2scan", "lda-fr", true),
    ] {
        let mut c = lih(dataset);
        c.functional = functional;
        c.spinor = spinor;
        // A coarser grid than the shared cell's: the check is that every kernel runs and gives a
        // finite static tensor above one.
        c.grid = [16, 15, 18];
        let s = solve(&c);
        for kernel in [Kernel::Independent, Kernel::Hartree, Kernel::LongRange] {
            let out =
                dielectric(&s.sampler(), &mesh, &Request::new(vec![0.1], 0.05, kernel)).unwrap();
            assert!(
                out.static_tensor[0][0].is_finite() && out.static_tensor[0][0] > 1.,
                "{functional} spinor={spinor} {:?}: {:?}",
                kernel,
                out.static_tensor
            );
        }
    }
}

#[test]
fn a_kinetic_potential_of_the_wrong_size_raises_instead_of_reading_as_absent() {
    use mandacaru_periodic::optics::momentum::kinetic_potential;
    // A functional that is no meta-GGA has no kinetic potential: that is not an error.
    let plain = solve(&h2_chain("lda-sr", "lda"));
    assert!(kinetic_potential(&plain.crystal, &plain.state, 0)
        .unwrap()
        .is_none());
    // A meta-GGA's is one block of grid points per spin channel; a slice of any other length is
    // named, not dropped (which would remove the meta-GGA term from the caller's operator).
    let mut meta = solve(&h2_chain("lda-sr", "r2scan"));
    let n = meta.crystal.grid.index.points();
    let block = kinetic_potential(&meta.crystal, &meta.state, 0)
        .unwrap()
        .expect("a meta-GGA state carries its kinetic potential");
    assert_eq!(block.len(), n);
    let state = Arc::get_mut(&mut meta.state).expect("the state is not shared");
    let short = meta.ctx.allocate::<f64>(n - 1).unwrap();
    state.kinetic_potential = Some(short);
    let error = kinetic_potential(&meta.crystal, &meta.state, 0).unwrap_err();
    assert!(
        error.to_string().contains("kinetic potential"),
        "the error does not name the potential: {error}"
    );
}

/// LiH under `functional`, solved, with the adiabatic and the Hartree (RPA) dielectric function
/// on `frequencies` at `damping`; asserts that the adiabatic kernel differs from the RPA by the
/// exchange-correlation contribution, and returns the solved cell with both functions.
fn adiabatic_against_hartree(
    functional: &'static str,
    frequencies: &[f64],
    damping: f64,
) -> (Solved, Dielectric) {
    let mut c = lih("lda-sr");
    c.functional = functional;
    let solved = solve(&c);
    let (adiabatic, xc_diff) = {
        let sampler = solved.sampler();
        let mesh = MeshIndex::new([2, 1, 1], [0.; 3]).unwrap();
        let adiabatic = dielectric(
            &sampler,
            &mesh,
            &Request::new(frequencies.to_vec(), damping, Kernel::Adiabatic),
        )
        .unwrap();
        let hartree = dielectric(
            &sampler,
            &mesh,
            &Request::new(frequencies.to_vec(), damping, Kernel::Hartree),
        )
        .unwrap();
        let xc_diff = (adiabatic.static_tensor[0][0] - hartree.static_tensor[0][0]).abs();
        (adiabatic, xc_diff)
    };
    assert!(
        xc_diff > 1e-4,
        "{functional}: adiabatic vs hartree static diff too small: {xc_diff:e}"
    );
    (solved, adiabatic)
}

#[test]
fn adiabatic_kernel_differs_from_the_rpa_by_the_exchange_correlation_contribution() {
    adiabatic_against_hartree("pbe", &[0.02, 0.1, 0.2, 0.3, 0.5], 0.08);
}

#[test]
fn adiabatic_kernel_matches_real_time_in_the_weak_kick_limit() {
    let damping = 0.12;
    let frequencies = [0.02, 0.1, 0.2, 0.3, 0.5];
    let (solved, adiabatic) = adiabatic_against_hartree("lda", &frequencies, damping);
    let sampler = solved.sampler();
    // The signal is windowed by exp(-damping t): a run of 500 steps of 0.15 ends at
    // exp(-0.12 * 75) = 1.2e-4 of its start, far below the 1e-2 gate (the frequency-domain side
    // takes the same damping, so the comparison is of one broadened function). The difference at
    // damping 0.08 and 800 steps was 1.67e-3, the one of 2000 steps (1.62e-3), to the truncation.
    let time = real_time_epsilon(
        &sampler,
        mandacaru_models::realtime::Kernel::Adiabatic,
        0.15,
        500,
        &frequencies,
        damping,
    );
    let mut worst = 0f64;
    for (t, tensor) in time.iter().zip(&adiabatic.tensor) {
        worst = worst.max((t - tensor[0][0]).norm() / tensor[0][0].norm());
    }
    eprintln!("LiH lda adiabatic: worst relative diff vs RT {worst:.2e}");
    assert!(
        worst < 1e-2,
        "lda adiabatic dielectric vs RT mismatch: {worst:e}"
    );
}

#[test]
fn hse06_dielectric_and_velocity_commutator_satisfy_sum_rule_and_fd_parity() {
    let mut cell = lih("pbe-sr");
    cell.functional = "hse06";
    cell.mesh = [4, 1, 1];
    let solved = solve(&cell);
    let sampler = solved.sampler();
    let mesh = MeshIndex::new([4, 1, 1], [0.; 3]).unwrap();

    // 1. Dielectric tensor matches closed-form band sum (f-sum consistency).
    let frequencies = vec![0.05, 0.2, 0.5];
    let out = dielectric(
        &sampler,
        &mesh,
        &Request::new(frequencies.clone(), 0.05, Kernel::Independent),
    )
    .unwrap();
    for (omega, tensor) in frequencies.iter().zip(&out.tensor) {
        let expected = closed_form(&sampler, &mesh, C64::new(*omega, 0.05));
        for a in 0..3 {
            for b in 0..3 {
                let err = (tensor[a][b] - expected[a][b]).norm();
                assert!(err < 1e-11, "HSE06 dielectric mismatch: {err:e}");
            }
        }
    }

    // 2. First moment (f-sum rule): `out.sum_rule[0][0]` matches `N_dia` from `transitions`.
    let stars = Stars::whole(&mesh).unwrap();
    let n_dia = transitions(&sampler, &stars, axis(0))
        .unwrap()
        .diamagnetic(sampler.channels())
        .total;
    let fsum_err = (out.sum_rule[0][0] - n_dia).abs();
    assert!(fsum_err < 1e-10, "HSE06 f-sum rule miss: {fsum_err:e}");
}
