//! The two-component linear response (`molecular::excitations::spinor`) beyond LDA and PBE:
//! two-component Hartree-Fock (TDHF on a generalized reference) and the screened hybrid HSE06.
//!
//! * The first-order Fock of the response is the derivative of the builder the SCF uses: the full
//!   matrix against the central difference of `spinor_response` for the Kohn-Sham models, and, for
//!   Hartree-Fock (whose Fock builder has no public matrix entry), the quadratic form
//!   `tr(dD F1[dD])` against the second difference of the energy.
//! * Collinear twins: the generalized Hartree-Fock roots of a state without spin-orbit coupling
//!   hold every spin-conserving root of the unrestricted TDHF; the HSE06 roots of a closed shell
//!   are the restricted singlets once and the restricted triplets three times (the triplets are the
//!   spin-polarizing part: the exchange of the spin-flip blocks and the spheres' kernel).
//! * A hybrid at a magnetized reference needs the second variation of the spheres' vector
//!   polarization, which the reduction layer does not give: it raises by name.
mod paw_molecular_support;

use mandacaru_core::{
    molecular::{
        excitations::{excitations, spinor::Spinor, Approximation, Request, Spin},
        spinor_dft::spinor_response,
        MeanField, MolecularIntegrals, ScfOptions,
    },
    quantum::C64,
    Context,
};
use nalgebra::DMatrix;
use paw_molecular_support::{integrals, H2};

type Matrix = DMatrix<C64>;

/// A bent H3 (Bohr): no symmetry, two electrons of one spin and one of the other.
const H3: [[f64; 3]; 3] = [[0., 0., 0.], [1.7, 0., 0.3], [0.4, 1.6, -0.5]];

fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-11,
        max_iterations: 400,
        ..Default::default()
    }
}

fn request(spin: Option<Spin>, approximation: Approximation, roots: usize) -> Request {
    let mut r = Request::new(roots);
    r.approximation = approximation;
    r.spin = spin;
    r.tolerance = 1e-9;
    r.max_iterations = 400;
    r
}

/// Occupied-by-empty amplitudes of every kind (real and imaginary parts, any spin mix).
fn amplitudes(o: usize, v: usize, scale: f64) -> Matrix {
    Matrix::from_fn(o, v, |i, a| {
        C64::new(
            (((i * 5 + a * 3) % 7) as f64 / 7. - 0.4) * scale,
            (((i * 3 + a * 11) % 9) as f64 / 9. - 0.45) * scale,
        )
    })
}

/// The spinor Kohn-Sham state of `name` with `electrons` electrons.
fn spinor_state(base: &MolecularIntegrals, name: &str, electrons: usize) -> MeanField {
    let state = base.spinor_kohn_sham(name, electrons, &options()).unwrap();
    assert!(state.converged, "{name}, {electrons} electrons");
    state
}

/// `max |G_fd - G|` against `max |G|` for `G(k) = <a| F1[dD(k)] |i>`, `F1` the central difference
/// of the Fock `spinor_response` builds, Richardson over `t` and `t / 2`.
fn first_order_gap(base: &MolecularIntegrals, name: &str, state: &MeanField) -> (f64, f64) {
    let op = Spinor::new(base, state).unwrap();
    let m = base.m();
    let o = op.occupied();
    let v = 2 * m - o;
    let k = amplitudes(o, v, 1.);
    let analytic = op.first_order(&k).unwrap();
    let dd = op.change(&k);
    let d = &state.densities[0];
    let fock = |t: f64| spinor_response(base, &(d + &dd * C64::new(t, 0.)), name, None).unwrap().fock;
    let central = |t: f64| (fock(t) - fock(-t)) * C64::new(0.5 / t, 0.);
    let fd = (central(5e-4) * C64::new(4., 0.) - central(1e-3)) * C64::new(1. / 3., 0.);
    let orbitals = op.orbitals();
    let (co, cv) = (orbitals.columns(0, o), orbitals.columns(o, v));
    let numeric = (cv.adjoint() * fd * co).transpose();
    let miss = (&numeric - &analytic).iter().fold(0f64, |a, z| a.max(z.norm()));
    let scale = analytic.iter().fold(0f64, |a, z| a.max(z.norm()));
    (miss, scale)
}

#[test]
fn the_spinor_first_order_fock_is_the_derivative_of_the_builder_for_every_model() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        // The closed shell is Kramers-unpolarized: the hybrid's spheres take their kernel there.
        for name in ["lda", "pbe", "hse06"] {
            let state = spinor_state(&base, name, 2);
            let (miss, scale) = first_order_gap(&base, name, &state);
            eprintln!("{name} closed shell: first-order Fock misses {miss:.3e} of {scale:.3e}");
            assert!(scale > 1e-3 && miss < 1e-6 * scale, "{name}: {miss:e} of {scale:e}");
        }
        // A magnetized reference: LDA and PBE (the kernel of the layer) as before. Three
        // electrons: a fully polarized one-electron state has `zeta = 1` where the potential is
        // not differentiable, so no finite difference follows its kernel.
        for name in ["lda", "pbe"] {
            let state = spinor_state(&base, name, 3);
            let (miss, scale) = first_order_gap(&base, name, &state);
            eprintln!("{name} three electrons: first-order Fock misses {miss:.3e} of {scale:.3e}");
            assert!(scale > 1e-3 && miss < 1e-6 * scale, "{name}: {miss:e} of {scale:e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_hybrid_response_at_a_magnetized_reference_is_refused_by_name() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        let state = spinor_state(&base, "hse06", 1);
        let error = excitations(&base, &state, &request(None, Approximation::TammDancoff, 2))
            .err()
            .expect("a magnetized hybrid reference must be refused");
        let text = error.to_string();
        eprintln!("{text}");
        assert!(text.contains("vector polarization"), "{text}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_hartree_fock_second_derivative_is_the_quadratic_form_of_the_spinor_response() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H3, "dual");
        for particles in [[2usize, 1], [2, 0]] {
            let state = base.mean_field("ghf", particles, &options()).unwrap();
            assert!(state.converged, "GHF {particles:?}");
            let op = Spinor::new(&base, &state).unwrap();
            let o = op.occupied();
            let v = 2 * base.m() - o;
            let k = amplitudes(o, v, 1.);
            let g = op.first_order(&k).unwrap();
            // tr(dD F1[dD]) = 2 Re sum conj(k_ia) G_ia.
            let form = 2. * k.iter().zip(g.iter()).map(|(k, g)| (k.conj() * g).re).sum::<f64>();
            let dd = op.change(&k);
            let d = &state.densities[0];
            let energy = |t: f64| {
                base.spinor_hartree_fock_energy(&(d + &dd * C64::new(t, 0.)))
                    .unwrap()
            };
            let second = |t: f64| (energy(t) + energy(-t) - 2. * energy(0.)) / (t * t);
            let numeric = (4. * second(5e-4) - second(1e-3)) / 3.;
            eprintln!("GHF {particles:?}: form {form:+.10} second difference {numeric:+.10}");
            assert!(form.abs() > 1e-3, "{particles:?}: the form is not exercised");
            assert!(
                (form - numeric).abs() < 1e-6 * form.abs(),
                "{particles:?}: {form} against {numeric}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Each root of `inner` (a collinear spectrum) is a root of `outer` (the spinor spectrum), by
/// value: the spinor spectrum also holds the spin-flip roots.
fn contained(inner: &[f64], outer: &[f64], tolerance: f64, label: &str) -> f64 {
    let mut worst = 0f64;
    for omega in inner {
        let nearest = outer
            .iter()
            .map(|w| (w - omega).abs())
            .fold(f64::INFINITY, f64::min);
        worst = worst.max(nearest);
        assert!(
            nearest < tolerance,
            "{label}: root {omega:.10} has no spinor partner (nearest {nearest:.2e})"
        );
    }
    worst
}

#[test]
fn the_generalized_hartree_fock_roots_hold_the_unrestricted_ones() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H3, "dual");
        let uhf = base.mean_field("uhf", [2, 1], &options()).unwrap();
        let ghf = base.mean_field("ghf", [2, 1], &options()).unwrap();
        assert!(uhf.converged && ghf.converged);
        eprintln!("energies: UHF {:.12} GHF {:.12}", uhf.electronic_energy, ghf.electronic_energy);
        assert!((uhf.electronic_energy - ghf.electronic_energy).abs() < 1e-9);
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            let collinear = excitations(&base, &uhf, &request(None, approximation, 4)).unwrap();
            let spinor = excitations(&base, &ghf, &request(None, approximation, 24)).unwrap();
            let worst = contained(
                &collinear.energies[..4],
                &spinor.energies,
                1e-8,
                approximation.name(),
            );
            eprintln!(
                "H3 {}: UHF {:?}\n  GHF {:?}\n  worst {worst:.2e}",
                approximation.name(),
                &collinear.energies[..4],
                &spinor.energies[..8.min(spinor.energies.len())]
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_generalized_hartree_fock_roots_of_a_closed_shell_are_the_restricted_multiplets() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        let rhf = base.mean_field("rhf", [1, 1], &options()).unwrap();
        let ghf = base.mean_field("ghf", [1, 1], &options()).unwrap();
        assert!(rhf.converged && ghf.converged);
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            let mut collinear = vec![];
            for (spin, copies) in [(Spin::Singlet, 1), (Spin::Triplet, 3)] {
                let found = excitations(&base, &rhf, &request(Some(spin), approximation, 3)).unwrap();
                for omega in found.energies.iter().take(3) {
                    collinear.extend(std::iter::repeat_n(*omega, copies));
                }
            }
            collinear.sort_by(f64::total_cmp);
            let spinor = excitations(&base, &ghf, &request(None, approximation, 6)).unwrap();
            let worst = (0..6)
                .map(|j| (spinor.energies[j] - collinear[j]).abs())
                .fold(0f64, f64::max);
            eprintln!(
                "H2 TDHF {}: spinor {:?}\n  restricted {:?}\n  worst {worst:.2e}",
                approximation.name(),
                &spinor.energies[..6],
                &collinear[..6]
            );
            assert!(worst < 1e-8, "{}: {worst:.3e}", approximation.name());
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_hse06_roots_of_a_closed_shell_are_the_restricted_multiplets() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        let restricted = base.kohn_sham("hse06", [1, 1], false, &options()).unwrap();
        let spinor = spinor_state(&base, "hse06", 2);
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            let mut collinear = vec![];
            for (spin, copies) in [(Spin::Singlet, 1), (Spin::Triplet, 3)] {
                let found =
                    excitations(&base, &restricted, &request(Some(spin), approximation, 3)).unwrap();
                for omega in found.energies.iter().take(3) {
                    collinear.extend(std::iter::repeat_n(*omega, copies));
                }
            }
            collinear.sort_by(f64::total_cmp);
            let found = excitations(&base, &spinor, &request(None, approximation, 6)).unwrap();
            let worst = (0..6)
                .map(|j| (found.energies[j] - collinear[j]).abs())
                .fold(0f64, f64::max);
            eprintln!(
                "H2 HSE06 {}: spinor {:?}\n  restricted {:?}\n  worst {worst:.2e}",
                approximation.name(),
                &found.energies[..6],
                &collinear[..6]
            );
            assert!(worst < 1e-8, "{}: {worst:.3e}", approximation.name());
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
