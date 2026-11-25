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
    first_order_gap_at(base, name, state, 1e-3)
}

/// [`first_order_gap`] with the coarse step `step` (the fine one is half of it).
fn first_order_gap_at(
    base: &MolecularIntegrals,
    name: &str,
    state: &MeanField,
    step: f64,
) -> (f64, f64) {
    let op = Spinor::new(base, state).unwrap();
    let m = base.m();
    let o = op.occupied();
    let v = 2 * m - o;
    let k = amplitudes(o, v, 1.);
    let analytic = op.first_order(&k).unwrap();
    let dd = op.change(&k);
    let d = &state.densities[0];
    let fock = |t: f64| {
        spinor_response(base, &(d + &dd * C64::new(t, 0.)), name, None)
            .unwrap()
            .fock
    };
    let central = |t: f64| (fock(t) - fock(-t)) * C64::new(0.5 / t, 0.);
    let fd = (central(step / 2.) * C64::new(4., 0.) - central(step)) * C64::new(1. / 3., 0.);
    let orbitals = op.orbitals();
    let (co, cv) = (orbitals.columns(0, o), orbitals.columns(o, v));
    let numeric = (cv.adjoint() * fd * co).transpose();
    let miss = (&numeric - &analytic)
        .iter()
        .fold(0f64, |a, z| a.max(z.norm()));
    let scale = analytic.iter().fold(0f64, |a, z| a.max(z.norm()));
    (miss, scale)
}

#[test]
#[ignore = "slow: 114 s (measured 2026-11-24, the closed shell with HSE06 about 100 s of it); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_response -- --ignored the_spinor_first_order_fock_is_the_derivative_of_the_builder_for_every_model"]
fn the_spinor_first_order_fock_is_the_derivative_of_the_builder_for_every_model() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        // The closed shell is Kramers-unpolarized: the hybrid's spheres take their kernel there.
        for name in ["lda", "pbe", "hse06"] {
            let state = spinor_state(&base, name, 2);
            let (miss, scale) = first_order_gap(&base, name, &state);
            eprintln!("{name} closed shell: first-order Fock misses {miss:.3e} of {scale:.3e}");
            assert!(
                scale > 1e-3 && miss < 1e-6 * scale,
                "{name}: {miss:e} of {scale:e}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A magnetized reference with LDA and PBE. Three electrons: a fully polarized one-electron state
/// has `zeta = 1` where the potential is not differentiable, so no finite difference follows its
/// kernel. The bond midpoint of H2 is a symmetry point: its gradients are round-off (`1e-14`) with
/// `omega~` of order one, and PBE's first-order Fock missed the builder by 7.4e-3 of its scale there
/// (RD3.24 NC-2c: the layer's mixture quotient had no digits at a point whose gradients carry no
/// information).
#[test]
fn the_spinor_first_order_fock_of_a_magnetized_reference_is_the_derivative_of_the_builder() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        for name in ["lda", "pbe"] {
            let state = spinor_state(&base, name, 3);
            let (miss, scale) = first_order_gap_at(&base, name, &state, 1e-3);
            eprintln!("{name} three electrons: first-order Fock misses {miss:.3e} of {scale:.3e}");
            assert!(
                scale > 1e-3 && miss < 1e-6 * scale,
                "{name}: {miss:e} of {scale:e}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The excited-state force of a magnetized reference with a gradient functional is refused by
/// name (the PBE kernel follows reconverged energies on the bent H3 to 4e-10 Ha/Bohr, but not on
/// H2+ nor, in its first-order Fock, on H2 with three electrons: see the two tests above).
#[test]
fn the_excited_state_force_of_a_magnetized_pbe_reference_is_refused_by_name() {
    use mandacaru_core::molecular::excitations::excited_state;
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        let state = spinor_state(&base, "pbe", 3);
        let error = excited_state(
            &base,
            &state,
            &request(None, Approximation::TammDancoff, 3),
            0,
        )
        .err()
        .expect("a magnetized PBE reference must be refused");
        let text = error.to_string();
        eprintln!("{text}");
        assert!(text.contains("gradient functional"), "{text}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The same finite difference of the builder on the bent H3 (two up, one down), whose
/// magnetization has no exact node on a grid plane (H2's `m = |sigma_u|^2` vanishes on the
/// mid-plane), printed for PBE and asserted for LDA.
#[test]
fn the_spinor_first_order_fock_of_bent_h3_is_the_derivative_of_the_builder() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H3, "dual");
        for name in ["lda", "pbe"] {
            let state = spinor_state(&base, name, 3);
            let (miss, scale) = first_order_gap_at(&base, name, &state, 1e-3);
            eprintln!("H3 {name}: first-order Fock misses {miss:.3e} of {scale:.3e}");
            if name == "lda" {
                assert!(scale > 1e-3 && miss < 1e-6 * scale, "{miss:e} of {scale:e}");
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The PBE kernel at a magnetized reference, on the fixture that missed the finite difference of
/// the builder by 7.6e-4 of 1.0e-1 at every step from 1e-3 to 4e-5 (RD3.24 NC-2c: the bond
/// midpoint's round-off gradients, where the layer's mixture quotient had no digits). Its miss at
/// the amplitudes 1 and 0.01 (a linear term keeps its relative size) is asserted below 1e-6 of
/// the scale, and so are the spin-conserving roots of the spinor response, which are the
/// unrestricted ones.
#[test]
fn the_spinor_pbe_roots_of_a_magnetized_reference_hold_the_unrestricted_ones() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        let state = spinor_state(&base, "pbe", 3);
        for scale in [1., 0.01] {
            let op = Spinor::new(&base, &state).unwrap();
            let (o, v) = (op.occupied(), 2 * base.m() - op.occupied());
            let k = amplitudes(o, v, scale);
            let analytic = op.first_order(&k).unwrap();
            let dd = op.change(&k);
            let d = &state.densities[0];
            let fock = |t: f64| {
                spinor_response(&base, &(d + &dd * C64::new(t, 0.)), "pbe", None)
                    .unwrap()
                    .fock
            };
            let t = 1e-3 / scale;
            let fd = (fock(t / 2.) - fock(-t / 2.)) * C64::new(1. / t, 0.);
            let orbitals = op.orbitals();
            let (co, cv) = (orbitals.columns(0, o), orbitals.columns(o, v));
            let numeric = (cv.adjoint() * fd * co).transpose();
            let miss = (&numeric - &analytic)
                .iter()
                .fold(0f64, |a, z| a.max(z.norm()));
            let size = analytic.iter().fold(0f64, |a, z| a.max(z.norm()));
            eprintln!(
                "pbe amplitudes x {scale}: miss {miss:.3e} of {size:.3e} ({:.2e})",
                miss / size
            );
            assert!(
                size > 1e-4 * scale && miss < 1e-6 * size,
                "amplitudes x {scale}: {miss:e} of {size:e}"
            );
        }
        let uks = base.kohn_sham("pbe", [2, 1], true, &options()).unwrap();
        assert!(uks.converged);
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            let collinear = excitations(&base, &uks, &request(None, approximation, 4)).unwrap();
            let spinor = excitations(&base, &state, &request(None, approximation, 24)).unwrap();
            let worst = contained(
                &collinear.energies[..4],
                &spinor.energies,
                1e-8,
                approximation.name(),
            );
            eprintln!(
                "H2 3 e PBE {}: UKS {:?} worst {worst:.2e}",
                approximation.name(),
                &collinear.energies[..4]
            );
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
            let form = 2.
                * k.iter()
                    .zip(g.iter())
                    .map(|(k, g)| (k.conj() * g).re)
                    .sum::<f64>();
            let dd = op.change(&k);
            let d = &state.densities[0];
            let energy = |t: f64| {
                base.spinor_hartree_fock_energy(&(d + &dd * C64::new(t, 0.)))
                    .unwrap()
            };
            let second = |t: f64| (energy(t) + energy(-t) - 2. * energy(0.)) / (t * t);
            let numeric = (4. * second(5e-4) - second(1e-3)) / 3.;
            eprintln!("GHF {particles:?}: form {form:+.10} second difference {numeric:+.10}");
            assert!(
                form.abs() > 1e-3,
                "{particles:?}: the form is not exercised"
            );
            assert!(
                (form - numeric).abs() < 1e-6 * form.abs(),
                "{particles:?}: {form} against {numeric}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// One complex transition density matrix gives both moments of a spinor root (the dipole reads
/// the de-excitation amplitudes with `+conj`, the velocity with `-conj`), its charge field carries
/// the transition dipole on the grid (the field's moment plus the PAW one-center part), and the
/// natural transition orbitals rebuild the amplitude.
#[test]
fn the_spinor_transition_density_carries_both_moments_and_the_orbitals_rebuild_the_amplitude() {
    use mandacaru_core::models::noncollinear::assemble_into;
    use mandacaru_core::molecular::multipoles::{gradient_integrals, position_integrals};
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        let m = base.m();
        let positions = position_integrals(&base, [0.; 3]).unwrap();
        let gradients = gradient_integrals(&base).unwrap();
        let mut lowdin = Matrix::zeros(2 * m, 2 * m);
        assemble_into(&mut lowdin, &[base.lowdin.map(|x| C64::new(x, 0.))], m);
        // `tr(P (O x 1))` of a real `m x m` operator `O` of the orthonormal frame.
        let trace = |p: &Matrix, o: &DMatrix<f64>| -> C64 {
            let mut sum = C64::new(0., 0.);
            for s in 0..2 {
                for a in 0..m {
                    for b in 0..m {
                        sum += p[(s * m + a, s * m + b)] * o[(b, a)];
                    }
                }
            }
            sum
        };
        for (electrons, approximation) in [
            (2usize, Approximation::Casida),
            (3, Approximation::TammDancoff),
        ] {
            let state = spinor_state(&base, "lda", electrons);
            let op = Spinor::new(&base, &state).unwrap();
            let (o, v) = (op.occupied(), 2 * m - op.occupied());
            let found = excitations(&base, &state, &request(None, approximation, 4)).unwrap();
            let spinors = found.spinor.as_ref().unwrap();
            let orbitals = op.orbitals();
            let (co, cv) = (orbitals.columns(0, o), orbitals.columns(o, v));
            let half = C64::new(0.5, 0.);
            let mut worst = [0f64; 4];
            for root in 0..found.energies.len() {
                let (plus, minus) = (&spinors.plus[root], &spinors.minus[root]);
                let (x, y) = ((plus + minus) * half, (plus - minus) * half);
                let ortho = cv * x.transpose() * co.adjoint() + co * y.conjugate() * cv.adjoint();
                for axis in 0..3 {
                    let dipole = trace(&ortho, &positions[axis]);
                    let velocity = trace(&ortho, &gradients[axis]);
                    worst[0] =
                        worst[0].max((dipole - spinors.transition_dipoles[root][axis]).norm());
                    worst[1] =
                        worst[1].max((velocity - spinors.transition_velocities[root][axis]).norm());
                }
                let raw = spinors.transition_density_matrix(root).unwrap();
                worst[2] = worst[2].max((&lowdin * &ortho * lowdin.adjoint() - raw).norm());
                // The charge field on the grid.
                let [re, im] = found
                    .spinor_transition_field(&base, root, 0, &base.grid)
                    .unwrap();
                for axis in 0..3 {
                    let dipole = C64::new(
                        re.moment[axis] + re.augmentation_dipole[axis],
                        im.moment[axis] + im.augmentation_dipole[axis],
                    );
                    worst[3] =
                        worst[3].max((dipole - spinors.transition_dipoles[root][axis]).norm());
                }
                // The orbitals rebuild `sum_ia (X + Y)_ia |a><i|` over the atomic basis.
                let (weights, holes, particles) =
                    found.spinor_natural_transition_orbitals(root).unwrap();
                let total: f64 = plus.iter().map(|z| z.norm_sqr()).sum();
                assert!((weights.iter().sum::<f64>() - 1.).abs() < 1e-12);
                assert!(weights.windows(2).all(|w| w[0] >= w[1] - 1e-14));
                assert!((weights[0] - found.nto_weights[root][0]).abs() < 1e-10);
                let mut rebuilt = Matrix::zeros(2 * m, 2 * m);
                for (k, w) in weights.iter().enumerate() {
                    rebuilt += particles.column(k)
                        * holes.column(k).adjoint()
                        * C64::new((w * total).sqrt(), 0.);
                }
                let (ao, av) = (
                    spinors.atomic_orbitals.columns(0, o),
                    spinors.atomic_orbitals.columns(o, v),
                );
                let target = av * plus.transpose() * ao.adjoint();
                let miss = (rebuilt - target).norm();
                assert!(
                    miss < 1e-10,
                    "{electrons} e root {root}: NTO rebuild {miss:e}"
                );
            }
            eprintln!(
                "{electrons} e {}: dipole {:.2e}, velocity {:.2e}, raw frame {:.2e}, field dipole {:.2e}",
                approximation.name(),
                worst[0], worst[1], worst[2], worst[3]
            );
            assert!(
                worst[0] < 1e-10 && worst[1] < 1e-10 && worst[2] < 1e-10,
                "{worst:?}"
            );
            assert!(worst[3] < 1e-10, "{worst:?}");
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
        eprintln!(
            "energies: UHF {:.12} GHF {:.12}",
            uhf.electronic_energy, ghf.electronic_energy
        );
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
                let found =
                    excitations(&base, &rhf, &request(Some(spin), approximation, 3)).unwrap();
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
#[ignore = "slow: 225 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_response -- --ignored the_hse06_roots_of_a_closed_shell_are_the_restricted_multiplets"]
fn the_hse06_roots_of_a_closed_shell_are_the_restricted_multiplets() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "dual");
        let restricted = base.kohn_sham("hse06", [1, 1], false, &options()).unwrap();
        let spinor = spinor_state(&base, "hse06", 2);
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            let mut collinear = vec![];
            for (spin, copies) in [(Spin::Singlet, 1), (Spin::Triplet, 3)] {
                let found = excitations(&base, &restricted, &request(Some(spin), approximation, 3))
                    .unwrap();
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
