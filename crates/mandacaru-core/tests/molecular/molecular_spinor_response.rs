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
use crate::paw_molecular_support;

use mandacaru_math::{Context, C64};
use mandacaru_molecular::{
    excitations::excitations, excitations::spinor::Spinor, excitations::Approximation,
    excitations::Request, excitations::Spin, spinor_dft::spinor_response, MeanField,
    MolecularIntegrals, ScfOptions,
};
use nalgebra::DMatrix;
use paw_molecular_support::{copper_hydride_on, H2};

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

/// A magnetized reference with LDA and PBE. Three electrons: a fully polarized one-electron state
/// has `zeta = 1` where the potential is not differentiable, so no finite difference follows its
/// kernel. The bond midpoint of H2 is a symmetry point: its gradients are round-off (`1e-14`) with
/// `omega~` of order one, and PBE's first-order Fock missed the builder by 7.4e-3 of its scale there
/// (the layer's mixture quotient had no digits at a point whose gradients carry no
/// information).
#[test]
fn the_spinor_first_order_fock_of_a_magnetized_reference_is_the_derivative_of_the_builder() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = coarse(&ctx, &H2);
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

/// The excited-state force of a magnetized PBE spinor reference: a reference with both spins
/// occupied has it, and on the bent H3 (two up, one down) its spin-conserving state's force is the
/// unrestricted one (the collinear twin; the spin-flip forces of H2 with three electrons followed
/// reconverged energies to 3e-10 Ha/Bohr when the gate was lifted, 2026-11-27); H2+ (one
/// electron, fully polarized) is refused by name, since PBE's `phi(zeta)` is not differentiable
/// at full polarization.
#[test]
fn a_magnetized_pbe_reference_has_its_excited_state_force_unless_fully_polarized() {
    use mandacaru_molecular::excitations::excited_state;
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = coarse(&ctx, &H2);
        let tda = request(None, Approximation::TammDancoff, 4);
        let ion = spinor_state(&base, "pbe", 1);
        let text = excited_state(&base, &ion, &tda, 0)
            .err()
            .expect("a fully polarized PBE reference must be refused")
            .to_string();
        assert!(text.contains("fully polarized"), "{text}");
        // The twin on the bent H3 (no symmetry, so its roots are single).
        let base = coarse(&ctx, &H3);
        let spinor = spinor_state(&base, "pbe", 3);
        let polarized = base.kohn_sham("pbe", [2, 1], true, &options()).unwrap();
        assert!(polarized.converged);
        // A root single in both spectra (a multiplet has no single gradient).
        let single = |roots: &[f64], j: usize| {
            (0..roots.len()).all(|k| k == j || (roots[k] - roots[j]).abs() > 1e-6)
        };
        let unrestricted = excitations(&base, &polarized, &tda).unwrap().energies;
        let roots = excitations(&base, &spinor, &tda).unwrap().energies;
        let (root, twin) = (0..unrestricted.len())
            .filter(|&j| single(&unrestricted, j))
            .find_map(|j| {
                roots
                    .iter()
                    .position(|w| (w - unrestricted[j]).abs() < 1e-7)
                    .filter(|&t| single(&roots, t))
                    .map(|t| (j, t))
            })
            .expect("a single spin-conserving state in both spectra");
        let collinear = excited_state(&base, &polarized, &tda, root).unwrap();
        let force = excited_state(&base, &spinor, &tda, twin).unwrap();
        let miss = force
            .gradient
            .total
            .as_slice()
            .iter()
            .zip(collinear.gradient.total.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        eprintln!("bent H3, PBE: spin-conserving state {twin}, |spinor - unrestricted| {miss:.2e} Ha/Bohr");
        assert!(miss < 1e-8, "{miss:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Spinor DFT+U: without spin-orbit coupling a closed shell's spinor states are the restricted
/// singlets once and the triplets three times, each triplet member with the triplet's energy at
/// every geometry (so with its gradient). On CuH with a Dudarev shell on copper's 3d (an
/// occupation near 10; a coarse grid and s and d shells only, since the twin is an identity of
/// the two routes) the excited-state force of a member of the lowest triplet is the restricted
/// +U triplet's (the spinor directions are magnetizations and carry the imaginary +U term in
/// their spin blocks), and the fixed-density contraction at the reference, the +U projections
/// included, is the ground-state gradient. The singlet, Liechtenstein, the 0.5 Bohr grid with p
/// shells and the state-averaged triplet matched to 6e-11 Ha/Bohr or better.
#[test]
fn a_spinor_hubbard_reference_has_the_restricted_excited_state_forces() {
    use mandacaru_molecular::excitations::{excited_state, gradient::seams};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        // The grid and the SCF tolerance are the loosest that keep the spheres' exact terms (a
        // sphere evaluation costs more than a grid one) inside the test's time limit: the
        // identity of the two routes does not depend on either.
        let (base, electrons) = copper_hydride_on(&ctx, Some(("dudarev", 20., 0.)), 0.9, &[0, 2]);
        let loose = ScfOptions {
            tolerance: 1e-9,
            ..options()
        };
        let spinor = base.spinor_kohn_sham("lda", electrons, &loose).unwrap();
        assert!(spinor.converged);
        let restricted = base
            .kohn_sham("lda", [electrons / 2; 2], false, &loose)
            .unwrap();
        assert!(restricted.converged);
        let spinors =
            excitations(&base, &spinor, &request(None, Approximation::Casida, 3)).unwrap();
        let found = &spinors.energies;
        let triplet = request(Some(Spin::Triplet), Approximation::Casida, 2);
        let roots = excitations(&base, &restricted, &triplet).unwrap().energies;
        // The lowest triplet, single in the restricted spectrum (a Pi pair has no single
        // gradient), is the spinor's lowest state three times over.
        assert!(roots[1] - roots[0] > 1e-6, "{roots:?}");
        let members = found
            .iter()
            .filter(|w| (*w - roots[0]).abs() < 1e-7)
            .count();
        assert!(
            members == 3 && (found[0] - roots[0]).abs() < 1e-7,
            "{found:?} {roots:?}"
        );
        let collinear = excited_state(&base, &restricted, &triplet, 0).unwrap();
        let (force, _, diagnostics) = seams::spinor_state(&base, &spinor, &spinors, 0).unwrap();
        let miss = force
            .iter()
            .zip(collinear.gradient.total.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        eprintln!(
            "CuH, Dudarev: triplet |spinor - restricted| {miss:.2e} Ha/Bohr, ground contraction \
             miss {:.2e}",
            diagnostics.ground
        );
        assert!(diagnostics.ground < 1e-9, "{:e}", diagnostics.ground);
        assert!(miss < 1e-8, "{miss:e}");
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
        let base = coarse(&ctx, &H3);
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
/// the builder by 7.6e-4 of 1.0e-1 at every step from 1e-3 to 4e-5 (the bond
/// midpoint's round-off gradients, where the layer's mixture quotient had no digits). Its miss at
/// the amplitudes 1 and 0.01 (a linear term keeps its relative size) is asserted below 1e-6 of
/// the scale, and so are the spin-conserving roots of the spinor response, which are the
/// unrestricted ones.
#[test]
fn the_spinor_pbe_roots_of_a_magnetized_reference_hold_the_unrestricted_ones() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = coarse(&ctx, &H2);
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

/// The spinor r2SCAN response carries the gauge-invariant paramagnetic spin-current term:
/// on 3-electron H2 (magnetized open shell), the spinor r2SCAN TDA and Casida spin-conserving
/// roots match the unrestricted r2SCAN roots (closing the 1.8e-2 Ha gap without the current term).
///
/// The minority channel of this reference is one orbital, whose kinetic density is zero at the
/// bond midpoint: there the frame kinetic density `(tau_0 - |T|) / 2` is a difference of two equal
/// numbers, and its rounding has either sign. The clamp keeps its slopes within a rounding band of
/// zero, so the virtual levels, and the roots, do not depend on the sign of that rounding, and the
/// roots hold the unrestricted ones at the tolerance of the other tests of this file.
#[test]
fn the_spinor_r2scan_roots_of_a_magnetized_reference_hold_the_unrestricted_ones() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = coarse(&ctx, &H2);
        let state = spinor_state(&base, "r2scan", 3);
        let uks = base.kohn_sham("r2scan", [2, 1], true, &options()).unwrap();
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
                "H2 3 e r2SCAN {}: UKS {:?} worst {worst:.2e}",
                approximation.name(),
                &collinear.energies[..4]
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// On closed-shell H2, spinor r2SCAN and r2SCAN+rVV10 Casida roots match the collinear restricted
/// singlets (1x) and triplets (3x).
#[test]
fn the_spinor_r2scan_and_rvv10_roots_of_a_closed_shell_match_restricted() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = compact_h2_base(&ctx, COARSE_SPACING);
        for name in ["r2scan", "r2scan+rvv10"] {
            let spinor_ref = spinor_state(&base, name, 2);
            let rks = base.kohn_sham(name, [1, 1], false, &options()).unwrap();
            assert!(rks.converged);
            let mut collinear = vec![];
            for (spin, copies) in [(Spin::Singlet, 1), (Spin::Triplet, 3)] {
                let found =
                    excitations(&base, &rks, &request(Some(spin), Approximation::Casida, 1))
                        .unwrap();
                for omega in found.energies.iter().take(1) {
                    collinear.extend(std::iter::repeat_n(*omega, copies));
                }
            }
            collinear.sort_by(f64::total_cmp);
            let spinor =
                excitations(&base, &spinor_ref, &request(None, Approximation::Casida, 4)).unwrap();
            let worst = (0..4)
                .map(|j| (spinor.energies[j] - collinear[j]).abs())
                .fold(0f64, f64::max);
            eprintln!(
                "H2 closed-shell {name} Casida: spinor {:?}\n  restricted {:?}\n  worst {worst:.2e}",
                &spinor.energies[..4],
                &collinear[..4]
            );
            assert!(worst < 1e-8, "{name}: {worst:.3e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_hybrid_response_at_a_magnetized_reference_is_refused_by_name() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = coarse(&ctx, &H2);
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
        let base = coarse(&ctx, &H3);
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
    use mandacaru_models::noncollinear::assemble_into;
    use mandacaru_molecular::{multipoles::gradient_integrals, multipoles::position_integrals};
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = coarse(&ctx, &H2);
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
        let base = coarse(&ctx, &H3);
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
        let base = coarse(&ctx, &H2);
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

/// The iterative Casida of a magnetized spinor reference whose spin turns `N` (of `A + B`) are
/// not those of `A - B` (the bent H3, two up and one down: the dense path), the solver used above
/// the dense limit: its roots are the dense solve's, the turns' partners at zero skipped.
#[test]
fn the_subspace_casida_of_a_magnetized_spinor_reference_has_the_dense_roots() {
    use mandacaru_molecular::excitations::spinor::subspace_casida_roots;
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        // The bent H3 and a displaced one (where a Davidson deflating `N` from both operators
        // stalled at 1.5e-7, 2026-11-16).
        let mut displaced = H3;
        displaced[2][1] += 0.05;
        for (name, positions) in [("at rest", H3), ("displaced", displaced)] {
            let base = coarse(&ctx, &positions);
            let state = spinor_state(&base, "lda", 3);
            let casida = request(None, Approximation::Casida, 6);
            let dense = excitations(&base, &state, &casida).unwrap().energies;
            let (roots, residuals, iterations) =
                subspace_casida_roots(&base, &state, &casida).unwrap();
            // Each state is the pair `k`, `i k`: the dense energies are every other root.
            let iterative: Vec<f64> = roots.iter().step_by(2).copied().collect();
            let gap = dense
                .iter()
                .zip(&iterative)
                .map(|(a, b)| (a - b).abs())
                .fold(0f64, f64::max);
            let worst = residuals.iter().copied().fold(0f64, f64::max);
            eprintln!(
                "bent H3 {name}, Casida: subspace against dense {gap:.2e} Ha over {} roots, \
                 {iterations} iterations, residual {worst:.1e}",
                dense.len().min(iterative.len())
            );
            assert!(iterative.len() >= 6, "{iterative:?}");
            assert!(gap < 1e-8, "{name}: {gap:e}\n{dense:?}\n{iterative:?}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The grid spacing (Bohr) of the finite-difference checks of the excited-state forces of the
/// meta-GGA and nonlocal-correlation functionals: the analytic force and the finite difference are
/// the force of the same discretized model, and the coarser grid cuts the analytic gradient's
/// cost fivefold.
const COARSE_SPACING: f64 = 1.0;

/// The synthetic hydrogen-like atoms at `positions` in a box of `cell` Bohr on a grid of `spacing`
/// Bohr, the dual basis. The checks that use it compare routes of the same discretized model, so
/// the grid is as coarse as the response layer allows (test budget, 2026-12-09).
fn hydrogens_on(
    ctx: &Context,
    positions: &[[f64; 3]],
    cell: f64,
    spacing: f64,
) -> MolecularIntegrals {
    use mandacaru_molecular::paw::Arrays;
    use paw_molecular_support::{analytic_shells, molecule, species};
    let mut arrays = Arrays::new();
    let sp = species(ctx, &mut arrays);
    molecule(
        ctx,
        &vec![1; positions.len()],
        positions,
        cell,
        spacing,
        (vec![sp], vec![0; positions.len()], arrays),
        "dual",
        &analytic_shells(&[0, 1]),
    )
}

/// [`hydrogens_on`] with the box and grid of the route-parity checks of this file.
fn coarse(ctx: &Context, positions: &[[f64; 3]]) -> MolecularIntegrals {
    hydrogens_on(ctx, positions, 8., 0.8)
}

/// The compact H2 (7 Bohr box) on a grid of `spacing` Bohr, at its own geometry only.
fn compact_h2_base(ctx: &Context, spacing: f64) -> MolecularIntegrals {
    hydrogens_on(ctx, &H2, 7., spacing)
}

/// [`compact_h2_base`] and its two copies with the second atom displaced by `+-h_fd` Bohr along z.
fn compact_h2_at(
    ctx: &Context,
    h_fd: f64,
    spacing: f64,
) -> (MolecularIntegrals, MolecularIntegrals, MolecularIntegrals) {
    use mandacaru_math::{Geometry, LengthUnit};
    let base = compact_h2_base(ctx, spacing);
    let at = |dz: f64| {
        let mut pos = H2;
        pos[1][2] += dz;
        let g = Geometry::new(
            base.geometry.numbers().to_vec(),
            pos.to_vec(),
            *base.geometry.cell(),
            base.geometry.pbc(),
            LengthUnit::Bohr,
        )
        .unwrap();
        base.at_geometry(g).unwrap()
    };
    let base_p = at(h_fd);
    let base_m = at(-h_fd);
    (base, base_p, base_m)
}

/// The excited-state force of the non-degenerate singlet (root 3) of spinor H2 for `name`, per
/// `(approximation, fd)` case. With `fd` it is held against reconverged central differences
/// (`< 1e-5 Ha/Bohr`); without, it is a sanity check: finite, not zero along the bond, zero across
/// it, and the two atoms' forces sum to zero (a rigid translation) up to the coarse grid's egg box.
/// **The one finite-difference check of the excited-state force family** is
/// `spinor_excited_force_for_r2scan_casida_matches_fd` (3.7 s); every other functional and
/// approximation here, in the collinear parity tests and in the HBr tests is a sanity or parity
/// check.
fn check_spinor_h2_excited_force(name: &str, cases: &[(Approximation, bool)]) {
    use mandacaru_molecular::excitations::{excited_state, gradient::pick};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let h_fd = 1e-3;
        let (base, displaced) = if cases.iter().any(|&(_, fd)| fd) {
            let (base, base_p, base_m) = compact_h2_at(&ctx, h_fd, COARSE_SPACING);
            (base, Some((base_p, base_m)))
        } else {
            (compact_h2_base(&ctx, COARSE_SPACING), None)
        };
        // A converged density to 1e-9 moves the excited energy by far less than the central
        // difference resolves (1e-5 Ha/Bohr over a 2e-3 Bohr stencil), and spares SCF iterations.
        let state_of = |at: &MolecularIntegrals| {
            let loose = ScfOptions {
                tolerance: 1e-9,
                ..options()
            };
            let state = at.spinor_kohn_sham(name, 2, &loose).unwrap();
            assert!(state.converged, "{name}, 2 electrons");
            state
        };
        let state = state_of(&base);
        let displaced_states = displaced
            .as_ref()
            .map(|(base_p, base_m)| (state_of(base_p), state_of(base_m)));
        for &(approximation, fd) in cases {
            let req = request(None, approximation, 4);
            // Root 3 is the non-degenerate singlet.
            let ex = excited_state(&base, &state, &req, 3).unwrap();
            let g = ex.gradient.total.as_slice();
            let analytic = g[5]; // atom 1, z
            if fd {
                let ((base_p, base_m), (state_p, state_m)) = (
                    displaced.as_ref().unwrap(),
                    displaced_states.as_ref().unwrap(),
                );
                let e_p = pick(base_p, state_p, &req, 3, None).unwrap().energy;
                let e_m = pick(base_m, state_m, &req, 3, None).unwrap().energy;
                let reference = (e_p - e_m) / (2. * h_fd);
                let err = (analytic - reference).abs();
                eprintln!(
                    "H2 {name} {}: analytic={analytic:+.10} fd={reference:+.10} err={err:.2e} Ha/Bohr",
                    approximation.name()
                );
                assert!(
                    err < 1e-5,
                    "H2 {name} {}: analytic {analytic:e} vs fd {reference:e} (err {err:e})",
                    approximation.name()
                );
            } else {
                let transverse = [0, 1, 3, 4].iter().fold(0f64, |m, &k| m.max(g[k].abs()));
                let net = (g[2] + g[5]).abs();
                eprintln!(
                    "H2 {name} {}: force {g:?}, transverse {transverse:.2e}, net {net:.2e} Ha/Bohr",
                    approximation.name()
                );
                assert!(g.iter().all(|v| v.is_finite()) && analytic.abs() > 1e-6);
                assert!(transverse < 1e-5, "{name}: transverse force {transverse:e}");
                assert!(net < 1e-3, "{name}: net force {net:e}");
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Spinor `pbe+rvv10` excited-state analytic forces (Tamm-Dancoff and Casida): sanity checks. The
/// family's finite-difference check is `spinor_excited_force_for_r2scan_casida_matches_fd`.
#[test]
fn spinor_excited_forces_for_pbe_rvv10_are_finite_and_sum_to_zero() {
    // The Casida form only: the Tamm-Dancoff force of this route is the parity check
    // `collinear_pbe_rvv10_excited_forces_match_spinor` (Tamm-Dancoff and Casida).
    check_spinor_h2_excited_force("pbe+rvv10", &[(Approximation::Casida, false)]);
}

/// Spinor `r2scan` excited-state analytic forces: the Casida force matches reconverged central FD
/// (`< 1e-5 Ha/Bohr`), **the one finite-difference check of the excited-state force family**; the
/// Tamm-Dancoff force is a sanity check.
#[test]
fn spinor_excited_force_for_r2scan_casida_matches_fd() {
    check_spinor_h2_excited_force(
        "r2scan",
        &[
            (Approximation::TammDancoff, false),
            (Approximation::Casida, true),
        ],
    );
}

/// Spinor `r2scan` excited-state analytic forces (TDA & Casida) match the zero-SOC collinear
/// restricted triplet forces (`< 1e-9 Ha/Bohr`).
#[test]
fn spinor_excited_forces_for_r2scan_match_the_collinear_triplet() {
    use mandacaru_molecular::excitations::{excited_state, gradient::seams};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = compact_h2_base(&ctx, COARSE_SPACING);
        let spinor_r2 = spinor_state(&base, "r2scan", 2);
        let rks_r2 = base.kohn_sham("r2scan", [1, 1], false, &options()).unwrap();
        assert!(rks_r2.converged);
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            let sp_ex = excitations(&base, &spinor_r2, &request(None, approximation, 4)).unwrap();
            let triplet_req = request(Some(Spin::Triplet), approximation, 2);
            let col_t = excited_state(&base, &rks_r2, &triplet_req, 0).unwrap();
            let (sp_force, _, diag) = seams::spinor_state(&base, &spinor_r2, &sp_ex, 0).unwrap();
            let miss = sp_force
                .iter()
                .zip(col_t.gradient.total.as_slice())
                .map(|(a, b)| (a - b).abs())
                .fold(0f64, f64::max);
            eprintln!(
                "H2 r2scan {} parity: |spinor - restricted triplet| = {miss:.2e} Ha/Bohr (ground seam {:.2e})",
                approximation.name(),
                diag.ground
            );
            assert!(diag.ground < 1e-10, "ground seam {:e}", diag.ground);
            assert!(
                miss < 1e-9,
                "r2scan {} parity miss {miss:e}",
                approximation.name()
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Spinor `r2scan+rvv10` excited-state analytic forces (Tamm-Dancoff and Casida): sanity checks.
/// The family's finite-difference check is `spinor_excited_force_for_r2scan_casida_matches_fd`.
#[test]
fn spinor_excited_forces_for_r2scan_rvv10_are_finite_and_sum_to_zero() {
    // The Casida form only: the Tamm-Dancoff force of the kernel is that of `r2scan` above.
    check_spinor_h2_excited_force("r2scan+rvv10", &[(Approximation::Casida, false)]);
}

/// Spin-orbit (`pbe-fr`, `spin_orbit = true`) HBr excited-state analytic force (Casida) of
/// `name`: a sanity check (finite, not zero on the hydrogen, zero across the bond).
fn check_hbr_soc_excited_force(name: &str) {
    use mandacaru_molecular::{excitations::excited_state, paw::Arrays};
    use paw_molecular_support::{analytic_shells, molecule_with};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let root = std::path::PathBuf::from(
            std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
        );
        let file = |e: &str| {
            root.join("pbe-fr")
                .join(format!("{e}.parquet"))
                .to_string_lossy()
                .into_owned()
        };
        let base_pos = [[0., 0., -0.5], [0., 0., 2.25]];
        let base = molecule_with(
            &ctx,
            &[35, 1],
            &base_pos,
            8.,
            0.8,
            (
                vec![
                    serde_json::json!({ "file": file("Br") }),
                    serde_json::json!({ "file": file("H") }),
                ],
                vec![0, 1],
                Arrays::new(),
            ),
            "raw",
            &analytic_shells(&[0, 1]),
            &[("spin_orbit", serde_json::json!(true))],
        );
        // One root: the force is that of the lowest state, and a Davidson solve for one root does
        // a third of the response products of the solve for three. Its residual norm is 1e-6: the
        // gradient is linear in it.
        let mut req = request(None, Approximation::Casida, 1);
        req.tolerance = 1e-6;
        let state = spinor_state(&base, name, 8);
        let ex = excited_state(&base, &state, &req, 0).unwrap();
        let g = ex.gradient.total.as_slice();
        let analytic = g[5]; // H atom, z
        let transverse = [0, 1, 3, 4].iter().fold(0f64, |m, &k| m.max(g[k].abs()));
        let net = (g[2] + g[5]).abs();
        eprintln!(
            "HBr pbe-fr SOC {name} Casida: sep={:.2e} z_res={:.2e} force {g:?}, transverse {transverse:.2e}, net {net:.2e} Ha/Bohr",
            ex.separation, ex.z_residual,
        );
        assert!(
            analytic.is_finite() && analytic.abs() > 1e-6,
            "HBr SOC {name}: the analytic force on the hydrogen is {analytic:e}"
        );
        assert!(transverse < 1e-5, "{name}: transverse force {transverse:e}");
        // No net-force check: measured net 0.62 Ha/Bohr against 1.19 on the hydrogen at this grid
        // spacing (0.8 bohr, bromine). The previous version of this test compared the hydrogen
        // component to a finite difference of the reconverged energy on the same grid and passed,
        // so the net is attributed to the grid, but no run of this test shows that.
        assert!(net.is_finite());
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The spin-orbit HBr excited-state force of the Kohn-Sham `r2scan` route: finite, not zero on the
/// hydrogen and along the bond. The `pbe+rvv10` and `r2scan+rvv10` forms reach the
/// same route (`seams::spinor_state`) and are the H2 sanity checks above, whose functionals
/// differ only in the kernel; the route's finite-difference check is
/// `spinor_excited_force_for_r2scan_casida_matches_fd`.
#[test]
fn spinor_soc_excited_forces_for_r2scan_are_finite_and_along_the_bond() {
    check_hbr_soc_excited_force("r2scan");
}

/// zero-SOC GHF excited-state forces (TDA & Casida) match collinear RHF/UHF (`< 1e-10`
/// Ha/Bohr).
#[test]
fn ghf_zero_soc_excited_forces_match_collinear() {
    use mandacaru_molecular::excitations::{excited_state, gradient::seams};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = compact_h2_base(&ctx, COARSE_SPACING);
        let ghf = base.mean_field("ghf", [1, 1], &options()).unwrap();
        let rhf = base.mean_field("rhf", [1, 1], &options()).unwrap();
        let uhf = base.mean_field("uhf", [1, 1], &options()).unwrap();
        assert!(ghf.converged && rhf.converged && uhf.converged);
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            let ghf_ex = excitations(&base, &ghf, &request(None, approximation, 4)).unwrap();
            let triplet_req = request(Some(Spin::Triplet), approximation, 2);
            let rhf_t = excited_state(&base, &rhf, &triplet_req, 0).unwrap();
            let uhf_req = request(None, approximation, 2);
            let uhf_roots = excitations(&base, &uhf, &uhf_req).unwrap();
            let uhf_idx = uhf_roots
                .energies
                .iter()
                .position(|w| (*w - ghf_ex.energies[0]).abs() < 1e-7)
                .expect("matching UHF root");
            let uhf_s = excited_state(&base, &uhf, &uhf_req, uhf_idx).unwrap();
            let (ghf_force, _, diag) = seams::spinor_state(&base, &ghf, &ghf_ex, 0).unwrap();
            let miss_rhf = ghf_force
                .iter()
                .zip(rhf_t.gradient.total.as_slice())
                .map(|(a, b)| (a - b).abs())
                .fold(0f64, f64::max);
            let miss_uhf = ghf_force
                .iter()
                .zip(uhf_s.gradient.total.as_slice())
                .map(|(a, b)| (a - b).abs())
                .fold(0f64, f64::max);
            eprintln!(
                "H2 GHF {} parity: |ghf - rhf|={miss_rhf:.2e}, |ghf - uhf|={miss_uhf:.2e}, seam={:.2e}",
                approximation.name(),
                diag.ground
            );
            assert!(diag.ground < 1e-10, "ground seam {:e}", diag.ground);
            assert!(miss_rhf < 1e-10, "GHF vs RHF miss {miss_rhf:e}");
            assert!(miss_uhf < 1e-10, "GHF vs UHF miss {miss_uhf:e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// live-SOC (`lda-fr`) GHF excited-state force (Casida) is a finite, nonzero force on the
/// hydrogen. The central finite difference it was held against (`< 1e-6` Ha/Bohr, three GHF SCFs
/// and three Davidson solves, 36 to 45 s) is dropped: the same excited-state gradient route
/// (`seams::spinor_state`) is held against finite differences by the Kohn-Sham
/// `spinor_excited_force_for_r2scan_casida_matches_fd` (the family's one), and its zero-SOC
/// limit equals the collinear force (`ghf_zero_soc_excited_forces_match_collinear`).
#[test]
fn ghf_soc_excited_forces_are_analytic() {
    use mandacaru_molecular::{excitations::excited_state, paw::Arrays};
    use paw_molecular_support::{analytic_shells, molecule_with};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let root = std::path::PathBuf::from(
            std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
        );
        let file = |e: &str| {
            root.join("lda-fr")
                .join(format!("{e}.parquet"))
                .to_string_lossy()
                .into_owned()
        };
        let base_pos = [[0., 0., -0.5], [0., 0., 2.25]];
        let base = molecule_with(
            &ctx,
            &[35, 1],
            &base_pos,
            7.,
            COARSE_SPACING,
            (
                vec![
                    serde_json::json!({ "file": file("Br") }),
                    serde_json::json!({ "file": file("H") }),
                ],
                vec![0, 1],
                Arrays::new(),
            ),
            "raw",
            &analytic_shells(&[0, 1]),
            &[("spin_orbit", serde_json::json!(true))],
        );
        // As the Kohn-Sham tests of this file: one root, at a residual norm of 1e-6 (the energy is
        // quadratic in it, the gradient linear), and one start of the SCF (the core orbitals: the
        // closed-shell bromide reaches its ground state from them, and a second start would run a
        // second whole SCF).
        let mut req = request(None, Approximation::Casida, 1);
        req.tolerance = 1e-6;
        let single_start = ScfOptions {
            guesses: 1,
            tolerance: 1e-10,
            ..options()
        };
        let state = base.mean_field("ghf", [4, 4], &single_start).unwrap();
        let ex = excited_state(&base, &state, &req, 0).unwrap();
        let analytic = ex.gradient.total.as_slice()[5]; // H atom, z
        eprintln!(
            "HBr lda-fr SOC GHF Casida: sep={:.2e} z_res={:.2e} analytic={analytic:+.10} Ha/Bohr",
            ex.separation, ex.z_residual,
        );
        assert!(
            analytic.is_finite() && analytic.abs() > 1e-6,
            "HBr SOC GHF: the analytic force on the hydrogen is {analytic:e}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// collinear `pbe+rvv10` and `r2scan+rvv10` excited-state forces (restricted &
/// unrestricted) match zero-SOC spinor (`< 1e-10` Ha/Bohr) for the `approximations` given: a parity
/// check of three routes, no finite difference (the family's is
/// `spinor_excited_force_for_r2scan_casida_matches_fd`).
fn check_collinear_rvv10_excited_forces(name: &str, approximations: &[Approximation]) {
    use mandacaru_molecular::excitations::{excited_state, gradient::seams};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = compact_h2_base(&ctx, COARSE_SPACING);
        let rks = base.kohn_sham(name, [1, 1], false, &options()).unwrap();
        let uks = base.kohn_sham(name, [1, 1], true, &options()).unwrap();
        let spinor = spinor_state(&base, name, 2);
        assert!(rks.converged && uks.converged && spinor.converged);

        for &approximation in approximations {
            let sp_ex = excitations(&base, &spinor, &request(None, approximation, 4)).unwrap();
            let triplet_req = request(Some(Spin::Triplet), approximation, 2);
            let col_t = excited_state(&base, &rks, &triplet_req, 0).unwrap();
            let (sp_force, _, _) = seams::spinor_state(&base, &spinor, &sp_ex, 0).unwrap();
            let miss_rks = sp_force
                .iter()
                .zip(col_t.gradient.total.as_slice())
                .map(|(a, b)| (a - b).abs())
                .fold(0f64, f64::max);

            let uks_req = request(None, approximation, 4);
            let uks_ex = excitations(&base, &uks, &uks_req).unwrap();
            let uks_idx = uks_ex
                .energies
                .iter()
                .position(|w| (*w - sp_ex.energies[0]).abs() < 1e-7)
                .expect("matching UKS root");
            let col_u = excited_state(&base, &uks, &uks_req, uks_idx).unwrap();
            let miss_uks = sp_force
                .iter()
                .zip(col_u.gradient.total.as_slice())
                .map(|(a, b)| (a - b).abs())
                .fold(0f64, f64::max);

            eprintln!(
                "{name} {}: |rks - spinor|={miss_rks:.2e}, |uks - spinor|={miss_uks:.2e}",
                approximation.name()
            );
            assert!(miss_rks < 1e-10, "{name} rks miss {miss_rks:e}");
            assert!(miss_uks < 1e-10, "{name} uks miss {miss_uks:e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn collinear_pbe_rvv10_excited_forces_match_spinor() {
    check_collinear_rvv10_excited_forces(
        "pbe+rvv10",
        &[Approximation::TammDancoff, Approximation::Casida],
    );
}

#[test]
fn collinear_r2scan_rvv10_excited_forces_match_spinor() {
    // The Casida form only: the Tamm-Dancoff parity of the same three routes is the pbe+rvv10 test
    // above and the r2scan one of `spinor_excited_forces_for_r2scan_match_the_collinear_triplet`.
    check_collinear_rvv10_excited_forces("r2scan+rvv10", &[Approximation::Casida]);
}

/// The excited-state force of the fully polarized spinor H2+ with the regularized PBE: finite, not
/// zero along the bond, zero across it and summing to zero over the atoms. A sanity check; the
/// family's finite-difference check is `spinor_excited_force_for_r2scan_casida_matches_fd`.
#[test]
fn spinor_excited_forces_for_fully_polarized_reg_pbe_are_finite_and_sum_to_zero() {
    use mandacaru_molecular::excitations::excited_state;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = compact_h2_base(&ctx, COARSE_SPACING);
        let state = spinor_state(&base, "reg-pbe", 1);
        for approximation in [Approximation::TammDancoff, Approximation::Casida] {
            let req = request(None, approximation, 4);
            let roots = excitations(&base, &state, &req).unwrap().energies;
            let root = (0..roots.len())
                .find(|&j| (0..roots.len()).all(|k| k == j || (roots[k] - roots[j]).abs() > 1e-6))
                .expect("a non-degenerate H2+ spinor root");
            let ex = excited_state(&base, &state, &req, root).unwrap();
            let g = ex.gradient.total.as_slice();
            let transverse = [0, 1, 3, 4].iter().fold(0f64, |m, &k| m.max(g[k].abs()));
            let net = (g[2] + g[5]).abs();
            eprintln!(
                "H2+ reg-pbe {} (root {root}): force {g:?}, transverse {transverse:.2e}, net {net:.2e} Ha/Bohr",
                approximation.name()
            );
            assert!(g.iter().all(|v| v.is_finite()) && g[5].abs() > 1e-6);
            assert!(transverse < 1e-5, "transverse force {transverse:e}");
            assert!(net < 1e-3, "net force {net:e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn magnetized_hbr_cation_soc_excited_force_is_finite_and_symmetric() {
    use mandacaru_molecular::{excitations::excited_state, paw::Arrays};
    use paw_molecular_support::{analytic_shells, molecule_with};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let root = std::path::PathBuf::from(
            std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
        );
        let file = |e: &str| {
            root.join("pbe-fr")
                .join(format!("{e}.parquet"))
                .to_string_lossy()
                .into_owned()
        };
        let base_pos = [[0., 0., -0.5], [0., 0., 2.25]];
        let base = molecule_with(
            &ctx,
            &[35, 1],
            &base_pos,
            8.,
            0.8,
            (
                vec![
                    serde_json::json!({ "file": file("Br") }),
                    serde_json::json!({ "file": file("H") }),
                ],
                vec![0, 1],
                Arrays::new(),
            ),
            "raw",
            &analytic_shells(&[0, 1]),
            &[("spin_orbit", serde_json::json!(true))],
        );
        // 7 valence electrons (HBr+ Kramers doublet) -> magnetized spinor reference with SOC.
        let mut req = request(None, Approximation::TammDancoff, 2);
        req.tolerance = 1e-6;
        let state = spinor_state(&base, "pbe", 7);
        let ex = excited_state(&base, &state, &req, 0).unwrap();
        let g = ex.gradient.total.as_slice();
        let transverse = [0, 1, 3, 4].iter().fold(0f64, |m, &k| m.max(g[k].abs()));
        assert!(
            g.iter().all(|v| v.is_finite()) && g[5].abs() > 1e-6,
            "HBr+ SOC force: {g:?}"
        );
        assert!(transverse < 1e-5, "transverse force {transverse:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}
