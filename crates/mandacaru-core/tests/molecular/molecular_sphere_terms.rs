//! The spheres' exact one-center Hartree and exchange-correlation remainders of a molecule
//! (`mandacaru_molecular::sphere_terms`): the datasets store both linearized at the reference
//! atom, and the Kohn-Sham energy now adds what that leaves out. Needs `MANDACARU_PAW_PATH`.
use crate::paw_forces_support;
use crate::paw_molecular_support;

use mandacaru_math::Context;
use mandacaru_molecular::{paw::Arrays, MolecularIntegrals};
use paw_forces_support::synthetic::{options, solve, Method};
use paw_forces_support::{ao_state, by_term, floor, term_derivatives, GATE};
use paw_molecular_support::{analytic_shells, dataset, molecule_float32_with, molecule_with, CELL};
use serde_json::{json, Value};

/// H2 on the `pbe-sr` hydrogen record at `bond` Bohr, the calculation's functional named in the
/// input.
fn h2(ctx: &Context, bond: f64, functional: &str) -> MolecularIntegrals {
    h2_at(
        ctx,
        &[[0., 0., -0.5 * bond], [0., 0., 0.5 * bond]],
        functional,
    )
}

/// H2 with its atoms at `positions`.
fn h2_at(ctx: &Context, positions: &[[f64; 3]; 2], functional: &str) -> MolecularIntegrals {
    let record = dataset::read(ctx, "pbe-sr", "H");
    let mut arrays = Arrays::new();
    let species = dataset::record_species(ctx, &mut arrays, &record, "s0.");
    let extra: Vec<(&str, Value)> = vec![("functional", json!(functional))];
    molecule_with(
        ctx,
        &[1, 1],
        positions,
        CELL,
        0.5,
        (vec![species], vec![0, 0], arrays),
        "raw",
        &analytic_shells(&[0, 1]),
        &extra,
    )
}

/// The Hartree and xc remainders (Ha) of the converged state of `integrals`.
fn remainders(
    integrals: &MolecularIntegrals,
    functional: &'static str,
    particles: [usize; 2],
) -> (f64, f64) {
    let state = solve(integrals, Method::Ks(functional), particles);
    integrals
        .sphere_remainders(functional, &state.densities)
        .unwrap()
        .expect("a setup of datasets carries the spheres")
}

/// The remainders of H2 are the physical size of a hydrogen sphere's response to bonding: the
/// Hartree remainder is positive (a charge fluctuation costs Coulomb energy) and the exchange-
/// correlation remainder is negative (the linearization misses the curvature of the functional),
/// each of milliHartree, for LDA and for PBE. Measured 0.71 and -2.1 mHa (LDA), 0.71 and -2.7 mHa
/// (PBE) at a grid step of 0.5 Bohr.
#[test]
fn the_sphere_remainders_of_a_bond_have_the_physical_signs() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        for functional in ["lda", "pbe"] {
            let (hartree, xc) = remainders(&h2(&ctx, 1.4, functional), functional, [1, 1]);
            assert!(hartree > 1e-4 && hartree < 5e-3, "{functional}: {hartree}");
            assert!(xc < -5e-4 && xc > -1e-2, "{functional}: {xc}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A cold SCF runs on the dataset's linearized one-center terms until its density settles and takes
/// the exact remainders from there ([`mandacaru_molecular::sphere_terms`] start residual): the state
/// it converges to is the fixed point of the exact Hamiltonian, so a restart that has the remainders
/// from its first iteration (`kohn_sham_from`) stays on it, and the remainders are on for what
/// follows the SCF (the Fock matrix of the converged density is stationary with them).
#[test]
fn a_cold_scf_switches_the_remainders_on_and_converges_to_the_exact_state() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let integrals = h2(&ctx, 1.4, "pbe");
        let state = solve(&integrals, Method::Ks("pbe"), [1, 1]);
        let (hartree, xc) = remainders(&integrals, "pbe", [1, 1]);
        assert!(hartree > 1e-4 && xc < -5e-4, "{hartree} {xc}");
        // The restart takes the exact terms from its first iteration and does not move.
        let restart = integrals
            .kohn_sham_from("pbe", &state, None, None, &options())
            .unwrap();
        assert!(restart.converged);
        assert!(
            (restart.electronic_energy - state.electronic_energy).abs() < 1e-9,
            "{} against {}",
            restart.electronic_energy,
            state.electronic_energy
        );
        assert!(
            restart.iterations.len() <= 3,
            "{} iterations from the converged state",
            restart.iterations.len()
        );
        // Both states are the one fixed point: their forces agree to the SCF's convergence.
        let (a, b) = (
            integrals.gradient(&state).unwrap(),
            integrals.gradient(&restart).unwrap(),
        );
        let worst = a
            .total
            .as_slice()
            .iter()
            .zip(b.total.as_slice())
            .fold(0f64, |w, (x, y)| w.max((x - y).abs()));
        assert!(worst < 1e-9, "forces differ by {worst:e}");
        // The converged Fock matrix carries the remainders: its energy is the SCF's.
        let (_, energy) = integrals.kohn_sham_fock("pbe", &state.densities).unwrap();
        assert!((energy - state.electronic_energy).abs() < 1e-9);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A PBE-based hybrid takes the exact PBE remainder of exchange-correlation (so it differs from its
/// PBE parent by the exchange terms only), keeps the short-range exchange linear in the charge of the
/// sphere and says so; the functionals the evaluator covers report nothing left linear.
#[test]
fn a_hybrid_takes_the_pbe_remainder_and_names_what_stays_linear() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let hybrid = h2(&ctx, 1.4, "hse06");
        let state = solve(&hybrid, Method::Ks("hse06"), [1, 1]);
        let (hartree, xc) = hybrid
            .sphere_remainders("hse06", &state.densities)
            .unwrap()
            .unwrap();
        assert!(hartree > 1e-4, "{hartree}");
        assert!(xc < -1e-5, "{xc}");
        let why = hybrid.sphere_linearization("hse06").unwrap().unwrap();
        assert!(
            why.contains("short-range exchange of a hybrid functional"),
            "{why}"
        );
        assert!(h2(&ctx, 1.4, "pbe")
            .sphere_linearization("pbe")
            .unwrap()
            .is_none());
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A hydrogen atom has one electron of one spin: the spin-polarized sphere carries both spin
/// channels (the two spin densities are given), converges, and its remainders have the signs of
/// the bond's: positive Hartree, negative exchange-correlation.
#[test]
fn a_spin_polarized_sphere_has_its_two_channels() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let record = dataset::read(&ctx, "pbe-sr", "H");
        let mut arrays = Arrays::new();
        let species = dataset::record_species(&ctx, &mut arrays, &record, "s0.");
        let atom = molecule_with(
            &ctx,
            &[1],
            &[[0., 0., 0.]],
            CELL,
            0.5,
            (vec![species], vec![0], arrays),
            "raw",
            &analytic_shells(&[0, 1]),
            &[("functional", json!("pbe"))],
        );
        let (hartree, xc) = remainders(&atom, "pbe", [1, 0]);
        assert!(hartree > 0. && hartree < 5e-3, "{hartree}");
        assert!(xc < 0. && xc > -1e-2, "{xc}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A spinor state carries the exact spheres of its collinear twin and the spin frame is free: the
/// block-diagonal spinor density of the open-shell H2 state has the unrestricted remainders, and
/// the same state turned by a rotation of the spin (the spheres' noncollinear reduction takes
/// the local frame) has them unchanged.
#[test]
fn a_spinor_sphere_is_the_collinear_one_in_any_spin_frame() {
    use nalgebra::DMatrix;
    use num_complex::Complex64;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let integrals = h2(&ctx, 1.5, "pbe");
        let state = solve(&integrals, Method::Ks("pbe"), [2, 1]);
        let (hartree, xc) = integrals
            .sphere_remainders("pbe", &state.densities)
            .unwrap()
            .unwrap();
        let m = state.densities[0].nrows();
        let mut d = DMatrix::<Complex64>::zeros(2 * m, 2 * m);
        d.view_mut((0, 0), (m, m)).copy_from(&state.densities[0]);
        d.view_mut((m, m), (m, m)).copy_from(&state.densities[1]);
        let (h_spinor, x_spinor) = integrals
            .sphere_remainders_spinor("pbe", &d)
            .unwrap()
            .unwrap();
        assert!((h_spinor - hartree).abs() < 1e-10, "{h_spinor} {hartree}");
        assert!((x_spinor - xc).abs() < 1e-9, "{x_spinor} {xc}");
        // A rotation of the spin by `t` about `y` and then about `x`.
        let rotate = |d: &DMatrix<Complex64>, axis: usize, t: f64| {
            let (c, s) = ((t / 2.).cos(), (t / 2.).sin());
            let u = match axis {
                1 => [
                    [Complex64::new(c, 0.), Complex64::new(-s, 0.)],
                    [Complex64::new(s, 0.), Complex64::new(c, 0.)],
                ],
                _ => [
                    [Complex64::new(c, 0.), Complex64::new(0., -s)],
                    [Complex64::new(0., -s), Complex64::new(c, 0.)],
                ],
            };
            let lift = DMatrix::from_fn(2 * m, 2 * m, |i, j| {
                if i % m == j % m && i / m < 2 && j / m < 2 {
                    u[i / m][j / m]
                } else {
                    Complex64::new(0., 0.)
                }
            });
            &lift * d * lift.adjoint()
        };
        let turned = rotate(&rotate(&d, 1, 0.9), 2, 0.7);
        let (h_turned, x_turned) = integrals
            .sphere_remainders_spinor("pbe", &turned)
            .unwrap()
            .unwrap();
        assert!((h_turned - hartree).abs() < 1e-9, "{h_turned} {hartree}");
        assert!(
            (x_turned - xc).abs() < 1e-8,
            "turned xc {x_turned} against {xc}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The analytic force of the exact sphere xc and Hartree is the derivative of their energy at the
/// fixed atomic-orbital density (the oracle of every term of the gradient: the central difference
/// of the term's energy on displaced integrals), off the bond axis so that every direction carries
/// a force.
#[test]
fn the_force_of_the_sphere_remainders_is_the_derivative_of_their_energy() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = h2_at(&ctx, &[[0.05, -0.03, -0.8], [0.02, 0.04, 0.8]], "pbe");
        let state = solve(&base, Method::Ks("pbe"), [1, 1]);
        let ao = ao_state(&base, &state);
        let gradient = base.gradient(&state).unwrap();
        let analytic = &by_term(&gradient)["sphere_remainders"];
        let mut largest: f64 = 0.;
        for (atom, axis) in [(0, 0), (0, 2), (1, 1)] {
            let (oracle, _) =
                term_derivatives(&ctx, &base, &state, &ao, atom, axis)["sphere_remainders"];
            let found = analytic[3 * atom + axis];
            largest = largest.max(found.abs());
            assert!(
                (found - oracle).abs() < GATE * floor("sphere_remainders"),
                "atom {atom} axis {axis}: analytic {found}, oracle {oracle}"
            );
        }
        // The term is a real force, well above the gate (a term left out would pass at zero).
        assert!(
            largest > 1e3 * GATE * floor("sphere_remainders"),
            "{largest}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The float32 route evaluates the spheres in float32: the H2 state converges and its energy is
/// that of float64 to what float32 resolves.
#[test]
fn the_sphere_remainders_run_in_float32() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let reference = solve(&h2(&ctx, 1.4, "pbe"), Method::Ks("pbe"), [1, 1]).electronic_energy;
        let record = dataset::read(&ctx, "pbe-sr", "H");
        let mut arrays = Arrays::new();
        let species = dataset::record_species(&ctx, &mut arrays, &record, "s0.");
        let narrow = molecule_float32_with(
            &ctx,
            &[1, 1],
            &[[0., 0., -0.7], [0., 0., 0.7]],
            CELL,
            0.5,
            (vec![species], vec![0, 0], arrays),
            "raw",
            &analytic_shells(&[0, 1]),
            &[("functional", json!("pbe"))],
        );
        let state = narrow.kohn_sham("pbe", [1, 1], false, &options()).unwrap();
        assert!(state.converged);
        let energy = f64::from(state.electronic_energy);
        assert!(
            (energy - reference).abs() < 1e-4,
            "float32 {energy} against float64 {reference}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The projector-basis transform of the sphere xc of a species (`V^-1` of a Vanderbilt matrix) is
/// inverted in the calculation's scalar: float64 is the exact inverse and float32 is a float32 inverse (every entry a float32 number) that misses the float64
/// one by the conditioning of the matrix. Oxygen `s` has condition 692 (`lda-sr`).
#[test]
fn the_vanderbilt_inverse_of_the_sphere_xc_is_formed_in_the_calculations_scalar() {
    use mandacaru_paw::onecenter_terms::vanderbilt_inverse_in;
    let ctx = Context::new(Some(1), 1 << 28).unwrap();
    let record = dataset::read(&ctx, "lda-sr", "O");
    for l in 0..=1 {
        let wide = vanderbilt_inverse_in::<f64>(&record, l).unwrap().unwrap();
        let product = &wide
            * nalgebra::DMatrix::from_row_slice(
                wide.nrows(),
                wide.ncols(),
                record.channels[&(l as u32)].vanderbilt.data(),
            );
        assert!(
            (product - nalgebra::DMatrix::identity(wide.nrows(), wide.ncols()))
                .abs()
                .max()
                < 1e-10
        );
        let narrow = vanderbilt_inverse_in::<f32>(&record, l).unwrap().unwrap();
        let scale = wide.iter().fold(0f64, |s, v| s.max(v.abs()));
        let miss = wide
            .iter()
            .zip(narrow.iter())
            .fold(0f64, |s, (a, b)| s.max((a - f64::from(*b)).abs()))
            / scale;
        println!("O l = {l}: float32 inverse misses float64 by {miss:.3e} of its largest entry");
        assert!(miss < 1e-3, "l = {l}: {miss:e}");
    }
}
