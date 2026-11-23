//! DFT+U on a screened hybrid, molecule SCF (`dev_plan/DFTU_CRPA_PLAN.md` section 6).
//!
//! The design (option (a) of the design note, 2026-11-22): `E = E_HSE06[D] + E_U[n(D)]`, the +U
//! layer exactly as it is for a semilocal functional, `U` and `J` the residual correction beyond
//! HSE06. The gates are identities, so no absolute energy of a dataset is quoted:
//!
//! * `U_eff = 0` (every shell inert) is plain HSE06 to the last bit;
//! * additivity: for one density matrix the +U energy and Fock matrix equal the plain hybrid's
//!   plus `MolecularHubbard::evaluate` of the same density;
//! * Hellmann-Feynman: the reconverged `dE/dU` equals the explicit derivative `dE_U/dU` at the
//!   converged occupations, because the SCF is stationary in the density matrix. A wrong `V` in
//!   the Fock matrix, or an exchange operator taken from the wrong density, breaks it;
//! * every consumer this package does not lift refuses a hybrid with a +U shell by name.
//!
//! The first fixture is the synthetic hydrogen-like species with the `d` channel of
//! `paw_forces_hubbard.rs` (a machinery fixture: its `d` shell holds a fraction of an electron);
//! the real `d` shells are the CuH2- and NiH molecules of the `pbe-sr` library (`$MANDACARU_PAW_PATH`;
//! a missing library FAILS), with differences only: the `pbe-sr` copper file carries a constant
//! offset in its HSE06 energy (DFTU_CRPA_PLAN.md 6.13), which every identity here cancels.
mod hubbard_hybrid_support;
mod paw_forces_support;
mod paw_molecular_support;

use hubbard_hybrid_support::{copper_dihydride, nickel_hydride, shell_request};
use mandacaru_core::{
    math::storage::Precision,
    molecular::{
        excitations::{self, gradient::seams, reference_fock},
        forces::Gradient,
        hubbard::MolecularHubbard,
        hubbard_response::{sum_over_states_chi0, MolecularProbe},
        realtime, MeanField, MolecularIntegrals, ScfOptions,
    },
    quantum::C64,
    units::HARTREE_TO_EV,
    Context, Error, Result,
};
use paw_forces_support::synthetic::{integrals_with, solve, Method, H2};

/// `U` of the synthetic hydrogen `d` shell, eV (as in `paw_forces_hubbard.rs`).
const U: f64 = 400.;
/// `J` of the Liechtenstein shell, eV.
const J: f64 = 60.;

fn request(form: &str, u: f64, j: f64) -> String {
    format!(r#"{{"H": {{"l": "d", "U": {u}, "J": {j}, "form": "{form}"}}}}"#)
}
fn dudarev(u: f64) -> String {
    request("dudarev", u, 0.)
}
fn liechtenstein(u: f64) -> String {
    request("liechtenstein", u, J)
}
/// The synthetic H2 with its `d` channel (a `pbe` species, whose HSE06 the SCF takes by name), with
/// the `hubbard_u` request.
fn hybrid(ctx: &Context, request: Option<&str>) -> MolecularIntegrals {
    integrals_with(ctx, &H2, "pbe", Precision::Float64, 2, request)
}
fn hubbard_of(integrals: &MolecularIntegrals) -> &MolecularHubbard {
    integrals
        .corrections
        .as_ref()
        .and_then(|c| c.hubbard.as_ref())
        .expect("a +U molecule")
}
fn ks(integrals: &MolecularIntegrals, particles: [usize; 2]) -> MeanField {
    solve(integrals, Method::Ks("hse06"), particles)
}

fn refuses<T>(result: Result<T>, parts: &[&str]) {
    match result {
        Err(Error::Unsupported(message)) => {
            for part in parts {
                assert!(message.contains(part), "{part:?} missing from: {message}");
            }
        }
        Err(other) => panic!("expected Unsupported, got {other}"),
        Ok(_) => panic!("the call must refuse {parts:?}"),
    }
}

fn same_bits(label: &str, plain: &MeanField, inert: &MeanField) {
    assert_eq!(
        plain.electronic_energy.to_bits(),
        inert.electronic_energy.to_bits(),
        "{label}: energy {} vs {}",
        plain.electronic_energy,
        inert.electronic_energy
    );
    assert_eq!(plain.iterations.len(), inert.iterations.len(), "{label}");
    for (a, b) in plain.iterations.iter().zip(&inert.iterations) {
        assert_eq!(a.energy.to_bits(), b.energy.to_bits(), "{label}: history");
    }
    assert_eq!(plain.energies.len(), inert.energies.len(), "{label}");
    for (a, b) in plain.energies.iter().zip(&inert.energies) {
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{label}: orbital energies"
        );
    }
    assert_eq!(
        plain.hartree_energy.to_bits(),
        inert.hartree_energy.to_bits(),
        "{label}"
    );
    assert_eq!(
        plain.xc_energy.to_bits(),
        inert.xc_energy.to_bits(),
        "{label}"
    );
    println!(
        "{label}: {} iterations, E {:.12} Ha ({:#018x}), E_U {:?}",
        plain.iterations.len(),
        plain.electronic_energy,
        plain.electronic_energy.to_bits(),
        inert.hubbard_energy
    );
    assert!(plain.hubbard_energy.is_none(), "{label}");
    assert!(
        inert.hubbard_energy.is_none_or(|e| e.to_bits() == 0),
        "{label}: E_U of an inert shell is {:?}",
        inert.hubbard_energy
    );
}

/// The gradients of a plain HSE06 state and of the same state with an inert +U shell: every term
/// the plain gradient has and the total are equal to the last bit, and the term the +U shell
/// adds (`hubbard/projection`) is zero.
fn same_gradient_bits(label: &str, plain: &Gradient, inert: &Gradient) {
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(plain.total.as_slice()),
        bits(inert.total.as_slice()),
        "{label}: gradient total {:?} vs {:?}",
        plain.total.as_slice(),
        inert.total.as_slice()
    );
    for (name, values) in &plain.terms {
        let (_, other) = inert
            .terms
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("{label}: the inert gradient has no term {name}"));
        assert_eq!(
            bits(values.as_slice()),
            bits(other.as_slice()),
            "{label}: term {name}"
        );
    }
    let added: Vec<_> = inert
        .terms
        .iter()
        .filter(|(n, _)| !plain.terms.iter().any(|(p, _)| p == n))
        .collect();
    assert_eq!(
        added.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
        ["hubbard/projection"],
        "{label}"
    );
    assert!(
        added[0].1.as_slice().iter().all(|&v| v == 0.),
        "{label}: the term of an inert shell is {:?}",
        added[0].1.as_slice()
    );
    println!(
        "{label}: gradient total {:?} Ha/Bohr identical to the last bit",
        plain.total.as_slice()
    );
}

#[test]
#[ignore = "slow: 181 s (measured 2026-11-22 on a loaded machine, with the gradients); run: cargo test --profile release-test -p mandacaru-core --test molecular_hubbard_hybrid -- --ignored --exact a_zero_u_shell_is_plain_hse06_to_the_last_bit"]
fn a_zero_u_shell_is_plain_hse06_to_the_last_bit() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let plain = hybrid(&ctx, None);
        // The restricted state and an unrestricted one (three electrons on the two sites).
        for particles in [[1, 1], [2, 1]] {
            let reference = ks(&plain, particles);
            let reference_gradient = plain.gradient(&reference).unwrap();
            for (label, text) in [
                ("dudarev U = 0", request("dudarev", 0., 0.)),
                ("liechtenstein U = J = 0", request("liechtenstein", 0., 0.)),
                ("dudarev U = J", request("dudarev", J, J)),
            ] {
                let inert = hybrid(&ctx, Some(&text));
                let state = ks(&inert, particles);
                same_bits(&format!("{label} {particles:?}"), &reference, &state);
                same_gradient_bits(
                    &format!("{label} {particles:?}"),
                    &reference_gradient,
                    &inert.gradient(&state).unwrap(),
                );
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The energy and Fock additivity at the converged density of a hybrid + U state.
fn additivity(label: &str, request: &str, particles: [usize; 2]) {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let plain = hybrid(&ctx, None);
        let with_u = hybrid(&ctx, Some(request));
        let state = ks(&with_u, particles);
        let d = &state.densities;
        let (e_u, delta_focks, _) = hubbard_of(&with_u).evaluate(&ctx, d).unwrap();
        assert!(e_u > 0., "{label}: E_U = {e_u}");
        let functional = "hse06";
        let energy_plain = plain.kohn_sham_energy(functional, d).unwrap();
        let energy_with = with_u.kohn_sham_energy(functional, d).unwrap();
        let miss = (energy_with - energy_plain - e_u).abs();
        println!("{label}: E_U {e_u:.6e} Ha, additivity miss {miss:.3e} Ha");
        assert!(miss < 1e-12, "{label}: energy additivity {miss:e}");
        // The SCF's own energy and +U report are the functional at its density.
        let scf = (state.electronic_energy - energy_with).abs();
        assert!(scf < 1e-9, "{label}: SCF energy vs functional {scf:e}");
        let reported = state.hubbard_energy.expect("a +U state reports E_U");
        assert!((reported - e_u).abs() < 1e-12, "{label}: reported E_U");
        // The Fock matrices of the same densities differ by Q V Q^T.
        let plain_state = ks(&plain, particles);
        let f_plain = reference_fock(&plain, &plain_state, d).unwrap();
        let f_with = reference_fock(&with_u, &state, d).unwrap();
        let mut worst = 0f64;
        for ((with, without), delta) in f_with.iter().zip(&f_plain).zip(&delta_focks) {
            let difference = with - without;
            let expected = delta.map(|v| C64::new(v, 0.));
            worst = worst.max((difference - expected).camax());
        }
        println!("{label}: Fock additivity miss {worst:.3e}");
        assert!(worst < 1e-12, "{label}: Fock additivity {worst:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 128 s (measured 2026-11-22 on a loaded machine); run: cargo test --profile release-test -p mandacaru-core --test molecular_hubbard_hybrid -- --ignored --exact the_hybrid_plus_u_energy_and_fock_are_the_plain_hybrid_plus_the_u_functional"]
fn the_hybrid_plus_u_energy_and_fock_are_the_plain_hybrid_plus_the_u_functional() {
    for (label, request) in [("dudarev", dudarev(U)), ("liechtenstein", liechtenstein(U))] {
        additivity(&format!("{label} restricted"), &request, [1, 1]);
        additivity(&format!("{label} unrestricted"), &request, [2, 1]);
    }
}

/// `dE/dU` of the reconverged state against `dE_U/dU` at its converged occupations, per Hartree.
/// Returns `(analytic, finite difference)`.
fn hellmann_feynman(
    label: &str,
    request: impl Fn(f64) -> String,
    particles: [usize; 2],
) -> (f64, f64) {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let to_ev = HARTREE_TO_EV;
    let energy = |u: f64| ks(&hybrid(&ctx, Some(&request(u))), particles).free_energy();
    let h = 0.1 * U;
    let coarse = (energy(U + h) - energy(U - h)) / (2. * h);
    let fine = (energy(U + 0.5 * h) - energy(U - 0.5 * h)) / h;
    let numeric = (4. * fine - coarse) / 3. * to_ev;
    let base = hybrid(&ctx, Some(&request(U)));
    let state = ks(&base, particles);
    // `E_U` is linear in `U` at fixed occupations: one doubling gives the exact slope.
    let e_u = state.hubbard_energy.unwrap();
    let mut doubled = hubbard_of(&base).clone();
    let u_ha = U / to_ev;
    for shell in &mut doubled.shells {
        shell.u += u_ha;
    }
    let (e_doubled, _, _) = doubled.evaluate(&ctx, &state.densities).unwrap();
    let analytic = (e_doubled - e_u) / u_ha;
    let trace = state.hubbard.as_ref().unwrap()[0].trace.clone();
    println!(
        "{label}: n_d {trace:?}, E_U {e_u:.6e} Ha, dE_U/dU {analytic:.9e}, dE/dU {numeric:.9e}, \
         relative difference {:.3e}",
        (numeric - analytic).abs() / analytic.abs()
    );
    (analytic, numeric)
}

fn gate_hellmann_feynman(label: &str, request: impl Fn(f64) -> String, particles: [usize; 2]) {
    let (analytic, numeric) = hellmann_feynman(label, request, particles);
    let relative = (numeric - analytic).abs() / analytic.abs();
    assert!(relative < 1e-6, "{label}: relative difference {relative:e}");
    // The control: an E_U reported 1 % high must miss.
    let control = (numeric - 1.01 * analytic).abs() / analytic.abs();
    assert!(
        control > 1e-5,
        "{label}: the 1 % control misses by {control:e}"
    );
}

#[test]
#[ignore = "slow: 41 s (measured 2026-11-22 on a loaded machine); run: cargo test --profile release-test -p mandacaru-core --test molecular_hubbard_hybrid -- --ignored --exact the_reconverged_energy_follows_u_through_the_hybrid_dudarev_restricted"]
fn the_reconverged_energy_follows_u_through_the_hybrid_dudarev_restricted() {
    gate_hellmann_feynman("dudarev restricted", dudarev, [1, 1]);
}

#[test]
#[ignore = "slow: 60 s (measured 2026-11-22 on a loaded machine); run: cargo test --profile release-test -p mandacaru-core --test molecular_hubbard_hybrid -- --ignored --exact the_reconverged_energy_follows_u_through_the_hybrid_liechtenstein_unrestricted"]
fn the_reconverged_energy_follows_u_through_the_hybrid_liechtenstein_unrestricted() {
    gate_hellmann_feynman("liechtenstein unrestricted", liechtenstein, [2, 1]);
}

#[test]
#[ignore = "slow: 73 s (measured 2026-11-22 on a loaded machine); run: cargo test --profile release-test -p mandacaru-core --test molecular_hubbard_hybrid -- --ignored --exact every_consumer_this_package_does_not_lift_refuses_a_hybrid_with_a_u_shell_by_name"]
fn every_consumer_this_package_does_not_lift_refuses_a_hybrid_with_a_u_shell_by_name() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = hybrid(&ctx, Some(&dudarev(U)));
        let state = ks(&base, [1, 1]);
        let named = |what: &'static str| ["hubbard_u", "hybrid functional 'hse06'", what];
        let zero = nalgebra::DMatrix::<f64>::zeros(base.m(), base.m());
        // The molecule force is lifted (2026-11-22): every entry of the contraction runs. Its
        // value is gated in `paw_forces_hubbard_hybrid.rs`. `gradient_with_split_roles` is the
        // seam of the spinor pseudo-orbitals, gated on semilocal states only: on a screened hybrid
        // it differed from `gradient` by 8.574e-2 Ha/Bohr, with and without the +U shell, so it
        // refuses both by name.
        let gradient = base.gradient(&state).unwrap();
        let plain = hybrid(&ctx, None);
        let plain_state = ks(&plain, [1, 1]);
        for (integrals, state) in [(&base, &state), (&plain, &plain_state)] {
            refuses(
                integrals.gradient_with_split_roles(state),
                &["gradient_with_split_roles", "screened hybrid", "hse06"],
            );
        }
        assert!(gradient.total.as_slice().iter().all(|v| v.is_finite()));
        let w = base.energy_weighted_density(&state).unwrap();
        assert!(w.iter().all(|v| v.is_finite()));
        // Spinor calculations.
        refuses(
            base.spinor_kohn_sham("hse06", 2, &ScfOptions::default()),
            &named("spinor"),
        );
        // The linear response of the +U shell occupations.
        refuses(
            MolecularProbe::new(&base, &state, "hse06"),
            &named("hubbard_response"),
        );
        // Excited states and their gradients.
        refuses(
            excitations::excitations(&base, &state, &excitations::Request::new(1)),
            &named("excited states"),
        );
        refuses(seams::ground_fixed(&base, &state), &named("excited states"));
        refuses(
            seams::hubbard_fock(&base, &state, [&zero, &zero], false),
            &named("excited states"),
        );
        refuses(
            seams::imaginary_fock(&base, &state, [&zero, &zero]),
            &named("excited states"),
        );
        // The complex-density builder of the real-time path.
        refuses(
            seams::complex_fock(&base, "hse06", &state.densities),
            &named("real-time propagation"),
        );
        // The sum-over-states chi^0.
        refuses(
            sum_over_states_chi0(&base, &state, 0.01),
            &named("hubbard_response"),
        );
        // Real time.
        let request = realtime::Request::new([0., 0., 1.], 1e-4, 0.05, 2);
        refuses(
            realtime::fock_matrices(&base, &state, &state.densities, None),
            &named("real-time propagation"),
        );
        refuses(
            realtime::propagate(&base, &state, &request),
            &named("real-time propagation"),
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Additivity and Hellmann-Feynman on a real shell. `build(u)` is the molecule with the shell at
/// `U = u` eV; the finite difference steps `step` eV about `u`.
fn real_shell(
    label: &str,
    u: f64,
    step: f64,
    build: impl Fn(&Context, f64) -> (MolecularIntegrals, [usize; 2]),
) {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let to_ev = HARTREE_TO_EV;
        let (base, particles) = build(&ctx, u);
        let state = solve(&base, Method::Ks("hse06"), particles);
        let d = &state.densities;
        let (e_u, _, reports) = hubbard_of(&base).evaluate(&ctx, d).unwrap();
        // The same molecule with an inert shell is plain HSE06 (Dudarev `U = 0`).
        let (plain, _) = build(&ctx, 0.);
        let miss = (base.kohn_sham_energy("hse06", d).unwrap()
            - plain.kohn_sham_energy("hse06", d).unwrap()
            - e_u)
            .abs();
        println!(
            "{label}: n_d {:?}, E_U {e_u:.6e} Ha, additivity miss {miss:.3e} Ha",
            reports[0].trace
        );
        assert!(miss < 1e-12, "{label}: additivity {miss:e}");
        // Hellmann-Feynman on U: the free energy is stationary in the density matrix.
        let energy = |value: f64| {
            let (moved, particles) = build(&ctx, value);
            solve(&moved, Method::Ks("hse06"), particles).free_energy()
        };
        let coarse = (energy(u + step) - energy(u - step)) / (2. * step);
        let fine = (energy(u + 0.5 * step) - energy(u - 0.5 * step)) / step;
        let numeric = (4. * fine - coarse) / 3. * to_ev;
        let mut doubled = hubbard_of(&base).clone();
        let u_ha = u / to_ev;
        for shell in &mut doubled.shells {
            shell.u += u_ha;
        }
        let (e_doubled, _, _) = doubled.evaluate(&ctx, d).unwrap();
        let analytic = (e_doubled - e_u) / u_ha;
        let relative = (numeric - analytic).abs() / analytic.abs();
        println!(
            "{label}: dE_U/dU {analytic:.9e}, dE/dU {numeric:.9e}, relative difference {relative:.3e}"
        );
        assert!(relative < 1e-6, "{label}: Hellmann-Feynman {relative:e}");
        assert!((numeric - 1.01 * analytic).abs() / analytic.abs() > 1e-5);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 237 s (measured 2026-11-22 on a loaded machine); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test molecular_hubbard_hybrid -- --ignored --exact a_copper_3d_shell_on_the_hybrid_obeys_additivity_and_hellmann_feynman"]
fn a_copper_3d_shell_on_the_hybrid_obeys_additivity_and_hellmann_feynman() {
    real_shell("CuH2- dudarev", 6., 1., |ctx, u| {
        copper_dihydride(ctx, &shell_request("Cu", "dudarev", u, 0.))
    });
    real_shell("CuH2- liechtenstein", 6., 1., |ctx, u| {
        // `J = 1 eV` is inert only with `U = 0` on the plain reference: the reference is `U = 0, J = 0`.
        let j = if u == 0. { 0. } else { 1. };
        copper_dihydride(ctx, &shell_request("Cu", "liechtenstein", u, j))
    });
}

#[test]
#[ignore = "slow: 133 s (measured 2026-11-22 on a loaded machine); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test molecular_hubbard_hybrid -- --ignored --exact a_nickel_3d_shell_on_an_unrestricted_hybrid_obeys_additivity_and_hellmann_feynman"]
fn a_nickel_3d_shell_on_an_unrestricted_hybrid_obeys_additivity_and_hellmann_feynman() {
    real_shell("NiH dudarev [10, 9]", 6., 1., |ctx, u| {
        nickel_hydride(ctx, &shell_request("Ni", "dudarev", u, 0.))
    });
}
