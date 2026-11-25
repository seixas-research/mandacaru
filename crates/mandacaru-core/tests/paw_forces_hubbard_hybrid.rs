//! The analytic force of a molecule with DFT+U on a screened hybrid
//! (`dev_plan/DFTU_CRPA_PLAN.md` section 6): `E = E_HSE06[D] + E_U[n(D)]`, so the force is
//! the hybrid's terms plus the `hubbard/projection` term, each the derivative of its own energy
//! term at the converged state.
//!
//! * gate (ii): for every atom and Cartesian component, the analytic force equals the Richardson
//!   central difference of reconverged total energies (`free_energy() + nuclear`, SCF tolerance
//!   1e-12) and the retired fixed-density expression, both at `TOLERANCE` (the hybrid's number of
//!   `paw_forces_dataset.rs`; the +U-only gate asks 1e-6 eV/A). A net force cannot see a wrong +U
//!   force (a translation invariant term sums to zero), so the gate is per atom (the sum rule of 2026-11-22);
//! * control: the same comparison with the `hubbard/projection` term removed from the analytic
//!   force misses by more than `CONTROL` (100) tolerances, on every fixture (red/green);
//! * the +U term alone equals `dE_U/dR` at the frozen atomic-orbital density (the Richardson
//!   difference of `E_U` of the displaced shells at `P = L D L` of the converged state).
//!
//! The U = 0 limit of the gradient, to the bit, is in `molecular_hubbard_hybrid.rs` with the
//! other bit tests.
//!
//! The fixtures are the synthetic hydrogen-like species with a `d` channel (`U = 400 eV` so that
//! the +U force is a signal; twelve electrons on the two sites as in `paw_forces_hubbard.rs`), the
//! bent CuH2- anion (Dudarev and Liechtenstein) and the unrestricted NiH of the `pbe-sr` library
//! (`$MANDACARU_PAW_PATH`; a missing library FAILS). The `pbe-sr` copper file carries a constant
//! offset in its HSE06 energy (DFTU_CRPA_PLAN.md 6.13): a constant has no gradient, so the force
//! gates are blind to it and no absolute copper energy is quoted here.
mod hubbard_hybrid_support;
mod paw_forces_support;
mod paw_molecular_support;

use hubbard_hybrid_support::{copper_dihydride, nickel_hydride, shell_request};
use mandacaru_core::{
    math::{storage::Precision, SpatialGrid},
    molecular::{hubbard::MolecularHubbard, MeanField, MolecularIntegrals},
    paw::molecular::{build, Arrays},
    Context, Geometry, LengthUnit,
};
use nalgebra::DMatrix;
use paw_forces_support::{
    fixed_density_derivative, moved, richardson,
    synthetic::{integrals_with, smooth_cutoff, solve, species_to, table, Method, H2},
};

const TO_EV: f64 = 27.211386245988 / 0.529177210903;
/// The pass/fail number of the combined gate, eV/Angstrom (DFTU_CRPA_PLAN.md 6.6 (ii)).
const TOLERANCE: f64 = 2e-5;
/// The smallest +U force, eV/Angstrom, that makes the gate a test of the term (6.6 (ii)).
const SIGNAL: f64 = 1e-3;
/// A force without its +U term must miss by this many tolerances (measured minimum 2026-11-22:
/// about 160, so 100 keeps the control a real assertion).
const CONTROL: f64 = 100.;

fn synthetic(ctx: &Context, request: &str) -> (MolecularIntegrals, Method) {
    (
        integrals_with(ctx, &H2, "pbe", Precision::Float64, 2, Some(request)),
        Method::Ks("hse06"),
    )
}
fn dudarev() -> String {
    shell_request("H", "dudarev", 400., 0.)
}
fn liechtenstein() -> String {
    shell_request("H", "liechtenstein", 400., 60.)
}
fn hubbard_of(integrals: &MolecularIntegrals) -> &MolecularHubbard {
    integrals
        .corrections
        .as_ref()
        .and_then(|c| c.hubbard.as_ref())
        .expect("a +U molecule")
}
fn all_components(atoms: usize) -> Vec<(usize, usize)> {
    (0..atoms)
        .flat_map(|atom| (0..3).map(move |axis| (atom, axis)))
        .collect()
}

/// What one fixture's force gate measured, eV/Angstrom.
struct Outcome {
    /// Worst miss against the retired fixed-density expression.
    retired: f64,
    /// Worst miss against the reconverged Richardson difference.
    reconverged: f64,
    /// Worst Richardson estimate of the step error of the reconverged difference.
    step: f64,
    /// Largest `hubbard/projection` component.
    signal: f64,
    /// Worst miss against the reconverged difference with the +U term removed.
    without_term: f64,
}

/// The analytic force of `base` at the converged state against both references, on `components`.
fn measure(
    label: &str,
    base: &MolecularIntegrals,
    method: Method,
    particles: [usize; 2],
    components: &[(usize, usize)],
) -> Outcome {
    let state = solve(base, method, particles);
    let gradient = base.gradient(&state).unwrap();
    let term = gradient
        .terms
        .iter()
        .find(|(name, _)| *name == "hubbard/projection")
        .expect("a +U molecule has a hubbard/projection term");
    let mut out = Outcome {
        retired: 0.,
        reconverged: 0.,
        step: 0.,
        signal: 0.,
        without_term: 0.,
    };
    for &(atom, axis) in components {
        let i = 3 * atom + axis;
        let (retired, _) = fixed_density_derivative(base, &state, atom, axis);
        out.retired = out
            .retired
            .max((gradient.total.as_slice()[i] - retired).abs() * TO_EV);
    }
    println!(
        "{label}: stationarity {:.2e}, max |F_retired - F| = {:.3e} eV/A over {} components",
        gradient.stationarity.unwrap(),
        out.retired,
        components.len()
    );
    for &(atom, axis) in components {
        let i = 3 * atom + axis;
        let (reference, step) = richardson(1e-3, |delta| {
            let moved = base.at_geometry(moved(base, atom, axis, delta)).unwrap();
            solve(&moved, method, particles).free_energy() + moved.nuclear
        });
        let analytic = gradient.total.as_slice()[i];
        let u_term = term.1.as_slice()[i];
        let miss = (analytic - reference).abs() * TO_EV;
        let without = (analytic - u_term - reference).abs() * TO_EV;
        println!(
            "{label}: atom {atom} axis {axis}: F {:+.9} eV/A, reference {:+.9}, miss {miss:.3e}, \
             step {:.1e}, +U term {:+.3e}, miss without it {without:.3e}",
            analytic * TO_EV,
            reference * TO_EV,
            step * TO_EV,
            u_term * TO_EV
        );
        out.reconverged = out.reconverged.max(miss);
        out.step = out.step.max(step * TO_EV);
        out.signal = out.signal.max(u_term.abs() * TO_EV);
        out.without_term = out.without_term.max(without);
    }
    let net: Vec<f64> = (0..3)
        .map(|axis| {
            (0..base.geometry.numbers().len())
                .map(|atom| gradient.total.as_slice()[3 * atom + axis])
                .sum::<f64>()
                * TO_EV
        })
        .collect();
    println!(
        "{label}: max |F - F_scf| = {:.3e} eV/A (step estimate {:.1e}), +U term {:.3e} eV/A, \
         without the +U term the miss is {:.3e} eV/A, net force {net:?} eV/A",
        out.reconverged, out.step, out.signal, out.without_term
    );
    out
}

fn gate(
    label: &str,
    base: &MolecularIntegrals,
    method: Method,
    particles: [usize; 2],
    components: &[(usize, usize)],
) {
    let out = measure(label, base, method, particles, components);
    assert!(
        out.retired.is_finite() && out.retired < TOLERANCE,
        "{label}: fixed-density miss {:.3e} eV/A",
        out.retired
    );
    assert!(
        out.reconverged.is_finite() && out.reconverged < TOLERANCE,
        "{label}: reconverged miss {:.3e} eV/A",
        out.reconverged
    );
    assert!(
        out.signal > SIGNAL,
        "{label}: the +U force is {:.3e} eV/A, too small to test",
        out.signal
    );
    assert!(
        out.without_term > CONTROL * TOLERANCE,
        "{label}: without the +U term the miss is only {:.3e} eV/A",
        out.without_term
    );
}

#[test]
#[ignore = "slow: 507 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_hubbard_hybrid -- --ignored --exact a_synthetic_d_shell_on_the_hybrid_has_forces_that_follow_the_energy"]
fn a_synthetic_d_shell_on_the_hybrid_has_forces_that_follow_the_energy() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        for (label, request, particles) in [
            (
                "synthetic dudarev restricted (charge -10)",
                dudarev(),
                [6, 6],
            ),
            (
                "synthetic liechtenstein restricted (charge -10)",
                liechtenstein(),
                [6, 6],
            ),
            (
                "synthetic dudarev unrestricted (charge -10)",
                dudarev(),
                [7, 5],
            ),
            (
                "synthetic liechtenstein unrestricted (charge -10)",
                liechtenstein(),
                [7, 5],
            ),
        ] {
            let (base, method) = synthetic(&ctx, &request);
            gate(label, &base, method, particles, &[(0, 2), (1, 2)]);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The converged state's `E_U` of `x` at the fixed atomic-orbital density `p` (`P^s = L D^s L`
/// of the reference state): `n^s = q_ao^T P^s q_ao` with the displaced shell's own `q_ao`.
fn u_energy_at_fixed_density(ctx: &Context, x: &MolecularIntegrals, p: &[DMatrix<f64>]) -> f64 {
    let hubbard = hubbard_of(x);
    hubbard
        .shells
        .iter()
        .map(|shell| {
            let n: Vec<DMatrix<f64>> = p
                .iter()
                .map(|p| shell.q_ao.transpose() * p * &shell.q_ao)
                .collect();
            hubbard.shell_response(ctx, shell, &n).unwrap().0
        })
        .sum()
}

/// The `hubbard/projection` term against the Richardson difference of `E_U` at the frozen
/// atomic-orbital density, Ha/Bohr, over `components`. Returns `(worst miss, largest term)`.
fn frozen_density(
    label: &str,
    ctx: &Context,
    base: &MolecularIntegrals,
    state: &MeanField,
    components: &[(usize, usize)],
) -> (f64, f64) {
    let gradient = base.gradient(state).unwrap();
    let term = gradient
        .terms
        .iter()
        .find(|(name, _)| *name == "hubbard/projection")
        .expect("a +U molecule has a hubbard/projection term");
    let p: Vec<DMatrix<f64>> = state
        .densities
        .iter()
        .map(|d| &base.lowdin * d.map(|v| v.re) * &base.lowdin)
        .collect();
    // The oracle at the reference geometry is the SCF's own `E_U`.
    let own = u_energy_at_fixed_density(ctx, base, &p);
    let reported = state.hubbard_energy.expect("a +U state reports E_U");
    assert!(
        (own - reported).abs() < 1e-10,
        "{label}: E_U at the frozen density {own} against the SCF's {reported}"
    );
    let (mut worst, mut size) = (0f64, 0f64);
    for &(atom, axis) in components {
        let (reference, step) = richardson(1e-3, |delta| {
            let x = base.at_geometry(moved(base, atom, axis, delta)).unwrap();
            u_energy_at_fixed_density(ctx, &x, &p)
        });
        let analytic = term.1.as_slice()[3 * atom + axis];
        println!(
            "{label}: atom {atom} axis {axis}: +U term {analytic:+.9e} Ha/Bohr, dE_U/dR at fixed \
             density {reference:+.9e}, miss {:.3e}, step {step:.1e}",
            (analytic - reference).abs()
        );
        worst = worst.max((analytic - reference).abs());
        size = size.max(analytic.abs());
    }
    (worst, size)
}

/// `1e-8` Ha/Bohr, the agreement of the per-term oracles of `paw_forces_dataset.rs`.
const TERM_TOLERANCE: f64 = 1e-8;

#[test]
#[ignore = "slow: 167 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_hubbard_hybrid -- --ignored --exact the_u_force_alone_is_the_derivative_of_the_u_energy_at_the_frozen_density_synthetic"]
fn the_u_force_alone_is_the_derivative_of_the_u_energy_at_the_frozen_density_synthetic() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        for (label, request, particles) in [
            ("synthetic dudarev restricted", dudarev(), [6, 6]),
            (
                "synthetic liechtenstein restricted",
                liechtenstein(),
                [6, 6],
            ),
            ("synthetic dudarev unrestricted", dudarev(), [7, 5]),
            (
                "synthetic liechtenstein unrestricted",
                liechtenstein(),
                [7, 5],
            ),
        ] {
            let (base, method) = synthetic(&ctx, &request);
            let state = solve(&base, method, particles);
            let (worst, size) = frozen_density(label, &ctx, &base, &state, &all_components(2));
            assert!(size > 1e-6, "{label}: the +U term is {size:.3e} Ha/Bohr");
            assert!(worst < TERM_TOLERANCE, "{label}: {worst:.3e} Ha/Bohr");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 267 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test paw_forces_hubbard_hybrid -- --ignored --exact the_u_force_alone_is_the_derivative_of_the_u_energy_at_the_frozen_density_real_shells"]
fn the_u_force_alone_is_the_derivative_of_the_u_energy_at_the_frozen_density_real_shells() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let cases: [(&str, String, bool); 3] = [
            (
                "CuH2- dudarev",
                shell_request("Cu", "dudarev", 6., 0.),
                true,
            ),
            (
                "CuH2- liechtenstein",
                shell_request("Cu", "liechtenstein", 6., 1.),
                true,
            ),
            (
                "NiH dudarev [10, 9]",
                shell_request("Ni", "dudarev", 6., 0.),
                false,
            ),
        ];
        for (label, request, copper) in cases {
            let (base, particles) = if copper {
                copper_dihydride(&ctx, &request)
            } else {
                nickel_hydride(&ctx, &request)
            };
            let state = solve(&base, Method::Ks("hse06"), particles);
            let atoms = base.geometry.numbers().len();
            let (worst, size) = frozen_density(label, &ctx, &base, &state, &all_components(atoms));
            println!("{label}: worst miss {worst:.3e} Ha/Bohr, largest +U term {size:.3e} Ha/Bohr");
            assert!(
                size * TO_EV > SIGNAL,
                "{label}: the +U term is {:.3e} eV/A",
                size * TO_EV
            );
            assert!(worst < TERM_TOLERANCE, "{label}: {worst:.3e} Ha/Bohr");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

fn synthetic_compact(ctx: &Context, request: &str) -> (MolecularIntegrals, Method) {
    const CELL: f64 = 9.0;
    const SPACING: f64 = 0.65;
    let geometry = Geometry::new(
        vec![1, 1],
        H2.to_vec(),
        [[CELL, 0., 0.], [0., CELL, 0.], [0., 0., CELL]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [SPACING; 3], false, false).unwrap();
    let mut arrays = Arrays::new();
    let species = species_to(ctx, &mut arrays, "pbe", 2);
    let radii: Vec<f64> = (0..=350).map(|k| 0.02 * k as f64).collect();
    let mut basis = Vec::new();
    for l in [0usize, 2usize] {
        let values: Vec<f64> = radii
            .iter()
            .map(|&r| {
                r.powi(l as i32)
                    * (-(if l == 2 { 2.5 } else { 1.1 }) * r).exp()
                    * smooth_cutoff(r, 3.6)
            })
            .collect();
        let r_key = table(ctx, &mut arrays, &radii);
        let v_key = table(ctx, &mut arrays, &values);
        for atom in 0..2 {
            for m in -(l as i32)..=l as i32 {
                basis.push(
                    serde_json::json!({"atom": atom, "l": l, "m": m, "r": r_key, "values": v_key}),
                );
            }
        }
    }
    let metadata = serde_json::json!({
        "format": "molecular-paw-input",
        "version": 1,
        "length_unit": "bohr",
        "energy_unit": "Ha",
        "projector_basis": "dual",
        "atoms": [0, 0],
        "species": [species],
        "basis": basis,
        "hubbard": request,
    });
    let integrals = build(
        ctx,
        geometry,
        grid,
        &metadata.to_string(),
        arrays,
        "spectral",
        1e-12,
        Precision::Float64,
    )
    .unwrap();
    (integrals, Method::Ks("hse06"))
}

fn fixed_density_d_shell_ladder(label: &str, request: &str, particles: [usize; 2]) {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let (base, method) = synthetic_compact(&ctx, request);
        let state = solve(&base, method, particles);
        let gradient = base.gradient(&state).unwrap();
        let term = gradient
            .terms
            .iter()
            .find(|(name, _)| *name == "hubbard/projection")
            .expect("a +U molecule has a hubbard/projection term");
        let (atom, axis) = (1, 2);
        let i = 3 * atom + axis;
        let p: Vec<DMatrix<f64>> = state
            .densities
            .iter()
            .map(|d| &base.lowdin * d.map(|v| v.re) * &base.lowdin)
            .collect();
        let own = u_energy_at_fixed_density(&ctx, &base, &p);
        let reported = state.hubbard_energy.expect("a +U state reports E_U");
        assert!(
            (own - reported).abs() < 1e-10,
            "{label}: E_U at the frozen density {own} against the SCF's {reported}"
        );
        let h = 2e-4;
        let eval = |delta: f64| {
            let rebuilt = base.at_geometry(moved(&base, atom, axis, delta)).unwrap();
            let total =
                rebuilt.kohn_sham_energy("hse06", &state.densities).unwrap() + rebuilt.nuclear;
            let u_only = u_energy_at_fixed_density(&ctx, &rebuilt, &p);
            (total, u_only)
        };
        let (tp, up) = eval(h);
        let (tm, um) = eval(-h);
        let retired = (tp - tm) / (2. * h);
        let frozen = (up - um) / (2. * h);
        let analytic = gradient.total.as_slice()[i];
        let u_term = term.1.as_slice()[i];
        let retired_miss = (analytic - retired).abs() * TO_EV;
        let without_retired = (analytic - u_term - retired).abs() * TO_EV;
        let u_miss = (u_term - frozen).abs();
        assert!(
            retired_miss.is_finite() && retired_miss < TOLERANCE,
            "{label}: fixed-density miss {retired_miss:.3e} eV/A"
        );
        assert!(
            u_term.abs() * TO_EV > SIGNAL,
            "{label}: the +U force is {:.3e} eV/A, too small to test",
            u_term.abs() * TO_EV
        );
        assert!(
            without_retired > CONTROL * TOLERANCE,
            "{label}: without the +U term the miss is only {without_retired:.3e} eV/A"
        );
        assert!(
            u_term.abs() > 1e-6,
            "{label}: the +U term is {:.3e} Ha/Bohr",
            u_term.abs()
        );
        assert!(u_miss < TERM_TOLERANCE, "{label}: {u_miss:.3e} Ha/Bohr");
    }
    assert_eq!(ctx.memory_used(), 0);
}

fn reconverged_cu_gate(
    label: &str,
    base: &MolecularIntegrals,
    method: Method,
    particles: [usize; 2],
    atom: usize,
    axis: usize,
) {
    let state = solve(base, method, particles);
    let gradient = base.gradient(&state).unwrap();
    let term = gradient
        .terms
        .iter()
        .find(|(name, _)| *name == "hubbard/projection")
        .expect("a +U molecule has a hubbard/projection term");
    let i = 3 * atom + axis;
    let (retired, _) = fixed_density_derivative(base, &state, atom, axis);
    let retired_miss = (gradient.total.as_slice()[i] - retired).abs() * TO_EV;
    let h = 5e-4;
    let at = |delta: f64| {
        let moved = base.at_geometry(moved(base, atom, axis, delta)).unwrap();
        solve(&moved, method, particles).free_energy() + moved.nuclear
    };
    let reference = (at(h) - at(-h)) / (2. * h);
    let analytic = gradient.total.as_slice()[i];
    let u_term = term.1.as_slice()[i];
    let reconverged_miss = (analytic - reference).abs() * TO_EV;
    let signal = u_term.abs() * TO_EV;
    let without_term = (analytic - u_term - reference).abs() * TO_EV;
    println!(
        "{label}: atom {atom} axis {axis}: F {:+.9} eV/A, reference {:+.9}, retired miss {retired_miss:.3e}, \
         reconverged miss {reconverged_miss:.3e}, +U term {:+.3e}, miss without it {without_term:.3e}",
        analytic * TO_EV,
        reference * TO_EV,
        u_term * TO_EV
    );
    assert!(
        retired_miss.is_finite() && retired_miss < TOLERANCE,
        "{label}: fixed-density miss {retired_miss:.3e} eV/A"
    );
    assert!(
        reconverged_miss.is_finite() && reconverged_miss < TOLERANCE,
        "{label}: reconverged miss {reconverged_miss:.3e} eV/A"
    );
    assert!(
        signal > SIGNAL,
        "{label}: the +U force is {signal:.3e} eV/A, too small to test"
    );
    assert!(
        without_term > CONTROL * TOLERANCE,
        "{label}: without the +U term the miss is only {without_term:.3e} eV/A"
    );
}

#[test]
#[ignore = "slow: 15 s (measured 2026-11-24 in release-test); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_hubbard_hybrid -- --ignored --exact a_dudarev_d_shell_on_the_hybrid_matches_fixed_density_derivatives"]
fn a_dudarev_d_shell_on_the_hybrid_matches_fixed_density_derivatives() {
    fixed_density_d_shell_ladder("synthetic dudarev fixed-density", &dudarev(), [2, 2]);
}

#[test]
#[ignore = "slow: 14 s (measured 2026-11-24 in release-test); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_hubbard_hybrid -- --ignored --exact a_liechtenstein_d_shell_on_the_hybrid_matches_fixed_density_derivatives"]
fn a_liechtenstein_d_shell_on_the_hybrid_matches_fixed_density_derivatives() {
    fixed_density_d_shell_ladder(
        "synthetic liechtenstein fixed-density",
        &liechtenstein(),
        [2, 2],
    );
}

#[test]
#[ignore = "slow: 84 s (measured 2026-11-24 in release-test); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test paw_forces_hubbard_hybrid -- --ignored --exact a_copper_3d_shell_dudarev_on_the_hybrid_has_forces_that_follow_the_energy"]
fn a_copper_3d_shell_dudarev_on_the_hybrid_has_forces_that_follow_the_energy() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let (base, particles) = copper_dihydride(&ctx, &shell_request("Cu", "dudarev", 6., 0.));
        reconverged_cu_gate("CuH2- dudarev", &base, Method::Ks("hse06"), particles, 0, 2);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 93 s (measured 2026-11-24 in release-test); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test paw_forces_hubbard_hybrid -- --ignored --exact a_copper_3d_shell_liechtenstein_on_the_hybrid_has_forces_that_follow_the_energy"]
fn a_copper_3d_shell_liechtenstein_on_the_hybrid_has_forces_that_follow_the_energy() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let (base, particles) =
            copper_dihydride(&ctx, &shell_request("Cu", "liechtenstein", 6., 1.));
        reconverged_cu_gate(
            "CuH2- liechtenstein",
            &base,
            Method::Ks("hse06"),
            particles,
            0,
            2,
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 565 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test paw_forces_hubbard_hybrid -- --ignored --exact a_nickel_3d_shell_on_an_unrestricted_hybrid_has_forces_that_follow_the_energy"]
fn a_nickel_3d_shell_on_an_unrestricted_hybrid_has_forces_that_follow_the_energy() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let (base, particles) = nickel_hydride(&ctx, &shell_request("Ni", "dudarev", 6., 0.));
        assert_ne!(
            particles[0], particles[1],
            "NiH is the unrestricted fixture"
        );
        gate(
            "NiH dudarev [10, 9]",
            &base,
            Method::Ks("hse06"),
            particles,
            &all_components(2),
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
