//! The one-center (sphere) terms of an r2SCAN molecule on PBE records (`pbe-sr`, `pbe-fr`): the
//! calculation's functional, named in the molecular input, makes the spheres r2SCAN
//! (`mandacaru_paw::meta_sphere`), in the energy, the analytic force, float32 arithmetic and the
//! spinor route; every functional that is not a meta-GGA reads the records as they are, bit for
//! bit. Needs `MANDACARU_PAW_PATH`.
use crate::paw_forces_support;
use crate::paw_molecular_support;

use mandacaru_math::Context;
use mandacaru_molecular::{paw::Arrays, MolecularIntegrals, ScfOptions};
use paw_forces_support::synthetic::{energy_derivative, options, solve, Method};
use paw_molecular_support::{analytic_shells, dataset, molecule_float32_with, molecule_with, CELL};
use serde_json::{json, Value};

/// H2 of `set` (the record of hydrogen) at bond length `bond` (Bohr), with the calculation's
/// functional named in the input when `functional` is `Some`.
fn h2(
    ctx: &Context,
    set: &str,
    bond: f64,
    functional: Option<&str>,
    spinor: bool,
) -> MolecularIntegrals {
    let record = dataset::read(ctx, set, "H");
    let mut arrays = Arrays::new();
    let species = dataset::record_species(ctx, &mut arrays, &record, "s0.");
    let positions = [[0., 0., -0.5 * bond], [0., 0., 0.5 * bond]];
    let mut extra: Vec<(&str, Value)> = Vec::new();
    if let Some(name) = functional {
        extra.push(("functional", json!(name)));
    }
    if spinor {
        extra.push(("spin_orbit", json!(true)));
    }
    molecule_with(
        ctx,
        &[1, 1],
        &positions,
        CELL,
        0.5,
        (vec![species], vec![0, 0], arrays),
        "raw",
        &analytic_shells(&[0, 1]),
        &extra,
    )
}

fn energy(integrals: &MolecularIntegrals, functional: &'static str) -> f64 {
    solve(integrals, Method::Ks(functional), [1, 1]).electronic_energy
}

/// An r2SCAN run on a PBE record now has r2SCAN spheres: its energy moves from the one with the
/// record's PBE spheres, by the sphere terms (mHa on hydrogen), and the answer is repeatable.
#[test]
fn an_r2scan_run_on_a_pbe_record_has_r2scan_spheres() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let pbe_spheres = energy(&h2(&ctx, "pbe-sr", 1.4, None, false), "r2scan");
        let r2scan_spheres = energy(&h2(&ctx, "pbe-sr", 1.4, Some("r2scan"), false), "r2scan");
        let again = energy(&h2(&ctx, "pbe-sr", 1.4, Some("r2scan"), false), "r2scan");
        println!(
            "H2 r2SCAN: PBE spheres {pbe_spheres:.9} Ha, r2SCAN spheres {r2scan_spheres:.9} Ha"
        );
        assert_eq!(r2scan_spheres.to_bits(), again.to_bits());
        let moved = (r2scan_spheres - pbe_spheres).abs();
        assert!(
            moved > 1e-5,
            "the spheres did not change the energy: {moved:e}"
        );
        assert!(moved < 0.5, "an implausible sphere change: {moved:e} Ha");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The functionals that are not meta-GGAs read the records as they are: naming them in the input
/// changes no bit of the LDA, PBE or HSE06 energy (and the other route, naming nothing, is the one
/// every earlier run took).
#[test]
fn a_functional_that_is_not_a_meta_gga_reads_the_record_as_it_is() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        for functional in ["lda", "pbe", "hse06"] {
            let named = h2(&ctx, "pbe-sr", 1.4, Some(functional), false);
            let silent = h2(&ctx, "pbe-sr", 1.4, None, false);
            let (a, b) = (energy(&named, functional), energy(&silent, functional));
            assert_eq!(a.to_bits(), b.to_bits(), "{functional}: {a} against {b}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A compressed r2SCAN bond is pushed apart, the forces on the two atoms are opposite, and the
/// analytic force is the slope of the total energy (the one derivative check of this file, the
/// Richardson difference of reconverged energies of the same grid).
#[test]
fn the_r2scan_force_of_a_compressed_bond_restores_it_and_is_the_slope_of_the_energy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = h2(&ctx, "pbe-sr", 1.0, Some("r2scan"), false);
        let state = solve(&base, Method::Ks("r2scan"), [1, 1]);
        let gradient = base.gradient(&state).unwrap();
        let g = gradient.total.as_slice();
        println!("compressed H2 r2SCAN gradient: {g:?}");
        // The gradient is dE/dR: negative on the atom at +z, which moves outward when released.
        assert!(g[5] < -1e-2, "the bond is not pushed apart: {g:?}");
        assert!(g[2] > 1e-2, "the bond is not pushed apart: {g:?}");
        assert!((g[2] + g[5]).abs() < 1e-3 * g[2].abs().max(1.), "{g:?}");
        let slope = energy_derivative(&base, Method::Ks("r2scan"), [1, 1], 1, 2);
        println!(
            "analytic {:.8} Ha/Bohr, slope of the energy {slope:.8}",
            g[5]
        );
        assert!((g[5] - slope).abs() < 2e-4, "{} against {slope}", g[5]);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The float32 molecule runs the r2SCAN spheres in float32 arithmetic (the sphere terms are
/// float64 data of the setup, as for every PAW term): its energy follows the float64 one.
#[test]
fn a_float32_r2scan_molecule_runs_the_r2scan_spheres() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let wide = h2(&ctx, "pbe-sr", 1.4, Some("r2scan"), false);
        let e64 = energy(&wide, "r2scan");
        let plain = energy(&h2(&ctx, "pbe-sr", 1.4, None, false), "r2scan");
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
            &[("functional", json!("r2scan"))],
        );
        let mut o: ScfOptions = options();
        o.tolerance = 1e-6;
        let state = narrow.kohn_sham("r2scan", [1, 1], false, &o).unwrap();
        assert!(state.converged);
        let e32 = f64::from(state.electronic_energy);
        println!("float32 {e32:.7}, float64 {e64:.9}, float64 with PBE spheres {plain:.9}");
        assert!((e32 - e64).abs() < 5e-4, "{e32} against {e64}");
        // The float32 energy sits on the r2SCAN spheres' side of the sphere change, not the PBE one.
        assert!((e32 - e64).abs() < (e64 - plain).abs() || (e64 - plain).abs() < 5e-4);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The spinor route (the fully relativistic `pbe-fr` record, `spin_orbit` in the input) reads the
/// same r2SCAN spheres: its energy moves from the PBE-sphere value, and its force is finite and
/// opposite on the two atoms.
#[test]
fn a_spinor_r2scan_molecule_on_a_fully_relativistic_record_has_r2scan_spheres() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let mut o = options();
        o.tolerance = 1e-9;
        let run = |functional: Option<&str>| {
            let base = h2(&ctx, "pbe-fr", 1.2, functional, true);
            let state = base.spinor_kohn_sham("r2scan", 2, &o).unwrap();
            assert!(state.converged);
            let g = base.gradient(&state).unwrap().total.as_slice().to_vec();
            (state.electronic_energy, g)
        };
        let (plain, _) = run(None);
        let (e, g) = run(Some("r2scan"));
        println!("spinor H2 r2SCAN: PBE spheres {plain:.9}, r2SCAN spheres {e:.9}, gradient {g:?}");
        assert!(
            (e - plain).abs() > 1e-5,
            "the spheres did not change the spinor energy"
        );
        assert!(g.iter().all(|v| v.is_finite()));
        assert!(
            g[5] < 0. && g[2] > 0. && (g[2] + g[5]).abs() < 1e-3,
            "{g:?}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
