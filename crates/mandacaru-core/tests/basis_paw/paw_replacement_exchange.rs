//! The sphere's share of a screened hybrid's `hole(0) - PBE_x` replacement
//! (`screened_atom::screened_hybrid`): the grid carries it on the smooth density only, so the
//! all-electron side (minus the frozen core's own) is owed by the sphere, at weight one and
//! linearized about the reference atom.
//!
//! Reads the shipped library: `MANDACARU_PAW_PATH`; a missing one fails the tests.
use mandacaru_math::Context;
use mandacaru_paw::{
    onecenter::Basis,
    pair_tables::layout,
    record::PawDataset,
    screened_atom::{screened, screened_hybrid},
    species_tables::SpeciesTables,
};
use nalgebra::DMatrix;
use std::path::PathBuf;

const OMEGA: f64 = 0.11;
const HARTREE_EV: f64 = 27.211_386_245_988;

fn read(ctx: &Context, set: &str, symbol: &str) -> PawDataset {
    let root = std::env::var_os("MANDACARU_PAW_PATH")
        .filter(|v| !v.is_empty())
        .expect("MANDACARU_PAW_PATH is unset");
    let path = PathBuf::from(root).join(format!("{set}/{symbol}.parquet"));
    PawDataset::read(ctx, &path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The energy the hybrid gains from the replacement term at the reference atom, in eV: the change
/// of `-fraction (X0 - V.D0 + V.D0)` that `screened_hybrid` makes to `screened`.
fn replacement_at_reference(ctx: &Context, symbol: &str, omega: f64, fraction: f64) -> f64 {
    let record = read(ctx, "pbe-sr", symbol);
    let tables = SpeciesTables::from_record(ctx, &record, Basis::Dual).unwrap();
    let view = tables.view();
    let projectors = layout(&view);
    let plain = screened(ctx, &view, &projectors, omega).unwrap();
    let hybrid = screened_hybrid(ctx, &view, &projectors, omega, fraction).unwrap();
    let d0 = DMatrix::from_fn(projectors.len(), projectors.len(), |a, b| {
        let (pa, pb) = (&projectors[a], &projectors[b]);
        if pa.channel == pb.channel && pa.m == pb.m {
            view.channels[pa.channel].reference[(pa.radial, pb.radial)]
        } else {
            0.
        }
    });
    let dot = |m: &DMatrix<f64>| m.component_mul(&d0).sum();
    -fraction * (hybrid.constant - plain.constant + dot(&(&hybrid.v - &plain.v))) * HARTREE_EV
}

#[test]
fn the_replacement_term_lowers_neon_and_leaves_beryllium_and_is_independent_of_the_fraction() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let ne = replacement_at_reference(&ctx, "Ne", OMEGA, 0.25);
    let ne_half = replacement_at_reference(&ctx, "Ne", OMEGA, 0.5);
    let be = replacement_at_reference(&ctx, "Be", OMEGA, 0.25);
    println!(
        "replacement at the reference atom: Ne {ne:.6} eV (f 0.5: {ne_half:.6}), Be {be:.6} eV"
    );
    // Neon's 2p shell makes it the large case (-0.28 eV on the dataset's radial grid), beryllium's
    // 2s^2 over a He-like core owes almost nothing.
    assert!(ne < -0.2 && ne > -0.4, "Ne {ne}");
    assert!(be.abs() < 0.01, "Be {be}");
    assert!(
        (ne - ne_half).abs() < 1e-9,
        "weight one, whatever the fraction"
    );
}

#[test]
fn the_replacement_term_is_absent_without_screening() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let record = read(&ctx, "pbe-sr", "Ne");
    let tables = SpeciesTables::from_record(&ctx, &record, Basis::Dual).unwrap();
    let view = tables.view();
    let projectors = layout(&view);
    let plain = screened(&ctx, &view, &projectors, 0.).unwrap();
    let hybrid = screened_hybrid(&ctx, &view, &projectors, 0., 0.25).unwrap();
    assert_eq!(plain.constant, hybrid.constant);
    assert_eq!(plain.v, hybrid.v);
    assert!(screened_hybrid(&ctx, &view, &projectors, OMEGA, 0.).is_err());
}

/// The record's species `symbol` (pbe-sr) as the plain and the hybrid atom (`fraction`), its
/// projector layout and the reference density matrix in that layout.
fn species_atoms(
    ctx: &Context,
    symbol: &str,
    fraction: f64,
) -> (
    mandacaru_paw::screened_atom::ScreenedAtom,
    mandacaru_paw::screened_atom::ScreenedAtom,
    DMatrix<f64>,
) {
    let record = read(ctx, "pbe-sr", symbol);
    let tables = SpeciesTables::from_record(ctx, &record, Basis::Dual).unwrap();
    let view = tables.view();
    let projectors = layout(&view);
    let plain = screened(ctx, &view, &projectors, OMEGA).unwrap();
    let hybrid = screened_hybrid(ctx, &view, &projectors, OMEGA, fraction).unwrap();
    let d0 = DMatrix::from_fn(projectors.len(), projectors.len(), |a, b| {
        let (pa, pb) = (&projectors[a], &projectors[b]);
        if pa.channel == pb.channel && pa.m == pb.m {
            view.channels[pa.channel].reference[(pa.radial, pb.radial)]
        } else {
            0.
        }
    });
    (plain, hybrid, d0)
}

#[test]
fn the_replacement_has_a_spin_remainder_that_vanishes_for_a_closed_shell() {
    // Exchange obeys the exact spin scaling, so the replacement owes the same remainder as the
    // short-range hole: zero, to the bit, when both spins hold the same density, and for one spin
    // the spin-scaling relation P(D, 0) = F[2 n] / 2 - F[n] of the combined functional.
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let fraction = 0.25;
    let (plain, hybrid, d0) = species_atoms(&ctx, "H", fraction);
    for scale in [0.3, 1.] {
        let d = &d0 * scale;
        let closed = hybrid.polarization.evaluate(&ctx, &d, &d).unwrap();
        assert_eq!(closed.energy, 0., "scale {scale}");
        assert!(closed.up.iter().chain(closed.down.iter()).all(|v| *v == 0.));
    }
    let zero = DMatrix::zeros(d0.nrows(), d0.ncols());
    let one = hybrid.polarization.evaluate(&ctx, &d0, &zero).unwrap();
    let two = hybrid.polarization.evaluate(&ctx, &d0, &d0).unwrap();
    let expected = 0.5 * two.unpolarized - one.unpolarized;
    assert!((one.energy - expected).abs() < 1e-13 * (1. + expected.abs()));
    // What the replacement adds to the hybrid's energy for one spin: `-fraction` times the
    // difference of the remainders.
    let short = plain.polarization.evaluate(&ctx, &d0, &zero).unwrap();
    let added = -fraction * (one.energy - short.energy);
    println!("H, one spin: remainder of the replacement {added:.6e} Ha");
    assert!(added.abs() > 1e-6, "the replacement has a spin remainder");
}

#[test]
fn the_replacements_spin_remainder_has_the_derivative_of_its_energy_as_its_potentials() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let (_, hybrid, d0) = species_atoms(&ctx, "H", 0.25);
    let p = d0.nrows();
    let weights = |seed: f64| {
        DMatrix::from_fn(p, p, |a, b| {
            let (i, j) = (a.min(b) as f64, a.max(b) as f64);
            d0[(a, b)] * (0.5 + (seed * (3. * i + 7. * j + 1.)).sin())
        })
    };
    let (up, down) = (&d0 * 0.8, &d0 * 0.3);
    let (g_up, g_down) = (weights(0.37), weights(0.91));
    let at = |e: f64| {
        hybrid
            .polarization
            .evaluate(&ctx, &(&up + &g_up * e), &(&down + &g_down * e))
            .unwrap()
            .energy
    };
    let e = 1e-5;
    let numeric = (at(e) - at(-e)) / (2. * e);
    let terms = hybrid.polarization.evaluate(&ctx, &up, &down).unwrap();
    let dot = |m: &DMatrix<f64>, g: &DMatrix<f64>| m.component_mul(g).sum();
    let analytic = dot(&terms.up, &g_up) + dot(&terms.down, &g_down);
    println!("dP = {numeric:.9e} (central difference) against {analytic:.9e}");
    assert!(
        (numeric - analytic).abs() < 1e-7 * (1. + analytic.abs()),
        "{numeric} against {analytic}"
    );
}
