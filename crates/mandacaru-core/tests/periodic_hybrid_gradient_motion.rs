//! The explicit terms of the hybrid crystal force on a DISPLACED crystal (HX-1): the basis
//! functions of the grid pair, the compensation phase, and the projection response chained
//! through the ownership identity of CF-2 (`dC_X = P_X G_C - G_C Q_X`), against central
//! differences of the production energy `Crystal::hybrid_exchange` of crystals rebuilt at the
//! moved geometry (`periodic_hybrid_gradient_motion_support`), and the negative controls of the
//! chain. Si, 2 atoms, SZ, Gamma, 10^3 grid, atom 1 off its site. The occupied coefficients are
//! held fixed (the fixed-state derivative). Needs `MANDACARU_PAW_PATH`.
mod periodic_hybrid_gradient_motion_support;
mod periodic_hybrid_gradient_support;
mod periodic_screened_augmentation_support;
mod setup_gradients_support;
mod setup_pulay_support;
mod setup_shells_support;
mod setup_support;

use periodic_hybrid_gradient_motion_support::*;
use periodic_hybrid_gradient_support::*;
use periodic_screened_augmentation_support::GB;

#[test]
fn the_rust_setup_reproduces_the_snapshots_samples_and_projections() {
    let si = Si::new();
    let (psi, c) = si.arrays(&si.ideal);
    let crystal = &si.rig.crystal;
    let point = &crystal.points[0];
    let stored = point.psi.read(&crystal.context).unwrap();
    let gap = psi
        .iter()
        .zip(stored.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0., f64::max);
    let c_gap = (&c - &point.projections)
        .iter()
        .map(|z| z.norm())
        .fold(0., f64::max);
    let rebuilt = si.crystal(&si.ideal);
    let e0 = full_energy(&si.rig, GB);
    let e1 = rebuilt.hybrid_exchange(&si.rig.d, GB).unwrap().energy;
    println!(
        "samples {gap:.2e}, projections {c_gap:.2e}, energy {e0:.12e} rebuilt {e1:.12e} ({:.1e})",
        (e0 - e1).abs()
    );
    assert!(gap < 1e-10 && c_gap < 1e-10, "{gap:e} {c_gap:e}");
    assert!((e0 - e1).abs() < 1e-9, "{:e}", (e0 - e1).abs());
}
