//! Analytic PAW-LCAO forces on molecules of the shipped dataset library: water
//! (partial core of oxygen, a p shell with d polarization), lithium hydride (the
//! closed-1s core exchange of lithium) and the OH radical (an open shell).
//!
//! The references are the retired fixed-density Richardson difference
//! (`fixed_density_derivative`), the per-term oracles at fixed atomic-orbital
//! density, and reconverged total energies. The library is
//! `$MANDACARU_PAW_PATH`; a missing one FAILS the test.
mod paw_forces_support;
mod paw_molecular_support;

use mandacaru_math::Context;
use mandacaru_molecular::{paw::Arrays, MolecularIntegrals, ScfOptions};
use paw_molecular_support::{analytic_shells, dataset, molecule};

const LIH: [[f64; 3]; 2] = [[0.04, -0.06, -0.08], [0.09, 0.03, 3.07]];

fn build(
    ctx: &Context,
    set: &str,
    elements: &[&str],
    numbers: &[u8],
    positions: &[[f64; 3]],
    shells: &[usize],
) -> MolecularIntegrals {
    build_on(ctx, set, elements, numbers, positions, shells, 0.5)
}
fn build_on(
    ctx: &Context,
    set: &str,
    elements: &[&str],
    numbers: &[u8],
    positions: &[[f64; 3]],
    shells: &[usize],
    spacing: f64,
) -> MolecularIntegrals {
    let mut arrays = Arrays::new();
    let mut species = Vec::new();
    let mut atoms = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    for element in elements {
        let index = seen.iter().position(|s| s == element).unwrap_or_else(|| {
            let data = dataset::read(ctx, set, element);
            species.push(dataset::species(ctx, &mut arrays, &data));
            seen.push(element);
            seen.len() - 1
        });
        atoms.push(index);
    }
    molecule(
        ctx,
        numbers,
        positions,
        12.,
        spacing,
        (species, atoms, arrays),
        "raw",
        &analytic_shells(shells),
    )
}
fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-10,
        max_iterations: 400,
        ..Default::default()
    }
}

/// Neutral lithium hydride (one valence electron per atom, `[1, 1]`) is the ground state the
/// `[2, 2]` gate above is not (that is LiH with charge -2). Measured 2026-11-15 (`pbe-sr`, 3 threads): the
/// HSE06 SCF converges to 1e-12 in 11 iterations and to 1e-10 in 9, on this geometry and on
/// every displacement of the excited-state gates, restricted and unrestricted. The iteration
/// cap here is what a regression (stagnating DIIS, a hybrid Fock that is not the derivative of
/// its energy) would hit, in a minute instead of the half hour of the 400-iteration budget of
/// `options` (every start, its level-shifted retry and the annealing run that long).
#[test]
fn neutral_lithium_hydride_hse06_converges_in_a_few_iterations() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let lih = build(&ctx, "pbe-sr", &["Li", "H"], &[3, 1], &LIH, &[0, 1]);
        let capped = ScfOptions {
            tolerance: 1e-12,
            max_iterations: 30,
            ..options()
        };
        let state = lih.kohn_sham("hse06", [1, 1], false, &capped).unwrap();
        assert!(state.converged, "{} iterations", state.iterations.len());
        assert!(state.aufbau_inversion.is_none());
    }
    assert_eq!(ctx.memory_used(), 0);
}
