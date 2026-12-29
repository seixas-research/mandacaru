//! The float64 driver's Hartree-Fock states on water: the restricted and the spinor determinant,
//! and the restricted one projected onto its point group. Each is reproducible to the bit, the
//! spinor determinant (whose set holds the restricted one) is no higher than the restricted one,
//! and the projected one is no lower than the spinor minimum.
//!
//! The unrestricted state of this water is not checked: its two starts reach two states a few mHa
//! apart, and a perturbation of 1e-15 Hartree of the core Hamiltonian decides which one wins.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

/// One contracted Gaussian per occupied shell.
const BASIS: &str = r#"{"name":"gaussian","recipe":{"core":[3],"valence":[3],"tight":[],"polarization":[],"polarization_h":[],"diffuse":[],"diffuse_h":[]}}"#;

/// A water molecule (Angstrom) in a 8 Angstrom cell, its twofold axis along z through the oxygen
/// at the middle of the cell, on a grid of 0.4 Angstrom.
fn water() -> Geometry {
    Geometry::new(
        vec![8, 1, 1],
        vec![[4., 4., 4.], [4.757, 4., 4.586], [3.243, 4., 4.586]],
        [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap()
}

/// The converged energy and the bits of the state.
fn solve(method: &str, particles: [usize; 2], symmetrize: bool) -> (f64, Vec<u64>) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let found = {
        let geometry = water();
        let grid =
            SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
        let integrals =
            MolecularIntegrals::new(&ctx, geometry, grid, BASIS, "spectral", None).unwrap();
        let options = ScfOptions {
            symmetrize,
            ..Default::default()
        };
        let state = integrals.mean_field(method, particles, &options).unwrap();
        assert!(state.converged, "{method} symmetrize {symmetrize}");
        let bits = std::iter::once(state.electronic_energy)
            .chain(state.energies.iter().flatten().copied())
            .chain(state.densities.iter().flat_map(|d| d.iter().map(|v| v.re)))
            .map(f64::to_bits)
            .collect();
        (state.electronic_energy, bits)
    };
    assert_eq!(ctx.memory_used(), 0);
    found
}

/// Two solves of the same problem give the same bits.
fn reproducible(method: &str, symmetrize: bool) -> f64 {
    let (energy, first) = solve(method, [5, 5], symmetrize);
    let (_, second) = solve(method, [5, 5], symmetrize);
    assert_eq!(first, second, "{method} symmetrize {symmetrize}");
    energy
}

#[test]
fn the_float64_restricted_and_spinor_states_are_reproducible_and_ordered() {
    let restricted = reproducible("rhf", false);
    let spinor = reproducible("ghf", false);
    assert!(spinor <= restricted + 1e-8, "{spinor} above {restricted}");
}

#[test]
fn the_float64_projected_state_is_reproducible_and_above_the_spinor_minimum() {
    let projected = reproducible("rhf", true);
    let spinor = reproducible("ghf", false);
    assert!(projected >= spinor - 1e-8, "{projected} below {spinor}");
}
