//! The float64 driver's Hartree-Fock states on water, as the bit patterns of their energy,
//! levels and densities: the numbers the float32 work must leave exactly as they were
//! (restricted and spinor determinants, and the restricted one projected onto its point group).
//! Recorded on the tree of 2026-12-07 before the float32 work (PX-1.2 included: its Hermitian
//! eigensolver moved the digits of the release `v26.12.6` on purpose), built from a copy of that
//! tree; the working tree gives the same digits. The same tree gives the digests
//! `813a3c4bd50685e5` (HAO H8 RHF, LDA, PBE) and `ed7fced2f99f6cfc` (HAO H7 UHF, LDA, PBE) of
//! `molecular_layout`, which the working tree reproduces as well.
//!
//! The unrestricted state of this water is not pinned: its two starts reach two states 3.4 mHa
//! apart, and a perturbation of 1e-15 Hartree of the core Hamiltonian decides which one wins
//! (measured at the release), so no digest of it outlasts the rounding of an eigensolver.
use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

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

fn digest(method: &str, particles: [usize; 2], symmetrize: bool) -> String {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let found = {
        let geometry = water();
        let grid =
            SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
        let integrals = MolecularIntegrals::new(
            &ctx,
            geometry,
            grid,
            r#"{"name":"HAO"}"#,
            "spectral",
            None,
            Precision::Float64,
        )
        .unwrap();
        let options = ScfOptions {
            symmetrize,
            ..Default::default()
        };
        let state = integrals.mean_field(method, particles, &options).unwrap();
        let sum = |values: &mut dyn Iterator<Item = f64>| values.fold(0., |a, v| a + v).to_bits();
        format!(
            "energy {:016x} converged {} iterations {} levels {:016x} density {:016x}",
            state.electronic_energy.to_bits(),
            state.converged,
            state.iterations.len(),
            sum(&mut state.energies.iter().flatten().copied()),
            sum(&mut state.densities.iter().flat_map(|d| d.iter().map(|v| v.re))),
        )
    };
    assert_eq!(ctx.memory_used(), 0);
    found
}

#[test]
fn the_float64_restricted_state_has_its_recorded_digest() {
    assert_eq!(
        digest("rhf", [5, 5], false),
        "energy c044bb0a67d6354c converged true iterations 33 \
         levels 3fe9e292a2fdaac8 density 4014b428572313c8"
    );
}

#[test]
fn the_float64_spinor_state_has_its_recorded_digest() {
    assert_eq!(
        digest("ghf", [5, 5], false),
        "energy c044d3d315bf69c8 converged true iterations 34 \
         levels 3ff47313cd8453be density 40211165a9a39da1"
    );
}

#[test]
fn the_float64_projected_state_has_its_recorded_digest() {
    assert_eq!(
        digest("rhf", [5, 5], true),
        "energy c044b511dea6eccd converged true iterations 9 \
         levels 3feef9bcdd59526c density 40114541f0801e67"
    );
}
