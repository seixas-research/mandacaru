//! A float32 molecule on a group of ranks: its Cholesky vectors are split and its Hartree-Fock
//! runs in float32, with the bits of one process.
use crate::molecular_ranks_support::{group, scf};
use mandacaru_communications::{Ranks, Transport};
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MeanField, MolecularIntegrals};

const BOHR: f64 = 0.529177210903;

/// A bent H4 chain with two Gaussian shells per atom on a 0.5 Angstrom grid.
fn chain(ctx: &Context) -> MolecularIntegrals<f32> {
    let positions: Vec<[f64; 3]> = (0..4)
        .map(|i| [3.5 + 0.3 * (i % 2) as f64, 3.5, 2.2 + 0.9 * i as f64])
        .collect();
    let geometry = Geometry::new(
        vec![1; 4],
        positions,
        [[7., 0., 0.], [0., 7., 0.], [0., 0., 7.1]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.5 / BOHR; 3], false, false).unwrap();
    MolecularIntegrals::<f32>::new_in(
        ctx,
        geometry,
        grid,
        crate::basis_specs::gto_hydrogen(1),
        "spectral",
        None,
    )
    .unwrap()
}

/// The bits of every float32 number of a converged state.
fn bits(state: &MeanField<f32>) -> Vec<u32> {
    assert!(state.converged);
    let mut out = vec![state.electronic_energy, state.reference_energy];
    for levels in &state.energies {
        out.extend(levels);
    }
    for c in &state.coefficients {
        out.extend(c.iter().flat_map(|v| [v.re, v.im]));
    }
    out.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn two_ranks_of_a_float32_molecule_end_with_the_bits_of_one_process() {
    // A float32 SCF settles at its own noise floor, not at the float64 tolerance of `scf`.
    let mut options = scf();
    options.tolerance = 1e-6;
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let alone = chain(&ctx).mean_field("rhf", [2, 2], &options).unwrap();
    let runs = group(2)
        .run(|rank| {
            let integrals = chain(rank.context());
            let shared = integrals.cholesky_on(Ranks::on(rank))?;
            integrals.mean_field_on(&shared, Ranks::on(rank), "rhf", [2, 2], &options)
        })
        .unwrap();
    for state in &runs {
        assert_eq!(bits(state), bits(&alone));
    }
}
