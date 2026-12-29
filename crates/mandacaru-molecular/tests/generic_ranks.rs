//! The generic driver on a group of simulated ranks (`MolecularIntegrals::<f32>::cholesky_on` and
//! `mean_field_on`): the Hartree-Fock SCF of water in float32 on the Cholesky vectors
//! split across 1, 2 and 3 ranks gives the single process's state bit for bit, and the vectors
//! are the float32 ones (the factorization is not refused for its precision).
use mandacaru_basis::Basis;
use mandacaru_communications::{InProcess, Ranks, Transport};
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{real::MolecularReal, MolecularIntegrals, ScfOptions};

const BOHR: f64 = 0.529177210903;
/// One contracted Gaussian per occupied shell.
const BASIS: &str = r#"{"name":"gaussian","recipe":{"core":[3],"valence":[3],"tight":[],"polarization":[],"polarization_h":[],"diffuse":[],"diffuse_h":[]}}"#;

/// Water (Angstrom) in a 8 Angstrom cell on a 0.4 Angstrom grid.
fn integrals<R: MolecularReal>(ctx: &Context) -> MolecularIntegrals<R> {
    let geometry = Geometry::new(
        vec![8, 1, 1],
        vec![[4., 4., 4.], [4.757, 4., 4.586], [3.243, 4., 4.586]],
        [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.4 / BOHR; 3], false, false).unwrap();
    let basis = Basis::build(ctx, &geometry, BASIS).unwrap();
    let samples = basis.sample(ctx, &grid, R::precision()).unwrap();
    MolecularIntegrals::<R>::build(ctx, (geometry, grid, basis), samples, ("spectral", None))
        .unwrap()
}

fn bits(energy: f32, levels: &[f32]) -> Vec<u32> {
    std::iter::once(energy)
        .chain(levels.iter().copied())
        .map(f32::to_bits)
        .collect()
}

#[test]
fn a_float32_scf_on_ranks_is_the_single_process_one_bit_for_bit() {
    let options = ScfOptions {
        tolerance: 1e-5,
        max_iterations: 60,
        ..Default::default()
    };
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let reference = {
        let single = integrals::<f32>(&ctx)
            .mean_field("rhf", [4, 4], &options)
            .unwrap();
        assert!(single.converged);
        bits(single.electronic_energy, &single.energies[0])
    };
    for size in 1..=3 {
        let group = InProcess::new(size, 1 << 30)
            .unwrap()
            .with_ranks_per_node(1)
            .unwrap();
        let runs = group
            .run(|rank| {
                let integrals = integrals::<f32>(rank.context());
                let shared = integrals.cholesky_on(Ranks::on(rank))?;
                let state =
                    integrals.mean_field_on(&shared, Ranks::on(rank), "rhf", [4, 4], &options)?;
                Ok(bits(state.electronic_energy, &state.energies[0]))
            })
            .unwrap();
        for (rank, found) in runs.iter().enumerate() {
            assert_eq!(found, &reference, "{size} ranks, rank {rank}");
        }
    }
}
