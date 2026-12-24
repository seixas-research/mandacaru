//! Ghost atoms of the all-electron numerical-orbital basis (`NAO-AE`): an atom that carries its
//! element's basis functions and its atom-centered grid but no nucleus, no electrons and no
//! relativistic potential. A ghost lowers a neighbor's energy by the basis-set superposition
//! error only when it is close, and its force is the Pulay force of its functions.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

/// The integrals of `numbers` at `positions` with the atoms in `ghosts` as ghosts; `scalar`
/// selects the scalar-relativistic (ZORA) basis.
fn integrals(
    ctx: &Context,
    numbers: &[u8],
    positions: &[[f64; 3]],
    ghosts: &[usize],
    scalar: bool,
) -> MolecularIntegrals {
    let geometry = Geometry::new(
        numbers.to_vec(),
        positions.to_vec(),
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let flags = (0..numbers.len()).map(|a| ghosts.contains(&a)).collect();
    let geometry = geometry.with_ghosts(flags).unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let relativity = if scalar { "scalar" } else { "none" };
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"{relativity}"}}"#
    );
    MolecularIntegrals::new(ctx, geometry, grid, &spec, "spectral", None).unwrap()
}

/// The total energy and the gradient of one hydrogen atom (electron in the first atom) with a
/// hydrogen ghost at `positions[1]`.
fn solve(ctx: &Context, positions: &[[f64; 3]], ghost: bool, scalar: bool) -> (f64, Vec<f64>) {
    let numbers = if ghost { vec![1, 1] } else { vec![1] };
    let ghosts: &[usize] = if ghost { &[1] } else { &[] };
    let integrals = integrals(ctx, &numbers, positions, ghosts, scalar);
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    assert_eq!(integrals.neutral_electrons(), 1);
    let state = integrals.kohn_sham("lda", [1, 0], true, &options).unwrap();
    assert!(state.converged);
    let gradient = integrals
        .gradient(&state)
        .unwrap()
        .total
        .as_slice()
        .to_vec();
    (state.electronic_energy + integrals.nuclear, gradient)
}

#[test]
fn a_nearby_ghost_lowers_the_hydrogen_energy_and_a_far_one_does_not() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (alone, _) = solve(&ctx, &[[7., 7., 7.]], false, false);
    let (shifted, _) = solve(&ctx, &[[7., 7., 3.]], false, false);
    println!("alone shifted {shifted:.8}");
    let (near, _) = solve(&ctx, &[[7., 7., 7.], [7., 7., 8.8]], true, false);
    let (far, _) = solve(&ctx, &[[7., 7., 0.5], [7., 7., 14.]], true, false);
    println!("alone {alone:.8} near ghost {near:.8} far ghost {far:.8}");
    let bsse = alone - near;
    assert!(bsse > 5e-4 && bsse < 5e-2, "bsse {bsse:e}");
    // A far ghost only shares the partition of space (level 0 quadrature of the tail: 5e-5 Ha).
    assert!(
        (far - alone).abs() < 1e-4 && (far - alone).abs() < 0.2 * bsse,
        "far ghost {:e}",
        far - alone
    );
}

#[test]
fn the_force_on_a_ghost_follows_a_central_difference() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    for scalar in [false, true] {
        let at = |dz: f64| [[7., 7., 7.], [7., 7., 8.8 + dz]];
        let (_, gradient) = solve(&ctx, &at(0.), true, scalar);
        let step = 0.004;
        let fd = (solve(&ctx, &at(step), true, scalar).0 - solve(&ctx, &at(-step), true, scalar).0)
            / (2. * step);
        let a = gradient[5];
        println!("scalar {scalar}: ghost analytic {a:.8} difference {fd:.8}");
        assert!(a.abs() > 1e-5, "the ghost feels no force: {a:e}");
        assert!((a - fd).abs() < 1e-5, "scalar {scalar}: {a:e} vs {fd:e}");
        // The ghost's force is the atom's reaction: the pair is translation invariant.
        assert!((gradient[2] + gradient[5]).abs() < 1e-6, "{gradient:?}");
    }
}
