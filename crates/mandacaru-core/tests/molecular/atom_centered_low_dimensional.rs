//! Chains and layers of the periodic all-electron engine (`NAO` periodic along one or two
//! axes): the Coulomb interaction is truncated across the vacuum, so the energy does not depend on
//! the vacuum, a chain of far-apart molecules has the molecular energy, a polar layer does not see
//! its own images, and a compressed or stretched bond is pushed back.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::atom_centered::periodic::{
    driver::{run, solve, Problem},
    Options,
};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

const SPEC: &str = r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#;

/// Atoms in a box of edges `edges`, periodic along the axes marked in `periodic`, with `mesh`
/// k-points.
fn problem(
    numbers: &[u8],
    positions: Vec<[f64; 3]>,
    edges: [f64; 3],
    periodic: [bool; 3],
    mesh: [usize; 3],
) -> Problem {
    let [a, b, c] = edges;
    Problem {
        numbers: numbers.to_vec(),
        ghosts: vec![],
        positions,
        cell: [[a, 0., 0.], [0., b, 0.], [0., 0., c]],
        spec: SPEC.to_string(),
        options: Options {
            isolated: periodic.map(|p| !p),
            mesh,
            tolerance: 1e-9,
            ..Default::default()
        },
    }
}

fn h2(length: f64) -> Vec<[f64; 3]> {
    vec![[0., 0., 0.], [0., 0., length]]
}

/// A chain along z of H2 molecules of bond `length`, `period` apart.
fn chain(length: f64, period: f64, vacuum: f64) -> Problem {
    problem(
        &[1, 1],
        h2(length),
        [vacuum, vacuum, period],
        [false, false, true],
        [1, 1, 4],
    )
}

fn context() -> Context {
    Context::new(Some(2), 3 << 30).unwrap()
}

fn molecule_energy(ctx: &Context, numbers: &[u8], positions: Vec<[f64; 3]>) -> f64 {
    let box_size = 14.;
    let geometry = Geometry::new(
        numbers.to_vec(),
        positions,
        [[box_size, 0., 0.], [0., box_size, 0.], [0., 0., box_size]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let integrals = MolecularIntegrals::new(ctx, geometry, grid, SPEC, "spectral", None).unwrap();
    let state = integrals
        .kohn_sham(
            "lda",
            [1, 1],
            false,
            &ScfOptions {
                tolerance: 1e-9,
                ..Default::default()
            },
        )
        .unwrap();
    state.electronic_energy + integrals.nuclear
}

#[test]
fn a_chain_and_a_layer_of_far_apart_molecules_have_the_molecular_energy() {
    let ctx = context();
    let molecule = molecule_energy(&ctx, &[1, 1], h2(1.4));
    for periodic in [[false, false, true], [true, true, false]] {
        let p = problem(
            &[1, 1],
            h2(1.4),
            periodic.map(|p| if p { 16. } else { 8. }),
            periodic,
            [1, 1, 1],
        );
        let out = solve::<f64>(&ctx, &p).unwrap();
        println!(
            "periodic {periodic:?}: {:.8}, molecule {molecule:.8}",
            out.energy
        );
        assert!(out.converged);
        assert!((out.energy - molecule).abs() < 3e-4);
    }
}

#[test]
fn the_energy_of_a_chain_does_not_depend_on_its_vacuum() {
    let ctx = context();
    let energies: Vec<f64> = [8., 24.]
        .iter()
        .map(|&vacuum| {
            let out = solve::<f64>(&ctx, &chain(1.4, 5., vacuum)).unwrap();
            assert!(out.converged);
            out.energy
        })
        .collect();
    println!("chain energies {energies:?}");
    assert!((energies[0] - energies[1]).abs() < 1e-7);
}

#[test]
fn a_polar_layer_does_not_interact_with_its_images_across_the_vacuum() {
    let ctx = context();
    // LiH standing on the layer: a net dipole along the vacuum direction.
    let layer = |vacuum: f64, periodic: [bool; 3]| {
        let p = problem(
            &[3, 1],
            vec![[0., 0., 0.], [0., 0., 3.0]],
            [7., 7., vacuum],
            periodic,
            [1, 1, 1],
        );
        let out = solve::<f64>(&ctx, &p).unwrap();
        assert!(out.converged);
        out.energy
    };
    let truncated = [12., 20.].map(|v| layer(v, [true, true, false]));
    let images = [12., 20.].map(|v| layer(v, [true; 3]));
    println!("layer {truncated:?}, three-dimensional {images:?}");
    assert!((truncated[0] - truncated[1]).abs() < 1e-7);
    // The fully periodic cell holds a stack of dipoles, whose energy follows the spacing.
    assert!((images[0] - images[1]).abs() > 100. * (truncated[0] - truncated[1]).abs());
}

#[test]
fn a_compressed_and_a_stretched_bond_of_a_chain_are_pushed_back() {
    let ctx = context();
    for (length, outward) in [(1.0, true), (2.0, false)] {
        let (out, derivatives) = run::<f64>(&ctx, &chain(length, 6., 9.), true, true).unwrap();
        let d = derivatives.unwrap();
        println!(
            "length {length}: energy {:.8}, forces {:?}, stress {:?}",
            out.energy, d.forces, d.stress
        );
        assert!(out.converged);
        assert_eq!(d.forces[1][2] > 0., outward);
        assert!((d.forces[0][2] + d.forces[1][2]).abs() < 1e-5);
        assert!(d
            .forces
            .iter()
            .all(|f| f[0].abs() < 1e-5 && f[1].abs() < 1e-5));
        // Stress only along the periodic direction.
        for i in 0..3 {
            for j in 0..3 {
                assert!((i, j) == (2, 2) || d.stress[i][j] == 0.);
            }
        }
    }
}

#[test]
fn a_compressed_bond_of_a_layer_is_pushed_back() {
    let ctx = context();
    let p = problem(
        &[1, 1],
        vec![[0., 0., 0.], [1.0, 0., 0.]],
        [6., 6., 9.],
        [true, true, false],
        [2, 2, 1],
    );
    let (out, derivatives) = run::<f64>(&ctx, &p, true, true).unwrap();
    let d = derivatives.unwrap();
    println!(
        "energy {:.8}, forces {:?}, stress {:?}",
        out.energy, d.forces, d.stress
    );
    assert!(out.converged);
    assert!(d.forces[0][0] < 0. && d.forces[1][0] > 0.);
    assert!((0..3).all(|i| d.stress[i][2] == 0. && d.stress[2][i] == 0.));
}

#[test]
fn a_spinor_chain_and_a_float32_chain_follow_the_collinear_float64_chain() {
    let ctx = context();
    let p = chain(1.2, 6., 9.);
    let (reference, derivatives) = run::<f64>(&ctx, &p, true, false).unwrap();
    let forces = derivatives.unwrap().forces;

    let mut spinor = p.clone();
    spinor.options.spinor = true;
    let (out, derivatives) = run::<f64>(&ctx, &spinor, true, false).unwrap();
    let spinor_forces = derivatives.unwrap().forces;
    println!(
        "collinear {:.8} {forces:?}, spinor {:.8} {spinor_forces:?}",
        reference.energy, out.energy
    );
    assert!(out.converged);
    assert!((out.energy - reference.energy).abs() < 1e-6);
    assert!((spinor_forces[1][2] - forces[1][2]).abs() < 1e-5);

    let mut single = p;
    single.options.tolerance = 1e-5;
    let (out, derivatives) = run::<f32>(&ctx, &single, true, false).unwrap();
    let single_forces = derivatives.unwrap().forces;
    println!("float32 {:.8} {single_forces:?}", out.energy);
    assert!(out.converged);
    assert!((out.energy - reference.energy).abs() < 2e-3);
    assert!((single_forces[1][2] - forces[1][2]).abs() < 5e-3);
}

#[test]
fn an_hse06_chain_does_not_depend_on_its_vacuum() {
    let ctx = context();
    let energies = [8., 16.].map(|vacuum| {
        let mut p = chain(1.4, 6., vacuum);
        p.options.functional = "hse06".into();
        // A tightly confined basis keeps the lattice sums short.
        p.spec = p.spec.replace(
            r#""onset":4.0,"width":2.0,"wall_radius":6.0"#,
            r#""onset":2.5,"width":1.0,"wall_radius":3.5"#,
        );
        // Gamma alone: the screened exchange of the pair potentials is the cost of this test.
        p.options.mesh = [1, 1, 1];
        let out = solve::<f64>(&ctx, &p).unwrap();
        println!(
            "energy {:.8} exchange {:.8}",
            out.energy, out.exact_exchange
        );
        assert!(out.converged);
        out.energy
    });
    assert!((energies[0] - energies[1]).abs() < 1e-7);
}

#[test]
fn a_chain_refuses_k_points_across_its_vacuum() {
    let ctx = context();
    let mut p = chain(1.4, 6., 9.);
    p.options.mesh = [2, 1, 4];
    let error = solve::<f64>(&ctx, &p).unwrap_err();
    assert!(error.to_string().contains("one k-point"), "{error}");
}
