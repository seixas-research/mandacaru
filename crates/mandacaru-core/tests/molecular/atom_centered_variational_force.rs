//! The analytic force of a variational state (VQE and ADAPT-VQE) on the all-electron
//! numerical-orbital basis (`NAO-AE`): the one-body and Coulomb-form densities of the relaxed
//! state differentiated on the atom-centered grid. A compressed hydrogen molecule is pushed
//! apart with no net force, and a stretched lithium hydride bond is pulled together.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::MolecularIntegrals;
use mandacaru_quantum::ModelProblem;
use mandacaru_quantum::{response, SolveOptions};

fn integrals(ctx: &Context, numbers: &[u8], positions: &[[f64; 3]]) -> MolecularIntegrals {
    let geometry = Geometry::new(
        numbers.to_vec(),
        positions.to_vec(),
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":1500,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#;
    MolecularIntegrals::new(ctx, geometry, grid, spec, "spectral", None).unwrap()
}

/// The ADAPT-VQE energy and analytic gradient (Hartree per Bohr) of the molecule.
fn adapt(numbers: &[u8], positions: &[[f64; 3]], electrons: [usize; 2]) -> (f64, Vec<f64>) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = integrals(&ctx, numbers, positions);
    let name = if electrons[0] == electrons[1] {
        "rhf"
    } else {
        "uhf"
    };
    let reference = integrals
        .mean_field(name, electrons, &Default::default())
        .unwrap();
    let model = reference.model(&integrals).unwrap();
    let problem = model
        .problem(&ctx, "parity_reduced", true, false, true)
        .unwrap();
    let solved = problem
        .solve(
            &SolveOptions {
                adapt: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let gradient = response::gradient(
        &integrals,
        &reference,
        &model,
        &problem,
        solved.state.as_slice(),
        &response::Options::default(),
    )
    .unwrap();
    (solved.energy, gradient.gradient.as_slice().to_vec())
}

#[test]
fn the_force_of_a_compressed_hydrogen_molecule_pushes_the_atoms_apart_with_no_net_force() {
    let (_, g) = adapt(&[1, 1], &[[7., 7., 6.4], [7., 7., 7.6]], [1, 1]);
    // dE/dz of the upper atom is negative: the energy falls as it moves away.
    assert!(g[5] < -0.05, "{g:?}");
    assert!(g
        .iter()
        .enumerate()
        .all(|(i, v)| i % 3 == 2 || v.abs() < 1e-6));
    assert!((g[2] + g[5]).abs() < 1e-4, "{g:?}");
}

#[test]
fn a_stretched_lithium_hydride_bond_is_pulled_together() {
    let (_, g) = adapt(&[3, 1], &[[7., 7., 6.], [7., 7., 10.]], [2, 2]);
    // The upper (hydrogen) atom feels a positive dE/dz: the energy rises as the bond stretches.
    assert!(g[5] > 0.005, "{g:?}");
    assert!((g[2] + g[5]).abs() < 1e-4, "{g:?}");
}

#[test]
fn a_compressed_open_shell_hydrogen_molecular_ion_is_pushed_apart() {
    let (_, g) = adapt(&[1, 1], &[[7., 7., 6.3], [7., 7., 7.7]], [1, 0]);
    assert!(g[5] < -0.02, "{g:?}");
    assert!((g[2] + g[5]).abs() < 1e-4, "{g:?}");
}
