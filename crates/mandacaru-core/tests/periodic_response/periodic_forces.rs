//! The analytic force of a simple crystal makes sense: one SCF and one force call, no finite
//! differences. Diamond silicon (SZ, Gamma only, coarse grid) with the second atom moved toward
//! the first: the compressed bond must push the atoms apart. Needs `MANDACARU_PAW_PATH`.
use crate::setup_shells_support;

use mandacaru_periodic::{
    response, setup::parse::create_setup, setup::parse::AtomSpec, setup::parse::SetupInput,
    solver::Options,
};
use nalgebra::Matrix3;
use setup_shells_support::*;
use std::sync::Arc;

/// The forces (Ha/Bohr) of diamond silicon with the second atom moved 0.18 Bohr along -[111].
fn silicon_forces(library: &str, functional: &str, spin: bool, spinor: bool) -> Vec<[f64; 3]> {
    let ctx = context();
    let path = std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap())
        .join(library)
        .join("Si.parquet");
    let digest = mandacaru_paw::digest::dataset_content_sha256(&ctx, &path).unwrap();
    let h = 5.13;
    let atom = |fractional: [f64; 3]| AtomSpec {
        species: 0,
        symbol: "Si".into(),
        fractional,
        moment: if spin { 0.2 } else { 0. },
    };
    // The first force of a crystal costs in proportion to the basis function images that reach an
    // atom's sphere (13.6 s of the 15.3 s of the LDA case at the default shift of 0.1 eV, a
    // reduced basis is cheaper by the cube of its reach); the test asks only for the sign of a
    // restoring force, which a compressed bond gives with any single-zeta basis.
    let input = SetupInput {
        mesh: None,
        recipes: Some(
            [(
                "Si".to_string(),
                serde_json::json!({
                    "zetas": 1,
                    "polarizations": 0,
                    "cutoff": "auto",
                    "energy_shift": 2.0,
                }),
            )]
            .into_iter()
            .collect(),
        ),
        projector_basis: "raw".into(),
        lattice: Matrix3::from_row_slice(&[0., h, h, h, 0., h, h, h, 0.]),
        grid_shape: [8, 8, 8],
        atoms: vec![atom([0.; 3]), atom([0.24; 3])],
        kpoints_frac: vec![[0.; 3]],
        weights: vec![1.],
        functional: functional.into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor,
        spin,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(vec![(path.to_string_lossy().into_owned(), digest)]),
        hubbard_u: None,
        charge: None,
    };
    let crystal = create_setup(&ctx, input, vec![Arc::new(dataset(&ctx, library, "Si"))])
        .unwrap()
        .build(&ctx)
        .unwrap();
    let state = crystal.solve(&Options::default()).unwrap();
    assert!(state.converged, "{functional}: the SCF did not converge");
    response::forces(&crystal, &state).unwrap()
}

/// The compressed bond pushes atom 1 along +[111] and atom 0 along -[111].
fn assert_restoring(label: &str, forces: &[[f64; 3]]) {
    eprintln!("{label}: {forces:?} Ha/Bohr");
    assert!(
        forces[1].iter().all(|&f| f > 0.) && forces[0].iter().all(|&f| f < 0.),
        "{label}: the force does not restore the bond: {forces:?}"
    );
}

#[test]
fn lda() {
    assert_restoring("LDA", &silicon_forces("lda-sr", "lda", false, false));
}

#[test]
fn lda_spin_polarized() {
    assert_restoring("LDA spin", &silicon_forces("lda-sr", "lda", true, false));
}

#[test]
fn lda_spin_orbit() {
    assert_restoring("LDA SOC", &silicon_forces("lda-fr", "lda", false, true));
}

#[test]
fn pbe() {
    assert_restoring("PBE", &silicon_forces("pbe-sr", "pbe", false, false));
}

#[test]
fn pbe_spin_polarized() {
    assert_restoring("PBE spin", &silicon_forces("pbe-sr", "pbe", true, false));
}

#[test]
fn pbe_spin_orbit() {
    assert_restoring("PBE SOC", &silicon_forces("pbe-fr", "pbe", false, true));
}

#[test]
fn hse06() {
    assert_restoring("HSE06", &silicon_forces("pbe-sr", "hse06", false, false));
}

#[test]
fn hse06_spin_polarized() {
    assert_restoring(
        "HSE06 spin",
        &silicon_forces("pbe-sr", "hse06", true, false),
    );
}

#[test]
fn hse06_spin_orbit() {
    assert_restoring("HSE06 SOC", &silicon_forces("pbe-fr", "hse06", false, true));
}

#[test]
fn crystal_ghost_atom_lowers_energy_and_matches_central_fd() {
    use mandacaru_periodic::setup::parse::{
        create_setup_with_ghosts, parse_ghosts_json, parse_input_json,
    };

    let ctx = context();
    let path = std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap())
        .join("lda-sr")
        .join("H.parquet");
    let digest = mandacaru_paw::digest::dataset_content_sha256(&ctx, &path).unwrap();
    let ds = Arc::new(dataset(&ctx, "lda-sr", "H"));
    let base_json = |with_ghost: bool, ghost_x: f64| {
        let mut atoms = vec![serde_json::json!({
            "species": 0,
            "symbol": "H",
            "fractional": [0.0, 0.0, 0.0],
        })];
        let mut files = vec![serde_json::json!([path.to_string_lossy(), digest])];
        let mut obj = serde_json::json!({
            "lattice": [6.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 6.0],
            "grid_shape": [10, 10, 10],
            "atoms": atoms,
            "kpoints": [{"fractional": [0.0, 0.0, 0.0], "weight": 1.0}],
            "functional": "lda",
            "precision": "float64",
            "basis_size": "SZ",
            "spin": false,
            "symmetry": false,
            "dataset_files": files,
        });
        if with_ghost {
            atoms.push(serde_json::json!({
                "species": 0,
                "symbol": "H",
                "fractional": [ghost_x, 0.0, 0.0],
            }));
            files.push(serde_json::json!([path.to_string_lossy(), digest]));
            obj["atoms"] = serde_json::Value::Array(atoms);
            obj["dataset_files"] = serde_json::Value::Array(files);
            obj["ghosts"] = serde_json::json!([1]);
        }
        obj
    };

    let setup_no_ghost = create_setup_with_ghosts(
        &ctx,
        parse_input_json(&base_json(false, 0.0)).unwrap(),
        vec![[0., 0., 1.]],
        vec![false],
        vec![ds.clone()],
    )
    .unwrap();
    let crystal_no_ghost = setup_no_ghost.build(&ctx).unwrap();
    let state_no_ghost = crystal_no_ghost.solve(&Options::default()).unwrap();
    assert!(state_no_ghost.converged);

    let ghost_json = base_json(true, 0.25);
    let mut ghost_input = parse_input_json(&ghost_json).unwrap();
    ghost_input.dataset_files = Some(vec![(path.to_string_lossy().into_owned(), digest.clone())]);
    let setup_ghost = create_setup_with_ghosts(
        &ctx,
        ghost_input,
        vec![[0., 0., 1.], [0., 0., 1.]],
        parse_ghosts_json(&ghost_json).unwrap(),
        vec![ds.clone()],
    )
    .unwrap();
    assert_eq!(setup_ghost.potentials[1].charge, 0.0);
    let crystal_ghost = setup_ghost.build(&ctx).unwrap();
    let state_ghost = crystal_ghost.solve(&Options::default()).unwrap();
    assert!(state_ghost.converged);

    // Variational basis enrichment lowers the total energy.
    assert!(
        state_ghost.energy < state_no_ghost.energy,
        "ghost atom did not lower energy: {} vs {}",
        state_ghost.energy,
        state_no_ghost.energy
    );

    // Analytic forces match central finite differences (< 1e-5 Ha/Bohr).
    let forces = response::forces(&crystal_ghost, &state_ghost).unwrap();
    assert_eq!(forces.len(), 2);
    assert!(
        forces[1][0].abs() > 1e-6,
        "ghost Pulay force should be nonzero"
    );

    let h_bohr = 1e-3;
    let h_frac = h_bohr / 6.0;
    let energy_at = |x_frac: f64| -> f64 {
        let j = base_json(true, x_frac);
        let s = create_setup_with_ghosts(
            &ctx,
            parse_input_json(&j).unwrap(),
            vec![[0., 0., 1.], [0., 0., 1.]],
            parse_ghosts_json(&j).unwrap(),
            vec![ds.clone()],
        )
        .unwrap();
        let c = s.build(&ctx).unwrap();
        let st = c.solve(&Options::default()).unwrap();
        assert!(st.converged);
        st.energy
    };
    let fd_fx = -(energy_at(0.25 + h_frac) - energy_at(0.25 - h_frac)) / (2.0 * h_bohr);
    assert!(
        (forces[1][0] - fd_fx).abs() < 1e-5,
        "ghost force mismatch: analytic={} vs fd={}",
        forces[1][0],
        fd_fx
    );
}
