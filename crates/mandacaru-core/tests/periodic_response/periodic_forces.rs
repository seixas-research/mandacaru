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
    let input = SetupInput {
        mesh: None,
        recipes: None,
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
