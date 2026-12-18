//! The DFT+U crystals of the Hubbard tests, built by the Rust setup in the test (`pbe-sr`, SZ, one
//! Gamma point, a 7 Bohr box): `cuh_7` (CuH, closed shell, Cu 3d shell), `cuh_7_spin` (the same
//! with two spin channels and no moment), `ni_atom_7` (a Ni atom, two spin channels, moment 2) and
//! `ni2_afm` (two Ni atoms 4.7 Bohr apart with opposite moments). Needs `MANDACARU_PAW_PATH`.
#![allow(dead_code)]

use mandacaru_math::Context;
use mandacaru_periodic::Crystal;
use nalgebra::Matrix3;

use crate::setup_support as support;

pub const HARTREE_EV: f64 = 27.211386245988;

const CU_D: &str = r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.0}}"#;
const NI_D: &str = r#"{"Ni": {"l": "d", "U": 4.0, "J": 0.0}}"#;

fn spec(case: &str) -> support::Spec {
    let cube = Matrix3::from_diagonal(&nalgebra::Vector3::new(7., 7., 7.));
    let base = support::Spec {
        library: "pbe-sr",
        symbols: vec!["Cu", "H"],
        lattice: cube,
        grid: [18, 18, 18],
        fractional: vec![[0.; 3], [0., 0., 0.4]],
        moments: vec![0.; 2],
        functional: "pbe",
        basis: "SZ",
        spin: false,
        spinor: false,
        mesh: [1, 1, 1],
        reduce: false,
        hubbard: Some(CU_D),
    };
    match case {
        "cuh_7" => base,
        "cuh_7_spin" => support::Spec { spin: true, ..base },
        "ni_atom_7" => support::Spec {
            symbols: vec!["Ni"],
            fractional: vec![[0.; 3]],
            moments: vec![2.],
            spin: true,
            hubbard: Some(NI_D),
            ..base
        },
        "ni2_afm" => support::Spec {
            symbols: vec!["Ni", "Ni"],
            lattice: Matrix3::from_diagonal(&nalgebra::Vector3::new(7., 7., 10.)),
            grid: [18, 18, 26],
            fractional: vec![[0.; 3], [0., 0., 0.47]],
            moments: vec![2., -2.],
            spin: true,
            hubbard: Some(NI_D),
            ..base
        },
        other => panic!("no DFT+U crystal named {other}"),
    }
}

/// The crystal `case` on `ctx`, built without the dataset files' provenance: it keeps the datasets'
/// linearized one-center terms (`sphere_linearization` says so): a DFT+U test of the operator, the
/// occupations or the response does not need the exact sphere terms, which cost about a second per
/// iteration for a d metal ([`load_with_spheres`] builds that crystal).
pub fn load(ctx: &Context, case: &str) -> Crystal {
    let (mut input, datasets) = spec(case).input(ctx);
    input.dataset_files = None;
    mandacaru_periodic::setup::create_setup(ctx, input, datasets)
        .unwrap()
        .build(ctx)
        .unwrap()
}

/// The crystal `case` with the exact sphere Hartree and exchange-correlation of its datasets.
pub fn load_with_spheres(ctx: &Context, case: &str) -> Crystal {
    spec(case).crystal(ctx)
}

/// The snapshot of `crystal` as metadata: a refusal test takes it once, changes one key of a
/// clone and [`restore`]s it, instead of building the crystal again for every refusal.
pub fn snapshot(crystal: &Crystal) -> serde_json::Value {
    support::snapshot_json(crystal)
}

/// The crystal of `metadata` (a [`snapshot`], perhaps edited).
pub fn restore(ctx: &Context, metadata: &serde_json::Value) -> mandacaru_math::Result<Crystal> {
    Crystal::from_json(ctx, &metadata.to_string())
}
