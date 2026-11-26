//! The DFT+U crystals of the Hubbard tests, built by the Rust setup in the test (`pbe-sr`, SZ, one
//! Gamma point, a 7 Bohr box): `cuh_7` (CuH, closed shell, Cu 3d shell), `cuh_7_spin` (the same
//! with two spin channels and no moment), `ni_atom_7` (a Ni atom, two spin channels, moment 2) and
//! `ni2_afm` (two Ni atoms 4.7 Bohr apart with opposite moments). Needs `MANDACARU_PAW_PATH`.
#![allow(dead_code)]

use mandacaru_math::Context;
use mandacaru_periodic::Crystal;
use nalgebra::Matrix3;

#[path = "../setup_support/mod.rs"]
mod support;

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

/// The crystal `case` on `ctx`.
pub fn load(ctx: &Context, case: &str) -> Crystal {
    spec(case).crystal(ctx)
}

/// [`load`] through its snapshot, after `edit` has changed the metadata (a refusal test changes
/// one key).
pub fn try_load(
    ctx: &Context,
    case: &str,
    edit: impl FnOnce(&mut serde_json::Value),
) -> mandacaru_math::Result<Crystal> {
    let mut metadata = support::snapshot_json(&load(ctx, case));
    edit(&mut metadata);
    Crystal::from_json(ctx, &metadata.to_string())
}
