//! The crystals of the hybrid + U gates (`periodic_hubbard_hybrid.rs`): the skew CuH cell of
//! `periodic_hubbard_crystal_forces_and_stress.rs` on `pbe-sr`, built by the Rust setup with HSE06
//! and a Cu 3d shell. The k mesh is one Gamma point, the 3 x 1 x 1 mesh listed whole (three
//! points) or the 3 x 1 x 1 mesh the setup reduces itself (by time reversal alone: the skew cell
//! has no other operation). Needs `MANDACARU_PAW_PATH`.
#![allow(dead_code)]

use mandacaru_core::{
    models::hubbard_request::Request,
    paw::digest::dataset_content_sha256,
    periodic::{
        hubbard::Seed,
        setup::{
            parse::{create_setup, AtomSpec, SetupInput},
            PeriodicSetup,
        },
        solver::Options,
        Crystal, PeriodicResult,
    },
    quantum::C64,
    Context,
};
use nalgebra::Matrix3;
use std::sync::Arc;

#[path = "../setup_shells_support/mod.rs"]
mod shells;

pub const HARTREE_EV: f64 = 27.211386245988;

/// The Cu 3d request of the gates (eV): Dudarev with `U - J = 4 eV`.
pub const CU_D: &str = r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.0}}"#;

/// Where the k-points come from.
#[derive(Clone, Copy, PartialEq)]
pub enum Mesh {
    /// One Gamma point.
    Gamma,
    /// The 3 x 1 x 1 mesh, Gamma, 1/3 and 2/3 listed at weight 1/3.
    Whole,
    /// The 3 x 1 x 1 Gamma-centered mesh as the setup reduces it (`SetupInput::mesh`): Gamma and
    /// 1/3, the second standing for 2/3 at twice the weight.
    Reduced,
}

/// One cell of the gates, before its setup.
pub struct Cell {
    pub library: &'static str,
    pub symbols: [&'static str; 2],
    pub lattice: Matrix3<f64>,
    pub grid: [usize; 3],
    pub fractional: [[f64; 3]; 2],
    pub moments: [f64; 2],
    pub spinor: bool,
    pub spin: bool,
    pub symmetry: bool,
    pub mesh: Mesh,
}

pub fn context() -> Context {
    Context::new(Some(2), 1 << 30).unwrap()
}

/// CuH in the anisotropic skew cell (Bohr, columns are the primitive vectors), `pbe-sr`.
pub fn skew_cuh(mesh: Mesh) -> Cell {
    Cell {
        library: "pbe-sr",
        symbols: ["Cu", "H"],
        lattice: Matrix3::new(7.8, 0.3, 0.1, 0.2, 8.1, 0.25, 0.15, 0.2, 8.4),
        grid: [20, 20, 20],
        fractional: [[0.15, 0.18, 0.20], [0.51, 0.22, 0.23]],
        moments: [0.; 2],
        spinor: false,
        spin: false,
        symmetry: false,
        mesh,
    }
}

/// A cubic CuH cell with the atoms on the z axis: the point group (C4v) reduces a 2 x 2 x 1 mesh.
pub fn axial_cuh() -> Cell {
    Cell {
        library: "pbe-sr",
        symbols: ["Cu", "H"],
        lattice: Matrix3::from_diagonal(&nalgebra::Vector3::new(8., 8., 8.)),
        grid: [16, 16, 16],
        fractional: [[0., 0., 0.], [0., 0., 0.35]],
        moments: [0.; 2],
        spinor: false,
        spin: false,
        symmetry: true,
        mesh: Mesh::Reduced,
    }
}

/// The request and datasets of `cell` on `functional` with the option `hubbard_u` (JSON, eV), and
/// the reduced mesh `size` when it is `Mesh::Reduced`.
pub fn input(
    ctx: &Context,
    cell: &Cell,
    functional: &str,
    hubbard_u: Option<&str>,
    size: [usize; 3],
) -> (
    SetupInput,
    Vec<Arc<mandacaru_core::paw::record::PawDataset>>,
) {
    let root = std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap())
        .join(cell.library);
    let files: Vec<_> = cell
        .symbols
        .iter()
        .map(|s| {
            let path = root.join(format!("{s}.parquet"));
            (
                path.to_string_lossy().into_owned(),
                dataset_content_sha256(ctx, &path).unwrap(),
            )
        })
        .collect();
    let datasets = cell
        .symbols
        .iter()
        .map(|s| Arc::new(shells::dataset(ctx, cell.library, s)))
        .collect();
    let (mesh, kpoints_frac, weights) = match cell.mesh {
        Mesh::Gamma => (None, vec![[0.; 3]], vec![1.]),
        Mesh::Whole => (
            None,
            vec![[0.; 3], [1. / 3., 0., 0.], [2. / 3., 0., 0.]],
            vec![1. / 3.; 3],
        ),
        Mesh::Reduced => (Some((size, true)), vec![], vec![]),
    };
    let input = SetupInput {
        mesh,
        recipes: None,
        projector_basis: "raw".into(),
        lattice: cell.lattice,
        grid_shape: cell.grid,
        atoms: (0..2)
            .map(|i| AtomSpec {
                species: i,
                symbol: cell.symbols[i].into(),
                fractional: cell.fractional[i],
                moment: cell.moments[i],
            })
            .collect(),
        kpoints_frac,
        weights,
        functional: functional.into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: cell.spinor,
        spin: cell.spin,
        symmetry: cell.symmetry,
        filter_cutoff: None,
        sigma: None,
        dataset_files: Some(files),
        hubbard_u: hubbard_u.map(|s| Request::parse(s).unwrap()),
        charge: None,
    };
    (input, datasets)
}

/// The setup and the crystal of `cell` on HSE06 with the Cu 3d request `hubbard_u`, the 3 x 1 x 1
/// mesh where the cell has one. The shell is seeded by explicit occupations (every Cu d orbital at
/// 0.9 per spin), so an SCF that misses its tolerance does not start the sweep of integer starts.
pub fn build(ctx: &Context, cell: &Cell, hubbard_u: Option<&str>) -> (PeriodicSetup, Crystal) {
    build_on(ctx, cell, "hse06", hubbard_u, [3, 1, 1])
}

/// [`build`] on `functional`, with the mesh `size` where the cell has the setup reduce one.
pub fn build_on(
    ctx: &Context,
    cell: &Cell,
    functional: &str,
    hubbard_u: Option<&str>,
    size: [usize; 3],
) -> (PeriodicSetup, Crystal) {
    let (input, datasets) = input(ctx, cell, functional, hubbard_u, size);
    let setup = create_setup(ctx, input, datasets).unwrap();
    let mut crystal = setup.build(ctx).unwrap();
    seed_shells(&mut crystal);
    (setup, crystal)
}

/// Seeds every correlated shell of `crystal` with explicit occupations (every `d` orbital at 0.9 per
/// spin), so a crystal rebuilt at another geometry (`PeriodicSetup::with_geometry`) starts as
/// [`build`]'s does and never meets the sweep of integer starts.
pub fn seed_shells(crystal: &mut Crystal) {
    if let Some(spec) = crystal.hubbard.as_mut() {
        let diagonal: Vec<C64> = (0..25)
            .map(|i| C64::new(if i / 5 == i % 5 { 0.9 } else { 0. }, 0.))
            .collect();
        for shell in &mut spec.shells {
            shell.seed = Seed::Occupations(vec![diagonal.clone(); crystal.spins]);
        }
    }
}

/// Tight enough that a free-energy difference at a 0.1 eV step in `U` and the levels of a
/// re-diagonalization are limited by the model: 0.1 eV Fermi-Dirac width (the +U gate's), the
/// exchange operator stopping within 1e-11 Ha.
pub fn tight() -> Options {
    Options {
        width: 0.1 / HARTREE_EV,
        tolerance: 1e-11,
        density_tolerance: 1e-9,
        max_iterations: 200,
        ..Default::default()
    }
}

pub fn solve(c: &Crystal, options: &Options) -> PeriodicResult {
    let r = c.solve(options).unwrap();
    assert!(r.converged, "the SCF did not converge");
    r
}
