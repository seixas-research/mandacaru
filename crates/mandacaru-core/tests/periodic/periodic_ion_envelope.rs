//! The width of the Gaussian ions of the electrostatic split is not physical: the total energy of
//! a crystal does not depend on it (`setup::shapes::dense_cutoff`: the dense reciprocal sums of
//! the ions run to the radius where their envelope has died, whatever the width). Needs
//! `MANDACARU_PAW_PATH`.
use crate::setup_support::paw_root;

use mandacaru_math::Context;
use mandacaru_paw::{digest::dataset_content_sha256, record::PawDataset};
use mandacaru_periodic::setup::parse::{create_setup, AtomSpec, SetupInput};
use mandacaru_periodic::Options;
use nalgebra::{Matrix3, Vector3};
use std::sync::Arc;

const BOHR: f64 = 0.529_177_210_903;

/// The Gamma-point energy (Ha) of fcc Cu on the shipped `pbe-sr` record, SZ, on a grid of `grid`
/// points per direction, with the ion width `sigma` (Bohr).
fn energy(grid: usize, sigma: Option<f64>) -> f64 {
    let ctx = Context::new(Some(2), 2usize << 30).unwrap();
    let path = paw_root().join("pbe-sr").join("Cu.parquet");
    let record = Arc::new(PawDataset::read(&ctx, &path).unwrap());
    let digest = dataset_content_sha256(&ctx, &path).unwrap();
    let x = 3.58 / BOHR;
    let lattice = Matrix3::from_columns(&[
        Vector3::new(0., x / 2., x / 2.),
        Vector3::new(x / 2., 0., x / 2.),
        Vector3::new(x / 2., x / 2., 0.),
    ]);
    let input = SetupInput {
        mesh: None,
        recipes: None,
        projector_basis: "raw".into(),
        lattice,
        grid_shape: [grid; 3],
        atoms: vec![AtomSpec {
            species: 0,
            symbol: "Cu".into(),
            fractional: [0.; 3],
            moment: 0.,
        }],
        kpoints_frac: vec![[0.; 3]],
        weights: vec![1.],
        functional: "pbe".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: Some(12.),
        sigma,
        dataset_files: Some(vec![(path.to_string_lossy().into_owned(), digest)]),
        hubbard_u: None,
        charge: None,
    };
    let setup = create_setup(&ctx, input, vec![record]).unwrap();
    let crystal = setup.build(&ctx).unwrap();
    let options = Options {
        max_iterations: 100,
        tolerance: 1e-10,
        density_tolerance: 1e-8,
        width: 0.2 / 27.211_386_245_988,
        ..Options::default()
    };
    let result = crystal.solve(&options).unwrap();
    assert!(result.converged);
    result.energy
}

/// Two widths of the ions give the same energy to 1e-6 Ha on a grid whose spacing (0.17 Bohr at 28
/// points) resolves the narrower one. Before the dense sums followed the width, 0.15 Bohr was
/// 0.9 Ha low and 0.2 Bohr 10 mHa low.
fn same_energy(grid: usize, narrow: f64, wide: f64) {
    let (a, b) = (energy(grid, Some(narrow)), energy(grid, Some(wide)));
    assert!(
        (a - b).abs() < 1e-6,
        "sigma {narrow}: {a} against {b} at {wide} bohr"
    );
}

#[test]
fn the_energy_of_the_narrowest_ions_is_the_energy_of_wide_ones() {
    same_energy(28, 0.15, 0.4);
}

#[test]
fn the_energy_does_not_ripple_between_narrow_and_wide_ions() {
    same_energy(28, 0.2, 0.6);
}

/// The default width follows the grid spacing down to a floor: a grid finer than the floor's does
/// not shrink the ions (at 40 points the default width was 0.17 Bohr and the energy 0.22 Ha low).
#[test]
fn a_fine_grid_keeps_the_energy_of_a_coarser_one() {
    let coarse = energy(24, Some(0.4));
    let fine = energy(36, None);
    assert!(
        (coarse - fine).abs() < 2e-5,
        "24^3 {coarse} against 36^3 {fine}"
    );
}
