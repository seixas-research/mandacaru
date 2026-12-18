//! The forces and the stress of the two-component plane-wave ground state (a spinor needs a fully
//! relativistic dataset): the crystal feels forces that sum to zero, a restoring force on a
//! displaced atom and a symmetric stress, the diamond cell has a hydrostatic one, the forces and
//! the stress of a magnet do not depend on the direction of its moment (the spin-orbit term of
//! hydrogen is negligible), and float32 follows float64.

use crate::plane_waves_forces::{forces, grid, hydrogen, options, EV};
use crate::setup_support::Spec;
use mandacaru_math::{Context, Real};
use mandacaru_periodic::{
    plane_waves::{self, PlaneWaveResult, Request},
    real::PeriodicReal,
    setup::parse::create_medium_setup_directed,
};
use nalgebra::Matrix3;
use num_complex::Complex;

/// The solved spinor cell with its forces and stress, the moments of every atom along `direction`.
pub(crate) fn run_spinor_along<R: PeriodicReal>(
    spec: &Spec,
    cutoff: f64,
    direction: [f64; 3],
) -> PlaneWaveResult<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let directions = vec![direction; input.atoms.len()];
    let setup = create_medium_setup_directed(&ctx, input, directions, datasets).unwrap();
    let medium = setup.medium_in::<R>(&ctx).unwrap();
    let request = Request {
        cutoff,
        bands: None,
        forces: true,
        stress: true,
    };
    // A meta-GGA magnet is converged to the default density tolerance: its tails hold a slow mode
    // of 1e-6 that moves no energy by more than 1e-8 Ha.
    let meta = spec.functional.contains("r2scan");
    let (energy, density) = if std::mem::size_of::<R>() == 4 {
        (1e-5, 5e-4)
    } else if meta {
        (1e-9, 1e-5)
    } else {
        (1e-9, 1e-7)
    };
    let result = plane_waves::solve(&setup, &medium, &request, &options(energy, density)).unwrap();
    assert!(result.converged, "{} iterations", result.iterations);
    result
}

pub(crate) fn run_spinor<R: PeriodicReal>(spec: &Spec, cutoff: f64) -> PlaneWaveResult<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    run_spinor_along(spec, cutoff, [0., 0., 1.])
}

pub(crate) fn stress_of<R: PeriodicReal>(result: &PlaneWaveResult<R>) -> [[f64; 3]; 3] {
    let s = result.stress.as_ref().unwrap();
    std::array::from_fn(|a| std::array::from_fn(|b| s[a][b].report()))
}

pub(crate) fn largest_difference(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max)
}

/// Two silicon atoms of the fully relativistic set in the diamond cell, the second displaced from
/// its site by `second - 1/4` of the diagonal.
fn relativistic_silicon(cutoff: f64, second: f64, mesh: [usize; 3]) -> Spec {
    let mut spec = crate::setup_support::fixture_spec("si_so");
    spec.lattice = Matrix3::from_columns(&[
        nalgebra::Vector3::new(0., 5.13, 5.13),
        nalgebra::Vector3::new(5.13, 0., 5.13),
        nalgebra::Vector3::new(5.13, 5.13, 0.),
    ]);
    spec.mesh = mesh;
    spec.grid = [grid(cutoff, 10.26 / 2f64.sqrt()); 3];
    spec.fractional = vec![[0.; 3], [second; 3]];
    spec
}

#[test]
fn a_spin_orbit_crystal_feels_forces_that_sum_to_zero_and_pull_a_displaced_atom_back() {
    let cutoff = 4.;
    let result = run_spinor::<f64>(&relativistic_silicon(cutoff, 0.27, [2, 1, 1]), cutoff);
    let f = forces(&result);
    let sum: Vec<f64> = (0..3).map(|a| f[0][a] + f[1][a]).collect();
    println!(
        "Si2 spin-orbit forces {f:?}, sum {sum:?} (|F| in eV/Angstrom is {:.3})",
        f[1][0].abs() * EV / 0.529177
    );
    assert!(sum.iter().all(|s| s.abs() < 1e-5), "{sum:?}");
    // The second atom sits beyond its site along the diagonal: the force on it points back.
    assert!(f[1].iter().sum::<f64>() < -1e-3, "{f:?}");
    let s = stress_of(&result);
    for a in 0..3 {
        for b in 0..a {
            assert!((s[a][b] - s[b][a]).abs() < 1e-10, "{s:?}");
        }
    }
}

/// A hydrogen atom with a moment of one Bohr magneton 3.5 Bohr from a helium atom, in a box of
/// the fully relativistic set (the unpaired electron keeps its moment).
pub(crate) fn magnet(cutoff: f64) -> Spec {
    let mut spec = hydrogen(cutoff, 10., &[[0., 0., -1.75], [0., 0., 1.75]]);
    spec.library = "lda-fr";
    spec.symbols = vec!["H", "He"];
    spec.spinor = true;
    spec.spin = true;
    spec.moments = vec![1., 0.];
    spec
}

#[test]
fn the_forces_and_stress_of_a_magnet_do_not_depend_on_the_direction_of_its_moment() {
    let cutoff = 5.;
    let spec = magnet(cutoff);
    let along_z = run_spinor_along::<f64>(&spec, cutoff, [0., 0., 1.]);
    let along_x = run_spinor_along::<f64>(&spec, cutoff, [1., 0., 0.]);
    let force_gap = largest_difference(&forces(&along_z), &forces(&along_x));
    let stress_gap = largest_difference(&stress_of(&along_z), &stress_of(&along_x));
    println!(
        "H2 magnet, moment along z against x: moment {:.3} / {:.3}, energy {:.2e} Ha, force {force_gap:.2e}, stress {stress_gap:.2e}",
        along_z.magnetization.report(),
        along_x.magnetization.report(),
        (along_z.energy - along_x.energy).report().abs()
    );
    assert!(along_z.magnetization.report() > 0.9);
    assert!(force_gap < 1e-4, "{force_gap}");
    assert!(stress_gap < 1e-6, "{stress_gap}");
    // The pair repels: the force is not zero, and it is equal and opposite.
    let f = forces(&along_z);
    assert!(
        f[0][2].abs() > 1e-4 && (f[0][2] + f[1][2]).abs() < 1e-5,
        "{f:?}"
    );
}

#[test]
fn the_stress_of_the_diamond_cell_of_a_spin_orbit_crystal_is_hydrostatic() {
    let cutoff = 4.;
    let result = run_spinor::<f64>(&relativistic_silicon(cutoff, 0.25, [1, 1, 1]), cutoff);
    let s = stress_of(&result);
    println!("Si2 spin-orbit stress at the diamond sites: {s:?}");
    for a in 0..3 {
        assert!((s[a][a] - s[0][0]).abs() < 1e-8, "{s:?}");
        for b in 0..a {
            assert!(s[a][b].abs() < 1e-8 && s[b][a].abs() < 1e-8, "{s:?}");
        }
    }
    let f = forces(&result);
    assert!(f.iter().flatten().all(|x| x.abs() < 1e-5), "{f:?}");
}

#[test]
fn a_float32_spinor_follows_float64_in_forces_and_stress() {
    let cutoff = 4.;
    let spec = relativistic_silicon(cutoff, 0.27, [1, 1, 1]);
    let wide = run_spinor::<f64>(&spec, cutoff);
    let narrow = run_spinor::<f32>(&spec, cutoff);
    let force_gap = largest_difference(&forces(&wide), &forces(&narrow));
    let stress_gap = largest_difference(&stress_of(&wide), &stress_of(&narrow));
    println!(
        "Si2 spin-orbit float32 against float64: force {force_gap:.2e}, stress {stress_gap:.2e}"
    );
    assert!(force_gap < 5e-3, "{force_gap}");
    assert!(stress_gap < 5e-4, "{stress_gap}");
}
