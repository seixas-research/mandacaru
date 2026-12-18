//! The forces of the plane-wave ground state (`mandacaru_periodic::plane_waves`): the symmetric
//! crystal feels none, the forces sum to zero, a compressed pair is pushed apart, a molecule in a
//! box is pushed apart or pulled together on either side of its bond, a force is a vector, and
//! float32 gives the same forces within its tolerance.

use crate::setup_support::{self, Spec};
use mandacaru_math::Context;
use mandacaru_math::Real;
use mandacaru_periodic::{
    plane_waves::{self, PlaneWaveResult, Request},
    real::PeriodicReal,
    setup::parse::create_medium_setup,
    Options,
};
use nalgebra::{Matrix3, Vector3};

pub(crate) const EV: f64 = 27.211386245988;
pub(crate) const SILICON: f64 = 10.26;
/// The k mesh of the distorted cells: a point away from Gamma, with complex Bloch states.
const MESH: [usize; 3] = [2, 1, 1];

pub(crate) fn options(tolerance: f64, density: f64) -> Options {
    Options {
        tolerance,
        density_tolerance: density,
        max_iterations: 80,
        width: 0.02 / EV,
        ..Options::default()
    }
}

/// The density grid that holds the products of the plane waves of `cutoff` (Hartree) along cell
/// vectors of length `length` (Bohr).
pub(crate) fn grid(cutoff: f64, length: f64) -> usize {
    let reach = ((2. * cutoff).sqrt() * length / (2. * std::f64::consts::PI)).ceil() as usize;
    mandacaru_math::fft::fast_len(4 * reach + 1).unwrap()
}

/// Two silicon atoms in the primitive cell, the second at the fractional position `second` along
/// the diagonal, on the whole k mesh `mesh`.
pub(crate) fn silicon(cutoff: f64, second: f64, mesh: [usize; 3]) -> Spec {
    let mut spec = setup_support::silicon();
    spec.mesh = mesh;
    spec.reduce = false;
    spec.grid = [grid(cutoff, SILICON / 2f64.sqrt()); 3];
    spec.fractional = vec![[0.; 3], [second; 3]];
    spec
}

/// `bonds` hydrogen atoms in a cubic box of `side` Bohr, at the Cartesian positions `at` (Bohr,
/// from the box center), on the Gamma point.
pub(crate) fn hydrogen(cutoff: f64, side: f64, at: &[[f64; 3]]) -> Spec {
    let mut spec = setup_support::silicon();
    spec.symbols = vec!["H"; at.len()];
    spec.lattice = Matrix3::from_diagonal(&Vector3::new(side, side, side));
    spec.fractional = at
        .iter()
        .map(|p| [0.5 + p[0] / side, 0.5 + p[1] / side, 0.5 + p[2] / side])
        .collect();
    spec.moments = vec![0.; at.len()];
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    spec.grid = [grid(cutoff, side); 3];
    spec
}

/// The solved cell at precision `R` with the forces (and the stress when `stress` is set).
pub(crate) fn run<R: PeriodicReal>(spec: &Spec, cutoff: f64, stress: bool) -> PlaneWaveResult<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let setup = create_medium_setup(&ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<R>(&ctx).unwrap();
    let request = Request {
        cutoff,
        bands: None,
        forces: true,
        stress,
    };
    // A tolerance float32 can reach is set per type.
    let (energy, density) = if std::mem::size_of::<R>() == 4 {
        (1e-5, 5e-4)
    } else {
        (1e-9, 1e-7)
    };
    let result = plane_waves::solve(&setup, &medium, &request, &options(energy, density)).unwrap();
    assert!(
        result.converged,
        "not converged after {} iterations: last (energy, residual) {:?}",
        result.iterations,
        result
            .history
            .iter()
            .rev()
            .take(4)
            .map(|&(e, r)| (e.report(), r.report()))
            .collect::<Vec<_>>()
    );
    result
}

fn solve<R: PeriodicReal>(spec: &Spec, cutoff: f64) -> PlaneWaveResult<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    run(spec, cutoff, false)
}

pub(crate) fn forces<R: PeriodicReal>(result: &PlaneWaveResult<R>) -> Vec<[f64; 3]> {
    result
        .forces
        .as_ref()
        .unwrap()
        .iter()
        .map(|f| [f[0].report(), f[1].report(), f[2].report()])
        .collect()
}

#[test]
fn the_forces_of_diamond_silicon_vanish_by_symmetry() {
    let cutoff = 5.;
    let f = forces(&solve::<f64>(&silicon(cutoff, 0.25, [1, 1, 1]), cutoff));
    let largest = f.iter().flatten().fold(0f64, |a, x| a.max(x.abs()));
    println!("diamond Si, 5 Ha, Gamma: forces {f:?}, largest {largest:.2e} Ha/Bohr");
    assert!(largest < 5e-4, "{f:?}");
}

#[test]
fn a_compressed_pair_is_pushed_apart_and_the_forces_sum_to_zero() {
    let cutoff = 5.;
    let f = forces(&solve::<f64>(&silicon(cutoff, 0.21, MESH), cutoff));
    let along = Vector3::new(1., 1., 1.) / 3f64.sqrt();
    let on = |a: usize| Vector3::new(f[a][0], f[a][1], f[a][2]);
    let sum = on(0) + on(1);
    println!(
        "compressed Si pair: force on atom 2 along the bond {:.4e}, on atom 1 {:.4e}; sum {:.2e}",
        on(1).dot(&along),
        on(0).dot(&along),
        sum.norm()
    );
    assert!(on(1).dot(&along) > 1e-3, "{f:?}");
    assert!(on(0).dot(&along) < -1e-3, "{f:?}");
    // Translation invariance holds to the egg-box of the grid.
    assert!(sum.norm() < 1e-3 * on(1).norm(), "{sum:?}");
}

/// The compressed pair at Gamma and 0.02 eV has two doublets 0.003 Ha apart that the Fermi level
/// cuts (occupations about 1.7 and 0.3): the SCF that tied the eigensolver tolerance to a tenth of
/// the density residual stalled at 2e-4 on the v4 library; it converges now.
#[test]
fn two_nearly_degenerate_partly_filled_doublets_do_not_stall_the_scf() {
    let cutoff = 5.;
    let result = solve::<f64>(&silicon(cutoff, 0.21, [1, 1, 1]), cutoff);
    let split: Vec<f64> = result.occupations[0].iter().map(|f| f.report()).collect();
    println!("occupations {split:?}, {} iterations", result.iterations);
    assert!(
        split[2] > 1.5 && split[4] > 0.1 && split[4] < 0.5,
        "{split:?}"
    );
}

#[test]
fn a_hydrogen_molecule_is_pushed_apart_when_short_and_pulled_together_when_long() {
    let cutoff = 700. / EV;
    let bohr = 1. / 0.529177210903;
    for (angstrom, pushed_apart) in [(0.6, true), (0.9, false)] {
        let half = 0.5 * angstrom * bohr;
        let spec = hydrogen(cutoff, 10., &[[-half, 0., 0.], [half, 0., 0.]]);
        let f = forces(&solve::<f64>(&spec, cutoff));
        println!("H2 at {angstrom} A: forces {f:?} Ha/Bohr");
        let on_right = f[1][0];
        assert_eq!(on_right > 0., pushed_apart, "{f:?}");
        assert!(
            (f[0][0] + f[1][0]).abs() < 1e-3 * f[1][0].abs() + 1e-5,
            "{f:?}"
        );
        assert!(f[1][1].abs() < 1e-4 && f[1][2].abs() < 1e-4, "{f:?}");
    }
}

#[test]
fn a_force_is_a_vector_along_the_axes_of_the_cell() {
    let cutoff = 500. / EV;
    let half = 0.7 / 0.529177210903;
    let along_x = hydrogen(cutoff, 8., &[[-half, 0., 0.], [half, 0., 0.]]);
    let along_z = hydrogen(cutoff, 8., &[[0., 0., -half], [0., 0., half]]);
    let (x, z) = (
        forces(&solve::<f64>(&along_x, cutoff)),
        forces(&solve::<f64>(&along_z, cutoff)),
    );
    println!("H2 along x: {:?}, along z: {:?}", x[1], z[1]);
    assert!((x[1][0] - z[1][2]).abs() < 1e-4 * x[1][0].abs());
    assert!(z[1][0].abs() < 1e-5 && z[1][1].abs() < 1e-5);
}

#[test]
fn float32_forces_agree_with_float64() {
    let cutoff = 5.;
    let spec = silicon(cutoff, 0.21, MESH);
    let wide = forces(&solve::<f64>(&spec, cutoff));
    let narrow = forces(&solve::<f32>(&spec, cutoff));
    println!("compressed Si pair: float64 {wide:?} float32 {narrow:?}");
    for (a, b) in wide.iter().flatten().zip(narrow.iter().flatten()) {
        assert!((a - b).abs() < 5e-4 + 0.02 * a.abs(), "{wide:?} {narrow:?}");
    }
}

/// The lower-symmetry pair (`C3v`) on the whole 2x2x2 mesh and on the mesh the setup reduces by
/// the symmetry of the cell: the same energy, forces and stress, from fewer k points.
#[test]
fn a_mesh_reduced_by_symmetry_gives_the_energy_forces_and_stress_of_the_whole_mesh() {
    let cutoff = 4.;
    let whole = run::<f64>(&silicon(cutoff, 0.23, [2, 2, 2]), cutoff, true);
    let mut spec = silicon(cutoff, 0.23, [2, 2, 2]);
    spec.reduce = true;
    let reduced = run::<f64>(&spec, cutoff, true);
    let (fw, fr) = (forces(&whole), forces(&reduced));
    let (sw, sr) = (whole.stress.unwrap(), reduced.stress.unwrap());
    let stress_gap = (0..3)
        .flat_map(|a| (0..3).map(move |b| (a, b)))
        .map(|(a, b)| (sw[a][b] - sr[a][b]).abs())
        .fold(0., f64::max);
    let force_gap = (0..2)
        .flat_map(|a| (0..3).map(move |i| (a, i)))
        .map(|(a, i)| (fw[a][i] - fr[a][i]).abs())
        .fold(0., f64::max);
    println!(
        "k points {} -> {}; energy gap {:.2e} Ha, force gap {force_gap:.2e} Ha/Bohr, stress gap {stress_gap:.2e} Ha/Bohr^3",
        whole.plane_waves.len(),
        reduced.plane_waves.len(),
        (whole.energy - reduced.energy).abs()
    );
    assert!(reduced.plane_waves.len() < whole.plane_waves.len());
    assert!((whole.energy - reduced.energy).abs() < 1e-7);
    assert!(force_gap < 1e-6 && stress_gap < 1e-7);
}
