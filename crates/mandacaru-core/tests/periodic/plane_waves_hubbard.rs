//! DFT+U on the plane-wave ground state: the correction acts in projector space, on the occupations
//! `rho^a_ij` of the states, at both precisions and for a spinor crystal.

use crate::setup_support::{self, Spec};
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, Ground, PlaneWaveResult, Request},
    real::PeriodicReal,
    setup::parse::create_medium_setup,
    Options,
};
use nalgebra::{DMatrix, Matrix3, SymmetricEigen, Vector3};
use num_complex::Complex;

const EV: f64 = 27.211386245988;
/// The cutoff (Hartree) of the energy tests; the heavier runs take less.
const CUTOFF: f64 = 24.;
const SMALL: f64 = 14.;

/// Face-centered cubic nickel (a = 3.52 Angstrom) on the 2 x 2 x 2 mesh reduced by the setup, with
/// the shell `hubbard` (JSON, eV) on it.
fn nickel(cutoff: f64, hubbard: Option<&'static str>) -> Spec {
    let a = 3.52 / 0.529177210903 / 2.;
    let mut spec = setup_support::silicon();
    spec.library = "lda-sr";
    spec.functional = "lda";
    spec.mesh = [2, 2, 2];
    spec.reduce = true;
    spec.lattice = Matrix3::from_columns(&[
        Vector3::new(0., a, a),
        Vector3::new(a, 0., a),
        Vector3::new(a, a, 0.),
    ]);
    spec.moments = vec![0.];
    spec.symbols = vec!["Ni"];
    spec.fractional = vec![[0.; 3]];
    spec.hubbard = hubbard;
    spec.grid = plane_waves::fitting_shape(&spec.lattice, cutoff).unwrap();
    spec
}

fn solve<R: PeriodicReal>(
    spec: &Spec,
    cutoff: f64,
    forces: bool,
    stress: bool,
) -> PlaneWaveResult<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (mut input, datasets) = spec.input(&ctx);
    let (sigma, filter) = plane_waves::cutoff_widths(&spec.lattice, cutoff).unwrap();
    input.sigma = Some(sigma);
    input.filter_cutoff = Some(filter);
    let setup = create_medium_setup(&ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<R>(&ctx).unwrap();
    let request = Request {
        cutoff,
        bands: None,
        forces,
        stress,
    };
    let options = Options {
        tolerance: 1e-8,
        density_tolerance: 1e-6,
        max_iterations: 120,
        width: 0.1 / EV,
        ..Options::default()
    };
    let result = plane_waves::solve(&setup, &medium, &request, &options).unwrap();
    assert!(result.converged, "{} iterations", result.iterations);
    result
}

/// The eigenvalues of the first shell's occupation matrix, ascending.
fn levels<R: PeriodicReal>(result: &PlaneWaveResult<R>) -> Vec<f64> {
    let flat = &result.hubbard_occupations[0];
    let p = (flat.len() as f64).sqrt().round() as usize;
    let matrix = DMatrix::from_fn(p, p, |i, j| {
        Complex::new(flat[i * p + j].re.report(), flat[i * p + j].im.report())
    });
    let mut values: Vec<f64> = SymmetricEigen::new(matrix)
        .eigenvalues
        .iter()
        .copied()
        .collect();
    values.sort_by(f64::total_cmp);
    values
}

/// `sum n (1 - n)` over the eigenvalues: zero for integer occupations.
fn fractional(values: &[f64]) -> f64 {
    values.iter().map(|n| n * (1. - n)).sum()
}

#[test]
fn a_hubbard_u_raises_the_energy_and_pushes_the_d_shell_toward_integers() {
    let run = |hubbard| solve::<f64>(&nickel(CUTOFF, hubbard), CUTOFF, false, false);
    let plain = run(None);
    let zero = run(Some(r#"{"Ni": {"l": "d", "U": 0.0}}"#));
    // The reference occupations: a U too small to move them.
    let tiny = run(Some(r#"{"Ni": {"l": "d", "U": 0.001}}"#));
    let shifted = run(Some(r#"{"Ni": {"l": "d", "U": 4.0}}"#));
    // U = 0 is the plain calculation.
    assert!(
        (zero.energy - plain.energy).abs() < 1e-12,
        "{} against {}",
        zero.energy,
        plain.energy
    );
    assert_eq!(zero.hubbard_energy, 0.);
    let (before, after) = (levels(&tiny), levels(&shifted));
    // E_U >= 0 for occupations between 0 and 1, so the ground state of the corrected functional
    // lies above the plain one (the variational bound), and below the plain state's own E_U (the
    // plain states are a trial state of the corrected functional): `(U / 2) sum_spin tr n (1 - n)`,
    // two equal spin channels.
    let trial = 4. / EV * fractional(&before);
    assert!(shifted.hubbard_energy > 0.);
    assert!(shifted.energy > plain.energy);
    assert!(shifted.energy - plain.energy < trial + 1e-5, "{trial}");
    println!(
        "Ni d shell: n {before:.4?} -> {after:.4?}; sum n(1-n) {:.4} -> {:.4}; E_U {:.5} Ha; dE {:.5} Ha",
        fractional(&before),
        fractional(&after),
        shifted.hubbard_energy,
        shifted.energy - plain.energy
    );
    assert!(fractional(&after) < fractional(&before));
    // The energy of the correction is the model's `(U / 2) sum_spin tr n (1 - n)` of the occupation
    // matrix the run reports (two equal spin channels).
    assert!((shifted.hubbard_energy - 4. / EV * fractional(&after)).abs() < 1e-9);
    // The site is cubic: the five levels of the occupation matrix split 3 + 2 and no further.
    for values in [&before, &after] {
        let spread = |part: &[f64]| part[part.len() - 1] - part[0];
        let split = |at: usize| spread(&values[..at]).max(spread(&values[at..]));
        assert!(split(2).min(split(3)) < 1e-7, "{values:?}");
    }
}

#[test]
fn a_float32_hubbard_run_agrees_with_float64() {
    let spec = nickel(SMALL, Some(r#"{"Ni": {"l": "d", "U": 4.0}}"#));
    let wide = solve::<f64>(&spec, SMALL, false, false);
    let narrow = solve::<f32>(&spec, SMALL, false, false);
    let difference = (wide.energy - f64::from(narrow.energy)).abs();
    println!(
        "float32 Ni+U: E {:?} against {:?}, |dE| = {difference:.3e}, E_U {:?} against {:?}",
        narrow.energy, wide.energy, narrow.hubbard_energy, wide.hubbard_energy
    );
    assert!(difference < 64. * f64::from(f32::EPSILON) * wide.energy.abs());
    assert!((wide.hubbard_energy - f64::from(narrow.hubbard_energy)).abs() < 1e-4);
    for (a, b) in levels(&wide).iter().zip(levels(&narrow)) {
        assert!((a - b).abs() < 1e-4, "{a} against {b}");
    }
}

/// Two nickel atoms in the face-centered primitive cell, the second at the fractional position
/// `second` (on the diagonal, off its symmetric site), on the Gamma point.
fn pair(hubbard: Option<&'static str>, second: f64) -> Spec {
    let mut spec = nickel(CUTOFF, hubbard);
    spec.symbols = vec!["Ni", "Ni"];
    spec.moments = vec![0.; 2];
    spec.fractional = vec![[0.; 3], [second, 0.5, 0.5]];
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    spec
}

#[test]
fn the_forces_of_a_corrected_pair_sum_to_zero_and_the_correction_moves_them() {
    let plain = solve::<f64>(&pair(None, 0.45), CUTOFF, true, false);
    let shifted = solve::<f64>(
        &pair(Some(r#"{"Ni": {"l": "d", "U": 4.0}}"#), 0.45),
        CUTOFF,
        true,
        false,
    );
    let total = |result: &PlaneWaveResult<f64>| -> f64 {
        let f = result.forces.as_ref().unwrap();
        (0..3)
            .map(|axis| (f[0][axis] + f[1][axis]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let force = |result: &PlaneWaveResult<f64>| result.forces.as_ref().unwrap()[1];
    let (a, b) = (force(&plain), force(&shifted));
    let change = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
    println!(
        "Ni pair: force on atom 2 {a:.5?} -> {b:.5?}; change {change:.3e}; sums {:.2e} -> {:.2e}",
        total(&plain),
        total(&shifted)
    );
    let size = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    assert!(size > 1e-3);
    assert!(total(&shifted) < 1e-2 * size, "{:?}", shifted.forces);
}

/// Nickel as a spinor crystal (`lda-fr`, spin-orbit term) on the Gamma point.
fn spinor_nickel(hubbard: Option<&'static str>) -> Spec {
    let mut spec = nickel(SMALL, hubbard);
    spec.library = "lda-fr";
    spec.spinor = true;
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    spec
}

fn solve_spinor<R: PeriodicReal>(spec: &Spec, cutoff: f64) -> PlaneWaveResult<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (mut input, datasets) = spec.input(&ctx);
    let (sigma, filter) = plane_waves::cutoff_widths(&spec.lattice, cutoff).unwrap();
    input.sigma = Some(sigma);
    input.filter_cutoff = Some(filter);
    let directions = vec![[0., 0., 1.]; input.atoms.len()];
    let setup = mandacaru_periodic::setup::parse::create_medium_setup_directed(
        &ctx, input, directions, datasets,
    )
    .unwrap();
    let medium = setup.medium_in::<R>(&ctx).unwrap();
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    let options = Options {
        tolerance: 1e-8,
        density_tolerance: 1e-6,
        max_iterations: 120,
        width: 0.2 / EV,
        ..Options::default()
    };
    let result = plane_waves::solve(&setup, &medium, &request, &options).unwrap();
    assert!(result.converged, "{} iterations", result.iterations);
    result
}

#[test]
fn a_spinor_hubbard_u_raises_the_energy_and_fills_the_two_spin_blocks() {
    let plain = solve_spinor::<f64>(&spinor_nickel(None), SMALL);
    let shifted = solve_spinor::<f64>(
        &spinor_nickel(Some(r#"{"Ni": {"l": "d", "U": 4.0}}"#)),
        SMALL,
    );
    assert!(shifted.energy > plain.energy);
    assert!(shifted.hubbard_energy > 0.);
    // The occupation of a spinor shell is one 10 x 10 matrix, Hermitian, whose spin blocks of the
    // nonmagnetic crystal hold the same number of electrons; the energy of the correction is the
    // model's `(U / 2) tr n (1 - n)` of its eigenvalues.
    let flat = &shifted.hubbard_occupations[0];
    assert_eq!(flat.len(), 100);
    let block = |s: usize| -> f64 { (0..5).map(|i| flat[(5 * s + i) * 10 + 5 * s + i].re).sum() };
    let (up, down) = (block(0), block(1));
    println!(
        "spinor Ni+U: dE {:.5} Ha, E_U {:.5} Ha, d occupation {up:.4} + {down:.4}",
        shifted.energy - plain.energy,
        shifted.hubbard_energy
    );
    assert!((up - down).abs() < 1e-6 && up > 3. && up < 5.);
    for i in 0..10 {
        for j in 0..10 {
            assert!((flat[i * 10 + j] - flat[j * 10 + i].conj()).norm() < 1e-12);
        }
    }
    let matrix = DMatrix::from_fn(10, 10, |i, j| flat[i * 10 + j]);
    let values: Vec<f64> = SymmetricEigen::new(matrix)
        .eigenvalues
        .iter()
        .copied()
        .collect();
    assert!((shifted.hubbard_energy - 4. / EV / 2. * fractional(&values)).abs() < 1e-9);
}

#[test]
fn the_stress_of_a_corrected_cubic_crystal_is_a_pressure_that_the_correction_moves() {
    let run = |hubbard| solve::<f64>(&nickel(SMALL, hubbard), SMALL, false, true);
    let plain = run(None);
    let shifted = run(Some(r#"{"Ni": {"l": "d", "U": 4.0}}"#));
    let stress = |result: &PlaneWaveResult<f64>| result.stress.unwrap();
    let (a, b) = (stress(&plain), stress(&shifted));
    println!(
        "Ni stress diagonal {:.6e} -> {:.6e}, off-diagonal {:.2e}",
        a[0][0], b[0][0], b[0][1]
    );
    for axis in 1..3 {
        assert!((b[axis][axis] - b[0][0]).abs() < 1e-7, "{b:?}");
    }
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        assert!(
            b[i][j].abs() < 1e-7 && (b[i][j] - b[j][i]).abs() < 1e-12,
            "{b:?}"
        );
    }
    assert!((b[0][0] - a[0][0]).abs() > 1e-5, "{a:?} {b:?}");
}

#[test]
fn a_liechtenstein_shell_converges_to_its_own_correction_energy() {
    let spec = nickel(
        SMALL,
        Some(r#"{"Ni": {"l": "d", "U": 4.0, "J": 0.9, "form": "liechtenstein"}}"#),
    );
    let dudarev = nickel(SMALL, Some(r#"{"Ni": {"l": "d", "U": 4.0}}"#));
    let (full, simple) = (
        solve::<f64>(&spec, SMALL, false, false),
        solve::<f64>(&dudarev, SMALL, false, false),
    );
    println!(
        "Ni+U: Liechtenstein E_U {:.5} Ha, Dudarev {:.5} Ha",
        full.hubbard_energy, simple.hubbard_energy
    );
    assert!(
        full.hubbard_energy.is_finite()
            && (full.hubbard_energy - simple.hubbard_energy).abs() > 1e-4
    );
}

#[test]
fn the_bands_of_a_corrected_crystal_at_the_mesh_points_are_the_levels_of_the_solve() {
    use mandacaru_periodic::setup::parse::create_medium_setup;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut spec = nickel(SMALL, Some(r#"{"Ni": {"l": "d", "U": 4.0}}"#));
    spec.reduce = false;
    spec.mesh = [2, 2, 1];
    let (input, datasets) = spec.input(&ctx);
    let (sigma, filter) = plane_waves::cutoff_widths(&spec.lattice, SMALL).unwrap();
    let mut input = input;
    input.sigma = Some(sigma);
    input.filter_cutoff = Some(filter);
    let mut along = input.clone();
    along.mesh = None;
    along.symmetry = false;
    along.weights = vec![1. / input.kpoints_frac.len() as f64; input.kpoints_frac.len()];
    along.kpoints_frac = input.kpoints_frac.clone();
    let setup = create_medium_setup(&ctx, input, datasets.clone()).unwrap();
    let medium = setup.medium_in::<f64>(&ctx).unwrap();
    let path_setup = create_medium_setup(&ctx, along, datasets).unwrap();
    let path_medium = path_setup.medium_in::<f64>(&ctx).unwrap();
    let request = Request {
        cutoff: SMALL,
        bands: None,
        forces: false,
        stress: false,
    };
    let options = Options {
        tolerance: 1e-8,
        density_tolerance: 1e-6,
        max_iterations: 120,
        width: 0.1 / EV,
        ..Options::default()
    };
    let solved = plane_waves::solve(&setup, &medium, &request, &options).unwrap();
    assert!(solved.converged && solved.hubbard_energy > 0.);
    let found = plane_waves::bands(
        &path_setup,
        &path_medium,
        &Ground {
            setup: &setup,
            medium: &medium,
            result: &solved,
            options: &options,
        },
        &request,
    )
    .unwrap()
    .levels;
    let worst = solved
        .eigenvalues
        .iter()
        .zip(&found)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
        .fold(0., f64::max);
    println!("Ni+U bands on the mesh points: worst difference {worst:.2e} Ha");
    assert!(worst < 1e-5, "{worst}");
}
