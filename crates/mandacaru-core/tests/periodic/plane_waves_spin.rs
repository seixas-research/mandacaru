//! The collinear spin-polarized plane-wave ground state: a hydrogen atom in a box carries its one
//! electron's moment and is lower than the unpolarized atom, a closed-shell crystal run with
//! `spin` on and no moments gives the closed-shell energy, the forces and the stress of a
//! polarized cell are those of the energy, and float32 agrees.

use crate::plane_waves_forces::{forces, grid, hydrogen, run, silicon, EV};
use crate::setup_support::{self, Spec};
use mandacaru_math::{Context, Real};
use mandacaru_periodic::{
    plane_waves::{self, PlaneWaveResult, Request},
    real::PeriodicReal,
    setup::parse::create_medium_setup,
    Options,
};
use nalgebra::{Matrix3, Vector3};

/// Low on purpose: the tests check the physics of the spin channels, not the basis limit.
const CUTOFF: f64 = 300. / EV;

fn atom(polarized: bool) -> Spec {
    let mut spec = hydrogen(CUTOFF, 7., &[[0.; 3]]);
    spec.spin = polarized;
    spec.moments = vec![if polarized { 1. } else { 0. }];
    spec
}

fn solved<R: PeriodicReal>(spec: &Spec, stress: bool) -> PlaneWaveResult<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    run::<R>(spec, CUTOFF, stress)
}

#[test]
fn a_hydrogen_atom_in_a_box_has_the_moment_of_its_electron_and_is_below_the_unpolarized_atom() {
    let polarized = solved::<f64>(&atom(true), false);
    let plain = solved::<f64>(&atom(false), false);
    println!(
        "H atom: moment {:.6}, energy polarized {:.6} Ha, unpolarized {:.6} Ha",
        polarized.magnetization.report(),
        polarized.energy.report(),
        plain.energy.report()
    );
    assert!((polarized.magnetization.report() - 1.).abs() < 1e-6);
    assert!(polarized.energy < plain.energy - 0.01);
    assert_eq!(polarized.spins, 2);
    // The one electron sits in the up level: the down level is empty.
    assert!(polarized.occupations[0][0].report() > 0.999);
    assert!(polarized.occupations[1][0].report() < 1e-6);
}

#[test]
fn a_closed_shell_crystal_with_spin_on_and_no_moments_reproduces_the_closed_shell_energy() {
    let cutoff = 5.;
    let plain = run::<f64>(&silicon(cutoff, 0.23, [2, 1, 1]), cutoff, true);
    let mut spec = silicon(cutoff, 0.23, [2, 1, 1]);
    spec.spin = true;
    let spin = run::<f64>(&spec, cutoff, true);
    let gap = (plain.energy.report() - spin.energy.report()).abs();
    let (fp, fs) = (forces(&plain), forces(&spin));
    let force_gap = (0..2)
        .flat_map(|a| (0..3).map(move |i| (a, i)))
        .map(|(a, i)| (fp[a][i] - fs[a][i]).abs())
        .fold(0., f64::max);
    let (sp, ss) = (plain.stress.unwrap(), spin.stress.unwrap());
    let stress_gap = (0..3)
        .flat_map(|a| (0..3).map(move |b| (a, b)))
        .map(|(a, b)| (sp[a][b] - ss[a][b]).abs().report())
        .fold(0., f64::max);
    println!("energy gap {gap:.2e}, force gap {force_gap:.2e}, stress gap {stress_gap:.2e}");
    assert!(spin.magnetization.report().abs() < 1e-8);
    assert!(gap < 1e-7 && force_gap < 1e-6 && stress_gap < 1e-7);
}

/// A hydrogen pair 5 Bohr apart, both moments up: too far to bond, so the two moments stay (at
/// 2.2 Bohr the pair relaxes to the nonmagnetic bond, as it should).
fn triplet_pair() -> Spec {
    let mut spec = hydrogen(CUTOFF, 9., &[[-2.5, 0., 0.], [2.5, 0., 0.]]);
    spec.spin = true;
    spec.moments = vec![1., 1.];
    spec
}

#[test]
fn a_far_pair_keeps_its_two_moments_and_the_forces_are_opposite() {
    let result = solved::<f64>(&triplet_pair(), true);
    let f = forces(&result);
    println!(
        "triplet H2: moment {:.6}, forces {f:?}",
        result.magnetization.report()
    );
    assert!((result.magnetization.report() - 2.).abs() < 1e-3);
    // The pair is translation invariant: the two forces are equal and opposite.
    assert!((f[0][0] + f[1][0]).abs() < 1e-6 && f[0][1].abs() < 1e-8);
    let s = result.stress.unwrap();
    assert!((s[0][1] - s[1][0]).abs() < 1e-9);
}

#[test]
fn a_float32_polarized_atom_agrees_with_float64() {
    let wide = solved::<f64>(&atom(true), false);
    let narrow = solved::<f32>(&atom(true), false);
    println!(
        "float64 {:.6} Ha moment {:.5}; float32 {:.6} Ha moment {:.5}",
        wide.energy.report(),
        wide.magnetization.report(),
        narrow.energy.report(),
        narrow.magnetization.report()
    );
    assert!((wide.energy.report() - narrow.energy.report()).abs() < 1e-3);
    assert!((narrow.magnetization.report() - 1.).abs() < 1e-3);
}

/// Body-centered cubic iron (2.87 A) on a 4 x 4 x 4 mesh reduced by symmetry, with or without spin.
fn iron(spin: bool) -> PlaneWaveResult<f64> {
    let (cutoff, max_iterations) = (14., 60);
    let h = 2.87 / 0.529177210903 / 2.;
    let mut spec = setup_support::silicon();
    spec.library = "lda-sr";
    spec.functional = "lda";
    spec.mesh = [4; 3];
    spec.reduce = true;
    spec.symbols = vec!["Fe"];
    spec.fractional = vec![[0.; 3]];
    spec.lattice = Matrix3::from_columns(&[
        Vector3::new(-h, h, h),
        Vector3::new(h, -h, h),
        Vector3::new(h, h, -h),
    ]);
    spec.spin = spin;
    spec.moments = vec![if spin { 2.5 } else { 0. }];
    spec.grid = [grid(cutoff, 2. * h * 3f64.sqrt() / 2.); 3];
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let setup = create_medium_setup(&ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<f64>(&ctx).unwrap();
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    let options = Options {
        tolerance: 1e-8,
        density_tolerance: 1e-6,
        max_iterations,
        width: 0.1 / EV,
        ..Options::default()
    };
    plane_waves::solve(&setup, &medium, &request, &options).unwrap()
}

#[test]
fn body_centered_iron_is_a_ferromagnet_below_the_unpolarized_crystal() {
    let magnet = iron(true);
    let plain = iron(false);
    println!(
        "Fe: moment {:.4}, energy {:.6} Ha (polarized), {:.6} Ha (unpolarized)",
        magnet.magnetization.report(),
        magnet.free_energy.report(),
        plain.free_energy.report()
    );
    println!(
        "Fe: {} iterations (polarized), {} (unpolarized)",
        magnet.iterations, plain.iterations
    );
    assert!(magnet.converged && plain.converged);
    // The dataset's `s` channel is ill-conditioned (Vanderbilt condition 2678, above the bound of
    // the exact sphere terms): the crystal keeps the linearized terms and says so.
    for run in [&magnet, &plain] {
        let reason = run.sphere_linearization.as_deref().unwrap_or("");
        assert!(reason.contains("Vanderbilt"), "linearization: {reason:?}");
    }
    // The measured moment is 2.2; the LDA value at this lattice constant is about 2.0.
    let moment = magnet.magnetization.report();
    assert!(moment > 1.5 && moment < 2.6, "moment {moment}");
    assert!(magnet.free_energy.report() < plain.free_energy.report() - 0.005);
}

/// A carbon atom (moment 2) alone in a box of unequal sides, open boundaries: its three up `p`
/// levels are split by a few meV, less than the smearing, and two electrons fill them.
fn carbon_in_an_open_box<R: PeriodicReal>(cutoff_ev: f64) -> PlaneWaveResult<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let cutoff = cutoff_ev / EV;
    let side = [12., 13., 14.];
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = "pbe";
    spec.symbols = vec!["C"];
    spec.lattice = Matrix3::from_diagonal(&Vector3::new(side[0], side[1], side[2]));
    spec.fractional = vec![[0.5; 3]];
    spec.moments = vec![2.];
    spec.spin = true;
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    spec.grid = [
        grid(cutoff, side[0]),
        grid(cutoff, side[1]),
        grid(cutoff, side[2]),
    ];
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let setup = create_medium_setup(&ctx, input, datasets)
        .unwrap()
        .with_open_boundaries()
        .unwrap();
    let medium = setup.medium_in::<R>(&ctx).unwrap();
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    // A density residual float32 can reach is set per type: the levels of the p shell are 1 to 20 meV
    // apart, and the rounding of the states rotates them into each other.
    let density_tolerance = if std::mem::size_of::<R>() == 4 {
        1e-3
    } else {
        Options::default().density_tolerance
    };
    let options = Options {
        width: 0.05 / EV,
        density_tolerance,
        max_iterations: 60,
        ..Options::default()
    };
    plane_waves::solve(&setup, &medium, &request, &options).unwrap()
}

#[test]
fn a_carbon_atom_in_a_box_of_unequal_sides_settles_in_its_broken_symmetry_state() {
    let atom = carbon_in_an_open_box::<f64>(170.);
    let up: Vec<f64> = atom.occupations[0].iter().map(|o| o.report()).collect();
    println!(
        "C in an open box: moment {:.5}, {} iterations, up occupations {:?}, free energy {:.6} Ha",
        atom.magnetization,
        atom.iterations,
        &up[..4],
        atom.free_energy
    );
    assert!(atom.converged);
    assert!((atom.magnetization - 2.).abs() < 1e-3);
    // The s level is full; of the three p levels two hold their electron and the third is empty
    // (the symmetric state has 2/3 in each, and the unfinished runs sit near it).
    assert!(
        up[0] > 0.999 && up[1] > 0.95 && up[2] > 0.9 && up[3] < 0.1,
        "{up:?}"
    );
    assert!(atom.iterations < 45, "{} iterations", atom.iterations);
}

#[test]
fn the_float32_carbon_atom_in_a_box_of_unequal_sides_settles_where_float64_does() {
    let wide = carbon_in_an_open_box::<f64>(110.);
    let narrow = carbon_in_an_open_box::<f32>(110.);
    let occupations = |r: &[f64]| r[..4].to_vec();
    let up64 = occupations(
        &wide.occupations[0]
            .iter()
            .map(|o| o.report())
            .collect::<Vec<_>>(),
    );
    let up32 = occupations(
        &narrow.occupations[0]
            .iter()
            .map(|o| o.report())
            .collect::<Vec<_>>(),
    );
    println!(
        "C in an open box, 110 eV: float64 {} iterations, {:.8} Ha, {:?}; float32 {} iterations, {:.8} Ha, {:?}",
        wide.iterations, wide.free_energy, up64, narrow.iterations, narrow.free_energy.report(), up32
    );
    assert!(wide.converged && narrow.converged);
    // The same electronic state: the broken-symmetry occupations (two p levels held, one nearly
    // empty), the same moment, the same energy to float32's rounding of a total of 5 Hartree.
    assert!((narrow.magnetization.report() - 2.).abs() < 1e-2);
    // The empty level of the broken-symmetry state sits on a flat energy surface: float32 runs
    // that agree with float64 to 4e-6 Ha in the total (and among themselves to 1e-5) put 0.080 to
    // 0.086 of an electron on it against float64's 0.0798, so the occupations are compared to 1e-2.
    for (a, b) in up64.iter().zip(&up32) {
        assert!((a - b).abs() < 1e-2, "{up64:?} against {up32:?}");
    }
    assert!(up32[1] > 0.9 && up32[2] > 0.9 && up32[3] < 0.15, "{up32:?}");
    assert!((narrow.free_energy.report() - wide.free_energy).abs() < 1e-4);
    assert!(
        narrow.iterations * 10 <= wide.iterations * 13,
        "{} iterations against {}",
        narrow.iterations,
        wide.iterations
    );
}
