//! The screened hybrid HSE06 and the meta-GGA r2SCAN on the two-component plane-wave ground state
//! (a fully relativistic dataset): the exact exchange of a mesh halved by time reversal is that of
//! the whole mesh (the Kramers partners `i sigma_y psi^*`), a magnet has the energy, forces and stress
//! of any direction of its moment (the spin-orbit term of hydrogen is negligible), the forces sum
//! to zero and pull a stretched bond back.

use crate::plane_waves_forces::{forces, hydrogen, EV};
use crate::plane_waves_spinor_gradients::{
    largest_difference, run_spinor, run_spinor_along, stress_of,
};
use crate::setup_support::Spec;
use mandacaru_math::Real;
use mandacaru_periodic::plane_waves::PlaneWaveResult;

/// Two hydrogen atoms in a box of 8 Bohr, the fully relativistic set, on the mesh `mesh` listed
/// whole or halved by time reversal.
fn pair(functional: &'static str, bond: f64, mesh: [usize; 3], reduce: bool, cutoff: f64) -> Spec {
    let mut spec = hydrogen(cutoff, 8., &[[0., 0., -0.5 * bond], [0., 0., 0.5 * bond]]);
    spec.library = "pbe-fr";
    spec.functional = functional;
    spec.spinor = true;
    spec.mesh = mesh;
    spec.reduce = reduce;
    spec
}

#[test]
fn hse06_on_a_mesh_halved_by_time_reversal_gives_the_spinor_energy_forces_and_stress_of_the_whole_mesh(
) {
    let cutoff = 3.;
    let whole = run_spinor::<f64>(&pair("hse06", 1.9, [3, 1, 1], false, cutoff), cutoff);
    let halved = run_spinor::<f64>(&pair("hse06", 1.9, [3, 1, 1], true, cutoff), cutoff);
    let energy = (whole.energy - halved.energy).report().abs();
    let exchange = (whole.exchange_energy - halved.exchange_energy)
        .report()
        .abs();
    let force = largest_difference(&forces(&whole), &forces(&halved));
    let stress = largest_difference(&stress_of(&whole), &stress_of(&halved));
    println!(
        "spinor HSE06 H2, {} -> {} points: energy {energy:.2e} Ha, exchange {exchange:.2e}, force {force:.2e}, stress {stress:.2e}",
        whole.plane_waves.len(),
        halved.plane_waves.len()
    );
    assert!(halved.plane_waves.len() < whole.plane_waves.len());
    assert!(whole.exchange_energy.report() < -0.05);
    assert!(energy < 1e-6 && exchange < 1e-6, "{energy} {exchange}");
    assert!(force < 1e-5 && stress < 1e-7, "{force} {stress}");
}

#[test]
fn hse06_on_a_mesh_reduced_by_the_space_group_gives_the_spinor_energy_forces_and_stress_of_the_whole_mesh(
) {
    let cutoff = 2.5;
    let whole = run_spinor::<f64>(&pair("hse06", 1.9, [2, 2, 1], false, cutoff), cutoff);
    let reduced = run_spinor::<f64>(&pair("hse06", 1.9, [2, 2, 1], true, cutoff), cutoff);
    let energy = (whole.energy - reduced.energy).report().abs();
    let exchange = (whole.exchange_energy - reduced.exchange_energy)
        .report()
        .abs();
    let force = largest_difference(&forces(&whole), &forces(&reduced));
    let stress = largest_difference(&stress_of(&whole), &stress_of(&reduced));
    println!(
        "spinor HSE06 H2, {} -> {} points: energy {energy:.2e} Ha, exchange {exchange:.2e}, force {force:.2e}, stress {stress:.2e}",
        whole.plane_waves.len(),
        reduced.plane_waves.len()
    );
    assert!(reduced.plane_waves.len() < whole.plane_waves.len());
    assert!(whole.exchange_energy.report() < -0.05);
    assert!(energy < 1e-6 && exchange < 1e-6, "{energy} {exchange}");
    assert!(force < 1e-5 && stress < 1e-7, "{force} {stress}");
}

/// The energy and the exchange energy of a spinor hydrogen atom with a moment of one Bohr magneton
/// along `z` in a box of 7 Bohr, on the 2 x 2 x 1 mesh listed whole or reduced by the setup, and the
/// number of points listed.
fn magnetic_atom_on_a_mesh(reduce: bool) -> (usize, f64, f64, usize) {
    use mandacaru_math::Context;
    use mandacaru_periodic::plane_waves::{self, Request};
    let cutoff = 2.;
    let mut spec = hydrogen(cutoff, 7., &[[0., 0., 0.]]);
    spec.library = "pbe-fr";
    spec.functional = "hse06";
    spec.spinor = true;
    spec.spin = true;
    spec.moments = vec![1.];
    spec.mesh = [2, 2, 1];
    spec.reduce = reduce;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let setup = mandacaru_periodic::setup::parse::create_medium_setup_directed(
        &ctx,
        input,
        vec![[0., 0., 1.]],
        datasets,
    )
    .unwrap();
    let medium = setup.medium_in::<f64>(&ctx).unwrap();
    let antiunitary = if reduce {
        medium.image_census().unwrap().reversed
    } else {
        0
    };
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    let result = plane_waves::solve(
        &setup,
        &medium,
        &request,
        &crate::plane_waves_forces::options(1e-9, 1e-7),
    )
    .unwrap();
    assert!(result.converged, "{} iterations", result.iterations);
    assert!(result.magnetization.report() > 0.99);
    (
        result.plane_waves.len(),
        result.energy.report(),
        result.exchange_energy.report(),
        antiunitary,
    )
}

#[test]
fn hse06_on_a_mesh_reduced_by_the_magnetic_group_gives_the_energy_of_the_whole_mesh() {
    let started = std::time::Instant::now();
    let (whole_points, whole, whole_exchange, _) = magnetic_atom_on_a_mesh(false);
    let middle = started.elapsed().as_secs_f64();
    let (points, reduced, reduced_exchange, antiunitary) = magnetic_atom_on_a_mesh(true);
    println!(
        "magnetic spinor HSE06 atom, {whole_points} -> {points} points ({antiunitary} antiunitary images): energy {:.2e} Ha, exchange {:.2e} Ha ({middle:.1} s, {:.1} s)",
        (whole - reduced).abs(),
        (whole_exchange - reduced_exchange).abs(),
        started.elapsed().as_secs_f64() - middle
    );
    assert!(points < whole_points);
    assert!(
        antiunitary > 0,
        "no image was reached through an antiunitary operation"
    );
    assert!(whole_exchange < -0.03);
    assert!((whole - reduced).abs() < 1e-6);
    assert!((whole_exchange - reduced_exchange).abs() < 1e-6);
}

#[test]
fn hse06_forces_of_a_stretched_spinor_bond_sum_to_zero_and_pull_it_back() {
    let cutoff = 3.;
    let result = run_spinor::<f64>(&pair("hse06", 2.6, [1, 1, 1], false, cutoff), cutoff);
    let f = forces(&result);
    println!("spinor HSE06 H2 stretched: forces {f:?}");
    assert!(f[0][2] > 1e-2 && f[1][2] < -1e-2, "{f:?}");
    assert!((f[0][2] + f[1][2]).abs() < 1e-5, "{f:?}");
}

#[test]
fn r2scan_forces_of_a_stretched_spinor_bond_sum_to_zero_and_pull_it_back() {
    let cutoff = 4.;
    let result = run_spinor::<f64>(&pair("r2scan", 2.6, [1, 1, 1], false, cutoff), cutoff);
    let f = forces(&result);
    println!("spinor r2SCAN H2 stretched: forces {f:?}");
    assert!(f[0][2] > 1e-2 && f[1][2] < -1e-2, "{f:?}");
    assert!((f[0][2] + f[1][2]).abs() < 1e-5, "{f:?}");
}

/// A lithium atom of the fully relativistic set with its moment along `direction`.
fn lithium_along(
    functional: &'static str,
    cutoff_ev: f64,
    direction: [f64; 3],
) -> PlaneWaveResult<f64> {
    let cutoff = cutoff_ev / EV;
    let mut spec = hydrogen(cutoff, 7., &[[0.; 3]]);
    spec.symbols = vec!["Li"];
    spec.library = "pbe-fr";
    spec.functional = functional;
    spec.spinor = true;
    spec.spin = true;
    spec.moments = vec![1.];
    run_spinor_along::<f64>(&spec, cutoff, direction)
}

fn lithium_invariance(functional: &'static str, cutoff_ev: f64) {
    let along_z = lithium_along(functional, cutoff_ev, [0., 0., 1.]);
    let along_x = lithium_along(functional, cutoff_ev, [1., 0., 0.]);
    let energy = (along_z.energy - along_x.energy).report().abs();
    let stress = largest_difference(&stress_of(&along_z), &stress_of(&along_x));
    let force = forces(&along_z)
        .iter()
        .chain(forces(&along_x).iter())
        .flatten()
        .fold(0f64, |a, f| a.max(f.abs()));
    println!(
        "spinor {functional} Li atom, z against x: moment {:.3}, energy {energy:.2e} Ha, stress {stress:.2e}, largest force {force:.2e}",
        along_z.magnetization.report()
    );
    assert!(along_z.magnetization.report() > 0.9);
    assert!(
        energy < 1e-5 && stress < 1e-6 && force < 1e-5,
        "{energy} {stress} {force}"
    );
}

#[test]
fn hse06_energy_and_stress_of_a_magnetic_atom_do_not_depend_on_the_direction_of_its_moment() {
    lithium_invariance("hse06", 300.);
}

#[test]
fn r2scan_four_pauli_channels_of_a_magnetic_crystal_without_moments_give_the_forces_and_stress_of_two(
) {
    let cutoff = 2.;
    let mut plain = hydrogen(cutoff, 5., &[[0., 0., -1.2], [0., 0., 1.2]]);
    plain.library = "pbe-fr";
    plain.functional = "r2scan";
    plain.spinor = true;
    let mut magnetic = plain.clone();
    magnetic.spin = true;
    magnetic.moments = vec![0.; 2];
    let two = run_spinor::<f64>(&plain, cutoff);
    let four = run_spinor::<f64>(&magnetic, cutoff);
    let energy = (two.energy - four.energy).report().abs();
    let force = largest_difference(&forces(&two), &forces(&four));
    let stress = largest_difference(&stress_of(&two), &stress_of(&four));
    println!(
        "spinor r2SCAN H2: four against two channels: energy {energy:.2e} Ha, force {force:.2e}, stress {stress:.2e}, moment {:.1e}, iterations {} and {}",
        four.magnetization.report(),
        two.iterations,
        four.iterations
    );
    assert_eq!(four.density.len(), 4 * two.density.len());
    assert!(four.magnetization.report() < 1e-6);
    assert!(
        energy < 1e-7 && force < 1e-5 && stress < 1e-7,
        "{energy} {force} {stress}"
    );
}

/// A stretched spinor bond at float32 pulls back like the float64 one, to float32 rounding.
fn float32_follows_float64(functional: &'static str, cutoff: f64) {
    let spec = pair(functional, 2.6, [1, 1, 1], false, cutoff);
    let wide = run_spinor::<f64>(&spec, cutoff);
    let narrow = run_spinor::<f32>(&spec, cutoff);
    let (fw, fn_) = (forces(&wide), forces(&narrow));
    let force = largest_difference(&fw, &fn_);
    let stress = largest_difference(&stress_of(&wide), &stress_of(&narrow));
    let energy = (wide.energy.report() - narrow.energy.report()).abs();
    println!(
        "spinor {functional} H2 stretched, float32 against float64: energy {energy:.2e} Ha, force {force:.2e}, stress {stress:.2e}"
    );
    assert!(fn_[0][2] > 1e-2 && fn_[1][2] < -1e-2, "{fn_:?}");
    assert!(
        energy < 1e-4 && force < 2e-3 && stress < 1e-5,
        "{energy} {force} {stress}"
    );
}

#[test]
fn hse06_float32_spinor_on_a_mesh_reduced_by_the_space_group_follows_float64() {
    let cutoff = 2.5;
    let spec = pair("hse06", 2.6, [2, 2, 1], true, cutoff);
    let wide = run_spinor::<f64>(&spec, cutoff);
    let narrow = run_spinor::<f32>(&spec, cutoff);
    let force = largest_difference(&forces(&wide), &forces(&narrow));
    let stress = largest_difference(&stress_of(&wide), &stress_of(&narrow));
    let energy = (wide.energy.report() - narrow.energy.report()).abs();
    println!(
        "spinor HSE06 H2 on {} points, float32 against float64: energy {energy:.2e} Ha, force {force:.2e}, stress {stress:.2e}",
        narrow.plane_waves.len()
    );
    assert_eq!(narrow.plane_waves.len(), 3);
    assert!(
        energy < 1e-4 && force < 2e-3 && stress < 1e-5,
        "{energy} {force} {stress}"
    );
}

#[test]
fn hse06_float32_spinor_follows_float64_in_forces_and_stress() {
    float32_follows_float64("hse06", 2.5);
}

#[test]
fn r2scan_float32_spinor_follows_float64_in_forces_and_stress() {
    float32_follows_float64("r2scan", 4.);
}

#[test]
fn r2scan_energy_and_stress_of_a_magnetic_atom_do_not_depend_on_the_direction_of_its_moment() {
    lithium_invariance("r2scan", 220.);
}

/// A fully polarized spinor atom reaches its ground state in about the iterations of the collinear
/// one, without the excursions of the energy a negative minority frame density of the mixed input
/// used to cause (energies of +1.5 Ha, 76 iterations against 19), and its spin moment, the sphere
/// part included, is one Bohr magneton.
#[test]
fn a_polarized_spinor_atom_converges_like_the_collinear_one_without_energy_excursions() {
    let cutoff = 3.;
    let atom = |spinor: bool| {
        let mut spec = hydrogen(cutoff, 8., &[[0., 0., 0.]]);
        spec.library = if spinor { "pbe-fr" } else { "pbe-sr" };
        spec.functional = "pbe";
        spec.spinor = spinor;
        spec.spin = true;
        spec.moments = vec![1.];
        run_spinor_along::<f64>(&spec, cutoff, [0., 0., 1.])
    };
    let (spinor, collinear) = (atom(true), atom(false));
    let highest = spinor
        .history
        .iter()
        .map(|(e, _)| e.report())
        .fold(f64::MIN, f64::max);
    let lowest = spinor
        .history
        .iter()
        .map(|(e, _)| e.report())
        .fold(f64::MAX, f64::min);
    println!(
        "polarized H atom: {} iterations against {} collinear, energy window [{lowest:.6}, {highest:.6}] Ha, moment {:.6}",
        spinor.iterations,
        collinear.iterations,
        spinor.magnetization.report()
    );
    assert!(spinor.iterations <= 2 * collinear.iterations);
    assert!(highest - lowest < 0.05, "{lowest} {highest}");
    assert!((spinor.magnetization.report() - 1.).abs() < 1e-3);
}

/// A hydrogen atom with a moment of one Bohr magneton 2.8 Bohr from a helium atom in a box of 8
/// Bohr (three electrons, a closed-shell neighbor inside the polarized tail), solved at `cutoff`
/// with `functional`, collinear (`pbe-sr`) or as a spinor (`pbe-fr`): the iterations it takes, its
/// energy, whether it converged and its moment.
fn hydrogen_helium_magnet(
    functional: &'static str,
    spinor: bool,
    cutoff: f64,
) -> (usize, bool, f64, f64) {
    use mandacaru_math::Context;
    use mandacaru_periodic::plane_waves::{self, Request};
    let mut spec = crate::plane_waves_spinor_gradients::magnet(cutoff);
    spec.library = if spinor { "pbe-fr" } else { "pbe-sr" };
    spec.functional = functional;
    spec.spinor = spinor;
    spec.lattice = nalgebra::Matrix3::identity() * 8.;
    spec.grid = [crate::plane_waves_forces::grid(cutoff, 8.); 3];
    spec.fractional = vec![[0.5, 0.5, 0.5 - 1.4 / 8.], [0.5, 0.5, 0.5 + 1.4 / 8.]];
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let setup = mandacaru_periodic::setup::parse::create_medium_setup_directed(
        &ctx,
        input,
        vec![[0., 0., 1.]; 2],
        datasets,
    )
    .unwrap();
    let medium = setup.medium_in::<f64>(&ctx).unwrap();
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    let mut options = crate::plane_waves_forces::options(1e-9, 1e-7);
    options.max_iterations = 60;
    let result = plane_waves::solve(&setup, &medium, &request, &options).unwrap();
    (
        result.iterations,
        result.converged,
        result.energy.report(),
        result.magnetization.report(),
    )
}

/// A spinor magnet of two atoms converges like the collinear pair. Its fully polarized tail used
/// to be cut to a minority density of exactly zero at 35 to 55 percent of the grid, which held the
/// density residual at 1e-3 forever (PBE and HSE06 alike).
#[test]
fn a_spinor_magnet_of_two_atoms_converges_like_the_collinear_pair() {
    let (collinear, ok, _, _) = hydrogen_helium_magnet("pbe", false, 3.);
    assert!(ok);
    let (spinor, ok, energy, moment) = hydrogen_helium_magnet("pbe", true, 3.);
    println!("H-He magnet, PBE: spinor {spinor} iterations ({energy:.6} Ha, moment {moment:.4}), collinear {collinear}");
    assert!(ok && moment > 0.99);
    assert!(spinor <= 2 * collinear + 5, "{spinor} against {collinear}");
}

#[test]
fn hse06_a_spinor_magnet_of_two_atoms_converges() {
    let (iterations, ok, energy, moment) = hydrogen_helium_magnet("hse06", true, 3.);
    println!("H-He magnet, HSE06: {iterations} iterations ({energy:.6} Ha, moment {moment:.4})");
    assert!(ok && moment > 0.99);
}
