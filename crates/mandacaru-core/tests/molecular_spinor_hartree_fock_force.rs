//! The analytic force of a spinor (generalized) Hartree-Fock state, `spinor_hartree_fock_gradient`.
//!
//! * The collinear twin: without spin-orbit coupling the Hartree-Fock functional is invariant under
//!   a global spin rotation, so a converged unrestricted state turned to a general axis is a
//!   stationary spinor state with the unrestricted energy and force, term by term.
//!
//! The gate is the plan's: the force of the turned state equals the unrestricted force to 1e-10
//! Ha/Bohr, and every term the two share (the grid terms of the charge channel, the exchange on the
//! grid and in the compensation charges, the sphere projections) agrees to the same bound.
mod paw_molecular_support;

use mandacaru_core::{molecular::ScfOptions, quantum::C64, Context};
use nalgebra::DMatrix;
use paw_molecular_support::integrals;

type Matrix = DMatrix<C64>;

#[test]
fn a_turned_collinear_state_has_the_unrestricted_hartree_fock_force() {
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let base = integrals(&ctx, &[[0., 0.1, -0.8], [0.05, 0., 0.8]], "dual");
        let m = base.m();
        let options = ScfOptions {
            tolerance: 1e-11,
            max_iterations: 300,
            ..Default::default()
        };
        let (theta, phi) = (1.1f64, 0.7f64);
        let (c, s) = ((theta / 2.).cos(), (theta / 2.).sin());
        let u = [
            [C64::new(c, 0.), -C64::from_polar(s, -phi)],
            [C64::from_polar(s, phi), C64::new(c, 0.)],
        ];
        let mut turn = Matrix::zeros(2 * m, 2 * m);
        for a in 0..2 {
            for b in 0..2 {
                for k in 0..m {
                    turn[(a * m + k, b * m + k)] = u[a][b];
                }
            }
        }
        for particles in [[1usize, 0], [2, 0], [3, 0], [2, 1]] {
            let uhf = base.mean_field("uhf", particles, &options).unwrap();
            assert!(uhf.converged, "UHF {particles:?}");
            let mut d = Matrix::zeros(2 * m, 2 * m);
            d.view_mut((0, 0), (m, m)).copy_from(&uhf.densities[0]);
            d.view_mut((m, m), (m, m)).copy_from(&uhf.densities[1]);
            let turned = &turn * d * turn.adjoint();
            let energy = base.spinor_hartree_fock_energy(&turned).unwrap();
            assert!(
                (energy - uhf.electronic_energy).abs() < 1e-9,
                "{particles:?}: {energy} vs {}",
                uhf.electronic_energy
            );
            let spinor = base
                .spinor_hartree_fock_gradient_of(&turned, energy)
                .unwrap();
            let collinear = base.gradient(&uhf).unwrap();
            let gap = |a: &[f64], b: &[f64]| {
                a.iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f64, f64::max)
            };
            for (name, values) in spinor.terms.iter() {
                let other = collinear
                    .terms
                    .iter()
                    .find(|(n, _)| n == name)
                    .map(|(_, b)| gap(values.as_slice(), b.as_slice()));
                eprintln!("  {particles:?} {name}: spinor - UHF {other:?}");
            }
            for (name, values) in spinor.terms.iter() {
                if let Some((_, other)) = collinear.terms.iter().find(|(n, _)| n == name) {
                    let miss = gap(values.as_slice(), other.as_slice());
                    assert!(miss < 1e-10, "{particles:?} {name}: {miss:e}");
                }
            }
            let total = gap(spinor.total.as_slice(), collinear.total.as_slice());
            let size = collinear
                .total
                .as_slice()
                .iter()
                .fold(0f64, |m, v| m.max(v.abs()));
            eprintln!("HF {particles:?}, turned: max |F(spinor) - F(UHF)| = {total:.2e} (force {size:.3e})");
            assert!(size > 1e-3, "{particles:?}: no force");
            assert!(
                total < 1e-10,
                "{particles:?}: total force differs by {total:e}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// HBr on the fully relativistic PBE set (`pbe-fr`, spin-orbit term on), closed shell and the
/// open-shell cation: the analytic force of the converged spinor Hartree-Fock state is the central
/// difference of the energy of its own orthonormal-frame density at displaced geometries (the
/// fixed-density oracle: the derivative of a stationary state, the molecular spin-orbit
/// convention), two Richardson levels. `tolerance` in eV/A.
fn spin_orbit_force_gate(particles: [usize; 2], tolerance: f64) {
    use mandacaru_core::{molecular::forces::Gradient, paw::molecular::Arrays};
    use paw_molecular_support::{analytic_shells, molecule_with};
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    {
        let root = std::path::PathBuf::from(
            std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
        );
        let file = |e: &str| {
            root.join("pbe-fr")
                .join(format!("{e}.parquet"))
                .to_string_lossy()
                .into_owned()
        };
        let positions = [[0.03, -0.02, 0.01], [0.21, 0.14, 2.75]];
        let base = molecule_with(
            &ctx,
            &[35, 1],
            &positions,
            12.,
            0.5,
            (
                vec![
                    serde_json::json!({ "file": file("Br") }),
                    serde_json::json!({ "file": file("H") }),
                ],
                vec![0, 1],
                Arrays::new(),
            ),
            "raw",
            &analytic_shells(&[0, 1]),
            &[("spin_orbit", serde_json::json!(true))],
        );
        let options = ScfOptions {
            tolerance: 1e-12,
            max_iterations: 400,
            ..Default::default()
        };
        let state = base.mean_field("ghf", particles, &options).unwrap();
        assert!(state.converged, "GHF {particles:?}");
        let m = base.m();
        let magnetization = (1..4)
            .map(|a| {
                mandacaru_core::models::noncollinear::component(&state.densities[0], m, a)
                    .map(|v| v.re)
                    .norm()
            })
            .fold(0f64, f64::max);
        eprintln!("HBr {particles:?}: max |Re D_a| = {magnetization:.3e}");
        let analytic: Gradient = base.gradient(&state).unwrap();
        let so = analytic
            .terms
            .iter()
            .find(|(n, _)| *n == "spin_orbit/projections")
            .map(|(_, b)| b.as_slice().iter().fold(0f64, |m, v| m.max(v.abs())))
            .unwrap_or(0.);
        assert!(
            so > 1e-6,
            "the spin-orbit force term is not exercised: {so:e}"
        );
        let d = state.densities[0].clone();
        let energy = |atom: usize, axis: usize, step: f64| {
            let mut moved = positions;
            moved[atom][axis] += step;
            let geometry = mandacaru_core::Geometry::new(
                base.geometry.numbers().to_vec(),
                moved.to_vec(),
                *base.geometry.cell(),
                base.geometry.pbc(),
                mandacaru_core::LengthUnit::Bohr,
            )
            .unwrap();
            let integrals = base.at_geometry(geometry).unwrap();
            integrals.spinor_hartree_fock_energy(&d).unwrap() + integrals.nuclear
        };
        let to_ev = 27.211386245988 / 0.529177210903;
        let mut worst = 0f64;
        for atom in 0..2 {
            for axis in [0, 2] {
                let central: Vec<f64> = [4e-3, 2e-3, 1e-3]
                    .iter()
                    .map(|&h| (energy(atom, axis, h) - energy(atom, axis, -h)) / (2. * h))
                    .collect();
                let first: Vec<f64> = central
                    .windows(2)
                    .map(|w| (4. * w[1] - w[0]) / 3.)
                    .collect();
                let oracle = (16. * first[1] - first[0]) / 15.;
                let value = analytic.total.as_slice()[3 * atom + axis];
                let miss = (value - oracle).abs() * to_ev;
                eprintln!(
                    "HBr {particles:?} atom {atom} axis {axis}: analytic {value:+.12e}, oracle {oracle:+.12e}, miss {miss:.2e} eV/A"
                );
                worst = worst.max(miss);
            }
        }
        assert!(
            worst < tolerance,
            "{particles:?}: worst miss {worst:.2e} eV/A"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 22 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_hartree_fock_force -- --ignored --exact a_closed_shell_spin_orbit_force_is_the_fixed_density_finite_difference"]
fn a_closed_shell_spin_orbit_force_is_the_fixed_density_finite_difference() {
    spin_orbit_force_gate([4, 4], 5e-7);
}

#[test]
#[ignore = "slow: 41 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_hartree_fock_force -- --ignored --exact an_open_shell_spin_orbit_force_is_the_fixed_density_finite_difference"]
fn an_open_shell_spin_orbit_force_is_the_fixed_density_finite_difference() {
    spin_orbit_force_gate([4, 3], 5e-7);
}
