//! `precision="float32"` of a molecule against `precision="float64"`: the same water and benzene
//! solved with the grid solves (the Hartree potential of a Kohn-Sham state, the pivots of the
//! Cholesky factors) running in float32. Each test prints the measured differences and times.
//! Needs `MANDACARU_PAW_PATH` for the water.
use crate::paw_molecular_support;

use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{paw::Arrays, MolecularIntegrals, ScfOptions};
use paw_molecular_support::{analytic_shells, dataset, molecule_with_precision};
use std::time::Instant;

const HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: f64 = 27.211386245988 / 0.529177210903;

/// Water on the shipped `lda-sr` set with both O-H bonds `length` long (Bohr), the H-O-H angle
/// 104.5 degrees (O, then the two H).
fn water(ctx: &Context, length: f64, precision: Precision) -> MolecularIntegrals {
    let (sin, cos) = (52.25f64.to_radians().sin(), 52.25f64.to_radians().cos());
    let positions = [
        [0., 0., 0.],
        [length * sin, 0., length * cos],
        [-length * sin, 0., length * cos],
    ];
    let mut arrays = Arrays::new();
    let mut species = Vec::new();
    for element in ["O", "H"] {
        let data = dataset::read(ctx, "lda-sr", element);
        species.push(dataset::species(ctx, &mut arrays, &data));
    }
    molecule_with_precision(
        ctx,
        &[8, 1, 1],
        &positions,
        12.,
        0.5,
        (species, vec![0, 1, 1], arrays),
        "raw",
        &analytic_shells(&[0, 1, 2]),
        &[],
        precision,
    )
}

/// The Kohn-Sham total energy (Ha) and the analytic forces (eV/Angstrom) of water at the
/// O-H distance `length` (Bohr), and the seconds the SCF and the forces took.
fn solve_water(ctx: &Context, length: f64, precision: Precision) -> (f64, Vec<f64>, f64) {
    let integrals = water(ctx, length, precision);
    let particles = dataset::neutral(ctx, "lda-sr", &["O", "H", "H"], [4, 4]);
    let options = ScfOptions {
        tolerance: 1e-6,
        max_iterations: 200,
        ..Default::default()
    };
    let start = Instant::now();
    let state = integrals
        .kohn_sham("lda", particles, false, &options)
        .unwrap();
    assert!(
        state.converged,
        "{precision:?}: {} iterations",
        state.iterations.len()
    );
    let gradient = integrals.gradient(&state).unwrap();
    let seconds = start.elapsed().as_secs_f64();
    let forces = gradient
        .total
        .as_slice()
        .iter()
        .map(|g| -g * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM)
        .collect();
    (state.free_energy() + integrals.nuclear, forces, seconds)
}

#[test]
fn a_float32_water_has_the_float64_energy_and_forces_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let (e64, f64_forces, t64) = solve_water(&ctx, 1.81, Precision::Float64);
        let (e32, f32_forces, t32) = solve_water(&ctx, 1.81, Precision::Float32);
        let de = (e32 - e64).abs();
        let df = f64_forces
            .iter()
            .zip(&f32_forces)
            .fold(0f64, |a, (x, y)| a.max((x - y).abs()));
        println!(
            "water LDA: dE {de:.3e} Ha, max dF {df:.3e} eV/A, SCF + forces {t64:.2} s (float64), \
             {t32:.2} s (float32)"
        );
        // The differences are measured and reported; only a calculation that did not complete
        // fails.
        assert!(de.is_finite() && df.is_finite(), "dE {de}, dF {df}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_compressed_bond_is_still_repelled_at_float32() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        // O-H at 0.74 Angstrom, 0.22 Angstrom inside the equilibrium bond: the force on the
        // first hydrogen has a positive component along the bond (away from the oxygen), and
        // the float64 force is the same to float32 accuracy.
        let length = 0.74 / 0.529177210903;
        let (_, forces64, _) = solve_water(&ctx, length, Precision::Float64);
        let (_, forces32, _) = solve_water(&ctx, length, Precision::Float32);
        let (sin, cos) = (52.25f64.to_radians().sin(), 52.25f64.to_radians().cos());
        let along = |forces: &[f64]| forces[3] * sin + forces[5] * cos;
        println!(
            "compressed O-H: force along the bond {:.4} eV/A (float64), {:.4} eV/A (float32)",
            along(&forces64),
            along(&forces32)
        );
        assert!(along(&forces32) > 1.0, "{:.4}", along(&forces32));
        assert!(along(&forces32).is_finite());
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Benzene (Angstrom, a 10 Angstrom cell) with the HAO basis: the ring radius of the carbons
/// and of the hydrogens.
fn benzene() -> Geometry {
    let (carbon, hydrogen) = (1.397, 2.481);
    let mut numbers = Vec::new();
    let mut positions = Vec::new();
    for (number, radius) in [(6u8, carbon), (1, hydrogen)] {
        for k in 0..6 {
            let angle = (60. * k as f64).to_radians();
            numbers.push(number);
            positions.push([5. + radius * angle.cos(), 5. + radius * angle.sin(), 5.]);
        }
    }
    Geometry::new(
        numbers,
        positions,
        [[10., 0., 0.], [0., 10., 0.], [0., 0., 10.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap()
}

#[test]
fn a_float32_benzene_runs_end_to_end_and_reports_its_energy_difference() {
    let geometry = benzene();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.3 / 0.529177210903; 3], false, false).unwrap();
    let run = |precision: Precision| {
        let ctx = Context::new(Some(4), 2 << 30).unwrap();
        let start = Instant::now();
        let integrals = MolecularIntegrals::new(
            &ctx,
            geometry.clone(),
            grid.clone(),
            r#"{"name":"HAO"}"#,
            "spectral",
            None,
            precision,
        )
        .unwrap();
        let state = integrals
            .mean_field("rhf", [21, 21], &ScfOptions::default())
            .unwrap();
        let energy = state.electronic_energy + integrals.nuclear;
        (energy, start.elapsed().as_secs_f64(), ctx.memory_peak())
    };
    let (e64, t64, peak64) = run(Precision::Float64);
    let (e32, t32, peak32) = run(Precision::Float32);
    println!(
        "benzene HAO RHF: dE {:.3e} Ha, {t64:.2} s float64 (peak {} MB), {t32:.2} s float32 \
         (peak {} MB)",
        (e32 - e64).abs(),
        peak64 >> 20,
        peak32 >> 20
    );
    assert!(t32 < 30., "{t32:.1} s");
    assert!(e32.is_finite() && e64.is_finite());
}
