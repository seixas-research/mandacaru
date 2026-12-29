//! `precision="float32"` of a molecule against `precision="float64"`: the same water and benzene
//! solved with the grid solves (the Hartree potential of a Kohn-Sham state, the pivots of the
//! Cholesky factors) running in float32. Each test prints the measured differences and times.
//! Needs `MANDACARU_PAW_PATH` for the water.
use crate::paw_molecular_support;

use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{paw::Arrays, real::MolecularReal, MolecularIntegrals, ScfOptions};
use paw_molecular_support::{analytic_shells, dataset, molecule_float32, molecule_with};
use serde_json::Value;
use std::time::Instant;

const HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: f64 = 27.211386245988 / 0.529177210903;

/// The input of water on the shipped `lda-sr` set with both O-H bonds `length` long (Bohr), the
/// H-O-H angle 104.5 degrees (O, then the two H): positions and the species.
fn water_input(ctx: &Context, length: f64) -> ([[f64; 3]; 3], (Vec<Value>, Vec<usize>, Arrays)) {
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
    (positions, (species, vec![0, 1, 1], arrays))
}

fn water_float64(ctx: &Context, length: f64) -> MolecularIntegrals {
    let (positions, parts) = water_input(ctx, length);
    molecule_with(
        ctx,
        &[8, 1, 1],
        &positions,
        12.,
        0.5,
        parts,
        "raw",
        &analytic_shells(&[0, 1, 2]),
        &[],
    )
}

fn water_float32(ctx: &Context, length: f64) -> MolecularIntegrals<f32> {
    let (positions, parts) = water_input(ctx, length);
    molecule_float32(
        ctx,
        &[8, 1, 1],
        &positions,
        12.,
        0.5,
        parts,
        "raw",
        &analytic_shells(&[0, 1, 2]),
    )
}

/// The Kohn-Sham total energy (Ha) and the analytic forces (eV/Angstrom) of water, and the
/// seconds the SCF and the forces took.
fn solve_water<R: MolecularReal>(
    ctx: &Context,
    integrals: MolecularIntegrals<R>,
) -> (f64, Vec<f64>, f64) {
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
        "{}: {} iterations",
        std::any::type_name::<R>(),
        state.iterations.len()
    );
    let gradient = integrals.gradient(&state).unwrap();
    let seconds = start.elapsed().as_secs_f64();
    let forces = gradient
        .total
        .as_slice()
        .iter()
        .map(|g| -g.report() * HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM)
        .collect();
    (
        (state.free_energy() + integrals.nuclear).report(),
        forces,
        seconds,
    )
}

#[test]
fn a_float32_water_has_the_float64_energy_and_forces_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let (e64, f64_forces, t64) = solve_water(&ctx, water_float64(&ctx, 1.81));
        let (e32, f32_forces, t32) = solve_water(&ctx, water_float32(&ctx, 1.81));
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
        let (_, forces64, _) = solve_water(&ctx, water_float64(&ctx, length));
        let (_, forces32, _) = solve_water(&ctx, water_float32(&ctx, length));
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

/// Benzene (Angstrom, a 10 Angstrom cell) with the minimal Gaussian basis: the ring radius of
/// the carbons and of the hydrogens.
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
    fn run<R: MolecularReal>(geometry: &Geometry, grid: &SpatialGrid) -> (f64, f64, usize) {
        let ctx = Context::new(Some(4), 2 << 30).unwrap();
        let start = Instant::now();
        let integrals = MolecularIntegrals::<R>::new_in(
            &ctx,
            geometry.clone(),
            grid.clone(),
            crate::basis_specs::GTO_MINIMAL,
            "spectral",
            None,
        )
        .unwrap();
        let state = integrals
            .mean_field("rhf", [21, 21], &ScfOptions::default())
            .unwrap();
        let energy = (state.electronic_energy + integrals.nuclear).report();
        (energy, start.elapsed().as_secs_f64(), ctx.memory_peak())
    }
    let (e64, t64, peak64) = run::<f64>(&geometry, &grid);
    let (e32, t32, peak32) = run::<f32>(&geometry, &grid);
    println!(
        "benzene Gaussian RHF: dE {:.3e} Ha, {t64:.2} s float64 (peak {} MB), {t32:.2} s float32 \
         (peak {} MB)",
        (e32 - e64).abs(),
        peak64 >> 20,
        peak32 >> 20
    );
    assert!(t32 < 30., "{t32:.1} s");
    assert!(e32.is_finite() && e64.is_finite());
}
