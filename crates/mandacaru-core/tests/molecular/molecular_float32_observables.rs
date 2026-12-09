//! The observables of a float32 reference, formed in float32 arithmetic: the dipole moment
//! (`multipoles::dipole_moment`), the kinetic energy and the kinetic energy density and ELF fields
//! (`observables::kinetic`), and the orbital symmetry (`symmetry::orbitals`), against the same
//! quantities of the float64 reference of the same molecule.
//!
//! The two references are different SCF states (each converged in its own arithmetic), so each
//! quantity differs by the rounding of the orbitals as well as of the observable. Each has its
//! bound in float32 epsilons times the largest float64 value of the quantity; the case prints
//! every measurement beside its bound.
use mandacaru_basis::Basis;
use mandacaru_math::storage::Precision;
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::observables::{self, kinetic};
use mandacaru_molecular::{multipoles, symmetry, MolecularIntegrals, ScfOptions};
use nalgebra::DMatrix;
use num_complex::Complex;

/// The bounds in float32 epsilons of the largest float64 value of each quantity. Measured on
/// this chain: dipole 1612 epsilons (the moment is a difference of the nuclear and the electron
/// dipoles, each some hundred times its size about the origin), kinetic energy 5.7, field norms
/// 22.2 and 6.0, electron counts 1.0, characters 13.0; each bound is about four times the largest
/// of its quantity.
const DIPOLE_ULPS: f64 = 6144.;
const KINETIC_ULPS: f64 = 24.;
const FIELD_ULPS: f64 = 96.;
const CHARACTER_ULPS: f64 = 64.;

fn bound(ulps: f64, scale: f64) -> f64 {
    ulps * f64::from(f32::EPSILON) * scale
}

const BASIS: &str = r#"{"name":"HAO"}"#;

/// A bent hydrogen chain of four atoms (Angstrom) on a coarse grid.
fn molecule() -> (Geometry, SpatialGrid) {
    let geometry = Geometry::new(
        vec![1; 4],
        vec![
            [3., 3., 1.95],
            [3., 3., 2.65],
            [3., 3.3, 3.35],
            [3., 3., 4.05],
        ],
        [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.9; 3], false, false).unwrap();
    (geometry, grid)
}

fn chain_float64(ctx: &Context) -> MolecularIntegrals<f64> {
    let (geometry, grid) = molecule();
    MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        BASIS,
        "spectral",
        Some(1e-10),
        Precision::Float64,
    )
    .unwrap()
}

fn chain_float32(ctx: &Context) -> MolecularIntegrals<f32> {
    let (geometry, grid) = molecule();
    let basis = Basis::build(ctx, &geometry, BASIS).unwrap();
    let samples = basis.sample(ctx, &grid, Precision::Float32).unwrap();
    MolecularIntegrals::<f32>::build(
        ctx,
        (geometry, grid, basis),
        samples,
        ("spectral", Some(1e-10)),
    )
    .unwrap()
}

fn check(label: &str, measured: f64, scale: f64, ulps: f64) {
    let limit = bound(ulps, scale);
    println!(
        "float32 against float64 {label}: {measured:.3e} over {scale:.3e} ({:.1} epsilons), \
         bound {limit:.3e} ({ulps} epsilons)",
        measured / (f64::from(f32::EPSILON) * scale)
    );
    assert!(measured <= limit, "{label}: {measured:e} > {limit:e}");
}

#[test]
fn float32_dipole_kinetic_fields_and_orbital_symmetry_are_the_float64_ones_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let wide = chain_float64(&ctx);
    let narrow = chain_float32(&ctx);
    let loose = ScfOptions {
        tolerance: 1e-6,
        ..ScfOptions::default()
    };
    let rhf64 = wide
        .mean_field("rhf", [2, 2], &ScfOptions::default())
        .unwrap();
    let rhf32 = narrow.mean_field("rhf", [2, 2], &loose).unwrap();
    assert!(rhf64.converged && rhf32.converged);

    let dipole64 = multipoles::dipole_moment(&wide, &rhf64.densities, [0.; 3]).unwrap();
    let dipole32 = multipoles::dipole_moment(&narrow, &rhf32.densities, [0.; 3]).unwrap();
    let scale = dipole64.iter().fold(0f64, |a, v| a.max(v.abs()));
    let diff = (0..3).fold(0f64, |a, k| a.max((dipole64[k] - dipole32[k]).abs()));
    check("dipole moment (e Bohr)", diff, scale, DIPOLE_ULPS);

    let t64 = kinetic::kinetic_energy(&wide, &rhf64).unwrap();
    let t32 = kinetic::kinetic_energy(&narrow, &rhf32).unwrap();
    check(
        "kinetic energy (Ha)",
        (t64 - t32).abs(),
        t64.abs(),
        KINETIC_ULPS,
    );
    for quantity in kinetic::QUANTITIES {
        let a = kinetic::sample(&wide, &rhf64, &wide.grid, quantity).unwrap();
        let b = kinetic::sample(&narrow, &rhf32, &narrow.grid, quantity).unwrap();
        check(
            &format!("{quantity} field norm"),
            (a.norm - b.norm).abs(),
            a.norm.abs(),
            FIELD_ULPS,
        );
        check(
            &format!("{quantity} field electrons"),
            (a.electrons - b.electrons).abs(),
            a.electrons.abs(),
            FIELD_ULPS,
        );
    }

    // The orbital multiplets and their characters under the operations of the molecule.
    let sym64 = symmetry::orbitals(
        &wide,
        &rhf64,
        &DMatrix::<Complex<f64>>::identity(wide.m(), wide.m()),
    )
    .unwrap();
    let sym32 = symmetry::orbitals(
        &narrow,
        &rhf32,
        &DMatrix::<Complex<f32>>::identity(narrow.m(), narrow.m()),
    )
    .unwrap();
    assert_eq!(sym64.order, sym32.order);
    assert_eq!(sym64.sets, sym32.sets);
    let scale = sym64
        .characters
        .iter()
        .flatten()
        .fold(1f64, |a, v| a.max(v.abs()));
    let diff = sym64
        .characters
        .iter()
        .flatten()
        .zip(sym32.characters.iter().flatten())
        .fold(0f64, |a, (x, y)| a.max((x - y).abs()));
    check("orbital characters", diff, scale, CHARACTER_ULPS);
}

/// The bound in float32 epsilons of the largest float64 population, for the partitions of the
/// density: the density is sampled, traced (Bader), upsampled by the spline, and summed per atom
/// in float32. Measured on this chain: at most 165 epsilons (the interpolated Bader populations);
/// the bound is about four times it.
const PARTITION_ULPS: f64 = 768.;

#[test]
fn float32_partial_charges_and_volume_ratios_are_the_float64_ones_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let wide = chain_float64(&ctx);
    let narrow = chain_float32(&ctx);
    let loose = ScfOptions {
        tolerance: 1e-6,
        ..ScfOptions::default()
    };
    let rhf64 = wide
        .mean_field("rhf", [2, 2], &ScfOptions::default())
        .unwrap();
    let rhf32 = narrow.mean_field("rhf", [2, 2], &loose).unwrap();
    assert!(rhf64.converged && rhf32.converged);

    for method in ["voronoi", "hirshfeld", "bader"] {
        for interpolate in [false, true] {
            let a = observables::partial_charges(&wide, &rhf64, None, method, None, interpolate)
                .unwrap();
            let b = observables::partial_charges(&narrow, &rhf32, None, method, None, interpolate)
                .unwrap();
            let scale = a.populations.iter().fold(0f64, |s, v| s.max(v.abs()));
            let worst = a
                .populations
                .iter()
                .zip(&b.populations)
                .fold(0f64, |d, (x, y)| d.max((x - y).abs()));
            check(
                &format!("{method} populations (e), interpolate {interpolate}"),
                worst,
                scale,
                PARTITION_ULPS,
            );
            check(
                &format!("{method} grid electrons, interpolate {interpolate}"),
                (a.grid_electrons - b.grid_electrons).abs(),
                a.grid_electrons.abs(),
                PARTITION_ULPS,
            );
        }
    }
    let a = observables::hirshfeld_volume_ratios(&wide, &rhf64, None, None).unwrap();
    let b = observables::hirshfeld_volume_ratios(&narrow, &rhf32, None, None).unwrap();
    let scale = a.iter().fold(0f64, |s, v| s.max(v.abs()));
    let worst = a
        .iter()
        .zip(&b)
        .fold(0f64, |d, (x, y)| d.max((x - y).abs()));
    check("Hirshfeld volume ratios", worst, scale, PARTITION_ULPS);
}
