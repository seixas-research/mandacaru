//! The spinor (generalized Hartree-Fock) lane in float32 arithmetic: the MP2 natural spinors of a
//! spinor reference (`MeanField::<f32>::active_model` with `"method": "mp2"`), and the active
//! space whose degenerate clusters of spinors are turned into eigenvectors of the double group
//! (`"symmetry": true`, the signatures found by `spinor_irreps` in float32), against the same
//! quantities of the float64 reference of the same molecule.
//!
//! The two references are different SCF states (each converged in its own arithmetic), so each
//! quantity differs by the rounding of the orbitals as well as of the correlation. Each has its
//! bound in float32 epsilons times the largest float64 value of the quantity; the case prints
//! every measurement beside its bound.
use mandacaru_basis::Basis;
use mandacaru_math::storage::Precision;
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

/// The bounds in float32 epsilons of the largest float64 value of each quantity: the MP2
/// correlation energy, the natural pair occupations, the trace and constant of the active space,
/// and the unitarity violation of the irrep matrices. Measured on this molecule: 3.9, 0.9, 2.5
/// (the constant 0.4) and 24 epsilons; each bound is about four times the measurement.
const ENERGY_ULPS: f64 = 16.;
const OCCUPATION_ULPS: f64 = 8.;
const TRACE_ULPS: f64 = 16.;
const VIOLATION_ULPS: f64 = 96.;

fn bound(ulps: f64, scale: f64) -> f64 {
    ulps * f64::from(f32::EPSILON) * scale
}

const BASIS: &str = r#"{"name":"HAO"}"#;

/// A planar bent hydrogen chain of four atoms (Angstrom) on a coarse grid: its plane is a mirror
/// of the molecule, so the double group has a generator.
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
fn float32_spinor_mp2_and_the_double_group_active_space_are_the_float64_ones_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let wide = chain_float64(&ctx);
    let narrow = chain_float32(&ctx);
    let loose = ScfOptions {
        tolerance: 1e-6,
        ..ScfOptions::default()
    };
    let ghf64 = wide
        .mean_field("ghf", [2, 2], &ScfOptions::default())
        .unwrap();
    let ghf32 = narrow.mean_field("ghf", [2, 2], &loose).unwrap();
    assert!(ghf64.converged && ghf32.converged);

    // The MP2 natural spinors: the correlation energy and the natural pair occupations.
    let spec = r#"{"method": "mp2", "orbitals": 3}"#;
    let mp64 = ghf64.active_model(&wide, spec).unwrap();
    let mp32 = ghf32.active_model(&narrow, spec).unwrap();
    let (rot64, rot32) = (
        mp64.orbital_rotation.as_ref().unwrap(),
        mp32.orbital_rotation.as_ref().unwrap(),
    );
    assert!(rot64.correlation_energy < 0.);
    check(
        "spinor MP2 correlation energy (Ha)",
        (rot64.correlation_energy - f64::from(rot32.correlation_energy)).abs(),
        rot64.correlation_energy.abs(),
        ENERGY_ULPS,
    );
    assert_eq!(rot64.occupations.len(), rot32.occupations.len());
    let scale = rot64.occupations.iter().fold(0f64, |s, v| s.max(v.abs()));
    let worst = rot64
        .occupations
        .iter()
        .zip(&rot32.occupations)
        .fold(0f64, |d, (w, n)| d.max((w - f64::from(*n)).abs()));
    check(
        "spinor MP2 natural pair occupations",
        worst,
        scale,
        OCCUPATION_ULPS,
    );

    // The active space in the frame of the double group.
    let spec = r#"{"orbitals": 3, "symmetry": true}"#;
    let active64 = ghf64.active_model(&wide, spec).unwrap();
    let active32 = ghf32.active_model(&narrow, spec).unwrap();
    assert_eq!(active64.m, active32.m);
    let (irreps64, irreps32) = (
        active64.orbital_irreps.as_ref().expect("float64 irreps"),
        active32.orbital_irreps.as_ref().expect("float32 irreps"),
    );
    assert_eq!(irreps64.group, irreps32.group);
    assert!(irreps64.spinors && irreps32.spinors);
    assert_eq!(irreps64.generators, irreps32.generators);
    println!(
        "float32 spinor irreps: group {}, signatures found {} of {} (float64: {})",
        irreps32.group,
        irreps32.orbital.iter().flatten().count(),
        irreps32.orbital.len(),
        irreps64.orbital.iter().flatten().count(),
    );
    assert_eq!(
        irreps64.orbital.iter().flatten().count(),
        irreps32.orbital.iter().flatten().count()
    );
    check(
        "spinor irreps unitarity violation",
        irreps32.violation,
        1.,
        VIOLATION_ULPS,
    );
    let n = 2 * active64.m;
    let trace64: f64 = (0..n).map(|i| active64.one.as_slice()[i * n + i].re).sum();
    let trace32: f64 = (0..n)
        .map(|i| f64::from(active32.one.as_slice()[i * n + i].re))
        .sum();
    check(
        "spinor active one-body trace (Ha)",
        (trace64 - trace32).abs(),
        trace64.abs(),
        TRACE_ULPS,
    );
    check(
        "spinor active constant (Ha)",
        (active64.constant - f64::from(active32.constant)).abs(),
        active64.constant.abs(),
        TRACE_ULPS,
    );
}
