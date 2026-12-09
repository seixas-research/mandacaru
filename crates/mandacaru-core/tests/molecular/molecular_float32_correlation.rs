//! Second-order correlation of a float32 reference, formed in float32 arithmetic: the canonical
//! MP2 natural orbitals (`correlation::natural_orbitals::<f32>`), the local (pair natural
//! orbital) MP2 (`local_correlation::calculate`) and the active space chosen by the MP2 natural
//! occupations (`MeanField::<f32>::active_model`), against the same quantities of the float64
//! reference of the same molecule.
//!
//! The two references are different SCF states (each converged in its own arithmetic), so each
//! quantity differs by the rounding of the orbitals as well as of the correlation. Each has its
//! bound in float32 epsilons times the largest float64 value of the quantity; the case prints
//! every measurement beside its bound.
use mandacaru_basis::Basis;
use mandacaru_math::storage::Precision;
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{correlation, local_correlation, MolecularIntegrals, ScfOptions};

/// The bounds in float32 epsilons of the largest float64 value of each quantity: the MP2
/// energy, the natural occupations, and the trace of the active one-body matrix. Measured on this
/// chain: canonical energy 2.3 epsilons, local energy 6.9, occupations 24.9, active trace 3.5 and
/// active constant 0.4; each bound is about four times the largest of its quantity.
const ENERGY_ULPS: f64 = 32.;
const OCCUPATION_ULPS: f64 = 100.;
const TRACE_ULPS: f64 = 16.;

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

/// The largest absolute difference of a float64 list and a float32 one, and the largest
/// absolute value of the first.
fn worst(wide: &[f64], narrow: &[f32]) -> (f64, f64) {
    assert_eq!(wide.len(), narrow.len());
    wide.iter()
        .zip(narrow)
        .fold((0f64, 0f64), |(diff, scale), (w, n)| {
            (diff.max((w - f64::from(*n)).abs()), scale.max(w.abs()))
        })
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
fn float32_mp2_local_mp2_and_the_active_space_are_the_float64_ones_to_float32_accuracy() {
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

    // Canonical MP2 over the model of each reference.
    let model64 = rhf64.model(&wide).unwrap();
    let model32 = rhf32.model(&narrow).unwrap();
    let two64 = model64.dense_two(&ctx, "the canonical reference").unwrap();
    let two32 = model32.dense_two(&ctx, "the canonical reference").unwrap();
    let mp64 = correlation::natural_orbitals(
        &ctx,
        wide.m(),
        model64.one.as_slice(),
        &two64,
        2,
        model64.exchange_madelung,
    )
    .unwrap();
    let mp32 = correlation::natural_orbitals(
        &ctx,
        narrow.m(),
        model32.one.as_slice(),
        &two32,
        2,
        model32.exchange_madelung,
    )
    .unwrap();
    assert!(mp64.correlation_energy < 0.);
    check(
        "canonical MP2 energy (Ha)",
        (mp64.correlation_energy - f64::from(mp32.correlation_energy)).abs(),
        mp64.correlation_energy.abs(),
        ENERGY_ULPS,
    );
    let (occupations, scale) = worst(
        mp64.virtual_occupations.as_slice(),
        mp32.virtual_occupations.as_slice(),
    );
    check(
        "MP2 virtual natural occupations",
        occupations,
        scale,
        OCCUPATION_ULPS,
    );

    // Local MP2 with whole domains and no pair-natural-orbital cut recovers the canonical value.
    let options = local_correlation::Options {
        full_domains: true,
        pno_cutoff: 0.,
        ..Default::default()
    };
    let local64 = local_correlation::calculate(&wide, &rhf64, &[], &options).unwrap();
    let local32 = local_correlation::calculate(&narrow, &rhf32, &[], &options).unwrap();
    check(
        "local MP2 energy (Ha)",
        (local64.mp2.correlation_energy - f64::from(local32.mp2.correlation_energy)).abs(),
        local64.mp2.correlation_energy.abs(),
        ENERGY_ULPS,
    );
    assert_eq!(local64.pno_counts, local32.pno_counts);

    // The active space of the three most occupied natural orbitals.
    let spec = r#"{"method": "mp2", "orbitals": 3}"#;
    let active64 = rhf64.active_model(&wide, spec).unwrap();
    let active32 = rhf32.active_model(&narrow, spec).unwrap();
    assert_eq!(active64.m, active32.m);
    let trace = |m: usize, one: &[num_complex::Complex<f64>]| -> f64 {
        (0..m).map(|i| one[i * m + i].re).sum()
    };
    let trace64 = trace(active64.m, active64.one.as_slice());
    let trace32: f64 = (0..active32.m)
        .map(|i| f64::from(active32.one.as_slice()[i * active32.m + i].re))
        .sum();
    check(
        "active one-body trace (Ha)",
        (trace64 - trace32).abs(),
        trace64.abs(),
        TRACE_ULPS,
    );
    check(
        "active constant (Ha)",
        (active64.constant - f64::from(active32.constant)).abs(),
        active64.constant.abs(),
        TRACE_ULPS,
    );
}
