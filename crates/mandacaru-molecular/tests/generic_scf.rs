//! The Hartree-Fock SCF of the generic driver (`MolecularIntegrals::<f32>::mean_field_generic`)
//! on water, against the float64 driver: every method and the projection onto the point group
//! must run to a converged, finite state in float32. The tests print the measured differences
//! from float64 and fail only on a crash, a non-finite number or a state that did not converge.
//! The float64 driver itself is pinned by `float64_digest.rs`.
use mandacaru_basis::Basis;
use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MeanField, MolecularIntegrals, ScfOptions};

/// A water molecule (Angstrom) in a 8 Angstrom cell, its twofold axis along z through the oxygen
/// at the middle of the cell, on a grid of 0.4 Angstrom: the grid maps onto itself under the
/// operations of C2v.
fn water() -> Geometry {
    Geometry::new(
        vec![8, 1, 1],
        vec![[4., 4., 4.], [4.757, 4., 4.586], [3.243, 4., 4.586]],
        [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap()
}

/// The generic integrals of `water` in the scalar `R`.
fn generic<R: mandacaru_molecular::real::MolecularReal>(ctx: &Context) -> MolecularIntegrals<R> {
    let geometry = water();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
    let basis = Basis::build(ctx, &geometry, r#"{"name":"HAO"}"#).unwrap();
    let samples = basis.sample(ctx, &grid, R::precision()).unwrap();
    MolecularIntegrals::<R>::build(ctx, (geometry, grid, basis), samples, ("spectral", None))
        .unwrap()
}

/// The float64 driver's integrals of `water` (the route every float64 calculation takes).
fn reference(ctx: &Context) -> MolecularIntegrals {
    let geometry = water();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
    MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        r#"{"name":"HAO"}"#,
        "spectral",
        None,
        Precision::Float64,
    )
    .unwrap()
}

fn options(symmetrize: bool) -> ScfOptions {
    ScfOptions {
        symmetrize,
        ..Default::default()
    }
}

/// The generic driver in float32 against float64: converged, finite, with the measured energy
/// difference printed.
fn runs_at_float32(method: &str, particles: [usize; 2], symmetrize: bool) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let wide = reference(&ctx)
            .mean_field(method, particles, &options(symmetrize))
            .unwrap();
        let narrow = generic::<f32>(&ctx)
            .mean_field_generic(method, particles, &options(symmetrize))
            .unwrap();
        let difference = (f64::from(narrow.electronic_energy) - wide.electronic_energy).abs();
        println!(
            "{method} {particles:?} symmetrize {symmetrize}: dE {difference:.3e} Ha, {} iterations \
             (float64 {}), projection {:?}",
            narrow.iterations.len(),
            wide.iterations.len(),
            narrow.projection.as_ref().map(|group| group.describe()),
        );
        assert!(narrow.converged, "{method}: not converged at float32");
        assert!(difference.is_finite(), "{method}: dE {difference}");
        assert!(narrow.energies.iter().flatten().all(|v| v.is_finite()));
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_float32_restricted_determinant_converges() {
    runs_at_float32("rhf", [5, 5], false);
}

#[test]
fn a_float32_unrestricted_determinant_converges() {
    runs_at_float32("uhf", [5, 4], false);
}

#[test]
fn a_float32_spinor_determinant_converges() {
    runs_at_float32("ghf", [5, 5], false);
}

#[test]
fn a_float32_projected_determinant_converges_in_its_point_group() {
    runs_at_float32("rhf", [5, 5], true);
}

/// Benzene (Angstrom, a 10 Angstrom cell): the ring radius of the carbons and of the hydrogens.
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

/// The float64 driver on benzene: the state, its seconds.
fn benzene_wide(ctx: &Context) -> (MeanField, f64) {
    let geometry = benzene();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.3 / 0.529177210903; 3], false, false).unwrap();
    let start = std::time::Instant::now();
    let integrals = MolecularIntegrals::new(
        ctx,
        geometry,
        grid,
        r#"{"name":"HAO"}"#,
        "spectral",
        None,
        Precision::Float64,
    )
    .unwrap();
    let state = integrals
        .mean_field("rhf", [21, 21], &ScfOptions::default())
        .unwrap();
    (state, start.elapsed().as_secs_f64())
}

/// The generic restricted driver on benzene in the scalar `R`: the state, its seconds.
fn benzene_in<R: mandacaru_molecular::real::MolecularReal>(
    ctx: &Context,
) -> (MeanField<R>, MolecularIntegrals<R>, f64) {
    let geometry = benzene();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.3 / 0.529177210903; 3], false, false).unwrap();
    let basis = Basis::build(ctx, &geometry, r#"{"name":"HAO"}"#).unwrap();
    let samples = basis.sample(ctx, &grid, R::precision()).unwrap();
    let start = std::time::Instant::now();
    let integrals =
        MolecularIntegrals::<R>::build(ctx, (geometry, grid, basis), samples, ("spectral", None))
            .unwrap();
    let state = integrals
        .mean_field_generic("rhf", [21, 21], &ScfOptions::default())
        .unwrap_or_else(|error| panic!("benzene RHF in {}: {error}", std::any::type_name::<R>()));
    (state, integrals, start.elapsed().as_secs_f64())
}

#[test]
fn a_float32_benzene_runs_through_the_generic_driver_and_its_frame() {
    let ctx = Context::new(Some(4), 2 << 30).unwrap();
    {
        let (wide, seconds64) = benzene_wide(&ctx);
        let (narrow, integrals, seconds32) = benzene_in::<f32>(&ctx);
        let difference = (f64::from(narrow.electronic_energy) - wide.electronic_energy).abs();
        println!(
            "benzene HAO RHF: dE {difference:.3e} Ha, {} iterations (float64 {}), {seconds64:.2} s \
             float64, {seconds32:.2} s float32, m {}, frame resolved {}",
            narrow.iterations.len(),
            wide.iterations.len(),
            integrals.m(),
            narrow.require_frame().is_ok(),
        );
        assert!(narrow.converged);
        assert!(difference.is_finite());
    }
    assert_eq!(ctx.memory_used(), 0);
}
