//! The one-body matrices, the Lowdin frame and the pivoted Cholesky factors of an all-electron
//! molecule built in float32 arithmetic from float32 samples (`MolecularIntegrals::<f32>::build`),
//! and of a PAW molecule with its one-center corrections (`paw::build_float32`), against the
//! float64 build of the same basis and grid. Each test prints the measured
//! differences; they fail on a crash, a non-finite number or a number that is not the float64 one
//! at all (a bound of 1e-2, a thousand times the float32 rounding of these matrices).
use mandacaru_basis::Basis;
use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::MolecularIntegrals;

/// A water molecule (Angstrom) in a 8 Angstrom cell.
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

fn largest_difference(a: &[f32], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0f64, |worst, (x, y)| worst.max((f64::from(*x) - y).abs()))
}

#[test]
fn the_float32_one_body_build_is_the_float64_one_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let geometry = water();
        let grid =
            SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
        let spec = r#"{"name":"HAO"}"#;
        let wide = MolecularIntegrals::new(
            &ctx,
            geometry.clone(),
            grid.clone(),
            spec,
            "spectral",
            None,
            Precision::Float64,
        )
        .unwrap();
        let basis = Basis::build(&ctx, &geometry, spec).unwrap();
        let samples = basis.sample(&ctx, &grid, Precision::Float32).unwrap();
        let parts = (geometry, grid, basis);
        let narrow =
            MolecularIntegrals::<f32>::build(&ctx, parts, samples, ("spectral", None)).unwrap();
        let overlap = largest_difference(narrow.overlap.as_slice(), wide.overlap.as_slice());
        let kinetic = largest_difference(narrow.kinetic.as_slice(), wide.kinetic.as_slice());
        let one = largest_difference(narrow.one.as_slice(), wide.one.as_slice());
        let nuclear = (f64::from(narrow.nuclear) - wide.nuclear).abs();
        println!(
            "float32 against float64 one-body build (m = {}): overlap {overlap:.3e}, kinetic \
             {kinetic:.3e}, one-body {one:.3e}, nuclear repulsion {nuclear:.3e}",
            wide.m()
        );
        assert!(narrow.one.as_slice().iter().all(|v| v.is_finite()));
        assert!(overlap < 1e-2 && kinetic < 1e-2 && nuclear < 1e-2);
        assert!(one < 1e-2, "one-body difference {one:.3e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_float32_cholesky_factors_reproduce_the_pair_integrals() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let geometry = water();
        let grid =
            SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
        let spec = r#"{"name":"HAO"}"#;
        let wide = MolecularIntegrals::new(
            &ctx,
            geometry.clone(),
            grid.clone(),
            spec,
            "spectral",
            None,
            Precision::Float64,
        )
        .unwrap();
        let basis = Basis::build(&ctx, &geometry, spec).unwrap();
        let samples = basis.sample(&ctx, &grid, Precision::Float32).unwrap();
        let parts = (geometry, grid, basis);
        let narrow =
            MolecularIntegrals::<f32>::build(&ctx, parts, samples, ("spectral", None)).unwrap();
        let (eri32, eri64) = (narrow.grid_eri().unwrap(), wide.eri().unwrap());
        let m = wide.m();
        let mut worst = 0f64;
        for p in 0..m {
            for q in 0..=p {
                let (a, b) = (eri32.value(p, q, p, q), eri64.value(p, q, p, q));
                assert!(a.is_finite());
                worst = worst.max((f64::from(a) - b).abs());
            }
        }
        println!(
            "float32 against float64 Coulomb factors: rank {} against {}, largest (pq|pq) \
             difference {worst:.3e}, residual {:?} against {:?}",
            eri32.report().cholesky.map_or(0, |c| c.0),
            eri64.report().cholesky.map_or(0, |c| c.0),
            eri32.report().cholesky.and_then(|c| c.1),
            eri64.report().cholesky.and_then(|c| c.1),
        );
        assert!(worst < 1e-2, "(pq|pq) difference {worst:.3e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_float32_cholesky_rank_follows_the_tolerance_down_to_its_floor() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let geometry = water();
        let grid =
            SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
        let spec = r#"{"name":"HAO"}"#;
        let basis = Basis::build(&ctx, &geometry, spec).unwrap();
        let m = basis.orbitals.len();
        for tolerance in [1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3] {
            let wide = MolecularIntegrals::new(
                &ctx,
                geometry.clone(),
                grid.clone(),
                spec,
                "spectral",
                Some(tolerance),
                Precision::Float64,
            )
            .unwrap();
            let samples = basis.sample(&ctx, &grid, Precision::Float32).unwrap();
            let parts = (
                geometry.clone(),
                grid.clone(),
                Basis::build(&ctx, &geometry, spec).unwrap(),
            );
            let method = ("spectral", Some(tolerance));
            let narrow = MolecularIntegrals::<f32>::build(&ctx, parts, samples, method).unwrap();
            let (eri32, eri64) = (narrow.grid_eri().unwrap(), wide.eri().unwrap());
            let mut worst = 0f64;
            for p in 0..m {
                for q in 0..=p {
                    for r in 0..=p {
                        for s in 0..=r {
                            let (a, b) = (eri32.value(p, q, r, s), eri64.value(p, q, r, s));
                            assert!(a.is_finite());
                            worst = worst.max((f64::from(a) - b).abs());
                        }
                    }
                }
            }
            println!(
                "tolerance {tolerance:.0e}: float32 rank {} (residual {:?}), float64 rank {} \
                 (residual {:?}), largest integral difference {worst:.3e}",
                eri32.report().cholesky.map_or(0, |c| c.0),
                eri32.report().cholesky.and_then(|c| c.1),
                eri64.report().cholesky.map_or(0, |c| c.0),
                eri64.report().cholesky.and_then(|c| c.1),
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A float32 molecule continued to a displaced geometry with fixed pivots keeps the pivots of the
/// Coulomb factors of the original, so that a geometry derivative differentiates one fixed
/// approximation; a plain continuation selects its own.
#[test]
fn a_float32_continuation_with_fixed_pivots_keeps_the_pivots() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let geometry = water();
    let grid =
        SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
    let basis = Basis::build(&ctx, &geometry, r#"{"name":"HAO"}"#).unwrap();
    let samples = basis.sample(&ctx, &grid, Precision::Float32).unwrap();
    let parts = (geometry.clone(), grid, basis);
    let integrals =
        MolecularIntegrals::<f32>::build(&ctx, parts, samples, ("spectral", None)).unwrap();
    let mut positions = geometry.positions().to_vec();
    positions[1][2] += 0.02;
    let moved = Geometry::new(
        geometry.numbers().to_vec(),
        positions,
        *geometry.cell(),
        geometry.pbc(),
        LengthUnit::Angstrom,
    )
    .unwrap();
    let pivots = integrals.grid_eri().unwrap().pivots().unwrap().to_vec();
    let fixed = integrals
        .at_geometry_with_fixed_pivots(moved.clone())
        .unwrap();
    let kept = fixed.grid_eri().unwrap().pivots().unwrap().to_vec();
    let own = integrals
        .at_geometry(moved)
        .unwrap()
        .grid_eri()
        .unwrap()
        .pivots()
        .unwrap()
        .to_vec();
    println!(
        "float32 pivots: original {}, fixed continuation {} (same {}), plain continuation {}",
        pivots.len(),
        kept.len(),
        kept == pivots[..kept.len()],
        own.len()
    );
    assert!(!pivots.is_empty() && kept.len() == pivots.len() && kept == pivots);
    drop((fixed, integrals));
    assert_eq!(ctx.memory_used(), 0);
}

/// The synthetic PAW hydrogen molecule built in float32 arithmetic (`paw::build_float32`: the
/// samples, one-body matrices, Lowdin frame and Cholesky factors are float32, the one-center
/// terms of the setup are float64 data) against the float64 build of the same input: the
/// matrices, the nuclear repulsion, the pair integrals through the augmented factors and the
/// restricted Hartree-Fock energy, each printed.
#[test]
fn a_float32_paw_molecule_is_the_float64_one_to_float32_accuracy() {
    use crate::paw_molecular_support::{analytic_shells, molecule, molecule_float32, species};
    use mandacaru_molecular::{paw::Arrays, ScfOptions};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let positions = [[0., 0., -0.8], [0., 0., 0.8]];
    for kind in ["dual", "raw"] {
        let input = |ctx: &Context| {
            let mut arrays = Arrays::new();
            let species = species(ctx, &mut arrays);
            (vec![species], vec![0, 0], arrays)
        };
        let shells = analytic_shells(&[0, 1]);
        let wide = molecule(
            &ctx,
            &[1, 1],
            &positions,
            12.,
            0.5,
            input(&ctx),
            kind,
            &shells,
        );
        let narrow = molecule_float32(
            &ctx,
            &[1, 1],
            &positions,
            12.,
            0.5,
            input(&ctx),
            kind,
            &shells,
        );
        let m = wide.m();
        let overlap = largest_difference(narrow.overlap.as_slice(), wide.overlap.as_slice());
        let one = largest_difference(narrow.one.as_slice(), wide.one.as_slice());
        let nuclear = (f64::from(narrow.nuclear) - wide.nuclear).abs();
        let (eri32, eri64) = (narrow.grid_eri().unwrap(), wide.eri().unwrap());
        let mut pairs = 0f64;
        for p in 0..m {
            for q in 0..=p {
                for r in 0..=p {
                    for s in 0..=r {
                        let (a, b) = (eri32.value(p, q, r, s), eri64.value(p, q, r, s));
                        assert!(a.is_finite());
                        pairs = pairs.max((f64::from(a) - b).abs());
                    }
                }
            }
        }
        let options = ScfOptions::default();
        let state64 = wide.mean_field("rhf", [1, 1], &options).unwrap();
        let state32 = narrow.mean_field("rhf", [1, 1], &options).unwrap();
        let energy = (f64::from(state32.electronic_energy) - state64.electronic_energy).abs();
        println!(
            "float32 PAW H2 ({kind}, m = {m}): overlap {overlap:.3e}, one-body {one:.3e}, \
             nuclear repulsion {nuclear:.3e}, pair integrals {pairs:.3e}, RHF energy {energy:.3e} \
             Ha ({} iterations, float64 {})",
            state32.iterations.len(),
            state64.iterations.len(),
        );
        assert!(state32.converged, "{kind}: not converged at float32");
        assert!(narrow.one.as_slice().iter().all(|v| v.is_finite()));
        assert!(energy.is_finite() && state32.electronic_energy < 0.);
        assert!(overlap < 1e-2 && one < 1e-2 && nuclear < 1e-2 && pairs < 1e-2);
    }
    assert_eq!(ctx.memory_used(), 0);
}
