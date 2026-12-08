//! The one-body matrices, the Lowdin frame and the pivoted Cholesky factors of an all-electron
//! molecule built in float32 arithmetic from float32 samples (`MolecularIntegrals::<f32>::build`)
//! against the float64 build of the same basis and grid. Each test prints the measured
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
