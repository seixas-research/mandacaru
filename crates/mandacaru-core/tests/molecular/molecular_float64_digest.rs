//! The float64 one-body matrices, Lowdin frame and pivoted Cholesky factors of a water molecule
//! on a grid, as the bit patterns of their sums. The generic scalar of the molecular integrals
//! must leave a float64 calculation exactly as it was.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::MolecularIntegrals;

fn bits(values: impl Iterator<Item = f64>) -> u64 {
    values.fold(0., |sum, v| sum + v).to_bits()
}

#[test]
fn the_float64_water_integrals_have_their_recorded_digest() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let geometry = Geometry::new(
            vec![8, 1, 1],
            vec![[4., 4., 4.], [4.757, 4., 4.586], [3.243, 4., 4.586]],
            [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
            [false; 3],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let grid =
            SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
        let integrals =
            MolecularIntegrals::new(&ctx, geometry, grid, r#"{"name":"HAO"}"#, "spectral", None)
                .unwrap();
        let eri = integrals.eri().unwrap();
        let m = integrals.m();
        let mut pairs = vec![];
        for p in 0..m {
            for q in 0..=p {
                for r in 0..m {
                    for s in 0..=r {
                        pairs.push(eri.value(p, q, r, s));
                    }
                }
            }
        }
        let report = eri.report();
        let found = format!(
            "overlap {:016x} kinetic {:016x} one {:016x} lowdin {:016x} nuclear {:016x} eri \
             {:016x} rank {:?} residual {:?}",
            bits(integrals.overlap.as_slice().iter().copied()),
            bits(integrals.kinetic.as_slice().iter().copied()),
            bits(integrals.one.as_slice().iter().copied()),
            bits(integrals.lowdin.iter().copied()),
            integrals.nuclear.to_bits(),
            bits(pairs.into_iter()),
            report.cholesky.map(|c| c.0),
            report.cholesky.and_then(|c| c.1).map(f64::to_bits),
        );
        // Recorded on Linux x86_64 (rustc 1.99.1, glibc libm); the Mac aarch64 values before the
        // integrals were generic in the scalar differed in `one` by one ulp (...a2) and in the
        // residual (4465305214222557140): the platform's libm, as the committed HEAD gives the same.
        assert_eq!(
            found,
            "overlap 4058f77d84e2005f kinetic 408b1d75a3494543 one c046dbfe471460a3 lowdin \
             401b5bb3e575d64e nuclear 4022634895f3beea eri 403c5cc7eb4c5d86 rank Some(25) \
             residual Some(4465305216169220260)"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
