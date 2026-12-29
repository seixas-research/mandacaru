//! The float64 one-body matrices, Lowdin frame and pivoted Cholesky factors of a water molecule
//! on a grid: the matrices are symmetric, the frame orthonormalizes the overlap, and the factors
//! reproduce the pair integrals formed independently of them.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{integrals::pair_integrals, MolecularIntegrals};
use nalgebra::DMatrix;

#[test]
fn the_float64_water_integrals_are_consistent_with_their_pair_integrals() {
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
        let integrals = MolecularIntegrals::new(
            &ctx,
            geometry,
            grid,
            crate::basis_specs::GTO_MINIMAL,
            "spectral",
            None,
        )
        .unwrap();
        let m = integrals.m();
        let square = |values: &[f64]| DMatrix::from_row_slice(m, m, values);
        for matrix in [
            square(integrals.overlap.as_slice()),
            square(integrals.kinetic.as_slice()),
            square(integrals.one.as_slice()),
        ] {
            assert!((&matrix - matrix.transpose()).amax() < 1e-10);
        }
        let x = &integrals.lowdin;
        let frame = x.transpose() * square(integrals.overlap.as_slice()) * x;
        assert!((frame - DMatrix::identity(m, m)).amax() < 1e-9);
        assert!(integrals.nuclear > 0.);
        let eri = integrals.eri().unwrap();
        let exact = pair_integrals(
            &ctx,
            &integrals.grid,
            integrals.orthonormal_samples.rows().float64().unwrap(),
            m,
        )
        .unwrap();
        for p in 0..m {
            for q in 0..m {
                for r in 0..m {
                    for s in 0..m {
                        let miss = eri.value(p, q, r, s) - exact.value(p, q, r, s);
                        assert!(miss.abs() < 1e-6, "({p}{q}|{r}{s}): {miss:e}");
                    }
                }
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
