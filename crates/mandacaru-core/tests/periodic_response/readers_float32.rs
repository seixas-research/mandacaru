//! The post-processing readers of a crystal in the scalar of its precision: the irreducible
//! representation classification of the bands, the band unfolding and the tetrahedron density of
//! states run in float32 on a float32 crystal (no widened float64 view) and follow the float64 ones.
//! Needs `MANDACARU_PAW_PATH`.
use crate::berry_support::*;
use mandacaru_math::Context;
use mandacaru_periodic::{
    irreps::classify_crystal_kpoint,
    unfold::{tetrahedron_dos, Axis, Reduction},
};

const TIGHT: ScfTolerance = ScfTolerance {
    energy: 1e-9,
    density: 1e-7,
};

const LOOSE: ScfTolerance = ScfTolerance {
    energy: 1e-6,
    density: 1e-5,
};

#[test]
fn the_float32_irreps_and_tetrahedron_dos_of_silicon_follow_the_float64_ones() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup64, s64) = silicon_scf(&ctx, [2, 2, 2], true, "lda", None, TIGHT);
    let (setup32, s32) = silicon_scf_f32(&ctx, [2, 2, 2], true, "lda", None, LOOSE);
    // The classification of the bands at Gamma: the same clusters and irreps.
    let wide = classify_crystal_kpoint(&s64.crystal, &s64.state, 0, 0, 1e-4).unwrap();
    let narrow = classify_crystal_kpoint(&s32.crystal, &s32.state, 0, 0, 1e-4).unwrap();
    let (a, b) = (&wide.irreps.clusters, &narrow.irreps.clusters);
    assert_eq!(a.len(), b.len(), "the number of band clusters");
    for (x, y) in a.iter().zip(b) {
        assert_eq!(
            (x.lo, x.hi, x.dominant_irrep),
            (y.lo, y.hi, y.dominant_irrep)
        );
        assert!(
            (x.energy - y.energy).abs() < 1e-4,
            "{} {}",
            x.energy,
            y.energy
        );
    }
    let eps = f64::from(f32::EPSILON);
    println!(
        "float32 irreps: overlap residual {:.3e}, unitarity {:.3e}",
        narrow.overlap_residual, narrow.irreps.max_unitarity_error
    );
    assert!(narrow.overlap_residual < 1e3 * eps);
    assert!(narrow.irreps.max_unitarity_error < 1e3 * eps);
    // The tetrahedron density of states on the whole mesh.
    let dos = |setup: &mandacaru_periodic::setup::PeriodicSetup, f32_run: bool| {
        let axis = Axis::Spanning {
            npoints: 200,
            margin_ev: 2.,
        };
        if f32_run {
            let reduction = Reduction::whole(&s32.crystal.context, [2, 2, 2], true).unwrap();
            tetrahedron_dos(&s32.crystal, setup, &s32.state, &reduction, axis, true).unwrap()
        } else {
            let reduction = Reduction::whole(&s64.crystal.context, [2, 2, 2], true).unwrap();
            tetrahedron_dos(&s64.crystal, setup, &s64.state, &reduction, axis, true).unwrap()
        }
    };
    let (d64, d32) = (dos(&setup64, false), dos(&setup32, true));
    let peak = d64.dos.iter().fold(0f64, |m, v| m.max(v.abs()));
    let miss = d64
        .dos
        .iter()
        .zip(&d32.dos)
        .fold(0f64, |m, (x, y)| m.max((x - y).abs()));
    let integrated = d64
        .integrated
        .iter()
        .zip(&d32.integrated)
        .fold(0f64, |m, (x, y)| m.max((x - y).abs()));
    println!("float32 DOS: peak {peak:.3e}, miss {miss:.3e}, integrated miss {integrated:.3e}");
    assert!(peak > 0. && miss < 5e-2 * peak, "dos {miss:e} of {peak:e}");
    assert!(integrated < 5e-2, "integrated {integrated:e}");
}
