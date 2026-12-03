//! The Z2 index of a crystal (`periodic::berry::flow`, `periodic::berry::parity`):
//! - the H2 chain (spin-degenerate, centrosymmetric) is zero by the flow of every plane and by the
//!   Fu-Kane product, and the two agree plane by plane;
//! - HI on `lda-fr` (large spin-orbit coupling, no inversion center): every plane has Z2 = 0, the
//!   parity route refuses for want of an inversion center;
//! - a spin-polarized crystal raises.
//!
//! Bulk Bi2Se3, the Z2 = 1 crystal, is `test/integrations/test_berry.py`. Needs
//! `MANDACARU_PAW_PATH`.
use crate::berry_support;

use berry_support::*;
use mandacaru_periodic::{berry::flow, berry::parity, berry::Bands};

#[test]
fn a_spin_degenerate_centrosymmetric_crystal_has_z2_zero_by_parity_and_by_one_flow() {
    let solved = solve(&h2_chain("lda-sr", "lda"));
    let sampler = solved.sampler();
    let by_parity = parity::parity(&sampler).unwrap();
    assert_eq!((by_parity.strong, by_parity.weak), (0, [0, 0, 0]));
    assert_eq!(by_parity.trims.len(), 8);
    for t in &by_parity.trims {
        assert!(t.residual < 1e-6 && t.occupied == 1, "{t:?}");
        assert_eq!(t.delta, if t.minus % 2 == 0 { 1 } else { -1 });
    }
    // The cell center is an inversion center of the chain (modulo half lattice vectors).
    for c in by_parity.inversion.center {
        assert!((2. * c - (2. * c).round()).abs() < 1e-6, "{c}");
    }
    let plane = flow::plane_flow(&sampler, 2, 0, [3, 3, 3], 0.5, Bands::Occupied).unwrap();
    assert!(plane.half && plane.spin_degenerate && plane.winding.is_none());
    let z = plane.z2.as_ref().unwrap();
    // Every center is doubled, so every crossing is counted twice.
    assert_eq!((z.parity, z.crossings % 2), (0, 0));
    assert_eq!(plane.flow.k[0], 0.);
    assert!((plane.flow.k.last().unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(z.parity, by_parity.planes[2][1]);
}

#[test]
fn a_time_reversal_plane_off_the_invariant_lines_has_a_whole_period_flow_and_a_zero_chern_number() {
    let solved = solve(&h2_chain("lda-sr", "lda"));
    let plane =
        flow::plane_flow(&solved.sampler(), 2, 0, [3, 3, 3], 0.25, Bands::Occupied).unwrap();
    assert!(!plane.half && plane.z2.is_none() && plane.winding == Some(0));
    assert!((plane.flow.k.last().unwrap() - 1.).abs() < 1e-12);
    assert_eq!(plane.flow.centers.first(), plane.flow.centers.last());
}

#[test]
fn a_spin_polarized_crystal_has_no_z2_index_but_computes_per_channel_flow() {
    let unpolarized = solve(&h2_chain("lda-sr", "lda"));
    let ref_flow = flow::plane_flow(
        &unpolarized.sampler(),
        2,
        0,
        [3, 3, 3],
        0.25,
        Bands::Occupied,
    )
    .unwrap();

    let mut cell = h2_chain("lda-sr", "lda");
    cell.spin = true;
    cell.moments = vec![0., 0.];
    let solved = solve(&cell);
    let sampler = solved.sampler();
    for message in [
        flow::indices(&sampler, [3, 3, 3]).unwrap_err().to_string(),
        parity::parity(&sampler).unwrap_err().to_string(),
    ] {
        assert!(message.contains("spin-polarized"), "{message}");
    }

    let plane = flow::plane_flow(&sampler, 2, 0, [3, 3, 3], 0.25, Bands::Occupied).unwrap();
    assert!(!plane.half && !plane.spin_degenerate && plane.z2.is_none());
    assert_eq!(plane.channels.len(), 2);
    assert_eq!(plane.winding, Some(0));
    for ch in &plane.channels {
        assert_eq!(ch.winding, Some(0));
        assert_eq!(ch.flow.k.len(), ref_flow.flow.k.len());
        for (a, b) in ch.flow.centers.iter().zip(&ref_flow.flow.centers) {
            for (x, y) in a.iter().zip(b) {
                assert!((x - y).abs() < 1e-12, "mismatch {x} vs {y}");
            }
        }
    }

    // Magnetized spin-polarized flow returns finite per-channel centers cleanly.
    let mut mag_cell = h2_chain("lda-sr", "lda");
    mag_cell.spin = true;
    mag_cell.moments = vec![0.5, 0.5];
    let mag_solved = solve(&mag_cell);
    let mag_plane =
        flow::plane_flow(&mag_solved.sampler(), 2, 0, [3, 3, 3], 0.0, Bands::Occupied).unwrap();
    assert!(!mag_plane.half && mag_plane.z2.is_none());
    assert_eq!(mag_plane.channels.len(), 2);
    for ch in &mag_plane.channels {
        assert!(ch.flow.centers.iter().flatten().all(|v| v.is_finite()));
    }
}

#[test]
fn a_magnetic_spinor_crystal_has_no_z2_index() {
    // Two parallel moments on a spinor H2 chain break time reversal.
    let mut cell = h2_chain("lda-fr", "lda");
    cell.spinor = true;
    cell.moments = vec![1., 1.];
    let solved = solve(&cell);
    assert!(solved.crystal.spinor && !solved.crystal.time_reversal);
    let sampler = solved.sampler();
    for message in [
        flow::indices(&sampler, [3, 3, 3]).unwrap_err().to_string(),
        parity::parity(&sampler).unwrap_err().to_string(),
    ] {
        assert!(
            message.contains("time-reversal-invariant crystal"),
            "{message}"
        );
    }
}

#[test]
fn a_crystal_without_an_inversion_center_refuses_the_parity_route_and_keeps_the_flow() {
    // LiH is polar: no inversion center. Its flow still gives the spin-degenerate zero.
    let solved = solve(&lih("lda-sr"));
    let sampler = solved.sampler();
    let message = parity::parity(&sampler).unwrap_err().to_string();
    assert!(message.contains("inversion center"), "{message}");
    let plane = flow::plane_flow(&sampler, 2, 0, [3, 3, 3], 0.5, Bands::Occupied).unwrap();
    assert_eq!(plane.z2.as_ref().unwrap().parity, 0);
}
