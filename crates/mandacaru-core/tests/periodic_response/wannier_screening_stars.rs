//! The screened downfold on the mesh vectors of the crystal's space group (`wannier::downfold`,
//! `stars.rs`): the screening is computed at one mesh vector per star and the others are the
//! rotated block, against the downfold that computes every vector.
//!
//! The chain is H2 along x in a 6 x 8 x 8 Bohr cell, so its group carries the fourfold axis along the
//! chain (16 operations). On a 1 x 3 x 3 mesh the nine vectors are 3 stars of the group, and the
//! star `{(+-1, 0), (0, +-1)}` joins them only by the rotation of the vectors. The gates are the
//! reduced against the whole interaction (every integral, the one-body part and the head), the
//! counts, that the conjugation of a time-reversed vector is needed and right (a complex screening
//! from a chain off the origin's inversion center), that a gauge the group does not leave alone is
//! declined by name, and that a crystal whose group is the identity keeps its route bit for bit.
//!
//! The weights of the constrained subspace are compared by degenerate set at the resolution of the
//! sets (1e-6): `weights_that_agree_to_the_resolution_of_the_states_*` mixes the gauge by 1e-8
//! per point (the weights of a star's members then differ by about 1e-8, which a per-band gate of
//! 1e-10 would decline) and the reduction still holds; `a_screening_environment_with_degenerate_
//! bands_*` runs the bonding function of H2 on the `DZP` basis with nine environment bands, among
//! them pairs degenerate by the fourfold axis (its frozen window makes the weights exactly 0 or
//! 1, so it shows that the reduction runs with degenerate bands present, not that the gate
//! matters; the rule itself is gated by the unit tests of `wannier::downfold::stars`).
//!
//! Needs `MANDACARU_PAW_PATH`.
use crate::wannier_downfold_support::{
    chain_skewed, chain_symmetric, chain_with_degenerate_environment, request,
};
use mandacaru_math::C64;
use mandacaru_periodic::{
    bloch_mesh::degenerate_sets,
    wannier::downfold::{Downfolded, Request, Screening},
};

fn screened(screening: Screening, functions: Vec<(usize, [i64; 3])>, reduce: bool) -> Request {
    Request {
        screening: Some(screening),
        cutoff: Some(2.0),
        reduce,
        ..request(Some(functions))
    }
}

/// The largest difference of the two downfolded problems, relative to the largest integral.
fn difference(a: &Downfolded, b: &Downfolded) -> f64 {
    let (a, b) = (&a.problem, &b.problem);
    let scale = a.wannier.two_body[0]
        .iter()
        .map(|v| v.norm())
        .fold(0., f64::max);
    let mut worst = a
        .wannier
        .two_body
        .iter()
        .zip(&b.wannier.two_body)
        .flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).norm()))
        .fold(0., f64::max);
    for (x, y) in a.wannier.one_body.iter().zip(&b.wannier.one_body) {
        worst = f64::max(worst, (x - y).norm());
    }
    worst = f64::max(
        worst,
        (a.dielectric_head.unwrap() - b.dielectric_head.unwrap()).abs(),
    );
    worst / scale
}

/// Whether every two-body integral and the head are the same bits.
fn identical(a: &Downfolded, b: &Downfolded) -> bool {
    let bits =
        |x: &C64, y: &C64| x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits();
    let (a, b) = (&a.problem, &b.problem);
    a.wannier.two_body[0]
        .iter()
        .zip(&b.wannier.two_body[0])
        .all(|(x, y)| bits(x, y))
        && a.dielectric_head.unwrap().to_bits() == b.dielectric_head.unwrap().to_bits()
}

#[test]
fn the_space_group_reproduces_the_whole_mesh_screening_from_fewer_vectors() {
    let (_ctx, wannier) = chain_symmetric([1, 3, 3]);
    let one = vec![(0, [0; 3])];
    // the reduced run first: a crystal that stored no operations, or weights the group does not
    // leave alone, fail here with the reason before the reference is computed
    let reduced = wannier
        .downfold(&screened(Screening::Crpa, one.clone(), true))
        .unwrap();
    let r = reduced.q_reduction.as_ref().unwrap();
    println!("reduced {r:?}");
    // before: every vector (a scalar crystal has no pairing); now one per star of the 16 operations
    assert_eq!((r.mesh, r.paired, r.computed), (9, 9, 3), "{r:?}");
    assert!(r.declined.is_none() && r.operations > 1, "{r:?}");
    let whole = wannier
        .downfold(&screened(Screening::Crpa, one, false))
        .unwrap();
    let w = whole.q_reduction.as_ref().unwrap();
    println!("whole {w:?}");
    assert_eq!((w.mesh, w.computed), (9, 9));
    let miss = difference(&whole, &reduced);
    let u = |d: &Downfolded| d.problem.wannier.two_body[0][0].re * 27.211386;
    println!(
        "cRPA U whole {:.10} eV, reduced {:.10} eV; worst difference {miss:.2e} of the largest integral",
        u(&whole),
        u(&reduced)
    );
    assert!(miss < 1e-10, "reduced against whole: {miss:.3e}");
    // the screening is not vacuous: it moved U below the bare interaction by more than the gate
    let bare = wannier.downfold(&request(Some(vec![(0, [0; 3])]))).unwrap();
    assert!(
        u(&bare) - u(&reduced) > 1e-3,
        "{} {}",
        u(&bare),
        u(&reduced)
    );
}

#[test]
fn the_full_rpa_of_the_chain_reproduces_the_whole_mesh_from_the_same_stars() {
    // the full RPA has no weights to be uneven: the stars are the group's alone
    let (_ctx, wannier) = chain_symmetric([1, 3, 3]);
    let both = vec![(0, [0; 3]), (1, [0; 3])];
    let reduced = wannier
        .downfold(&screened(Screening::Rpa, both.clone(), true))
        .unwrap();
    assert_eq!(reduced.q_reduction.as_ref().unwrap().computed, 3);
    let whole = wannier
        .downfold(&screened(Screening::Rpa, both, false))
        .unwrap();
    let miss = difference(&whole, &reduced);
    println!("RPA worst difference {miss:.2e}");
    assert!(miss < 1e-10, "RPA reduced against whole: {miss:.3e}");
}

#[test]
fn a_gauge_the_group_does_not_leave_alone_is_declined_and_still_reproduces_the_whole_mesh() {
    let (_ctx, mut wannier) = chain_symmetric([1, 3, 3]);
    // mix the two functions by a different angle at every mesh point: the weights of the first
    // differ from those at the points the operations carry it to
    for (k, gauge) in wannier.channels[0].localized.gauge.iter_mut().enumerate() {
        let angle = 0.05 * (k as f64 + 1.);
        let (c, s) = (angle.cos(), angle.sin());
        let (first, second) = (gauge.column(0).into_owned(), gauge.column(1).into_owned());
        gauge.set_column(0, &(&first * C64::new(c, 0.) + &second * C64::new(s, 0.)));
        gauge.set_column(1, &(&second * C64::new(c, 0.) - &first * C64::new(s, 0.)));
    }
    let one = vec![(0, [0; 3])];
    let whole = wannier
        .downfold(&screened(Screening::Crpa, one.clone(), false))
        .unwrap();
    let reduced = wannier
        .downfold(&screened(Screening::Crpa, one, true))
        .unwrap();
    let r = reduced.q_reduction.as_ref().unwrap();
    println!("uneven gauge: {r:?}");
    assert!(
        r.declined
            .as_deref()
            .is_some_and(|why| why.contains("uneven")),
        "{r:?}"
    );
    assert_eq!((r.mesh, r.computed), (9, 9));
    // neither run pairs or rotates anything: the same blocks through the same code, bit for bit
    assert!(identical(&whole, &reduced));
}

#[test]
fn weights_that_agree_to_the_resolution_of_the_states_still_form_the_stars() {
    let (_ctx, mut wannier) = chain_symmetric([1, 3, 3]);
    // the same mixing as above, by an angle of 1e-8 per mesh point instead of 5e-2: the weights
    // of a star's members differ to the order of the angle (about 1e-8, the gate of the earlier
    // 1e-10 would decline them), far below the resolution of a degenerate set (1e-6)
    for (k, gauge) in wannier.channels[0].localized.gauge.iter_mut().enumerate() {
        let angle = 1e-8 * (k as f64 + 1.);
        let (c, s) = (angle.cos(), angle.sin());
        let (first, second) = (gauge.column(0).into_owned(), gauge.column(1).into_owned());
        gauge.set_column(0, &(&first * C64::new(c, 0.) + &second * C64::new(s, 0.)));
        gauge.set_column(1, &(&second * C64::new(c, 0.) - &first * C64::new(s, 0.)));
    }
    let one = vec![(0, [0; 3])];
    let reduced = wannier
        .downfold(&screened(Screening::Crpa, one.clone(), true))
        .unwrap();
    let r = reduced.q_reduction.as_ref().unwrap();
    println!("noisy gauge: {r:?}");
    assert_eq!((r.mesh, r.computed), (9, 3), "{r:?}");
    assert!(r.declined.is_none(), "{r:?}");
    let whole = wannier
        .downfold(&screened(Screening::Crpa, one, false))
        .unwrap();
    let miss = difference(&whole, &reduced);
    println!("noisy gauge, reduced against whole: {miss:.2e}");
    assert!(miss < 1e-5, "{miss:.3e}");
}

#[test]
fn a_screening_environment_with_degenerate_bands_reduces_like_one_without() {
    // the bonding function of H2 on the DZP basis: nine environment bands screen it, among them
    // the p pairs perpendicular to the chain, degenerate where the group's fourfold axis holds
    let (_ctx, wannier) = chain_with_degenerate_environment([1, 3, 3]);
    let largest_set = wannier.channels[0]
        .frames
        .iter()
        .flat_map(|frame| degenerate_sets(frame.energies.as_slice()))
        .map(|set| set.len())
        .max()
        .unwrap();
    println!("the largest degenerate set of the frames: {largest_set}");
    assert!(largest_set >= 2, "the environment has no degenerate band");
    let one = vec![(0, [0; 3])];
    let reduced = wannier
        .downfold(&screened(Screening::Crpa, one.clone(), true))
        .unwrap();
    let r = reduced.q_reduction.as_ref().unwrap();
    println!("degenerate environment: {r:?}");
    assert_eq!((r.mesh, r.computed), (9, 3), "{r:?}");
    assert!(r.declined.is_none() && r.operations > 1, "{r:?}");
    let whole = wannier
        .downfold(&screened(Screening::Crpa, one.clone(), false))
        .unwrap();
    let miss = difference(&whole, &reduced);
    let u = |d: &Downfolded| d.problem.wannier.two_body[0][0].re * 27.211386;
    let bare = wannier.downfold(&request(Some(one))).unwrap();
    println!(
        "cRPA U reduced {:.10} eV, whole {:.10} eV, bare {:.10} eV; worst difference {miss:.2e}",
        u(&reduced),
        u(&whole),
        u(&bare)
    );
    assert!(miss < 1e-8, "reduced against whole: {miss:.3e}");
    assert!(
        u(&bare) - u(&reduced) > 1e-3,
        "the environment must screen: bare {} cRPA {}",
        u(&bare),
        u(&reduced)
    );
}

#[test]
fn a_complex_screening_follows_time_reversal_by_conjugation() {
    // the second atom is off the axis in y: the only operations that carry the grid are the
    // identity and the mirror in z, and the inversion center is off the origin, so the blocks are
    // complex and the star `(+-1, +-1)` is reached only by the mirror and time reversal together
    let (_ctx, wannier) = chain_skewed([1, 3, 3], [0.3, 0.]);
    let one = vec![(0, [0; 3])];
    let reduced = wannier
        .downfold(&screened(Screening::Crpa, one.clone(), true))
        .unwrap();
    let r = reduced.q_reduction.as_ref().unwrap();
    println!("{r:?}");
    assert_eq!((r.mesh, r.paired, r.computed), (9, 9, 4), "{r:?}");
    let chi = wannier
        .polarizability([0, 1, 0], Screening::Crpa, &[0], Some(2.0), None, None)
        .unwrap()
        .chi;
    let imaginary = chi.map(|v| C64::new(v.im, 0.)).norm() / chi.norm();
    println!("|Im chi| / |chi| = {imaginary:.3e}");
    assert!(
        imaginary > 1e-4,
        "the polarizability is real: {imaginary:.3e}"
    );
    let whole = wannier
        .downfold(&screened(Screening::Crpa, one, false))
        .unwrap();
    let miss = difference(&whole, &reduced);
    println!("reduced against whole: {miss:.2e}");
    assert!(miss < 1e-10, "{miss:.3e}");
}

#[test]
fn a_trivial_group_keeps_the_route_it_had_bit_for_bit() {
    // the second atom is off the chain's axis in y and z: the crystal stores its operations
    // (symmetry on) and the only one that carries the grid is the identity
    let (_ctx, wannier) = chain_skewed([3, 1, 1], [0.3, 0.5]);
    let one = vec![(0, [0; 3])];
    let reduced = wannier
        .downfold(&screened(Screening::Crpa, one.clone(), true))
        .unwrap();
    let r = reduced.q_reduction.as_ref().unwrap();
    println!("{r:?}");
    assert_eq!((r.mesh, r.paired, r.computed, r.operations), (3, 3, 3, 0));
    assert!(
        r.declined
            .as_deref()
            .is_some_and(|why| why.contains("besides the identity")),
        "{r:?}"
    );
    let whole = wannier
        .downfold(&screened(Screening::Crpa, one, false))
        .unwrap();
    assert!(identical(&whole, &reduced));
}
