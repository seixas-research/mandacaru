//! The atom derivative of the spin-orbit block between the spinor Bloch sums of Si `lda-fr`, SZ
//! (`periodic::setup::spin_orbit::matrix_derivative`, CS-1) on the real union projectors. The
//! projections' derivative is the existing `projection_slopes` with the spin-orbit projector list
//! as its projector set (no second derivative code); the gates are central differences of the
//! Rust block `matrices` with the atom's functions and spin-orbit projectors (and their
//! quadrature spheres) moved together, on every (atom, axis) move, plus the value invariance of
//! the block under a rigid shift of every center. There is no Python derivative to freeze: the
//! block itself is pinned to the frozen Python matrix by `setup_spin_orbit.rs`, so the
//! differences are anchored to it. Needs `MANDACARU_PAW_PATH`.
mod setup_shells_support;
mod setup_spin_orbit_silicon_support;

use mandacaru_periodic::{setup::spin_orbit::matrix_derivative, setup::spin_orbit::Block};
use setup_spin_orbit_silicon_support::*;
use std::collections::BTreeMap;

/// Translation invariance in its physical form: the block `h^SO(k)` depends on the basis and the
/// projectors through their relative positions only, so moving every center by one vector leaves
/// it unchanged (and with it `E_SO = Re tr[D h]` for any `D`). Compared at a finite shift, not
/// differentiated: this is what the vanishing atom-sum of the force term stands for.
#[test]
fn a_rigid_shift_of_every_center_leaves_the_block_unchanged() {
    let t = silicon();
    let base = t.block(None, 0, 0., true, true);
    let scale = peak(&base);
    assert!(scale > 1e-4, "non-vacuous: {scale:e}");
    // Measured 2e-16 .. 2.5e-16 absolute (4e-13 of the peak 5.8e-4: round-off of the quadrature);
    // the gate is 1e-10 of the peak, 230 x the measured defect.
    let gate = 1e-10 * scale;
    for (axis, delta) in [(0, 0.37), (1, -0.52), (2, 0.81)] {
        let shifted = t.block(None, axis, delta, true, true);
        let defect = gap(&shifted, &base);
        eprintln!("shift {delta} along {axis}: |h' - h| = {defect:e}, peak {scale:e}");
        assert!(defect < gate, "{defect:e}");
    }
    // Moving the basis alone IS visible: the block is not insensitive to positions.
    let basis_only = t.block(None, 0, 0.37, true, false);
    let visible = gap(&basis_only, &base);
    eprintln!("basis alone shifted: |h' - h| = {visible:e}");
    assert!(visible > 100. * gate);
}

#[test]
fn a_crystal_without_the_term_and_a_bad_request_are_handled() {
    let t = silicon();
    let empty = BTreeMap::new();
    let block = Block {
        couplings: &empty,
        ..t.block_of()
    };
    let none = matrix_derivative(&t.ctx, &block, KS[0], 0, 0).unwrap();
    assert_eq!(none.as_slice().len(), SIZE);
    assert!(none.as_slice().iter().all(|v| v.norm() == 0.));
    let bad = |owner: &[usize], axis: usize| {
        let block = Block {
            row_owner: owner,
            ..t.block_of()
        };
        matrix_derivative(&t.ctx, &block, KS[0], 0, axis)
    };
    assert!(bad(&t.row_owner[1..], 0).is_err());
    assert!(bad(&t.row_owner, 3).is_err());
}
