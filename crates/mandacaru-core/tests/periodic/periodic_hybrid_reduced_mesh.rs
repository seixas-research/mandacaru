//! A magnetic spin-orbit (spinor, `pbe-fr`) hybrid (HSE06) crystal has no star images: the stars of
//! a mesh the setup reduces by the space group include the time-reversed image of every operation
//! (`periodic::star`), so a crystal that is not time-reversal symmetric is refused naming the cause
//! and `symmetry=False`. This is the one test of the file. The reduced-versus-whole gates of the
//! hybrid's exchange energy, SCF, forces and stress (collinear, two spin channels and spinor) that
//! this file once held were deleted with the long tests (v26.11.26 and v26.11.27, owner order of
//! 2026-11-25: no test runs 10 minutes or more); none is marked `#[ignore]` any more.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic a_magnetic_spinor_crystal_has_no_star_images`.
use crate::periodic_reduced_mesh_support;

use periodic_reduced_mesh_support::{build, context, silicon, Points};

/// The stars of a reduced mesh include the time-reversed image of every operation, so a magnetic
/// spin-orbit crystal (not time-reversal symmetric) is refused naming the cause.
#[test]
fn a_magnetic_spinor_crystal_has_no_star_images() {
    let ctx = context();
    let cell = silicon("pbe-fr", "hse06", true, 16, 0.08);
    let mut crystal = build(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    assert!(
        crystal.image_census().is_ok(),
        "a nonmagnetic spinor crystal has its stars"
    );
    crystal.time_reversal = false;
    let cause = crystal.image_census().unwrap_err().to_string();
    assert!(
        cause.contains("not time-reversal symmetric") && cause.contains("symmetry=False"),
        "{cause}"
    );
}
