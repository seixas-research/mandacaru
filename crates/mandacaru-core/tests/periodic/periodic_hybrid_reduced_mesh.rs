//! Q11/SH-5b, 5c and 5e: a collinear (also with two spin channels, one polarized by a hole) and a spin-orbit (spinor, `pbe-fr`) hybrid (HSE06) crystal on the k mesh the setup reduces by the space group
//! of its cell. The exact exchange sums over the occupied states of every mesh point, so the states
//! of the points a star lists no longer are rotated from the listed one (`periodic::star`: grid-node
//! permutation with the phase of the fractional translation, the PAW projections through the
//! complex-harmonic rotation of every operation and the atom map, time reversal where the star needs
//! it; a spinor state also turns its spin by the SU(2) matrix of the operation), and the projected
//! density of the one-center terms is the average over the star. Every gate runs for both.
//!
//! * fixed state: the whole mesh's density matrices handed to the reduced crystal give the same
//!   exchange energy and the same `K(k)` at every listed point (1e-12 Ha), with the energy split into
//!   the grid pair, the cross term and the compensation charges, and controls that bite (a wrong
//!   atom map, no rotation phase);
//! * SCF: Si HSE06 with the second atom moved along the cubic z axis (a 2 x 2 x 2 mesh whose
//!   points the operations send to other points): the free energy of the reduced mesh is the whole
//!   mesh's to 1e-10 Ha, the levels to 1e-9;
//! * forces: the reduced mesh's analytic force is the whole mesh's to 1e-8 Ha/Bohr and matches the
//!   central differences of the reconverged free energy of the whole mesh to 1e-6 (step 1e-3 Bohr,
//!   filter cutoff and ion width pinned by the undisplaced cell).
//! * stress (SH-5d, both): the reduced mesh's analytic strain derivative equals the whole mesh's to
//!   the plan's gates (3e-6 eV/A^3 of the diagonal, 5e-8 of a shear) and the central differences of the
//!   whole mesh's reconverged free energy under a strain of the cell (node counts, filter cutoff and
//!   ion width pinned) to 1e-6, with controls (no group average, wrong rotations). A wrong atom map
//!   is not a control of a stress: the average of a rank-2 tensor reads the rotations alone.
//!
//! Needs `MANDACARU_PAW_PATH`. Run: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic_hybrid_reduced_mesh -- --ignored --nocapture --test-threads=1`.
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
