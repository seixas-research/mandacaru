//! The magnetic group of a spinor crystal whose initial moments are vectors
//! (`Magnetism::Axial`): the kept operations are those that map every moment onto the
//! moment of the image atom by the axial rotation `(det R) R` (unitary) or by `-(det R) R`
//! (anti-unitary, time reversal times the operation).
//!
//! The counts below follow from the point group alone, with no frozen number. A simple cubic cell
//! with one atom keeps all 48 operations of `Oh`; an axial moment `m` keeps the proper rotations
//! `Q` (each with and without inversion, which leaves an axial vector unchanged) with `Q m = m`
//! (unitary) and with `Q m = -m` (anti-unitary):
//!
//! * `m` along `z`: `C4` about `z` (4) unitary, the four `C2` about `x`, `y` and the two face
//!   diagonals of the `xy` plane anti-unitary: 8 + 8 operations;
//! * `m` along `(1, 1, 0)`: the identity and `C2` about `m`: 2 unitary; `C2` about `z` and about
//!   `(1, -1, 0)` flip it: 2 anti-unitary; each doubled by inversion, 4 + 4;
//! * `m` along `(1, 1, 1)`: `C3` about `m`: 3 unitary; the three `C2` about the `(1, -1, 0)` type
//!   diagonals flip it: 3 anti-unitary; doubled by inversion, 6 + 6;
//! * two atoms at the body centre: the translation `(1/2, 1/2, 1/2)` swaps them. With moments `+z`
//!   and `-z` (an antiferromagnet) it is kept with time reversal, and the rotations that flip `z`
//!   are kept with the translation but without time reversal: of the 32 operations, 16 unitary
//!   (`R` with `Q z = z`, `R t` with `Q z = -z`) and 16 anti-unitary. With `+z` on both atoms the
//!   translation is a plain unitary one: the same 16 + 16.
//!
//! No moment at all keeps nothing (a nonmagnetic crystal reads `Magnetism::None`, not this one).
//!
//! The collinear group (`Magnetism::Collinear`) is the group the setup keeps and the log names:
//! the same detection (`space_group::detect`) feeds both.
use crate::setup_symmetry_support;

use mandacaru_math::Context;
use mandacaru_periodic::setup::symmetry::Symmetry;
use mandacaru_periodic::space_group::Magnetism;
use setup_symmetry_support::{logged, Cell};

fn axial(cell: &Cell, moments: &[[f64; 3]]) -> Symmetry {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    Symmetry::new(&ctx, &cell.geometry(), &Magnetism::Axial(moments.to_vec())).unwrap()
}

fn cubic(atoms: &[[f64; 3]]) -> Cell {
    Cell::new(
        [[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]],
        atoms,
        26,
        [8; 3],
    )
}

fn counts(cell: &Cell, moments: &[[f64; 3]]) -> (usize, usize) {
    let symmetry = axial(cell, moments);
    let flags = symmetry.anti_unitary_flags().unwrap();
    assert_eq!(flags.len(), symmetry.len());
    let anti = flags.iter().filter(|&&f| f).count();
    (symmetry.len() - anti, anti)
}

#[test]
fn a_moment_keeps_the_rotations_that_fix_or_flip_it() {
    let cell = cubic(&[[0.; 3]]);
    assert_eq!(counts(&cell, &[[0., 0., 2.]]), (8, 8));
    assert_eq!(counts(&cell, &[[0., 0., -2.]]), (8, 8));
    assert_eq!(counts(&cell, &[[1., 1., 0.]]), (4, 4));
    assert_eq!(counts(&cell, &[[0.5, 0.5, 0.5]]), (6, 6));
}

#[test]
fn a_collinear_moment_is_the_same_vector_along_either_sense_of_z() {
    let cell = cubic(&[[0.; 3]]);
    let up = axial(&cell, &[[0., 0., 1.]]);
    let down = axial(&cell, &[[0., 0., -1.]]);
    assert_eq!(up.len(), down.len());
    assert_eq!(up.anti_unitary_flags(), down.anti_unitary_flags());
}

#[test]
fn an_antiferromagnet_keeps_the_translation_with_time_reversal() {
    let cell = cubic(&[[0.; 3], [0.5; 3]]);
    assert_eq!(counts(&cell, &[[0., 0., 1.], [0., 0., -1.]]), (16, 16));
    // The ferromagnetic arrangement keeps the translation as a unitary operation.
    assert_eq!(counts(&cell, &[[0., 0., 1.], [0., 0., 1.]]), (16, 16));
    // Canted by a right angle: an operation must carry each moment onto the other's, so the
    // rotations that fix the pair are the ones of the shared plane.
    let canted = counts(&cell, &[[0., 0., 1.], [1., 0., 0.]]);
    assert!(canted.0 + canted.1 < 32, "{canted:?}");
}

#[test]
fn no_moment_keeps_no_operation() {
    let cell = cubic(&[[0.; 3]]);
    let symmetry = axial(&cell, &[[0.; 3]]);
    assert!(symmetry.is_empty());
}

/// bcc Fe in its simple-cubic cell: the log's group is the one the setup keeps. The ferromagnet
/// keeps all 96 operations of the species (the translation swaps two atoms of one moment), the
/// antiferromagnet 48; none reverses a moment (Type I: the spin-flip operations are not kept).
#[test]
fn a_collinear_ferromagnet_reports_the_scalar_moment_group_the_setup_keeps() {
    let mut cell = Cell::new(
        [[2.87, 0., 0.], [0., 2.87, 0.], [0., 0., 2.87]],
        &[[0.; 3], [0.5; 3]],
        26,
        [8; 3],
    );
    for (moments, expected) in [([2.2, 2.2], 96), ([2.2, -2.2], 48)] {
        cell.moments = moments.to_vec();
        let setup = cell.symmetry();
        assert_eq!(setup.len(), expected, "the setup, moments {moments:?}");
        assert_eq!(setup.detection().counts(), (expected, 0));
        let fields = logged(&cell);
        assert_eq!(
            fields["magnetic_operations"],
            format!("{expected} unitary, 0 anti-unitary"),
            "the log, moments {moments:?}"
        );
        assert!(fields["magnetic_group_type"].contains("Type I"));
    }
}

/// Moments 1.00004 and 1.00006 are 2e-5 apart, inside the moment tolerance (1e-4): one class,
/// though `round(1e4 m)` would put a rounding boundary between them. The translation that swaps
/// the two atoms is kept.
#[test]
fn moments_closer_than_the_tolerance_are_one_class_across_a_rounding_boundary() {
    let mut cell = Cell::new(
        [[2.87, 0., 0.], [0., 2.87, 0.], [0., 0., 2.87]],
        &[[0.; 3], [0.5; 3]],
        26,
        [8; 3],
    );
    cell.moments = vec![1.00004, 1.00006];
    assert_eq!(cell.symmetry().len(), 96);
    // Moments farther apart than the tolerance are two classes: the swapping translation is lost.
    cell.moments = vec![1.0, 1.0003];
    assert_eq!(cell.symmetry().len(), 48);
}
