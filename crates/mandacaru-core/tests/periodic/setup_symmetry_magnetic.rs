//! The magnetic group of a spinor crystal whose initial moments are vectors
//! (`Symmetry::new_magnetic_spinor`): the kept operations are those that map every moment onto the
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
//! No moment at all keeps nothing (a nonmagnetic crystal does not call this constructor).
use crate::setup_symmetry_support;

use mandacaru_periodic::setup::symmetry::Symmetry;
use setup_symmetry_support::Cell;

fn cubic(atoms: &[[f64; 3]]) -> Cell {
    Cell::new(
        [[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]],
        atoms,
        26,
        [8; 3],
    )
}

fn counts(cell: &Cell, moments: &[[f64; 3]]) -> (usize, usize) {
    let symmetry = Symmetry::new_magnetic_spinor(&cell.geometry(), moments).unwrap();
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
    let up = Symmetry::new_magnetic_spinor(&cell.geometry(), &[[0., 0., 1.]]).unwrap();
    let down = Symmetry::new_magnetic_spinor(&cell.geometry(), &[[0., 0., -1.]]).unwrap();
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
    let symmetry = Symmetry::new_magnetic_spinor(&cell.geometry(), &[[0.; 3]]).unwrap();
    assert!(symmetry.is_empty());
}
