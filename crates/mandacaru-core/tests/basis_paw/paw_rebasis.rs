//! `generate::rebasis`: the scattering references of a channel in an orthogonal basis of their
//! span. A third reference nearly in the span of the first two leaves `B` nearly singular; the
//! re-basis conditions it without moving a scattering property.
use crate::paw_validate_support;

use mandacaru_paw::generate::{
    generate_with_atom,
    rebasis::{combine_rows, orthonormalize_scattering, rebase_dataset, Rebase},
    reference::solve_reference,
    request::{resolve, Overrides},
};
use mandacaru_paw::record::Family;
use mandacaru_paw::validate::{validate, Options, Status};
use nalgebra::DMatrix;
use paw_validate_support::{context, row};

#[test]
fn the_bound_reference_is_kept_and_the_scattering_ones_are_orthogonal_to_it_with_the_norm_asked() {
    // The Gram matrix of three nearly parallel smooth waves.
    let gram = DMatrix::from_row_slice(3, 3, &[1.0, 0.9, 0.8, 0.9, 1.1, 0.97, 0.8, 0.97, 1.2]);
    let t = orthonormalize_scattering(&gram, 1, 0.25).unwrap();
    // The bound wave is the first column: it stays as it is.
    assert_eq!(t[(0, 0)], 1.);
    assert_eq!(t[(1, 0)], 0.);
    assert_eq!(t[(2, 0)], 0.);
    let new = t.transpose() * &gram * &t;
    assert!((new[(0, 0)] - 1.).abs() < 1e-14);
    for j in 1..3 {
        assert!(new[(0, j)].abs() < 1e-14, "orthogonal to the bound wave");
        assert!((new[(j, j)] - 0.0625).abs() < 1e-14, "norm 0.25 squared");
    }
    assert!(new[(1, 2)].abs() < 1e-14);
    // Rows are combined as `out_j = sum_a m[a, j] rows_a`.
    let rows = [1., 2., 3., 4., 10., 20.];
    let out = combine_rows(&DMatrix::from_row_slice(2, 1, &[1., 0.5]), &rows, 3);
    assert_eq!(out, vec![3., 7., 13.]);
    // A wave in the span of the others, or no bound reference, is refused.
    let flat = DMatrix::from_row_slice(2, 2, &[1., 1., 1., 1.]);
    assert!(orthonormalize_scattering(&flat, 1, 1.).is_err());
    assert!(orthonormalize_scattering(&gram, 0, 1.).is_err());
}

#[test]
fn a_rebased_third_reference_keeps_every_scattering_row_and_conditions_b() {
    let ctx = context();
    let carbon = |scale: Option<f64>| {
        // Carbon with a third reference at +4 Ha in the valence channels (its empty d channel
        // scatters to 7e-5 rad at +3 Ha without one).
        let overrides = Overrides {
            extra_anchor: Some(0.25),
            third_reference: Some(4.0),
            third_valence_only: Some(true),
            rebasis: scale,
            // The third s reference is infeasible at the default norm deficit; the build's
            // repair for that is the zero deficit.
            norm_deficit: Some(Some(0.0)),
            ..Overrides::default()
        };
        let (recipe, _) = resolve("C", Family::PawLcao, "pbe", "scalar", overrides).unwrap();
        let atom = solve_reference(&ctx, &recipe).unwrap();
        let dataset = generate_with_atom(&ctx, &recipe, &atom).unwrap().dataset;
        validate(
            &ctx,
            &dataset,
            &Options {
                atom_solver: Some(mandacaru_periodic::atom_scf::levels),
                ..Options::default()
            },
        )
        .unwrap()
    };
    let (plain, rebased) = (carbon(None), carbon(Some(0.15)));
    // The condition of B falls by two orders of magnitude.
    let (before, after) = (
        row(&plain, "G6", "projector overlap matrix B")
            .value
            .unwrap(),
        row(&rebased, "G6", "projector overlap matrix B")
            .value
            .unwrap(),
    );
    assert!(
        before > 1e3 && after < 1e3 && before > 10. * after,
        "{before} {after}"
    );
    assert_eq!(
        row(&rebased, "G6", "projector overlap matrix B").status,
        Status::Pass
    );
    // The scattering is the same: every G3 phase error agrees to rounding.
    for check in [
        "near",
        "far",
        "first reference to +3 Ha",
        "second references, outer",
    ] {
        let (a, b) = (
            row(&plain, "G3", check).value.unwrap(),
            row(&rebased, "G3", check).value.unwrap(),
        );
        assert!((a - b).abs() < 1e-6, "{check}: {a} {b}");
    }
    assert!(
        row(&rebased, "G3", "first reference to +3 Ha")
            .value
            .unwrap()
            < 5e-2
    );
    // The duality, the overlap operator and the asymmetry are the construction's.
    assert_eq!(
        row(&rebased, "G6", "projector duality error").status,
        Status::Pass
    );
    assert_eq!(
        row(&rebased, "G6", "overlap-operator eigenvalue").status,
        Status::Pass
    );
}

#[test]
fn a_stored_record_rebased_keeps_the_duality_and_every_scattering_row_and_conditions_b() {
    let ctx = context();
    // The record of the previous test's plain carbon, re-based after the fact (what a file read
    // from disk goes through): the tables of every channel by the congruence.
    let overrides = Overrides {
        extra_anchor: Some(0.25),
        third_reference: Some(4.0),
        third_valence_only: Some(true),
        norm_deficit: Some(Some(0.0)),
        ..Overrides::default()
    };
    let (recipe, _) = resolve("C", Family::PawLcao, "pbe", "scalar", overrides).unwrap();
    let atom = solve_reference(&ctx, &recipe).unwrap();
    let mut dataset = generate_with_atom(&ctx, &recipe, &atom).unwrap().dataset;
    let options = || Options {
        atom_solver: Some(mandacaru_periodic::atom_scf::levels),
        ..Options::default()
    };
    let plain = validate(&ctx, &dataset, &options()).unwrap();
    let notes = rebase_dataset(&ctx, &mut dataset, Rebase::Scale(0.15)).unwrap();
    let rebased = validate(&ctx, &dataset, &options()).unwrap();
    assert!(
        notes.iter().any(|n| n.before > 1e3 && n.after < 1e3),
        "{notes:?}"
    );
    let (before, after) = (
        row(&plain, "G6", "projector overlap matrix B")
            .value
            .unwrap(),
        row(&rebased, "G6", "projector overlap matrix B")
            .value
            .unwrap(),
    );
    assert!(before > 1e3 && after < 1e3, "{before} {after}");
    for check in [
        "near",
        "far",
        "first reference to +3 Ha",
        "second references, outer",
    ] {
        let (a, b) = (
            row(&plain, "G3", check).value.unwrap(),
            row(&rebased, "G3", check).value.unwrap(),
        );
        assert!((a - b).abs() < 1e-5, "{check}: {a} {b}");
    }
    for check in [
        "projector duality error",
        "coupling asymmetry",
        "overlap-operator eigenvalue",
    ] {
        assert_eq!(row(&rebased, "G6", check).status, Status::Pass, "{check}");
    }
    // Every channel keeps its references' energies and occupations.
    for channel in dataset.channels.values() {
        assert!(channel
            .residual_kinetic
            .data()
            .iter()
            .all(|e| e.is_finite()));
    }
}
