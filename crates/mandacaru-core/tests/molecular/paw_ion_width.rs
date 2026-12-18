//! The width of the Gaussian ions that split the ionic potential of a molecular PAW setup is not
//! physical: the local-potential matrix `V = <a| v_local |b>` is the grid integral of the
//! long-range part (a Gaussian of width `sigma`) plus the sphere integral of the short-range part,
//! and the sum does not depend on `sigma` once the grid resolves the Gaussian (a width of about
//! one grid step or more). The input pins the width with its `ion_width` metadata entry.
use crate::paw_molecular_support::{analytic_shells, molecule_with, species};

use mandacaru_math::Context;
use mandacaru_molecular::paw::Arrays;
use serde_json::json;

/// The local-potential matrix of a hydrogen-like dimer on a grid of `spacing` Bohr, with the ion
/// width `width` (Bohr; `None`: the default of the grid).
fn local_matrix(spacing: f64, width: Option<f64>) -> Vec<f64> {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut arrays = Arrays::new();
    let species = species(&ctx, &mut arrays);
    let extra: Vec<(&str, serde_json::Value)> =
        width.map(|w| ("ion_width", json!(w))).into_iter().collect();
    let integrals = molecule_with(
        &ctx,
        &[1, 1],
        &[[5.3, 6., 6.], [6.7, 6., 6.]],
        12.,
        spacing,
        (vec![species], vec![0, 0], arrays),
        "raw",
        &analytic_shells(&[0, 1]),
        &extra,
    );
    integrals.potential.as_slice().to_vec()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max)
}

/// Widths of 0.35, 0.5 and 0.8 Bohr (1.2, 1.7 and 2.7 grid steps of 0.3 Bohr) give the same
/// local-potential matrix to 3e-4 of its largest element. The molecular route has no reciprocal
/// sums to truncate; what remains is the quadrature of the grid, which does not follow the width:
/// measured 1.3e-4 (0.35) and 1.2e-4 (0.8) against 0.5 at a step of 0.3, 7.0e-4 at 0.4 and 7.5e-5
/// at 0.22: the difference falls with the step, not with the width.
#[test]
fn the_local_potential_matrix_does_not_depend_on_the_ion_width() {
    let middle = local_matrix(0.3, Some(0.5));
    let scale = middle.iter().fold(0., |m: f64, x| m.max(x.abs()));
    for width in [0.35, 0.8] {
        let difference = largest_difference(&local_matrix(0.3, Some(width)), &middle);
        assert!(
            difference < 3e-4 * scale,
            "sigma {width}: {difference} of {scale}"
        );
    }
}

/// The default width is the one rule of `mandacaru_paw::local_split::ion_width`: 1.4 spacings of
/// the grid, here 0.56 Bohr, is the matrix of that width pinned.
#[test]
fn the_default_width_is_the_shared_rule() {
    let default = local_matrix(0.4, None);
    let pinned = local_matrix(0.4, Some(mandacaru_paw::local_split::ion_width(0.4)));
    assert_eq!(default, pinned);
}

/// A width that is not a positive number raises.
#[test]
fn a_bad_ion_width_raises() {
    let result = std::panic::catch_unwind(|| local_matrix(0.5, Some(-1.0)));
    assert!(result.is_err());
}
