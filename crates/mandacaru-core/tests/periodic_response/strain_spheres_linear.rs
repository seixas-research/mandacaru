//! The strain derivative of the short-range ion-compensation sum
//! (`periodic::setup::strain_spheres::linear_strain`): the compensation sphere of
//! atom `A` is rigid, the ion `B` in the image `T` sits at `Delta = R_B + T - R_A` and the explicit
//! image-potential term `d v^sr(|y|)/d eps_ab = -(v^sr)'(|y|) y_a Delta_b / |y|` carries the OWN
//! images `T != 0`, which an atom displacement cancels and a strain does not.
//!
//! The gate is a Richardson central difference of the `short_range_ion_compensation` sum over the
//! carried `Sites` (lattice and atoms by `x -> (1 + eps) x`, the Gaussian width, the compensation
//! radii and the sphere rule fixed: the rule of the unstrained lattice, which the library's own
//! rule follows only to its quadrature error, see `linear_at`), with the image list asserted
//! unchanged at every strained point (a pinned list) and the oracle's sum asserted equal to the
//! library's at the unstrained cell. The on-site long-range integral that `linear` subtracts is a radial
//! integral at a pinned radius and width: it has no strain derivative. The controls compare a
//! WRONG variant with the difference: the own images skipped (right for forces), the sign, the
//! long-range slope not subtracted, and the lattice read as rows (asserted on the skewed Al2; on
//! LiH only two neighbors reach a sphere, so it is reported there). Needs
//! `MANDACARU_PAW_PATH`.
use crate::setup_gradients_support;
use crate::strain_spheres_support;

use mandacaru_periodic::setup::ions::short_range_ion_compensation;
use mandacaru_periodic::setup::strain_spheres::linear_strain;
use num_complex::Complex64;
use setup_gradients_support::context;
use strain_spheres_support::{
    linear::{linear_at, linear_derivative, linear_variant, members, Switch},
    local::{Control, Local},
};

/// The gate of the derivative against the central difference, relative to the largest component
/// of the difference.
const GATE: f64 = 1e-7;
/// Equality of two exact routes.
const IDENTITY: f64 = 1e-12;
/// The step of the Richardson pair (`FD_STEP`, `2 FD_STEP`). The error of the difference is
/// roundoff over the step and falls with it: worst absolute error over the nine components, Si
/// 6.5e-12 / 3.9e-12 / 1.5e-12 / 1.5e-12 and Al2 3.8e-12 / 3.5e-12 / 6.1e-13 / 6.3e-13 at the steps
/// 5e-6 / 1e-5 / 2e-5 / 4e-5, a plateau from 2e-5 on (measured on 2026-11-02). At the step in use
/// the error against the library's derivative is Si 2.96e-12 and Al2 7.97e-13 (2026-12-06).
const FD_STEP: f64 = 2e-5;

type Tensor = Vec<[[Complex64; 3]; 3]>;

fn peak(t: &Tensor) -> f64 {
    t.iter()
        .flatten()
        .flatten()
        .map(|x| x.norm())
        .fold(0., f64::max)
}

/// Largest `|a - b|` over the channels and the nine components (absolute, Hartree per unit
/// strain times the moment of the channel).
fn gap(a: &Tensor, b: &Tensor) -> f64 {
    let mut worst = 0f64;
    for (x, y) in a.iter().zip(b) {
        for i in 0..3 {
            for j in 0..3 {
                worst = worst.max((x[i][j] - y[i][j]).norm());
            }
        }
    }
    worst
}

/// The gate: `GATE` of the term's maximum.
fn gate(fd: &Tensor) -> f64 {
    GATE * peak(fd)
}

fn check(local: &Local, own_images: Control, transposed: Control) {
    let ctx = context();
    let sites = local.cell.sites();
    let got = linear_strain(&ctx, &sites, &local.potentials).unwrap();
    // The image list is a pin: no member changes at any strained point of the difference.
    let base = members(&sites, &local.potentials);
    let own = base.iter().filter(|m| m.0 == m.1).count();
    // The control "own images skipped" is vacuous unless some own image reaches a sphere.
    assert!(
        own > 0,
        "{}: no own image reaches a compensation sphere",
        local.name
    );
    let mut fd: Tensor = vec![[[Complex64::new(0., 0.); 3]; 3]; got.len()];
    for a in 0..3 {
        for b in 0..3 {
            for sign in [-2., -1., 1., 2.] {
                let mut eps = [[0.; 3]; 3];
                eps[a][b] = sign * FD_STEP;
                assert_eq!(
                    members(&local.cell.strained(eps).sites(), &local.potentials),
                    base,
                    "{}: the image list changed at eps_{a}{b} = {:.0e}",
                    local.name,
                    sign * FD_STEP
                );
            }
            for (row, value) in linear_derivative(&ctx, local, (a, b), FD_STEP)
                .iter()
                .enumerate()
            {
                fd[row][a][b] = *value;
            }
        }
    }
    assert!(
        peak(&fd) > 1e-6,
        "{}: the derivative is not vacuous",
        local.name
    );
    // The oracle is the library's sum at the unstrained cell: a difference of it is then the
    // derivative of the sum `linear_strain` differentiates.
    let sum = short_range_ion_compensation(&ctx, &sites, &local.potentials).unwrap();
    let oracle = linear_at(&ctx, local, &local.cell);
    let scale = sum.iter().map(|z| z.norm()).fold(0f64, f64::max);
    let difference = sum
        .iter()
        .zip(&oracle)
        .map(|(a, b)| (a - b).norm())
        .fold(0f64, f64::max);
    assert!(scale > 0., "{}: the sphere sum is zero", local.name);
    assert!(
        difference < IDENTITY * scale,
        "{}: the oracle's sum differs from the library's by {difference:.2e} of {scale:.2e}",
        local.name
    );
    let gate = gate(&fd);
    // The library is the variant with everything switched on.
    let all = Switch {
        own_images: true,
        long_range: true,
    };
    let written = gap(&got, &linear_variant(&ctx, &sites, &local.potentials, all));
    assert!(
        written < IDENTITY,
        "{} written form: {written:.2e}",
        local.name
    );
    let error = gap(&got, &fd);
    assert!(
        error < gate,
        "{}: {error:.2e} (gate {gate:.2e})",
        local.name
    );
    let bite = |label: &str, miss: f64, how: Control| {
        let gates = match how {
            Control::Asserted => Some(100.),
            Control::Margin(gates) => Some(gates),
            Control::Skip | Control::Reported => None,
        };
        if let Some(gates) = gates {
            assert!(
                miss > gates * gate,
                "{} {label} misses by only {miss:.2e} (gate {gate:.2e}, asks for {gates} gates)",
                local.name
            );
        }
        println!(
            "{}: {label} misses by {miss:.2e} ({:.0} gates)",
            local.name,
            miss / gate
        );
    };
    let negated: Tensor = got.iter().map(|t| t.map(|r| r.map(|x| -x))).collect();
    bite("sign", gap(&negated, &fd), Control::Asserted);
    let variant = |own_images, long_range| {
        let switch = Switch {
            own_images,
            long_range,
        };
        gap(
            &linear_variant(&ctx, &sites, &local.potentials, switch),
            &fd,
        )
    };
    bite(
        "long-range slope kept",
        variant(true, false),
        Control::Asserted,
    );
    bite("own images skipped", variant(false, true), own_images);
    if transposed != Control::Skip {
        let l = local.cell.lattice;
        assert!(
            (l - l.transpose()).norm() > 1e-3 * l.norm(),
            "{}: the skew guard needs a lattice that is not symmetric",
            local.name
        );
        let mut cell = local.cell.clone();
        cell.lattice = l.transpose();
        let t = linear_strain(&ctx, &cell.sites(), &local.potentials).unwrap();
        bite("transposed lattice", gap(&t, &fd), transposed);
    }
    println!(
        "{}: linear strain against the central difference {error:.2e} (gate {gate:.2e}, peak {:.2e}, own images {own})",
        local.name,
        peak(&fd)
    );
}

#[test]
fn the_linear_strain_is_the_central_difference_of_the_ion_compensation_of_si() {
    // Skipping the own images moves the tensor of Si by 1.05e-7 against a gate of 1.39e-9 (76
    // gates), less than the 100 the Al2 cells ask for (they miss by 55838 gates): the own images
    // of Si contribute little to the sphere sum (measured, not derived). The control still has to
    // bite by 50 gates.
    check(
        &Local::wpx(&context(), "si"),
        Control::Margin(50.),
        Control::Skip,
    );
}

#[test]
fn the_linear_strain_is_the_central_difference_of_the_ion_compensation_of_al2() {
    check(
        &Local::wpx(&context(), "al2"),
        Control::Asserted,
        Control::Skip,
    );
}

#[test]
fn the_linear_strain_is_the_central_difference_of_the_ion_compensation_of_the_skew_lih_cell() {
    // Two own images sit at the edge of the reach and only two neighbors reach a sphere across
    // the 11 Bohr box: neither control has much to bite on, both are reported.
    check(&Local::lih(), Control::Reported, Control::Reported);
}

#[test]
fn the_linear_strain_is_the_central_difference_of_the_ion_compensation_of_a_skewed_al2() {
    // The own images and the neighbors of the skewed tetragonal cell reach every sphere: the
    // row/column convention of the lattice shows.
    check(
        &Local::al2_skew(&context()),
        Control::Asserted,
        Control::Asserted,
    );
}
