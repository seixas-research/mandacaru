//! The analytic stress differentiates the energy at the discretization of the unstrained cell: the
//! grid node counts, the ion width and the Fourier-filter cutoff of the basis stay fixed. The
//! automatic cutoff is the Nyquist wave-vector of the grid, so a cell re-set-up at a strained
//! lattice resolves a different basis; the energy of those cells is not the surface the stress
//! differentiates. Holding the pins of the unstrained setup (what a scan on one calculator does)
//! restores the agreement. Needs `MANDACARU_PAW_PATH`.

use crate::setup_support::fixture_spec;
use mandacaru_math::Context;
use mandacaru_periodic::{response, setup::parse::create_setup, solver::Options};
use nalgebra::Matrix3;

/// Free energy and stress trace (when `stress`) of the fcc Al cell strained by `scale`, with the pins of `held` (the
/// filter cutoff and ion width of another cell) or resolved from this cell's own grid; also the
/// pins the setup used.
fn solve(
    ctx: &Context,
    scale: f64,
    held: Option<(f64, f64)>,
    stress: bool,
) -> (f64, f64, (f64, f64)) {
    let mut spec = fixture_spec("al_fcc_gamma");
    spec.lattice = Matrix3::from_column_slice(spec.lattice.as_slice()) * scale;
    let (mut input, datasets) = spec.input(ctx);
    if let Some((cutoff, sigma)) = held {
        input.filter_cutoff = Some(cutoff);
        input.sigma = Some(sigma);
    }
    let setup = create_setup(ctx, input, datasets).unwrap();
    let pins = (setup.pins.filter_cutoff, setup.pins.sigma);
    let crystal = setup.build(ctx).unwrap();
    let result = crystal
        .solve(&Options {
            max_iterations: 200,
            tolerance: 1e-8,
            density_tolerance: 1e-6,
            width: 0.1 / 27.211386245988,
            ..Options::default()
        })
        .unwrap();
    assert!(result.converged);
    let trace = if stress {
        let stress = response::stress(&crystal, &result).unwrap();
        stress.gradient[0][0] + stress.gradient[1][1] + stress.gradient[2][2]
    } else {
        0.
    };
    (result.free_energy, trace, pins)
}

#[test]
fn the_stress_trace_is_the_strain_derivative_of_the_energy_at_the_pins_of_the_unstrained_cell() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let eps = 4e-3;
    let (_, analytic, pins) = solve(&ctx, 1., None, true);
    let (plus, _, held_plus) = solve(&ctx, 1. + eps, Some(pins), false);
    let (minus, _, held_minus) = solve(&ctx, 1. - eps, Some(pins), false);
    assert_eq!(held_plus, pins, "a held setup keeps the pins it is given");
    assert_eq!(held_minus, pins);
    let held_fd = (plus - minus) / (2. * eps);
    println!("held pins {pins:?}: analytic {analytic:.6e}, finite difference {held_fd:.6e}");
    assert!(
        (analytic - held_fd).abs() < 3e-2 * analytic.abs().max(1e-3),
        "the stress {analytic:e} is not the derivative {held_fd:e} of the energy at the held pins"
    );

    // The automatic cutoff is pi over the coarsest grid step of the cell, so a re-set-up strained
    // cell resolves another one: the basis follows the cell, which the stress at the unstrained
    // pins does not include.
    let spec = fixture_spec("al_fcc_gamma");
    let step = (0..3)
        .map(|axis| spec.lattice.column(axis).norm() / spec.grid[axis] as f64)
        .fold(0., f64::max);
    assert!(
        (pins.0 - std::f64::consts::PI / step).abs() < 1e-12,
        "the automatic cutoff is the Nyquist wave-vector of the grid"
    );
    println!(
        "a cell strained by +eps would resolve {}",
        pins.0 / (1. + eps)
    );
}
