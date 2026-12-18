//! The grid fields of a converged plane-wave state (`plane_waves::total_density`,
//! `plane_waves::orbital_density`): the smooth fields integrate to the electrons minus the PAW
//! augmentation charge, and the one-state densities add up to the density of the solve.

use crate::setup_support;
use mandacaru_math::Context;
use mandacaru_periodic::{
    plane_waves::{self, PlaneWaveResult, Request},
    setup::{parse::create_medium_setup, PeriodicSetup},
    Crystal, Options,
};

const EV: f64 = 27.211386245988;
const CUTOFF: f64 = 8.;

fn request() -> Request {
    Request {
        cutoff: CUTOFF,
        bands: Some(8),
        forces: false,
        stress: false,
    }
}

/// Silicon (two atoms) on the Gamma point alone, solved.
fn solved(ctx: &Context) -> (PeriodicSetup, Crystal<f64>, PlaneWaveResult<f64>) {
    let mut spec = setup_support::silicon();
    spec.reduce = false;
    spec.mesh = [1, 1, 1];
    spec.grid = plane_waves::fitting_shape(&spec.lattice, CUTOFF).unwrap();
    let (input, datasets) = spec.input(ctx);
    let setup = create_medium_setup(ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<f64>(ctx).unwrap();
    let options = Options {
        tolerance: 1e-8,
        density_tolerance: 1e-6,
        max_iterations: 80,
        width: 0.02 / EV,
        ..Options::default()
    };
    let result = plane_waves::solve(&setup, &medium, &request(), &options).unwrap();
    assert!(result.converged);
    (setup, medium, result)
}

#[test]
fn the_smooth_density_holds_the_electrons_less_the_augmentation_charge() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, medium, ground) = solved(&ctx);
    let field = plane_waves::total_density(&medium, &ground);
    let electrons = medium.electrons;
    let augmentation = field.augmentation(electrons);
    println!(
        "Si: {electrons} electrons, smooth density {:.6}, augmentation {augmentation:.6}",
        field.integral
    );
    // A pseudo density is a sum of squares: its integral is its norm, and the spheres hold the
    // rest of the charge.
    assert!(field.values.iter().all(|&v| v >= 0.));
    assert!((field.integral - field.norm).abs() < 1e-12 * electrons);
    assert!((augmentation / electrons).abs() < 1e-2);
}

#[test]
fn the_densities_of_the_occupied_states_add_up_to_the_density_of_the_solve() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, medium, ground) = solved(&ctx);
    let total = plane_waves::total_density(&medium, &ground);
    let mut sum = vec![0.; total.values.len()];
    let mut one = None;
    for (band, &f) in ground.occupations[0].iter().enumerate() {
        if f == 0. {
            continue;
        }
        let field =
            plane_waves::orbital_density(&setup, &medium, &ground, &request(), 0, 0, band).unwrap();
        // One state, normalized in the overlap metric: the smooth field holds one electron less
        // the state's share of the augmentation charge (a few 1e-5 here, of either sign: the
        // overlap correction of silicon is tiny and not positive definite), and nothing negative.
        assert!(field.values.iter().all(|&v| v >= 0.));
        assert!((field.integral - 1.).abs() < 1e-2, "{}", field.integral);
        for (s, v) in sum.iter_mut().zip(&field.values) {
            *s += medium.points[0].weight * f * v;
        }
        one.get_or_insert(field.integral);
    }
    let worst = sum
        .iter()
        .zip(&total.values)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    let peak = total.values.iter().copied().fold(0., f64::max);
    println!(
        "Si Gamma: worst |sum of states - density| {worst:.2e} of a peak {peak:.4}; first state {:?}",
        one
    );
    assert!(worst < 1e-9 * peak, "{worst} {peak}");
    // Requests outside the state raise by name.
    assert!(plane_waves::orbital_density(&setup, &medium, &ground, &request(), 0, 3, 0).is_err());
    assert!(plane_waves::orbital_density(&setup, &medium, &ground, &request(), 0, 0, 99).is_err());
}
