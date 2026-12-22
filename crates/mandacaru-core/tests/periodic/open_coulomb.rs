//! The Coulomb interaction of a cluster alone in its box (`mandacaru_periodic::solver::open`): the
//! potential of a Gaussian charge, bare and screened, is the analytic one over the whole box up to
//! its faces (no image, no cut), at any position of the charge in the cell.

use mandacaru_math::{Context, SpatialGrid};
use mandacaru_periodic::solver::open::OpenCoulomb;
use nalgebra::Matrix3;
use num_complex::Complex;

const SIDE: f64 = 16.;
const SHAPE: usize = 48;
const WIDTH: f64 = 1.2;

fn grid() -> SpatialGrid {
    let h = SIDE / SHAPE as f64;
    SpatialGrid::new([SHAPE; 3], [0.; 3], [h, 0., 0., 0., h, 0., 0., 0., h], true).unwrap()
}

/// The unit Gaussian charge `(a / pi)^(3/2) exp(-a |r - c|^2)` on the grid, and its distance from the
/// center at every point (the charge wraps with the cell: a charge on the corner is whole across the faces, and the
/// solver moves it to the middle).
fn gaussian(center: [f64; 3]) -> (Vec<f64>, Vec<f64>) {
    let h = SIDE / SHAPE as f64;
    let (mut rho, mut distance) = (vec![], vec![]);
    for i in 0..SHAPE {
        for j in 0..SHAPE {
            for k in 0..SHAPE {
                let r2: f64 = [i, j, k]
                    .iter()
                    .zip(center)
                    .map(|(&n, c)| {
                        let d = n as f64 * h - c;
                        (d - SIDE * (d / SIDE).round()).powi(2)
                    })
                    .sum();
                rho.push((WIDTH / std::f64::consts::PI).powf(1.5) * (-WIDTH * r2).exp());
                distance.push(r2.sqrt());
            }
        }
    }
    (rho, distance)
}

fn erf_over_r(a: f64, r: f64) -> f64 {
    if r < 1e-12 {
        2. * (a / std::f64::consts::PI).sqrt()
    } else {
        libm::erf(a.sqrt() * r) / r
    }
}

fn solver(ctx: &Context, center: [f64; 3]) -> OpenCoulomb<f64> {
    let lattice = Matrix3::identity() * SIDE;
    OpenCoulomb::new(ctx, &grid(), &lattice, &[center]).unwrap()
}

#[test]
fn the_potential_of_a_gaussian_charge_in_a_box_is_the_open_space_one_up_to_its_faces() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    // In the middle, and on the corner (the cluster is moved to the middle by whole grid steps).
    for center in [[8.; 3], [0.5, 0.5, 0.5]] {
        let (rho, distance) = gaussian(center);
        let open = solver(&ctx, center);
        let potential = open.potential(&rho).unwrap();
        let worst = potential
            .as_slice()
            .iter()
            .zip(&distance)
            // Within a box of 7 Bohr around the charge (a grid step of margin from half the box, as the
            // charge is moved by whole steps), where the nearest image is the charge itself.
            .filter(|(_, &r)| r < 7.)
            .map(|(v, &r)| (v - erf_over_r(WIDTH, r)).abs())
            .fold(0., f64::max);
        println!("Coulomb, center {center:?}: worst error {worst:.2e}");
        assert!(worst < 2e-4, "{worst}");
    }
}

#[test]
fn the_screened_potential_of_a_gaussian_charge_in_a_box_is_the_analytic_one() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let center = [8.; 3];
    let (rho, distance) = gaussian(center);
    let open = solver(&ctx, center);
    for omega in [0., 0.11, 0.3] {
        let mut field: Vec<Complex<f64>> = rho.iter().map(|&v| Complex::new(v, 0.)).collect();
        open.screened_potential(omega, &mut field).unwrap();
        // erfc(omega r) / r of a Gaussian: the bare potential minus that of the long-range part
        // erf(omega r) / r, a Gaussian of width a omega^2 / (a + omega^2).
        let long = if omega == 0. {
            0.
        } else {
            WIDTH * omega * omega / (WIDTH + omega * omega)
        };
        let mut worst = 0f64;
        let mut imaginary = 0f64;
        for (v, &r) in field.iter().zip(&distance) {
            let exact = erf_over_r(WIDTH, r) - if omega == 0. { 0. } else { erf_over_r(long, r) };
            worst = worst.max((v.re - exact).abs());
            imaginary = imaginary.max(v.im.abs());
        }
        println!("screened omega {omega}: worst error {worst:.2e}, imaginary {imaginary:.1e}");
        assert!(worst < 2e-4 && imaginary < 1e-12, "{worst} {imaginary}");
    }
}
