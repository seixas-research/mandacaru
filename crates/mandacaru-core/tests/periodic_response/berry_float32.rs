//! `periodic::berry` of a float32 crystal runs in float32 (the states are read at `f32`, the links,
//! their singular values and phases are float32 arithmetic) and follows the float64 calculation of
//! the same cell. Each quantity prints its measured difference; the bounds sit above the measured
//! values. Needs `MANDACARU_PAW_PATH`.
use crate::berry_support::*;
use mandacaru_math::Result;
use mandacaru_periodic::real::PeriodicReal;
use mandacaru_periodic::{berry::curvature, berry::polarization, berry::strings, berry::Bands};

/// The quantities of LiH on `size`, from the sampler in the precision of the solved crystal.
struct Measured {
    phases: Vec<[f64; 3]>,
    fractional: [f64; 3],
    minimum: f64,
    flux: Vec<f64>,
    connection: Vec<Vec<f64>>,
}

fn measure<R: PeriodicReal>(solved: &Solved<R>) -> Measured
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let run = || -> Result<Measured> {
        let (crystal, state, setup) = (&*solved.crystal, &*solved.state, &*solved.setup);
        let p = {
            let sampler = mandacaru_periodic::bloch_mesh::Sampler::new(crystal, state, setup)?;
            {
                polarization::polarization(&sampler, [3, 2, 2])
            }
        }?;
        let plane = {
            let sampler = mandacaru_periodic::bloch_mesh::Sampler::new(crystal, state, setup)?;
            {
                curvature::berry_curvature(&sampler, 2, [3, 3], 0., Bands::Occupied)
            }
        }?;
        let set = {
            let sampler = mandacaru_periodic::bloch_mesh::Sampler::new(crystal, state, setup)?;
            {
                strings::berry_phase(&sampler, 0, [4, 2, 2], Bands::Occupied)
            }
        }?;
        Ok(Measured {
            phases: p.phases.clone(),
            fractional: p.fractional,
            minimum: p.minimum.min(plane.minimum).min(set.minimum),
            flux: plane.flux[0].clone(),
            connection: set.connection[0].clone(),
        })
    };
    run().unwrap()
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .fold(0., |m, (x, y)| f64::max(m, (x - y).abs()))
}

/// The most the float32 Berry quantities of LiH differ from the float64 ones, measured at
/// 2026-12-09 (string phase 6.9e-7 rad, polarization 2.2e-7 quanta, flux 1.4e-6 rad, connection
/// 1.3e-6 Bohr): see the printed line. The exact sphere terms of the float32 raw-basis SCF are
/// formed from the dual projections of the crystal (`projector_carry`), which keeps the SCF levels
/// at the 1e-6 Ha of the dual basis; formed from the raw ones they moved the levels by 2.7e-5 Ha
/// and these quantities with them (phase 2.0e-4 rad, connection 4.2e-4 Bohr).
const PHASE: f64 = 1e-5;
const FLUX: f64 = 1e-5;
const CONNECTION: f64 = 1e-5;

#[test]
fn the_float32_berry_quantities_follow_the_float64_ones_with_their_measured_differences() {
    let cell = lih("lda-sr");
    let narrow = solve_in_precision_f32(&cell);
    let wide = solve(&cell);
    let (a, b) = (measure(&narrow), measure(&wide));
    let phase = a
        .phases
        .iter()
        .zip(&b.phases)
        .map(|(x, y)| worst(x, y))
        .fold(0., f64::max);
    let quanta = worst(&a.fractional, &b.fractional);
    let flux = worst(&a.flux, &b.flux);
    let connection = a
        .connection
        .iter()
        .zip(&b.connection)
        .map(|(x, y)| worst(x, y))
        .fold(0., f64::max);
    println!(
        "Berry float32 against float64 on LiH: string phase {phase:.3e} rad, polarization \
         {quanta:.3e} quanta, plaquette flux {flux:.3e} rad, connection {connection:.3e} Bohr, \
         smallest link singular value {:.4} (float64 {:.4})",
        a.minimum, b.minimum
    );
    assert!(phase < PHASE, "string phase differs by {phase:e}");
    assert!(quanta < PHASE, "polarization differs by {quanta:e}");
    assert!(flux < FLUX, "plaquette flux differs by {flux:e}");
    assert!(
        connection < CONNECTION,
        "connection differs by {connection:e}"
    );
    assert!(a.minimum > 0.1);
}
