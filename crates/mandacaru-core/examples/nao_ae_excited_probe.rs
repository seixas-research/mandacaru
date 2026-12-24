//! Scratch probe: the sweep pass of the Hartree form `1/2 (x|x)` of a fixed symmetric matrix
//! against finite differences of the energy of that form along the bond of H2.
//! `nao_ae_excited_probe BOX SIZE K` with `x = c_0 c_K^T + c_K c_0^T` of the base geometry.
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{solve_kept, Held, Problem},
    Options,
};
use nalgebra::DMatrix;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let boxsize: f64 = a[1].parse()?;
    let size: u8 = a[2].parse()?;
    let k: usize = a[3].parse()?;
    let step: f64 = a.get(4).map_or(0.02, |v| v.parse().unwrap());
    let spec = format!(
        r#"{{"name":"NAO-AE","n_zeta":{},"n_polarization":{},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}}"#,
        size + 1,
        size
    );
    let ctx = Context::new(Some(2), 3 << 30)?;
    let problem = |shift: f64| Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![
            [boxsize / 2., boxsize / 2., boxsize / 2. - 0.7],
            [boxsize / 2., boxsize / 2., boxsize / 2. + 0.7 + shift],
        ],
        cell: [[boxsize, 0., 0.], [0., boxsize, 0.], [0., 0., boxsize]],
        spec: spec.clone(),
        options: Options {
            functional: "lda".into(),
            tolerance: 1e-7,
            ..Default::default()
        },
    };
    let (_, held) = solve_kept::<f64>(&ctx, &problem(0.))?;
    let Held::Collinear { state, .. } = &held else {
        panic!("collinear");
    };
    let c: DMatrix<f64> = state.coefficients[0].map(|z| z.re);
    let m = c.nrows();
    let x = DMatrix::<f64>::from_fn(m, m, |p, q| c[(p, 0)] * c[(q, k)] + c[(q, 0)] * c[(p, k)]);
    let probe = |shift: f64| -> Result<(f64, Vec<[f64; 3]>), Box<dyn std::error::Error>> {
        let (_, held) = solve_kept::<f64>(&ctx, &problem(shift))?;
        let Held::Collinear { solid, basis, .. } = &held else {
            panic!("collinear");
        };
        Ok(solid.probe_hartree_form(basis, &x)?)
    };
    let (e0, f0) = probe(0.)?;
    println!("E {e0:.12} analytic force atoms z: {:+.9} {:+.9}", f0[0][2], f0[1][2]);
    let central = |h: f64| -> Result<f64, Box<dyn std::error::Error>> {
        Ok((probe(h)?.0 - probe(-h)?.0) / (2. * h))
    };
    let (d1, d2) = (central(step)?, central(step / 2.)?);
    println!(
        "FD -dE/dz {:+.9} {:+.9} Richardson {:+.9}  difference {:+.3e}",
        -d1,
        -d2,
        -(4. * d2 - d1) / 3.,
        f0[1][2] + (4. * d2 - d1) / 3.
    );
    Ok(())
}
