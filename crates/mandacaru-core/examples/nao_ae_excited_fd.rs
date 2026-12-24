//! Scratch driver of the NAO-AE crystal excited-state force: the analytic forces of one
//! Tamm-Dancoff root of H2 in a cubic cell and the Richardson finite differences of `E_0 + omega`
//! along the bond (scratch diagnostic only).
//! `nao_ae_excited_fd BOX SIZE SPIN ROOT [fd] [step=H] [d=BOND]`
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{excited_forces, Problem},
    solid::excited::Request,
    Options,
};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let boxsize: f64 = a[1].parse()?;
    let size: u8 = a[2].parse()?;
    let triplet = a[3] == "triplet";
    let root: usize = a[4].parse()?;
    let fd = a.iter().skip(5).any(|f| f == "fd");
    let value = |key: &str| -> Option<f64> {
        a.iter().skip(5).find_map(|f| {
            f.strip_prefix(&format!("{key}="))
                .map(|v| v.parse().unwrap())
        })
    };
    let bond = value("d").unwrap_or(1.4);
    let base = value("step").unwrap_or(0.02);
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
            [boxsize / 2., boxsize / 2., boxsize / 2. - bond / 2.],
            [boxsize / 2., boxsize / 2., boxsize / 2. + bond / 2. + shift],
        ],
        cell: [[boxsize, 0., 0.], [0., boxsize, 0.], [0., 0., boxsize]],
        spec: spec.clone(),
        options: Options {
            functional: "lda".into(),
            tolerance: value("tol").unwrap_or(1e-11),
            ..Default::default()
        },
    };
    let request = Request {
        triplet,
        debug_no_hartree: a.iter().skip(5).any(|f| f == "nohart"),
        debug_cutoff_scale: value("cut").unwrap_or(1.),
        root,
    };
    if let Some(spacing) = value("mol") {
        // The molecular route of the same basis for the same molecule (a 16 Bohr box).
        use mandacaru_math::{Geometry, LengthUnit, SpatialGrid};
        use mandacaru_molecular::excitations::{
            gradient::excited_state, Approximation, Request as MolRequest, Spin,
        };
        use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
        let geometry = Geometry::new(
            vec![1, 1],
            vec![[8., 8., 8. - bond / 2.], [8., 8., 8. + bond / 2.]],
            [[16., 0., 0.], [0., 16., 0.], [0., 0., 16.]],
            [false; 3],
            LengthUnit::Bohr,
        )?;
        let grid = SpatialGrid::from_geometry(&geometry, [spacing; 3], false, false)?;
        let integrals = MolecularIntegrals::new(&ctx, geometry, grid, &spec, "spectral", None)?;
        let options = ScfOptions {
            tolerance: 1e-11,
            ..Default::default()
        };
        let reference = integrals.kohn_sham("lda", [1, 1], false, &options)?;
        let mut req = MolRequest::new(if size == 0 { 1 } else { 3 });
        req.approximation = Approximation::TammDancoff;
        req.spin = Some(if triplet { Spin::Triplet } else { Spin::Singlet });
        req.tolerance = 1e-10;
        let found = excited_state(&integrals, &reference, &req, root)?;
        let g = found.gradient.total.as_slice();
        println!(
            "molecule: omega {:.10} ({:.4} eV) E {:.10} forces z {:+.8} {:+.8}",
            found.excitation,
            found.excitation * 27.211386,
            found.energy,
            -g[2],
            -g[5]
        );
        return Ok(());
    }
    let t = Instant::now();
    let (output, f) = excited_forces::<f64>(&ctx, &problem(0.), &request)?;
    println!(
        "E0 {:.10} omega {:.10} ({:.4} eV) E_ex {:.10} [{:.1} s]",
        output.energy,
        f.omega,
        f.omega * 27.211386,
        output.energy + f.omega,
        t.elapsed().as_secs_f64()
    );
    println!(
        "transitions {} gap {:.4e} asymmetry oo/vv {:.3e} ov {:.3e} kernel {:.3e}",
        f.transitions, f.gap, f.asymmetry.0, f.asymmetry.1, f.kernel_asymmetry
    );
    for (name, v) in [("ground", &f.ground_forces), ("excited", &f.forces)] {
        println!("{name} forces z: {:+.8} {:+.8}", v[0][2], v[1][2]);
        println!("{name} forces xy: {:+.2e} {:+.2e} {:+.2e} {:+.2e}", v[0][0], v[0][1], v[1][0], v[1][1]);
    }
    if a.iter().skip(5).any(|f| f == "scan") {
        // E_ex, omega and E_0 at shifts k * step, k = -n..n, and the derivative at zero of their
        // least-squares polynomials (degree `deg`): the fit averages the point-set noise of the
        // discretized energy.
        let n = value("n").map_or(3, |v| v as i32);
        let degree = value("deg").map_or(4, |v| v as usize);
        let mut samples: Vec<(f64, f64, f64)> = vec![];
        for k in -n..=n {
            let shift = k as f64 * base;
            let (o, f) = excited_forces::<f64>(&ctx, &problem(shift), &request)?;
            println!("scan {shift:+.5} {:.13} {:.13}", o.energy, f.omega);
            samples.push((shift, o.energy, f.omega));
        }
        let fit = |pick: &dyn Fn(&(f64, f64, f64)) -> f64| -> f64 {
            let design = nalgebra::DMatrix::<f64>::from_fn(samples.len(), degree + 1, |i, j| {
                (samples[i].0 / base).powi(j as i32)
            });
            let y = nalgebra::DVector::<f64>::from_iterator(samples.len(), samples.iter().map(pick));
            let coefficients = (design.transpose() * &design)
                .lu()
                .solve(&(design.transpose() * y))
                .unwrap();
            coefficients[1] / base
        };
        let d_total = fit(&|s| s.1 + s.2);
        let d_omega = fit(&|s| s.2);
        println!(
            "fit degree {degree} on {} points: -dE_ex/dz {:+.8}  -domega/dz {:+.8}  (analytic {:+.8} {:+.8})",
            samples.len(),
            -d_total,
            -d_omega,
            f.forces[1][2],
            f.forces[1][2] - f.ground_forces[1][2]
        );
    }
    if fd {
        // The force on atom 2 along z from E_ex(shift) with Richardson in the step.
        let energy = |shift: f64| -> Result<f64, Box<dyn std::error::Error>> {
            let (o, f) = excited_forces::<f64>(&ctx, &problem(shift), &request)?;
            Ok(o.energy + f.omega)
        };
        let central = |h: f64| -> Result<f64, Box<dyn std::error::Error>> {
            Ok((energy(h)? - energy(-h)?) / (2. * h))
        };
        let (d1, d2, d4) = (central(base)?, central(base / 2.)?, central(base / 4.)?);
        let r1 = (4. * d2 - d1) / 3.;
        let r2 = (4. * d4 - d2) / 3.;
        let r = (16. * r2 - r1) / 15.;
        println!(
            "FD force on atom 2 (z): -dE/dz = {:+.8} {:+.8} {:+.8} | Richardson {:+.8} {:+.8} | {:+.8}",
            -d1, -d2, -d4, -r1, -r2, -r
        );
        println!("analytic {:+.8}  difference {:+.3e}", f.forces[1][2], f.forces[1][2] + r);
    }
    Ok(())
}
