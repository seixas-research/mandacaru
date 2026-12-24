//! Scratch driver of the NAO-AE crystal response at q = 0.
//! `nao_ae_crystal_response SYSTEM XC KERNEL APPROX SPIN [f32] [mesh=N] [bands=N] [box=X] [size=N]`
//! with SYSTEM `h2` (cubic cell), `lih` (rock salt primitive cell) or `si` (diamond primitive
//! cell), KERNEL `independent|hartree|adiabatic`, APPROX `tda|casida`, SPIN `singlet|triplet`.
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{excitations, Problem},
    response::{Kernel, Request},
    Options,
};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let (system, xc) = (a[1].as_str(), a[2].as_str());
    let kernel = match a[3].as_str() {
        "independent" => Kernel::Independent,
        "hartree" => Kernel::Hartree,
        _ => Kernel::Adiabatic,
    };
    let tda = a[4] == "tda";
    let triplet = a[5] == "triplet";
    let flag = |name: &str| a.iter().skip(6).any(|f| f == name);
    let value = |key: &str| -> Option<f64> {
        a.iter().skip(6).find_map(|f| {
            f.strip_prefix(&format!("{key}="))
                .map(|v| v.parse().unwrap())
        })
    };
    let size = value("size").map_or(1, |v| v as u8);
    let mesh = value("mesh").map_or(1, |v| v as usize);
    let bands = value("bands").map_or(0, |v| v as usize);
    let boxsize = value("box").unwrap_or(6.);
    let (numbers, positions, cell, spec_mesh): (Vec<u8>, Vec<[f64; 3]>, [[f64; 3]; 3], [usize; 3]) =
        match system {
            "h2" => (
                vec![1, 1],
                vec![
                    [boxsize / 2., boxsize / 2., boxsize / 2. - 0.7],
                    [boxsize / 2., boxsize / 2., boxsize / 2. + 0.7],
                ],
                [[boxsize, 0., 0.], [0., boxsize, 0.], [0., 0., boxsize]],
                [mesh, mesh, mesh],
            ),
            "lih" => {
                let h = value("h").unwrap_or(3.85);
                (
                    vec![3, 1],
                    vec![[0.; 3], [h, h, h]],
                    [[0., h, h], [h, 0., h], [h, h, 0.]],
                    [mesh, mesh, mesh],
                )
            }
            "chain" => (
                vec![1, 1],
                vec![[0., 0., 0.], [0., 0., 1.5]],
                [[boxsize, 0., 0.], [0., boxsize, 0.], [0., 0., 3.]],
                [1, 1, mesh],
            ),
            _ => {
                let h = 5.13;
                (
                    vec![14, 14],
                    vec![[0.; 3], [h / 2., h / 2., h / 2.]],
                    [[0., h, h], [h, 0., h], [h, h, 0.]],
                    [mesh, mesh, mesh],
                )
            }
        };
    let (zeta, pol) = (size + 1, size);
    let problem = Problem {
        numbers,
        ghosts: vec![],
        positions,
        cell,
        spec: format!(
            r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}}"#
        ),
        options: Options {
            functional: xc.into(),
            mesh: spec_mesh,
            tolerance: 1e-9,
            // `moment=M`: two spin channels with the total moment M (0: unrestricted, equal).
            moment: value("moment"),
            ..Default::default()
        },
    };
    let request = Request {
        tda,
        kernel,
        triplet,
        roots: 6,
        bands,
        mesh_points: 1,
    };
    let ctx = Context::new(Some(2), 6 << 30)?;
    let started = Instant::now();
    if flag("molecule") {
        // The same H2 as an isolated molecule on the same recipe: the finite-size reference.
        use mandacaru_math::{Geometry, LengthUnit, SpatialGrid};
        use mandacaru_molecular::{
            excitations::{excitations, Approximation, Request as MolRequest, Spin},
            MolecularIntegrals, ScfOptions,
        };
        let geometry = Geometry::new(
            problem.numbers.clone(),
            problem.positions.clone(),
            problem.cell,
            [false; 3],
            LengthUnit::Bohr,
        )?;
        let grid = SpatialGrid::from_geometry(&geometry, [0.5; 3], false, false)?;
        let integrals =
            MolecularIntegrals::new(&ctx, geometry, grid, &problem.spec, "spectral", None)?;
        let options = ScfOptions {
            tolerance: 1e-10,
            ..Default::default()
        };
        let ks = integrals.kohn_sham(xc, [1, 1], false, &options)?;
        let mut request = MolRequest::new(6);
        request.approximation = if tda {
            Approximation::TammDancoff
        } else {
            Approximation::Casida
        };
        request.spin = Some(if triplet {
            Spin::Triplet
        } else {
            Spin::Singlet
        });
        request.tolerance = 1e-8;
        let found = excitations(&integrals, &ks, &request)?;
        println!(
            "molecule energy {:.8} roots {:?}",
            ks.reference_energy, found.energies
        );
        return Ok(());
    }
    if let Some(steps) = value("rt") {
        // Real time: a step of the vector potential along `dir` (0, 1, 2), and the spectrum.
        let axis = value("dir").map_or(2, |v| v as usize);
        let mut direction = [0.; 3];
        direction[axis] = 1.;
        let rt = mandacaru_molecular::atom_centered::periodic::solid::realtime::Request {
            direction,
            strength: value("strength").unwrap_or(1e-3),
            time_step: value("dt").unwrap_or(0.1),
            steps: steps as usize,
        };
        let (output, run) = if flag("f32") {
            mandacaru_molecular::atom_centered::periodic::driver::real_time::<f32>(
                &ctx, &problem, &rt,
            )?
        } else {
            mandacaru_molecular::atom_centered::periodic::driver::real_time::<f64>(
                &ctx, &problem, &rt,
            )?
        };
        println!(
            "energy {:.8} norm_error {:.2e} passes {} seconds {:.1}",
            output.energy,
            run.norm_error,
            run.passes,
            started.elapsed().as_secs_f64()
        );
        let damping = value("damping").unwrap_or(0.01);
        let mut best = (0., 0.);
        for i in 1..=600 {
            let e = 0.002 * i as f64;
            let eps = run.epsilon(e, damping);
            let im = eps[axis].im;
            if im > best.1 {
                best = (e, im);
            }
            if flag("spectrum") {
                println!("{e:.4} {:.5} {:.5}", eps[axis].re, im);
            }
        }
        println!(
            "peak {:.5} Ha ({:.4} eV) Im eps {:.4}",
            best.0,
            best.0 * 27.211386,
            best.1
        );
        return Ok(());
    }
    let (output, response) = if flag("f32") {
        excitations::<f32>(&ctx, &problem, &request)?
    } else {
        excitations::<f64>(&ctx, &problem, &request)?
    };
    println!(
        "energy {:.8} converged {} transitions {} onset {:.6} hermiticity {:.2e} seconds {:.1}",
        output.energy,
        output.converged,
        response.transitions,
        response.onset,
        response.hermiticity,
        started.elapsed().as_secs_f64()
    );
    for (i, root) in response.roots.iter().take(8).enumerate() {
        let strength: f64 =
            (0..3).map(|c| root.moment[c].norm_sqr()).sum::<f64>() * 2. / (3. * root.energy);
        println!(
            "root {i} {:.6} Ha {:.4} eV f {:.5} dominant {:?} part {:.2}",
            root.energy,
            root.energy * 27.211386,
            strength,
            root.dominant,
            root.participation
        );
    }
    println!(
        "f_sum {:?} electrons {} static {:?}",
        response.f_sum(),
        response.electrons,
        response.static_tensor()
    );
    Ok(())
}
