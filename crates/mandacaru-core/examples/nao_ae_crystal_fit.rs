//! The density fit of the exact exchange of a NAO-AE crystal against the pair route: energy,
//! forces and stress of a hybrid functional with the time of each.
//! `nao_ae_crystal_fit SYSTEM SIZE XC ROUTE [grad] [stress] [f32] [spin] [spinor] [shift=ATOM:AXIS:DELTA] [scale=X]`
//! with SYSTEM `h2`, `lih` (rock salt primitive cell) or `si` (diamond primitive cell), SIZE 0
//! (SZ), 1 (DZP) or 2 (TZ2P), ROUTE `pair`, `ri-v[:THRESHOLD[:LMAX[:none|l/zeta;l/zeta]]]` or `ri-lvl[...]` and a level 0 grid.
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{solve_with_forces, Problem},
    Options,
};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let (system, size, xc, route) = (
        a[1].as_str(),
        a[2].parse::<u8>()?,
        a[3].as_str(),
        a[4].as_str(),
    );
    let flag = |name: &str| a.iter().skip(5).any(|f| f == name);
    let (numbers, mut positions, cell): (Vec<u8>, Vec<[f64; 3]>, [[f64; 3]; 3]) = match system {
        "h2" => (
            vec![1, 1],
            vec![[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]],
            [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        ),
        "lih" => {
            let h = 3.85;
            (
                vec![3, 1],
                vec![[0.; 3], [h, h, h]],
                [[0., h, h], [h, 0., h], [h, h, 0.]],
            )
        }
        "si" => {
            let h = 5.13;
            (
                vec![14, 14],
                vec![[0.; 3], [h / 2., h / 2., h / 2.]],
                [[0., h, h], [h, 0., h], [h, h, 0.]],
            )
        }
        other => return Err(format!("unknown system {other}").into()),
    };
    if let Some(s) = a.iter().find_map(|f| f.strip_prefix("shift=")) {
        let p: Vec<&str> = s.split(':').collect();
        positions[p[0].parse::<usize>()?][p[1].parse::<usize>()?] += p[2].parse::<f64>()?;
    }
    // `scale=X` strains the cell and the positions isotropically (for the stress by differences).
    let scale = a
        .iter()
        .find_map(|f| f.strip_prefix("scale="))
        .map_or(Ok(1.), str::parse::<f64>)?;
    let cell = cell.map(|row| row.map(|v| v * scale));
    for p in positions.iter_mut() {
        *p = p.map(|v| v * scale);
    }
    let (zeta, pol) = (size + 1, size);
    let mut spec: serde_json::Value = serde_json::from_str(&format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}}"#
    ))?;
    if route != "pair" {
        // `METHOD[:THRESHOLD[:LMAX[:none]]]`; `none` drops the extra functions.
        let parts: Vec<&str> = route.split(':').collect();
        let mut fit = serde_json::json!({ "method": parts[0] });
        if let Some(t) = parts.get(1) {
            fit["threshold"] = t.parse::<f64>()?.into();
        }
        if let Some(l) = parts.get(2) {
            fit["l_max"] = l.parse::<u64>()?.into();
        }
        if let Some(list) = parts.get(3) {
            // `none`, or `l/zeta;l/zeta`.
            let mut extra = vec![];
            for item in list.split(';').filter(|v| *v != "none") {
                let (l, z) = item.split_once('/').ok_or("l/zeta")?;
                extra.push(serde_json::json!([l.parse::<u64>()?, z.parse::<f64>()?]));
            }
            fit["extra"] = extra.into();
        }
        spec["fit"] = fit;
    }
    let problem = Problem {
        numbers,
        ghosts: vec![],
        positions,
        cell,
        spec: spec.to_string(),
        options: Options {
            functional: xc.into(),
            mesh: [1, 1, 1],
            spinor: flag("spinor"),
            moment: flag("spin").then_some(0.),
            tolerance: if flag("f32") { 1e-5 } else { 1e-10 },
            max_iterations: 100,
            ..Default::default()
        },
    };
    let ctx = Context::new(Some(2), 6 << 30)?;
    let (forces, stress) = (flag("grad"), flag("stress"));
    let started = Instant::now();
    let (out, d) = if flag("f32") {
        solve_with_forces::<f32>(&ctx, &problem, forces, stress)?
    } else {
        solve_with_forces::<f64>(&ctx, &problem, forces, stress)?
    };
    println!(
        "{system} size {size} {xc} {route}: E {:.10} Ex {:.10} iterations {} converged {} seconds {:.2}",
        out.energy,
        out.exact_exchange,
        out.iterations,
        out.converged,
        started.elapsed().as_secs_f64()
    );
    if let Some((f, s)) = d {
        println!("forces {:?}", f);
        if let Some(s) = s {
            println!("stress {:?}", s);
        }
    }
    Ok(())
}
