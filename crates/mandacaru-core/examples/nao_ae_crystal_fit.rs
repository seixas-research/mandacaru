//! The density fit of the exact exchange of a NAO-AE crystal against the pair route: energy,
//! forces and stress of a hybrid functional with the time of each.
//! `nao_ae_crystal_fit SYSTEM SIZE XC ROUTE [grad] [stress] [f32] [spin] [spinor] [symmetry] [fold] [shift=ATOM:AXIS:DELTA] [scale=X] [scalex=X] [mesh=N1:N2:N3] [shifted=X:Y:Z] [level=N] [tol=X] [iter=N]`
//! with SYSTEM `h2`, `lih` (rock salt primitive cell) or `si` (diamond primitive cell), SIZE 0
//! (SZ), 1 (DZP) or 2 (TZ2P), ROUTE `pair`, `ri-v[:THRESHOLD[:LMAX[:none|l/zeta;l/zeta]]]` or `ri-lvl[...]` and a level 0 grid.
use mandacaru_math::Context;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{quantum_model_with_reference, solve_with_forces, Problem},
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
        // Two H atoms 1 Angstrom apart along x: the two-cell supercell of the H chain.
        "hchain" => (
            vec![1, 1],
            vec![[0.; 3], [1.889_726_1, 0., 0.]],
            [
                [3.779_452_2, 0., 0.],
                [0., 18.897_261, 0.],
                [0., 0., 18.897_261],
            ],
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
        "c" => {
            // Diamond, `a = 6.741` Bohr.
            let h = 3.3705;
            (
                vec![6, 6],
                vec![[0.; 3], [h / 2., h / 2., h / 2.]],
                [[0., h, h], [h, 0., h], [h, h, 0.]],
            )
        }
        other => return Err(format!("unknown system {other}").into()),
    };
    // Every `shift=` moves an atom (they add up, for a displaced geometry with a difference step).
    for s in a.iter().filter_map(|f| f.strip_prefix("shift=")) {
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
    // `scalex=X` strains the x axis only (the xx component of the stress by differences).
    let scale_x = a
        .iter()
        .find_map(|f| f.strip_prefix("scalex="))
        .map_or(Ok(1.), str::parse::<f64>)?;
    let cell = cell.map(|row| [row[0] * scale_x, row[1], row[2]]);
    for p in positions.iter_mut() {
        p[0] *= scale_x;
    }
    // `level=N` sets the integration level of the grid (default 0).
    let level: u32 = a
        .iter()
        .find_map(|f| f.strip_prefix("level="))
        .map_or(Ok(0), str::parse)?;
    let (zeta, pol) = (size + 1, size);
    let mut spec: serde_json::Value = serde_json::from_str(&format!(
        r#"{{"name":"NAO-AE","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level},"relativity":"none"}}"#
    ))?;
    // `default` takes the recipe `basis="NAO-AE"` of the public interface (DZP, level 1) instead
    // of SIZE and the level.
    if flag("default") {
        spec = serde_json::json!({
            "name": "NAO-AE", "n_zeta": 2, "n_polarization": 1, "onset": 5.669_178_373_877_31,
            "width": 1.889_726_124_625_770_2, "wall_radius": 7.558_904_498_503_081, "scale": 1.0,
            "points": 4000, "r_max": 25.0, "linear_dependence_tol": 0.0001, "tail_norm": 0.0001,
            "valence_tail": 0.01, "integration_level": 1, "relativity": "none", "diffuse": 0,
            "extra": null, "reference_functional": "lda", "spin_orbit": false
        });
    }
    if route.starts_with('{') {
        // A fit entry as JSON, like the specification of a test.
        spec["fit"] = serde_json::from_str(route)?;
    } else if route != "pair" {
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
    // `mesh=N1:N2:N3` runs the hybrid on that Gamma-centered k mesh. A density fit (`ri-v`,
    // `ri-lvl`; energy, forces and stress, collinear or spinor) samples the mesh itself (true-k);
    // `symmetry` solves it on the irreducible points. With `fold` it is folded into its supercell,
    // a second discretization of the same fit: the two energies of one mesh differ by about 3e-6 Ha (H2, default set), so a
    // comparison of energies uses one route.
    let mesh: [usize; 3] = match a.iter().find_map(|f| f.strip_prefix("mesh=")) {
        Some(m) => {
            let v: Vec<usize> = m.split(':').map(str::parse).collect::<Result<_, _>>()?;
            [v[0], v[1], v[2]]
        }
        None => [1, 1, 1],
    };
    let problem = Problem {
        numbers,
        ghosts: vec![],
        positions,
        cell,
        spec: spec.to_string(),
        options: Options {
            functional: xc.into(),
            mesh,
            spinor: flag("spinor"),
            moment: flag("spin").then_some(0.),
            symmetry: flag("symmetry"),
            fold_mesh: flag("fold"),
            // `isolated=X:Y:Z` (1 per non-periodic axis): a chain or a layer.
            isolated: match a.iter().find_map(|f| f.strip_prefix("isolated=")) {
                Some(s) => {
                    let v: Vec<bool> = s.split(':').map(|c| c == "1").collect();
                    [v[0], v[1], v[2]]
                }
                None => [false; 3],
            },
            // `shifted=X:Y:Z` (0 or 1 per axis) shifts the mesh by half a step on those axes.
            shifted: match a.iter().find_map(|f| f.strip_prefix("shifted=")) {
                Some(s) => {
                    let v: Vec<bool> = s.split(':').map(|c| c == "1").collect();
                    [v[0], v[1], v[2]]
                }
                None => [false; 3],
            },
            tolerance: a.iter().find_map(|f| f.strip_prefix("tol=")).map_or(
                Ok(if flag("f32") { 1e-5 } else { 1e-10 }),
                str::parse::<f64>,
            )?,
            max_iterations: a
                .iter()
                .find_map(|f| f.strip_prefix("iter="))
                .map_or(Ok(100), str::parse::<usize>)?,
            ..Default::default()
        },
    };
    let ctx = Context::new(Some(2), 6 << 30)?;
    let (forces, stress) = (flag("grad"), flag("stress"));
    let started = Instant::now();
    // `model` builds the second-quantized model a quantum method runs on (Hartree-Fock of the
    // cell and its integrals), with the time of each stage.
    if flag("model") {
        let (_, energy, _) = quantum_model_with_reference::<f64>(&ctx, &problem)?;
        println!(
            "{system} model: E {energy:.10} seconds {:.2}",
            started.elapsed().as_secs_f64()
        );
        for (name, seconds) in ctx.stage_seconds() {
            println!("stage {name}: {seconds:.2} s");
        }
        return Ok(());
    }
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
    for (name, seconds) in ctx.stage_seconds() {
        println!("stage {name}: {seconds:.2} s");
    }
    // `bits` prints the bit patterns of the energies, the forces and the stress, to compare builds.
    if flag("bits") {
        let mut words = vec![out.energy.to_bits(), out.exact_exchange.to_bits()];
        if let Some((f, s)) = &d {
            words.extend(f.iter().flatten().map(|v| v.to_bits()));
            words.extend(s.iter().flatten().flatten().map(|v| v.to_bits()));
        }
        println!(
            "bits {}",
            words
                .iter()
                .map(|w| format!("{w:016x}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
    }
    if let Some((f, s)) = d {
        println!("forces {:?}", f);
        if let Some(s) = s {
            println!("stress {:?}", s);
        }
    }
    Ok(())
}
