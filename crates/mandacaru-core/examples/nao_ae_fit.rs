//! The density fit against the pair-density route on one NAO-AE molecule: the closed-shell
//! hybrid energy (and the analytic force with `grad`) by the pivoted Cholesky route and by the
//! Coulomb-metric fit, with the time of each.
//! `nao_ae_fit GEOMETRY.xyz SPEC.json XC chol|ri[:THRESHOLD[:LMAX[:EXTRA]]]|lvl[:...] [grad|factors]` (`factors` times only the two-body factors)
//! `EXTRA` is a list `L/zeta;L/zeta`. The specification is the json of the `NAO-AE` basis.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use std::time::Instant;

fn symbol(s: &str) -> u8 {
    const SYMBOLS: [&str; 18] = [
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
        "Cl", "Ar",
    ];
    SYMBOLS.iter().position(|x| *x == s).expect("element") as u8 + 1
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[1])?;
    let mut spec: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&a[2])?)?;
    let xc = a[3].as_str();
    let mode = a[4].as_str();
    let (mut numbers, mut positions) = (vec![], vec![]);
    let bohr = LengthUnit::Angstrom.to_bohr(1.0);
    for line in text.lines().skip(2) {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() >= 4 {
            numbers.push(symbol(f[0]));
            positions.push([
                f[1].parse::<f64>()? * bohr + 12.,
                f[2].parse::<f64>()? * bohr + 12.,
                f[3].parse::<f64>()? * bohr + 12.,
            ]);
        }
    }
    spec["reference_functional"] = "pbe".into();
    spec["oriented_grid"] = true.into();
    let fit_mode = mode
        .strip_prefix("ri")
        .map(|rest| ("ri-v", rest))
        .or_else(|| mode.strip_prefix("lvl").map(|rest| ("ri-lvl", rest)));
    if let Some((method, rest)) = fit_mode {
        let mut fit = serde_json::json!({ "method": method });
        let parts: Vec<&str> = rest.trim_start_matches(':').split(':').collect();
        if !parts[0].is_empty() {
            fit["threshold"] = parts[0].parse::<f64>()?.into();
        }
        if parts.len() > 1 {
            fit["l_max"] = parts[1].parse::<u64>()?.into();
        }
        if parts.len() > 2 && parts[2] == "none" {
            fit["extra"] = serde_json::json!([]);
        } else if let Some(grid) = parts.get(2).and_then(|p| p.strip_prefix('L')) {
            // `L<lo>-<hi>@<zeta>,<zeta>,...`: every L in the range at every zeta.
            let (range, zetas) = grid.split_once('@').expect("L<lo>-<hi>@<zetas>");
            let (lo, hi) = range.split_once('-').expect("L<lo>-<hi>");
            let (lo, hi): (u64, u64) = (lo.parse()?, hi.parse()?);
            let mut extra = vec![];
            for l in lo..=hi {
                for z in zetas.split(',') {
                    extra.push(serde_json::json!([l, z.parse::<f64>()?]));
                }
            }
            fit["extra"] = extra.into();
        } else if parts.len() > 2 && !parts[2].is_empty() {
            let extra: Vec<serde_json::Value> = parts[2]
                .split(';')
                .map(|e| {
                    let (l, z) = e.split_once('/').expect("L/zeta");
                    serde_json::json!([l.parse::<u64>().unwrap(), z.parse::<f64>().unwrap()])
                })
                .collect();
            fit["extra"] = extra.into();
        }
        spec["fit"] = fit;
    }
    let electrons: usize = numbers.iter().map(|&z| z as usize).sum();
    let pairs = electrons / 2;
    let ctx = Context::new(Some(2), 6usize << 30)?;
    let geometry = Geometry::new(
        numbers,
        positions,
        [[24., 0., 0.], [0., 24., 0.], [0., 0., 24.]],
        [false; 3],
        LengthUnit::Bohr,
    )?;
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false)?;
    let started = Instant::now();
    let integrals =
        MolecularIntegrals::new(&ctx, geometry, grid, &spec.to_string(), "spectral", None)?;
    let setup = started.elapsed().as_secs_f64();
    if a.get(5).map(String::as_str) == Some("factors") {
        // Only the two-body factors: their build time and rank, no SCF.
        let started = Instant::now();
        let eri = integrals.grid_eri()?;
        println!(
            "FACTORS mode={mode} m={} setup_s={setup:.2} factors_s={:.2} rank={:?}",
            integrals.m(),
            started.elapsed().as_secs_f64(),
            eri.report().cholesky.map(|c| c.0),
        );
        return Ok(());
    }
    let options = ScfOptions {
        tolerance: 1e-9,
        ..Default::default()
    };
    let started = Instant::now();
    let state = integrals.kohn_sham(xc, [pairs, pairs], false, &options)?;
    let wall = started.elapsed().as_secs_f64();
    let energy = state.electronic_energy + integrals.nuclear;
    let report = integrals.grid_eri()?.report();
    println!(
        "RESULT mode={mode} m={} E_Ha={energy:.10} E_eV={:.8} setup_s={setup:.2} scf_s={wall:.2} converged={} iterations={} rank={:?}",
        integrals.m(),
        energy * 27.211386245988,
        state.converged,
        state.iterations.len(),
        report.cholesky.map(|c| c.0),
    );
    if a.get(5).map(String::as_str) == Some("grad") {
        let started = Instant::now();
        let gradient = integrals.gradient(&state)?;
        println!("GRAD_s={:.2}", started.elapsed().as_secs_f64());
        for (i, g) in gradient.total.as_slice().chunks(3).enumerate() {
            println!("GRAD {i} {:.10} {:.10} {:.10}", g[0], g[1], g[2]);
        }
    }
    Ok(())
}
