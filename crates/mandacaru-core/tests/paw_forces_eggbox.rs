//! The egg-box ripple of molecular PAW-LCAO forces on the production basis.
//!
//! On a fixed grid the net force of an isolated molecule is the derivative of the energy of a
//! rigid shift across the grid, and it is not zero. The two earlier amplitude gates measure an
//! unfiltered basis (`paw_forces_dataset.rs`: synthetic cusp shells; `paw_forces_diffuse.rs`: the
//! DZP recipe with `"cutoff": null`). The shipped `paw-lcao` family filters the recipe at the
//! grid's Nyquist wave-vector (`filter_cutoff: "auto"`, `k_c = pi / h` with `h` the largest grid
//! step), which is what the first test builds: neutral water, PBE, the `pbe-sr` set, the DZP
//! recipe without diffuse shells, eight rigid shifts of `step / 8` along (1, 1, 1) at each
//! spacing. The second test is the same-recipe pair unfiltered, without and with the default
//! diffuse shells (m = 23 against m = 40). Every shift also prints the net force of each named part
//! of the `xc` term that the force exposes (`xc/basis` and `xc/core` for a GGA such as PBE;
//! `xc/gradient_basis` and `xc/tau_basis` appear only for a functional that returns a flux or a
//! kinetic-energy-density potential) and, per spacing, the largest net component of each part over
//! the shifts, and each species' partial-core density. Both are measurements: they print every number
//! (`--nocapture`) and assert only what the numbers show. Forces are printed as dE/dR in eV/A
//! (the sign of the existing amplitude gates). The library is `$MANDACARU_PAW_PATH`; a missing
//! one FAILS the test.
mod paw_forces_support;
mod paw_molecular_support;

use mandacaru_core::{
    basis::filter,
    derived,
    math::{storage::Precision, SpatialGrid},
    molecular::{MeanField, MolecularIntegrals, ScfOptions},
    paw::{
        basis_recipe::{self, Recipe},
        molecular::{build, Arrays},
    },
    Context, Geometry, LengthUnit,
};
use paw_forces_support::by_term;
use paw_molecular_support::{dataset, rigid, table};
use serde_json::json;

const TO_EV: f64 = 27.211386245988 / 0.529177210903;
const WATER: [[f64; 3]; 3] = [
    [0.11, 0.07, 0.12],
    [1.55, 0.04, -0.93],
    [-1.43, -0.05, -0.97],
];
const CELL: f64 = 16.;
const SHIFTS: usize = 8;

/// The DZP recipe of the calculator. `filtered` is `"cutoff": "auto"` (the grid's Nyquist
/// wave-vector, the shipped default) or `null` (unfiltered); `diffuse` adds the default diffuse
/// shells.
fn recipe(filtered: bool, diffuse: bool, nyquist: f64) -> Recipe {
    let shells = if diffuse {
        json!({"shells": null, "count": 1, "ratio": 3.5f64.sqrt(), "cutoff_norm": 1e-4,
               "rms_ratio": 2.5, "rms_radius": null})
    } else {
        serde_json::Value::Null
    };
    let cutoff = if filtered {
        json!("auto")
    } else {
        serde_json::Value::Null
    };
    Recipe::from_json(
        &json!({"zetas": 2, "polarizations": 1, "cutoff": cutoff, "energy_shift": 0.1,
                "wall": [12.0, 0.6], "split_norm": 0.15, "tail_norms": [0.15, 0.31, 0.54],
                "polarization": "gaussian", "diffuse": shells}),
        Some(nyquist),
    )
    .unwrap()
}

/// Water (positions in Bohr, centroid in the middle of a cubic cell of `CELL` Bohr) on a grid of
/// `spacing` Bohr with the DZP basis. The grid is built first: its largest step sets the filter
/// cutoff `pi / step`, as `integrations/paw_molecular.py` does for `filter_cutoff="auto"`.
fn water(ctx: &Context, spacing: f64, filtered: bool, diffuse: bool) -> (MolecularIntegrals, f64) {
    let symbols = ["O", "H", "H"];
    let half = 0.5 * CELL;
    let centroid: Vec<f64> = (0..3)
        .map(|a| WATER.iter().map(|p| p[a]).sum::<f64>() / WATER.len() as f64)
        .collect();
    let placed: Vec<[f64; 3]> = WATER
        .iter()
        .map(|p| std::array::from_fn(|a| p[a] - centroid[a] + half))
        .collect();
    let geometry = Geometry::new(
        vec![8, 1, 1],
        placed,
        [[CELL, 0., 0.], [0., CELL, 0.], [0., 0., CELL]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [spacing; 3], false, false).unwrap();
    let step = grid.spacings().iter().fold(0f64, |a, &h| a.max(h));
    let cutoff = derived::nyquist_wavevector(filter::NYQUIST_FRACTION, step).unwrap();
    let recipe = recipe(filtered, diffuse, cutoff);
    let mut arrays = Arrays::new();
    let mut species = Vec::new();
    let mut shells_of = Vec::new();
    let mut atoms = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    for symbol in symbols {
        let index = seen.iter().position(|s| *s == symbol).unwrap_or_else(|| {
            let data = dataset::read(ctx, "pbe-sr", symbol);
            let core_peak = data
                .smooth_core_density
                .as_slice()
                .iter()
                .fold(0f64, |a, v| a.max(v.abs()));
            println!(
                "{symbol}: partial core applied {}, largest smooth core density {core_peak:.4e}",
                data.nlcc.applied
            );
            species.push(dataset::species(ctx, &mut arrays, &data));
            let (shells, _) = basis_recipe::species(ctx, &data, &recipe).unwrap();
            shells_of.push(shells);
            seen.push(symbol);
            seen.len() - 1
        });
        atoms.push(index);
    }
    let mut basis = Vec::new();
    for (atom, &kind) in atoms.iter().enumerate() {
        for shell in &shells_of[kind] {
            let r = table(ctx, &mut arrays, &shell.r);
            let values = table(ctx, &mut arrays, &shell.values);
            for m in -(shell.l as i32)..=shell.l as i32 {
                basis.push(json!({
                    "atom": atom, "l": shell.l, "m": m, "r": r, "values": values,
                    "diffuse": shell.diffuse,
                }));
            }
        }
    }
    let metadata = json!({
        "format": "molecular-paw-input", "version": 1, "length_unit": "bohr", "energy_unit": "Ha",
        "projector_basis": "raw", "atoms": atoms, "species": species, "basis": basis,
    });
    let integrals = build(
        ctx,
        geometry,
        grid,
        &metadata.to_string(),
        arrays,
        "spectral",
        1e-12,
        Precision::Float64,
    )
    .unwrap();
    (integrals, cutoff)
}

fn solve(integrals: &MolecularIntegrals, particles: [usize; 2]) -> MeanField {
    let options = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 600,
        ..Default::default()
    };
    let state = integrals
        .kohn_sham("pbe", particles, particles[0] != particles[1], &options)
        .unwrap();
    assert!(state.converged, "SCF did not converge");
    state
}

/// The numbers of one spacing (eV/A): the largest net-force component over the shifts; the
/// largest per-atom component of the force minus the mean over the atoms (`relative`, which holds
/// the physical intramolecular force of a molecule off its equilibrium as well as the ripple);
/// and the largest peak-to-peak variation of one of those nine components across the shifts
/// (`relative_spread`), the part that the translation projection does not remove.
struct Ripple {
    step: f64,
    m: usize,
    net: f64,
    relative: f64,
    relative_spread: f64,
}

/// Eight rigid shifts of `step / 8` along (1, 1, 1) of the molecule built by `water`, printing
/// the net force, the net force of every term and the relative ripple at each. With `slope`, the
/// net z at the starting position is checked against dE/dz of the rigid z shift (central
/// differences of reconverged energies, Richardson, 1e-5 eV/A).
fn ripple(
    ctx: &Context,
    particles: [usize; 2],
    label: &str,
    spacing: f64,
    filtered: bool,
    diffuse: bool,
    slope: bool,
) -> Ripple {
    let (base, cutoff) = water(ctx, spacing, filtered, diffuse);
    let step = base.grid.spacings()[0];
    let mut out = Ripple {
        step,
        m: base.m(),
        net: 0.,
        relative: 0.,
        relative_spread: 0.,
    };
    let filter = if filtered {
        format!("filter k_c {cutoff:.4} 1/Bohr")
    } else {
        "unfiltered".to_string()
    };
    println!(
        "{label} spacing {spacing}: grid step {step:.5} Bohr, {filter}, m = {}",
        out.m
    );
    let mut net_start = [0.; 3];
    let mut xc_peak: std::collections::BTreeMap<String, f64> = std::collections::BTreeMap::new();
    let mut projections: Vec<Vec<f64>> = Vec::new();
    for k in 0..SHIFTS {
        let x = rigid(&base, [step * k as f64 / SHIFTS as f64; 3]);
        let gradient = x.gradient(&solve(&x, particles)).unwrap();
        let total = gradient.total.as_slice();
        let atoms = total.len() / 3;
        let net: [f64; 3] =
            std::array::from_fn(|a| (0..atoms).map(|i| total[3 * i + a]).sum::<f64>() * TO_EV);
        let projected: Vec<f64> = (0..3 * atoms)
            .map(|k| total[k] * TO_EV - net[k % 3] / atoms as f64)
            .collect();
        let relative = projected.iter().fold(0f64, |a, v| a.max(v.abs()));
        let largest = net.iter().fold(0f64, |a, v| a.max(v.abs()));
        println!(
            "{label} spacing {spacing} (step {step:.4}) shift {k}/8: net force {net:.4?} eV/A, max {largest:.4}, \
             max per-atom component minus the mean {relative:.4}, those components {projected:.4?}"
        );
        for (term, values) in by_term(&gradient) {
            let net_term: [f64; 3] =
                std::array::from_fn(|a| (0..atoms).map(|i| values[3 * i + a]).sum::<f64>() * TO_EV);
            println!("{label} spacing {spacing} shift {k}/8: term {term} net {net_term:.4?} eV/A");
        }
        for (name, values) in gradient.terms.iter().filter(|(n, _)| n.starts_with("xc/")) {
            let net_part: [f64; 3] = std::array::from_fn(|a| {
                (0..atoms)
                    .map(|i| values.as_slice()[3 * i + a])
                    .sum::<f64>()
                    * TO_EV
            });
            println!(
                "{label} spacing {spacing} shift {k}/8: xc part {name} net {net_part:.4?} eV/A"
            );
            let peak = xc_peak.entry(name.to_string()).or_insert(0.);
            *peak = net_part.iter().fold(*peak, |a, v| a.max(v.abs()));
        }
        out.net = out.net.max(largest);
        out.relative = out.relative.max(relative);
        projections.push(projected);
        if k == 0 {
            net_start = net;
        }
    }
    for (name, peak) in &xc_peak {
        println!(
            "{label} spacing {spacing}: xc part {name}, largest net component over the shifts {peak:.4} eV/A ({peak:.3e})"
        );
    }
    if slope {
        let shifted = |t: f64| {
            let x = rigid(&base, [0., 0., t]);
            solve(&x, particles).free_energy() + x.nuclear
        };
        let h = 1e-3;
        let coarse = (shifted(h) - shifted(-h)) / (2. * h);
        let fine = (shifted(0.5 * h) - shifted(-0.5 * h)) / h;
        let derivative = (4. * fine - coarse) / 3. * TO_EV;
        println!(
            "{label} spacing {spacing}: net z {:.6}, dE/dz of the rigid shift {derivative:.6} eV/A, |net z - dE/dz| = {:.3e}",
            net_start[2],
            (net_start[2] - derivative).abs()
        );
        assert!(
            (net_start[2] - derivative).abs() < 1e-5,
            "{:.3e}",
            net_start[2] - derivative
        );
    }
    out.relative_spread = (0..projections[0].len())
        .map(|c| {
            let column = projections.iter().map(|p| p[c]);
            column.clone().fold(f64::MIN, f64::max) - column.fold(f64::MAX, f64::min)
        })
        .fold(0f64, f64::max);
    println!(
        "{label} spacing {spacing}: max net-force component {:.4} eV/A, max per-atom component minus the mean {:.4} eV/A, \
         largest peak-to-peak of one such component across the shifts {:.4} eV/A, m = {}",
        out.net, out.relative, out.relative_spread, out.m
    );
    out
}

/// The production basis: the DZP recipe filtered at the Nyquist wave-vector `pi / h`, water PBE.
#[test]
#[ignore = "slow: 214 s, 0.69 GB (measured 2026-11-22; filtered DZP water, eight rigid shifts at three grid spacings); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_eggbox -- --ignored --exact the_egg_box_force_amplitude_of_water_on_the_filtered_dzp_basis --nocapture"]
fn the_egg_box_force_amplitude_of_water_on_the_filtered_dzp_basis() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    {
        let particles = dataset::neutral(&ctx, "pbe-sr", &["O", "H", "H"], [4, 4]);
        let mut rows = Vec::new();
        for spacing in [0.378, 0.30, 0.25] {
            rows.push(ripple(
                &ctx,
                particles,
                "H2O PBE DZP filtered",
                spacing,
                true,
                false,
                true,
            ));
        }
        println!("spacing (Bohr) | grid step (Bohr) | m | max net component (eV/A) | max per-atom component minus the mean (eV/A) | its largest peak-to-peak across the shifts (eV/A)");
        for (spacing, row) in [0.378, 0.30, 0.25].iter().zip(&rows) {
            println!(
                "{spacing} | {:.5} | {} | {:.4} | {:.4} | {:.4}",
                row.step, row.m, row.net, row.relative, row.relative_spread
            );
        }
        // Measured 2026-11-22: 0.0149, 0.0076 and 0.0035 eV/A (net), 0.0148, 0.0090 and 0.0028
        // (peak-to-peak of the per-atom components), strictly falling in both.
        assert!(
            rows[1].net < rows[0].net && rows[2].net < rows[1].net,
            "net-force amplitudes {:?}",
            rows.iter().map(|r| r.net).collect::<Vec<_>>()
        );
        assert!(
            rows[1].relative_spread < rows[0].relative_spread
                && rows[2].relative_spread < rows[1].relative_spread,
            "per-atom spreads {:?}",
            rows.iter().map(|r| r.relative_spread).collect::<Vec<_>>()
        );
    }
    assert_eq!(ctx.memory_used(), 0);
    println!("elapsed {:.0} s", started.elapsed().as_secs_f64());
}

/// The same recipe unfiltered, without and with the default diffuse shells, at the spacings of the
/// earlier amplitude gates: the pair that isolates the diffuse effect.
#[test]
#[ignore = "slow: 286 s, 0.53 GB (measured 2026-11-22; unfiltered DZP water without and with diffuse shells, eight rigid shifts at three grid spacings); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_eggbox -- --ignored --exact the_unfiltered_egg_box_force_amplitude_of_water_with_and_without_diffuse_shells --nocapture"]
fn the_unfiltered_egg_box_force_amplitude_of_water_with_and_without_diffuse_shells() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    {
        let particles = dataset::neutral(&ctx, "pbe-sr", &["O", "H", "H"], [4, 4]);
        let mut rows = Vec::new();
        for spacing in [0.5, 0.38, 0.3] {
            for (diffuse, label) in [
                (false, "H2O PBE DZP unfiltered"),
                (true, "H2O PBE DZP+diffuse unfiltered"),
            ] {
                rows.push((
                    spacing,
                    diffuse,
                    ripple(&ctx, particles, label, spacing, false, diffuse, false),
                ));
            }
        }
        println!("spacing (Bohr) | diffuse | grid step (Bohr) | m | max net component (eV/A) | max per-atom component minus the mean (eV/A) | its largest peak-to-peak across the shifts (eV/A)");
        for (spacing, diffuse, row) in &rows {
            println!(
                "{spacing} | {diffuse} | {:.5} | {} | {:.4} | {:.4} | {:.4}",
                row.step, row.m, row.net, row.relative, row.relative_spread
            );
        }
        // Measured 2026-11-22: without diffuse shells 4.0575, 1.7526 and 0.7046 eV/A, with them
        // 4.0512, 1.7434 and 0.6918: both fall strictly with the spacing, and the shells move the
        // amplitude by at most 1.8 percent.
        for pair in rows.chunks(2) {
            let (without, with) = (pair[0].2.net, pair[1].2.net);
            assert!(
                (with - without).abs() < 0.03 * without,
                "spacing {}: {without} without, {with} with diffuse shells",
                pair[0].0
            );
        }
        for diffuse in [false, true] {
            let net: Vec<f64> = rows
                .iter()
                .filter(|row| row.1 == diffuse)
                .map(|row| row.2.net)
                .collect();
            assert!(
                net[1] < net[0] && net[2] < net[1],
                "diffuse {diffuse}: {net:?}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
    println!("elapsed {:.0} s", started.elapsed().as_secs_f64());
}
