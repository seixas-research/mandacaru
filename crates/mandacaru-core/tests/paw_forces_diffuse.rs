//! Analytic PAW-LCAO forces on molecules whose basis carries diffuse shells
//! (`dev_plan/DIFFUSE_FORCES_PLAN.md` DF-1): the production DZP recipe (`paw::basis_recipe`)
//! with the default diffuse recipe of
//! `basis={"name": "PAW-LCAO", "size": "DZP", "diffuse": True}` (the shells present, one per
//! channel, rms 2.5 times the free-atom valence rms, `cutoff_norm` 1e-4).
//!
//! References: the retired fixed-density Richardson difference (`fixed_density_derivative`) and
//! reconverged total energies on the same grid (`at_geometry` keeps the base grid, so the net
//! force is the egg-box ripple of that grid and is reported, not gated). Most cells cut the
//! diffuse tails on purpose (the policy is a warning, DF-3): the force must still be the
//! derivative of the energy of the cut basis. The library is `$MANDACARU_PAW_PATH`; a missing
//! one FAILS the test.
mod paw_forces_support;
mod paw_molecular_support;

use mandacaru_core::{
    basis,
    math::{spline::Cubic, storage::Precision, SpatialGrid},
    molecular::{MeanField, MolecularIntegrals, ScfOptions},
    paw::{
        basis_recipe::{self, Recipe},
        molecular::{build, Arrays},
    },
    Context, Geometry, LengthUnit,
};
use paw_forces_support::{fixed_density_derivative, moved};
use paw_molecular_support::{dataset, rigid, table};
use serde_json::json;

const TO_EV: f64 = 27.211386245988 / 0.529177210903;
const WATER: [[f64; 3]; 3] = [
    [0.11, 0.07, 0.12],
    [1.55, 0.04, -0.93],
    [-1.43, -0.05, -0.97],
];
const OH: [[f64; 3]; 2] = [[0.06, -0.04, 0.10], [0.13, 0.05, 1.88]];
const H2: [[f64; 3]; 2] = [[0.03, -0.02, -0.70], [0.12, 0.07, 0.71]];

/// The DZP recipe of the calculator, with the default diffuse shells or none (unfiltered).
fn recipe(diffuse: bool) -> Recipe {
    recipe_filtered(diffuse, None)
}

/// [`recipe`] Fourier-filtered at `cutoff` (Bohr^-1), as the production basis is.
fn recipe_filtered(diffuse: bool, cutoff: Option<f64>) -> Recipe {
    let shells = if diffuse {
        json!({"shells": null, "count": 1, "ratio": 3.5f64.sqrt(), "cutoff_norm": 1e-4,
               "rms_ratio": 2.5, "rms_radius": null})
    } else {
        serde_json::Value::Null
    };
    Recipe::from_json(
        &json!({"zetas": 2, "polarizations": 1, "cutoff": cutoff, "energy_shift": 0.1,
                "wall": [12.0, 0.6], "split_norm": 0.15, "tail_norms": [0.15, 0.31, 0.54],
                "polarization": "gaussian", "diffuse": shells}),
        None,
    )
    .unwrap()
}

/// A molecule (positions in Bohr, centered in a cubic `cell` in Bohr) on a grid of `spacing`
/// Bohr, with the DZP basis (+ diffuse); returns the integrals and the number of diffuse
/// functions.
fn molecule(
    ctx: &Context,
    set: &str,
    symbols: &[&str],
    numbers: &[u8],
    positions: &[[f64; 3]],
    cell: f64,
    spacing: f64,
    diffuse: bool,
) -> (MolecularIntegrals, usize) {
    molecule_in(
        ctx,
        set,
        symbols,
        numbers,
        positions,
        [cell; 3],
        spacing,
        &recipe(diffuse),
    )
}

/// [`molecule`] in a box of `cell` Bohr per axis, with the basis of `recipe`.
fn molecule_in(
    ctx: &Context,
    set: &str,
    symbols: &[&str],
    numbers: &[u8],
    positions: &[[f64; 3]],
    cell: [f64; 3],
    spacing: f64,
    recipe: &Recipe,
) -> (MolecularIntegrals, usize) {
    let mut arrays = Arrays::new();
    let mut species = Vec::new();
    let mut atoms = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    let mut shells_of = Vec::new();
    for symbol in symbols {
        let index = seen.iter().position(|s| s == symbol).unwrap_or_else(|| {
            let data = dataset::read(ctx, set, symbol);
            species.push(dataset::species(ctx, &mut arrays, &data));
            let (shells, _) = basis_recipe::species(ctx, &data, recipe).unwrap();
            shells_of.push(shells);
            seen.push(symbol);
            seen.len() - 1
        });
        atoms.push(index);
    }
    let mut basis = Vec::new();
    let mut n_diffuse = 0;
    for (atom, &kind) in atoms.iter().enumerate() {
        for shell in &shells_of[kind] {
            let r = table(ctx, &mut arrays, &shell.r);
            let values = table(ctx, &mut arrays, &shell.values);
            for m in -(shell.l as i32)..=shell.l as i32 {
                n_diffuse += usize::from(shell.diffuse);
                basis.push(
                    json!({"atom": atom, "l": shell.l, "m": m, "r": r, "values": values,
                                  "diffuse": shell.diffuse}),
                );
            }
        }
    }
    let centroid: Vec<f64> = (0..3)
        .map(|a| positions.iter().map(|p| p[a]).sum::<f64>() / positions.len() as f64)
        .collect();
    let placed: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| std::array::from_fn(|a| p[a] - centroid[a] + 0.5 * cell[a]))
        .collect();
    let geometry = Geometry::new(
        numbers.to_vec(),
        placed,
        [[cell[0], 0., 0.], [0., cell[1], 0.], [0., 0., cell[2]]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [spacing; 3], false, false).unwrap();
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
    (integrals, n_diffuse)
}

fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-10,
        max_iterations: 600,
        ..Default::default()
    }
}

#[derive(Clone, Copy)]
enum Method {
    Hf(&'static str),
    Ks(&'static str),
}

fn solve(integrals: &MolecularIntegrals, method: Method, particles: [usize; 2]) -> MeanField {
    let state = match method {
        Method::Hf(kind) => integrals.mean_field(kind, particles, &options()).unwrap(),
        Method::Ks(name) => integrals
            .kohn_sham(name, particles, particles[0] != particles[1], &options())
            .unwrap(),
    };
    assert!(state.converged, "SCF did not converge");
    state
}

/// Largest differences (eV/A) of the analytic force from the retired expression over
/// `components` and from reconverged total energies over `scf`; both gated at `tolerance_ev`.
fn check(
    label: &str,
    base: &MolecularIntegrals,
    method: Method,
    particles: [usize; 2],
    components: &[(usize, usize)],
    scf: &[(usize, usize)],
    tolerance_ev: f64,
) {
    let state = solve(base, method, particles);
    let gradient = base.gradient(&state).unwrap();
    let (mut retired_worst, mut scf_worst) = (0f64, 0f64);
    for &(atom, axis) in components {
        let (retired, _) = fixed_density_derivative(base, &state, atom, axis);
        let analytic = gradient.total.as_slice()[3 * atom + axis];
        retired_worst = retired_worst.max((analytic - retired).abs() * TO_EV);
    }
    for &(atom, axis) in scf {
        let energy = |delta: f64| {
            let x = base.at_geometry(moved(base, atom, axis, delta)).unwrap();
            solve(&x, method, particles).free_energy() + x.nuclear
        };
        let h = 1e-3;
        let coarse = (energy(h) - energy(-h)) / (2. * h);
        let fine = (energy(0.5 * h) - energy(-0.5 * h)) / h;
        let reference = (4. * fine - coarse) / 3.;
        scf_worst =
            scf_worst.max((gradient.total.as_slice()[3 * atom + axis] - reference).abs() * TO_EV);
    }
    let net: Vec<f64> = (0..3)
        .map(|a| {
            (0..base.geometry.numbers().len())
                .map(|i| gradient.total.as_slice()[3 * i + a])
                .sum::<f64>()
                * TO_EV
        })
        .collect();
    println!(
        "{label}: max |F - F_retired| = {retired_worst:.3e} eV/A, max |F - F_scf| = {scf_worst:.3e} eV/A, \
         net force (egg box) {net:.3?} eV/A, stationarity {:.2e}, max |F| = {:.3} eV/A, m = {}",
        gradient.stationarity.unwrap(),
        gradient.total.as_slice().iter().fold(0f64, |a, v| a.max(v.abs())) * TO_EV,
        base.m()
    );
    assert!(
        retired_worst.is_finite() && retired_worst < tolerance_ev,
        "{label}: {retired_worst:.3e}"
    );
    assert!(
        scf_worst.is_finite() && scf_worst < tolerance_ev,
        "{label}: {scf_worst:.3e}"
    );
}

#[test]
#[ignore = "slow: 136 s (measured 2026-11-22; diffuse DZP water, SCF reconvergence); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact water_rhf_with_diffuse_shells_follows_the_energy --nocapture"]
fn water_rhf_with_diffuse_shells_follows_the_energy() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(4), 2 << 30).unwrap();
    {
        let (base, n_diffuse) = molecule(
            &ctx,
            "lda-sr",
            &["O", "H", "H"],
            &[8, 1, 1],
            &WATER,
            16.,
            0.5,
            true,
        );
        assert!(n_diffuse > 0);
        let particles = dataset::neutral(&ctx, "lda-sr", &["O", "H", "H"], [4, 4]);
        check(
            "H2O RHF DZP+diffuse",
            &base,
            Method::Hf("rhf"),
            particles,
            &[(0, 2), (1, 0), (2, 1)],
            &[(1, 0), (0, 2)],
            2e-5,
        );
    }
    assert_eq!(ctx.memory_used(), 0);
    println!("elapsed {:.0} s", started.elapsed().as_secs_f64());
}

#[test]
#[ignore = "slow: 29 s (measured 2026-11-22; diffuse DZP water, SCF reconvergence); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact water_pbe_with_diffuse_shells_follows_the_energy --nocapture"]
fn water_pbe_with_diffuse_shells_follows_the_energy() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(4), 2 << 30).unwrap();
    {
        let (base, _) = molecule(
            &ctx,
            "pbe-sr",
            &["O", "H", "H"],
            &[8, 1, 1],
            &WATER,
            16.,
            0.5,
            true,
        );
        let particles = dataset::neutral(&ctx, "pbe-sr", &["O", "H", "H"], [4, 4]);
        check(
            "H2O PBE DZP+diffuse",
            &base,
            Method::Ks("pbe"),
            particles,
            &[(0, 2), (1, 0), (2, 1)],
            &[(1, 0)],
            2e-5,
        );
    }
    assert_eq!(ctx.memory_used(), 0);
    println!("elapsed {:.0} s", started.elapsed().as_secs_f64());
}

#[test]
#[ignore = "slow: 65 s (measured 2026-11-22; diffuse DZP anion, SCF reconvergence); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact the_hydroxide_anion_with_diffuse_shells_follows_the_energy --nocapture"]
fn the_hydroxide_anion_with_diffuse_shells_follows_the_energy() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(4), 2 << 30).unwrap();
    {
        let (base, _) = molecule(&ctx, "lda-sr", &["O", "H"], &[8, 1], &OH, 16., 0.5, true);
        check(
            "OH- RHF DZP+diffuse",
            &base,
            Method::Hf("rhf"),
            [4, 4],
            &[(0, 2), (1, 0), (1, 2)],
            &[(1, 2)],
            2e-5,
        );
    }
    assert_eq!(ctx.memory_used(), 0);
    println!("elapsed {:.0} s", started.elapsed().as_secs_f64());
}

#[test]
#[ignore = "slow: 88 s (measured 2026-11-22; diffuse DZP open shell, SCF reconvergence); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact the_hydroxyl_radical_with_diffuse_shells_has_an_open_shell_force --nocapture"]
fn the_hydroxyl_radical_with_diffuse_shells_has_an_open_shell_force() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(4), 2 << 30).unwrap();
    {
        let (base, _) = molecule(&ctx, "lda-sr", &["O", "H"], &[8, 1], &OH, 16., 0.5, true);
        check(
            "OH UHF DZP+diffuse",
            &base,
            Method::Hf("uhf"),
            [4, 3],
            &[(0, 2), (1, 0)],
            &[(1, 2)],
            2e-5,
        );
        let (pbe, _) = molecule(&ctx, "pbe-sr", &["O", "H"], &[8, 1], &OH, 16., 0.5, true);
        check(
            "OH UKS-PBE DZP+diffuse",
            &pbe,
            Method::Ks("pbe"),
            [4, 3],
            &[(0, 2), (1, 0)],
            &[(1, 2)],
            2e-5,
        );
    }
    assert_eq!(ctx.memory_used(), 0);
    println!("elapsed {:.0} s", started.elapsed().as_secs_f64());
}

/// A cell that holds every diffuse tail (H's s shell reaches about 13.6 Bohr): the force is the
/// derivative of the energy there too, and the egg-box net force stays the grid's ripple.
#[test]
#[ignore = "slow: 96 s (measured 2026-11-22; a 30 Bohr box); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact hydrogen_in_a_box_that_holds_the_diffuse_tails_follows_the_energy --nocapture"]
fn hydrogen_in_a_box_that_holds_the_diffuse_tails_follows_the_energy() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(4), 3 << 30).unwrap();
    {
        let (base, _) = molecule(&ctx, "lda-sr", &["H", "H"], &[1, 1], &H2, 30., 0.6, true);
        check(
            "H2 RHF DZP+diffuse, 30 Bohr box",
            &base,
            Method::Hf("rhf"),
            [1, 1],
            &[(0, 2), (1, 0)],
            &[(1, 2), (0, 0)],
            2e-5,
        );
    }
    assert_eq!(ctx.memory_used(), 0);
    println!("elapsed {:.0} s", started.elapsed().as_secs_f64());
}

#[test]
#[ignore = "slow: 90 s (measured 2026-11-22; meta-GGA with diffuse shells); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact water_r2scan_with_diffuse_shells_follows_the_energy --nocapture"]
fn water_r2scan_with_diffuse_shells_follows_the_energy() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(4), 2 << 30).unwrap();
    {
        let (base, _) = molecule(
            &ctx,
            "pbe-sr",
            &["O", "H", "H"],
            &[8, 1, 1],
            &WATER,
            16.,
            0.5,
            true,
        );
        let particles = dataset::neutral(&ctx, "pbe-sr", &["O", "H", "H"], [4, 4]);
        check(
            "H2O r2SCAN DZP+diffuse",
            &base,
            Method::Ks("r2scan"),
            particles,
            &[(0, 2), (1, 0)],
            &[(1, 0)],
            2e-5,
        );
    }
    assert_eq!(ctx.memory_used(), 0);
    println!("elapsed {:.0} s", started.elapsed().as_secs_f64());
}

#[test]
#[ignore = "slow: 188 s (measured 2026-11-22; screened exchange over diffuse pairs); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact water_hse06_with_diffuse_shells_follows_the_energy --nocapture"]
fn water_hse06_with_diffuse_shells_follows_the_energy() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(4), 3 << 30).unwrap();
    {
        let (base, _) = molecule(
            &ctx,
            "pbe-sr",
            &["O", "H", "H"],
            &[8, 1, 1],
            &WATER,
            16.,
            0.5,
            true,
        );
        let particles = dataset::neutral(&ctx, "pbe-sr", &["O", "H", "H"], [4, 4]);
        check(
            "H2O HSE06 DZP+diffuse",
            &base,
            Method::Ks("hse06"),
            particles,
            &[(0, 2), (1, 0)],
            &[(1, 0)],
            2e-5,
        );
    }
    assert_eq!(ctx.memory_used(), 0);
    println!("elapsed {:.0} s", started.elapsed().as_secs_f64());
}

/// On a fixed grid the net force of an isolated molecule is not zero: it is the derivative of
/// the energy of the rigid shift across the grid (the egg box). One position samples one phase
/// of that ripple, so the net force there is not its amplitude and need not fall with the grid
/// spacing. This gate pins two facts for neutral water with diffuse shells: at the starting
/// position the net force equals dE/dz of the rigid shift (1e-5 eV/A, a central difference of
/// reconverged energies), and the amplitude of the ripple, the largest net-force component over
/// eight rigid shifts that span one grid period along (1, 1, 1), falls as the spacing shrinks.
#[test]
#[ignore = "slow: 222 s (measured 2026-11-22; diffuse DZP water, eight rigid shifts at three grid spacings); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact the_net_force_amplitude_of_water_with_diffuse_shells_falls_with_the_grid_spacing --nocapture"]
fn the_net_force_amplitude_of_water_with_diffuse_shells_falls_with_the_grid_spacing() {
    let started = std::time::Instant::now();
    let ctx = Context::new(Some(4), 2 << 30).unwrap();
    {
        let particles = dataset::neutral(&ctx, "pbe-sr", &["O", "H", "H"], [4, 4]);
        let mut amplitudes = Vec::new();
        for spacing in [0.5, 0.38, 0.3] {
            let (base, n_diffuse) = molecule(
                &ctx,
                "pbe-sr",
                &["O", "H", "H"],
                &[8, 1, 1],
                &WATER,
                16.,
                spacing,
                true,
            );
            assert!(n_diffuse > 0);
            let step = base.grid.spacings()[0];
            let net_at = |t: f64| -> [f64; 3] {
                let x = rigid(&base, [t; 3]);
                let state = solve(&x, Method::Ks("pbe"), particles);
                let g = x.gradient(&state).unwrap();
                std::array::from_fn(|a| {
                    (0..3).map(|i| g.total.as_slice()[3 * i + a]).sum::<f64>() * TO_EV
                })
            };
            let mut amplitude = 0f64;
            for k in 0..8 {
                let net = net_at(step * k as f64 / 8.);
                let largest = net.iter().fold(0f64, |a, v| a.max(v.abs()));
                println!(
                    "H2O PBE DZP+diffuse spacing {spacing} (step {step:.4}) shift {k}/8: net force {net:.3?} eV/A, max {largest:.3}"
                );
                amplitude = amplitude.max(largest);
            }
            // At the starting position the net force is dE/dz of the rigid z shift.
            let state = solve(&base, Method::Ks("pbe"), particles);
            let g = base.gradient(&state).unwrap();
            let net_z = (0..3).map(|i| g.total.as_slice()[3 * i + 2]).sum::<f64>() * TO_EV;
            let shifted = |t: f64| {
                let x = rigid(&base, [0., 0., t]);
                solve(&x, Method::Ks("pbe"), particles).free_energy() + x.nuclear
            };
            let h = 1e-3;
            let coarse = (shifted(h) - shifted(-h)) / (2. * h);
            let fine = (shifted(0.5 * h) - shifted(-0.5 * h)) / h;
            let slope = (4. * fine - coarse) / 3. * TO_EV;
            println!(
                "H2O PBE DZP+diffuse spacing {spacing}: ripple amplitude {amplitude:.4} eV/A, net z {net_z:.6}, dE/dz of the rigid shift {slope:.6} eV/A, |net z - dE/dz| = {:.3e}, m = {}",
                (net_z - slope).abs(),
                base.m()
            );
            assert!((net_z - slope).abs() < 1e-5, "{:.3e}", net_z - slope);
            amplitudes.push(amplitude);
        }
        println!("ripple amplitudes (max net-force component over the shifts, eV/A) at spacings 0.5, 0.38, 0.3: {amplitudes:.4?}");
        assert!(
            amplitudes[1] < amplitudes[0] && amplitudes[2] < amplitudes[1],
            "{amplitudes:?}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
    println!("elapsed {:.0} s", started.elapsed().as_secs_f64());
}

// ---------------------------------------------------------------------------------------------
// DF-0 baseline (`dev_plan/ROADMAP_PLAN.md` RD1.1): the analytic force against central
// differences of the reconverged energy, with and without diffuse shells, in a cell that holds
// the tails (15.4 A) and one that cuts them (9.0 A), on a fixed grid of 0.35 A. These are
// measurements, not gates: they print a table (`--nocapture`) and assert only that every run
// converged. The bond of each molecule is tilted, forces are raw (no translation projection).
// ---------------------------------------------------------------------------------------------
mod variational_forces_support;

const DF0_SPACING: f64 = 0.35 / BOHR_TO_ANGSTROM;
const BOHR_TO_ANGSTROM: f64 = 0.529177210903;
/// The first finite-difference step (A) of the table; the second is half of it, and a third
/// (a quarter) gives the Richardson combination of the finer pair.
const DF0_STEP_A: f64 = 0.005;
const DF0_CELLS_A: [f64; 2] = [9.0, 15.4];
const DF0_HEADER: &str =
    "DF0 | case | cell (A) | diffuse | max|F| (eV/A) | max-axis |sum F| (eV/A) | \
miss d=0.005 (meV/A) | miss d=0.0025 (meV/A) | Richardson miss (meV/A) | Richardson miss of the finer pair 0.0025/0.00125 (meV/A) | force time (s)";

fn df0_context() -> Context {
    Context::new(Some(3), 1536 << 20).unwrap()
}

/// What one configuration keeps for the box comparison: the analytic derivative `dE/dR`
/// (Ha/Bohr, atom-major).
struct Df0Row {
    gradient: Vec<f64>,
}

/// The largest axis total of `sum_atoms dE/dR` in eV/A, and the largest `|dE/dR|` in eV/A.
fn df0_totals(gradient: &[f64]) -> (f64, f64) {
    let atoms = gradient.len() / 3;
    let net = (0..3)
        .map(|a| (0..atoms).map(|i| gradient[3 * i + a]).sum::<f64>().abs() * TO_EV)
        .fold(0f64, f64::max);
    let largest = gradient.iter().fold(0f64, |m, v| m.max(v.abs())) * TO_EV;
    (largest, net)
}

/// Central differences of `energy(atom, axis, delta_bohr)` (the energy, and whether it is on the
/// base state's branch) at the steps d, d/2 and d/4 and the Richardson combinations of the pairs
/// (d, d/2) and (d/2, d/4) against `gradient`, worst over every component whose six energies are on
/// the base branch, in meV/A: `[miss(d), miss(d/2), Richardson(d, d/2), Richardson(d/2, d/4)]`.
/// Prints the ratio of the first two raw misses (4 for a pure O(d^2) truncation) and the ratio of
/// the two Richardson misses (16 if what is left is the O(d^4) term, near 1 if it is a plateau),
/// and the components left out.
fn df0_misses(
    gradient: &[f64],
    mut energy: impl FnMut(usize, usize, f64) -> (f64, bool),
) -> [f64; 4] {
    let h = DF0_STEP_A / BOHR_TO_ANGSTROM;
    let to_mev = TO_EV * 1e3;
    let mut worst = [0f64; 4];
    let mut left_out = Vec::new();
    for k in 0..gradient.len() {
        let (atom, axis) = (k / 3, k % 3);
        let mut same_branch = true;
        let mut at = |delta: f64| {
            let (e, ok) = energy(atom, axis, delta);
            same_branch &= ok;
            e
        };
        let coarse = (at(h) - at(-h)) / (2. * h);
        let fine = (at(0.5 * h) - at(-0.5 * h)) / h;
        let finer = (at(0.25 * h) - at(-0.25 * h)) / (0.5 * h);
        let richardson = (4. * fine - coarse) / 3.;
        let richardson_finer = (4. * finer - fine) / 3.;
        let miss = [
            (gradient[k] - coarse).abs() * to_mev,
            (gradient[k] - fine).abs() * to_mev,
            (gradient[k] - richardson).abs() * to_mev,
            (gradient[k] - richardson_finer).abs() * to_mev,
        ];
        println!(
            "    component {k}: analytic {:.8} eV/A, miss {:.4} / {:.4} / {:.5} / {:.5} meV/A (d, d/2, Richardson, Richardson of the finer pair){}",
            gradient[k] * TO_EV,
            miss[0],
            miss[1],
            miss[2],
            miss[3],
            if same_branch {
                ""
            } else {
                " (LEFT OUT: a displaced SCF left the base branch)"
            }
        );
        if same_branch {
            for (w, m) in worst.iter_mut().zip(miss) {
                *w = w.max(m);
            }
        } else {
            left_out.push(k);
        }
    }
    println!(
        "    ratio of the raw misses (d=0.005 / d=0.0025): {:.3}; ratio of the Richardson misses (0.005,0.0025 / 0.0025,0.00125): {:.2}; components left out of the worst: {left_out:?}",
        worst[0] / worst[1],
        worst[2] / worst[3]
    );
    worst
}

/// What the cell does to the diffuse shells of `base`: the number cut and the worst kept fraction.
fn df0_cut(base: &MolecularIntegrals, n_diffuse: usize) -> String {
    if n_diffuse == 0 {
        return "no diffuse functions".to_string();
    }
    let report = base
        .paw_setup
        .as_ref()
        .unwrap()
        .diffuse_box(&base.grid, &[])
        .unwrap();
    let worst = report
        .ratios
        .iter()
        .map(|r| r.2)
        .fold(f64::INFINITY, f64::min);
    format!(
        "{} of {n_diffuse} diffuse functions cut, worst kept norm fraction {worst:.6}",
        report.short
    )
}

fn df0_row(
    case: &str,
    cell_a: f64,
    diffuse: bool,
    base: &MolecularIntegrals,
    n_diffuse: usize,
    gradient: Vec<f64>,
    misses: [f64; 4],
    seconds: f64,
) -> Df0Row {
    let (largest, net) = df0_totals(&gradient);
    println!(
        "  grid {:?}, m = {}, {}",
        base.grid.index.shape(),
        base.m(),
        df0_cut(base, n_diffuse)
    );
    println!(
        "DF0 | {case} | {cell_a} | {} | {largest:.5} | {net:.2e} | {:.4} | {:.4} | {:.5} | {:.5} | {seconds:.1}",
        if diffuse { "yes" } else { "no" },
        misses[0],
        misses[1],
        misses[2],
        misses[3]
    );
    Df0Row { gradient }
}

/// Largest componentwise `|dE/dR(9 A) - dE/dR(15.4 A)|` in meV/A (the D-DF3 measure).
fn df0_box_change(case: &str, diffuse: bool, rows: &[Df0Row]) {
    let change = rows[0]
        .gradient
        .iter()
        .zip(&rows[1].gradient)
        .map(|(a, b)| (a - b).abs() * TO_EV * 1e3)
        .fold(0f64, f64::max);
    println!(
        "DF0 box change | {case} | diffuse {} | max componentwise |F(9.0 A) - F(15.4 A)| = {change:.5} meV/A",
        if diffuse { "yes" } else { "no" }
    );
}

struct Df0Case {
    name: &'static str,
    set: &'static str,
    symbols: &'static [&'static str],
    numbers: &'static [u8],
    positions: &'static [[f64; 3]],
    method: Method,
    particles: [usize; 2],
}

/// The energy of the reference method on `x`: a Hartree-Fock state follows the base state's
/// branch (`continue_mean_field`, solved afresh and reported when it does not converge), a
/// Kohn-Sham one is solved afresh.
fn df0_energy(
    x: &MolecularIntegrals,
    method: Method,
    state: &MeanField,
    p: [usize; 2],
) -> (f64, bool) {
    let mut on_branch = true;
    let moved_state = match method {
        Method::Hf(_) => {
            // The branch of the base state at the tolerance of `options()`, else afresh (measured:
            // an attempt that fails at 600 iterations does not converge at 3000 with a tolerance
            // 10 times looser either). The fresh solve is flagged off the base branch, because it
            // is not a derivative of the same energy.
            let mut found = None;
            for (tolerance, max_iterations) in [(1e-10, 600)] {
                let attempt = ScfOptions {
                    tolerance,
                    max_iterations,
                    ..options()
                };
                match x.continue_mean_field(state, &attempt) {
                    Ok(s) if s.converged => {
                        if tolerance > 1e-10 {
                            println!(
                                "    (continuation converged only at tolerance {tolerance:e}, {max_iterations} iterations allowed; {} used)",
                                s.iterations.len()
                            );
                        }
                        found = Some(s);
                        break;
                    }
                    Ok(s) => {
                        let last = s.iterations.last();
                        println!(
                            "    (continuation at tolerance {tolerance:e} not converged after {} iterations: last E = {:?}, residual = {:?}, electronic E = {:.10})",
                            s.iterations.len(),
                            last.map(|i| i.energy),
                            last.map(|i| i.residual),
                            s.electronic_energy
                        );
                    }
                    Err(e) => println!("    (continuation refused: {e})"),
                }
            }
            found.unwrap_or_else(|| {
                on_branch = false;
                let fresh = solve(x, method, p);
                println!(
                    "    (solved afresh: electronic E = {:.10}, base state {:.10})",
                    fresh.electronic_energy, state.electronic_energy
                );
                fresh
            })
        }
        Method::Ks(_) => solve(x, method, p),
    };
    (moved_state.free_energy() + x.nuclear, on_branch)
}

/// The valence electrons of the case's datasets against its `particles` (printed, so a wrong
/// electron count cannot pass unseen).
fn df0_electrons(case: &Df0Case) {
    let ctx = df0_context();
    let total: f64 = case
        .symbols
        .iter()
        .map(|s| dataset::read(&ctx, case.set, s).valence_charge)
        .sum();
    println!(
        "{}: {total} valence electrons, particles {:?}",
        case.name, case.particles
    );
}

fn df0_mean_field(case: &Df0Case) {
    let started = std::time::Instant::now();
    df0_electrons(case);
    println!("{DF0_HEADER}");
    for diffuse in [false, true] {
        let mut rows = Vec::new();
        for cell_a in DF0_CELLS_A {
            let ctx = df0_context();
            {
                let (base, n_diffuse) = molecule(
                    &ctx,
                    case.set,
                    case.symbols,
                    case.numbers,
                    case.positions,
                    cell_a / BOHR_TO_ANGSTROM,
                    DF0_SPACING,
                    diffuse,
                );
                let t = std::time::Instant::now();
                let state = solve(&base, case.method, case.particles);
                let levels: Vec<String> = state
                    .energies
                    .iter()
                    .zip(case.particles)
                    .map(|(e, n)| {
                        let around = &e[n.saturating_sub(2)..(n + 1).min(e.len())];
                        around
                            .iter()
                            .map(|v| format!("{v:.5}"))
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .collect();
                println!(
                    "  SCF {:.1} s ({} iterations), E = {:.10} Ha, levels around the Fermi level (Ha, per spin): {}",
                    t.elapsed().as_secs_f64(),
                    state.iterations.len(),
                    state.free_energy() + base.nuclear,
                    levels.join(" | ")
                );
                let t = std::time::Instant::now();
                let gradient = base.gradient(&state).unwrap();
                let seconds = t.elapsed().as_secs_f64();
                let gradient = gradient.total.as_slice().to_vec();
                let misses = df0_misses(&gradient, |atom, axis, delta| {
                    let x = base.at_geometry(moved(&base, atom, axis, delta)).unwrap();
                    df0_energy(&x, case.method, &state, case.particles)
                });
                rows.push(df0_row(
                    case.name, cell_a, diffuse, &base, n_diffuse, gradient, misses, seconds,
                ));
            }
            assert_eq!(ctx.memory_used(), 0);
        }
        df0_box_change(case.name, diffuse, &rows);
    }
    println!("elapsed {:.0} s", started.elapsed().as_secs_f64());
}

#[test]
#[ignore = "measurement (DF-0 baseline), H2O LDA, slow: about 440 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact df0_water_lda_baseline --nocapture"]
fn df0_water_lda_baseline() {
    df0_mean_field(&Df0Case {
        name: "H2O LDA",
        set: "lda-sr",
        symbols: &["O", "H", "H"],
        numbers: &[8, 1, 1],
        positions: &WATER,
        method: Method::Ks("lda"),
        particles: [4, 4],
    });
}

#[test]
#[ignore = "measurement (DF-0 baseline), H2O PBE, slow: about 490 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact df0_water_pbe_baseline --nocapture"]
fn df0_water_pbe_baseline() {
    df0_mean_field(&Df0Case {
        name: "H2O PBE",
        set: "pbe-sr",
        symbols: &["O", "H", "H"],
        numbers: &[8, 1, 1],
        positions: &WATER,
        method: Method::Ks("pbe"),
        particles: [4, 4],
    });
}

#[test]
#[ignore = "measurement (DF-0 baseline), OH UHF, slow: about 730 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact df0_hydroxyl_uhf_baseline --nocapture"]
fn df0_hydroxyl_uhf_baseline() {
    df0_mean_field(&Df0Case {
        name: "OH UHF",
        set: "lda-sr",
        symbols: &["O", "H"],
        numbers: &[8, 1],
        positions: &OH,
        method: Method::Hf("uhf"),
        particles: [4, 3],
    });
}

/// The variational force of an ADAPT-VQE state (the fermionic pool) of H2 against the
/// finite-difference oracle at the steps of the table. The brief's case is the MP2-ranked active
/// space (2, 4 and 5 natural orbitals: with diffuse shells the third to fifth are a near-degenerate
/// cluster, R6 of the plan). The controls: energy-ranked spaces, DLPNO-MP2 ranking and the full
/// space (every orbital), which the refusal of an MP2 or energy ranking over diffuse shells names
/// as the way out. A refusal of the active space or of the analytic route is recorded, not raised.
#[test]
#[ignore = "measurement (DF-0 baseline), H2 ADAPT-VQE, slow: about 700 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact df0_h2_adapt_baseline --nocapture"]
fn df0_h2_adapt_baseline() {
    use mandacaru_core::{
        molecular::response,
        quantum::{lagrangian::Ansatz, SolveOptions},
    };
    use variational_forces_support::oracle;
    let started = std::time::Instant::now();
    println!("{DF0_HEADER}");
    // The brief's case is the MP2-ranked space; the others are controls (see above).
    let spaces: Vec<(String, Option<String>)> = vec![
        (
            "MP2, 2 orbitals".to_string(),
            Some(r#"{"orbitals": 2, "method": "mp2"}"#.to_string()),
        ),
        (
            "MP2, 4 orbitals".to_string(),
            Some(r#"{"orbitals": 4, "method": "mp2"}"#.to_string()),
        ),
        (
            "MP2, 5 orbitals".to_string(),
            Some(r#"{"orbitals": 5, "method": "mp2"}"#.to_string()),
        ),
        (
            "energy, 2 orbitals".to_string(),
            Some(r#"{"orbitals": 2}"#.to_string()),
        ),
        (
            "energy, 4 orbitals".to_string(),
            Some(r#"{"orbitals": 4}"#.to_string()),
        ),
        (
            "DLPNO-MP2, 4 orbitals".to_string(),
            Some(r#"{"orbitals": 4, "method": "dlpno-mp2"}"#.to_string()),
        ),
        ("full space".to_string(), None),
    ];
    for (label, spec_text) in &spaces {
        let spec = spec_text.as_deref();
        let name = format!("H2 ADAPT-VQE ({label})");
        for diffuse in [false, true] {
            let mut rows = Vec::new();
            for cell_a in DF0_CELLS_A {
                let ctx = df0_context();
                {
                    let (base, n_diffuse) = molecule(
                        &ctx,
                        "lda-sr",
                        &["H", "H"],
                        &[1, 1],
                        &H2,
                        cell_a / BOHR_TO_ANGSTROM,
                        DF0_SPACING,
                        diffuse,
                    );
                    let t = std::time::Instant::now();
                    let state = solve(&base, Method::Hf("rhf"), [1, 1]);
                    println!("  SCF {:.1} s", t.elapsed().as_secs_f64());
                    let built = match spec {
                        Some(spec) => state.active_model(&base, spec).map(std::sync::Arc::new),
                        None => state.model(&base),
                    };
                    let model = match built {
                        Ok(model) => model,
                        Err(error) => {
                            println!(
                                "DF0 | {name} | {cell_a} | {} | REFUSED by the active space: {error}",
                                if diffuse { "yes" } else { "no" }
                            );
                            continue;
                        }
                    };
                    if let Some(rotation) = &model.orbital_rotation {
                        let shown: Vec<String> = rotation
                            .occupations
                            .iter()
                            .take(10)
                            .map(|n| format!("{n:.4e}"))
                            .collect();
                        println!(
                            "  MP2 natural occupations (first 10): {}; active orbitals {:?}",
                            shown.join(" "),
                            model.orbital_indices
                        );
                    }
                    let problem = model
                        .problem(&ctx, "jordan_wigner", true, false, true)
                        .unwrap();
                    let t = std::time::Instant::now();
                    let solved = problem
                        .solve(
                            &SolveOptions {
                                adapt: true,
                                gradient_tolerance: Some(1e-9),
                                ..Default::default()
                            },
                            None,
                        )
                        .unwrap();
                    println!(
                        "  ADAPT {:.1} s: {} operators, E = {:.10} Ha",
                        t.elapsed().as_secs_f64(),
                        solved.indices.len(),
                        solved.energy
                    );
                    let prepared = problem
                        .prepare_state(&solved.indices, &solved.parameters, true)
                        .unwrap();
                    let psi = prepared.complex128().unwrap();
                    let ansatz = Ansatz {
                        indices: &solved.indices,
                        parameters: &solved.parameters,
                        product_form: true,
                    };
                    let t = std::time::Instant::now();
                    let analytic = response::gradient(
                        &base,
                        &state,
                        &model,
                        &problem,
                        psi,
                        &response::Options {
                            ansatz: Some(ansatz),
                            ..Default::default()
                        },
                    );
                    let seconds = t.elapsed().as_secs_f64();
                    let analytic = match analytic {
                        Ok(analytic) => analytic,
                        Err(error) => {
                            println!(
                                "  grid {:?}, m = {}, {}",
                                base.grid.index.shape(),
                                base.m(),
                                df0_cut(&base, n_diffuse)
                            );
                            println!(
                                "DF0 | {name} | {cell_a} | {} | REFUSED by the analytic force: {error}",
                                if diffuse { "yes" } else { "no" }
                            );
                            continue;
                        }
                    };
                    let gradient = analytic.gradient.as_slice().to_vec();
                    let central = |step_a: f64| {
                        oracle::gradient(
                            &base,
                            &state,
                            &model,
                            &problem,
                            psi,
                            &oracle::Options {
                                active_spec: spec,
                                ansatz: Some(ansatz),
                                step: step_a / BOHR_TO_ANGSTROM,
                                extrapolate: false,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                        .gradient
                        .as_slice()
                        .to_vec()
                    };
                    let coarse = central(DF0_STEP_A);
                    let fine = central(0.5 * DF0_STEP_A);
                    let finer = central(0.25 * DF0_STEP_A);
                    let mut misses = [0f64; 4];
                    for k in 0..gradient.len() {
                        let richardson = (4. * fine[k] - coarse[k]) / 3.;
                        let richardson_finer = (4. * finer[k] - fine[k]) / 3.;
                        let miss = [
                            (gradient[k] - coarse[k]).abs() * TO_EV * 1e3,
                            (gradient[k] - fine[k]).abs() * TO_EV * 1e3,
                            (gradient[k] - richardson).abs() * TO_EV * 1e3,
                            (gradient[k] - richardson_finer).abs() * TO_EV * 1e3,
                        ];
                        println!(
                            "    component {k}: analytic {:.8} eV/A, miss {:.4} / {:.4} / {:.5} / {:.5} meV/A (d, d/2, Richardson, Richardson of the finer pair)",
                            gradient[k] * TO_EV,
                            miss[0],
                            miss[1],
                            miss[2],
                            miss[3]
                        );
                        for (w, m) in misses.iter_mut().zip(miss) {
                            *w = w.max(m);
                        }
                    }
                    println!(
                        "    ratio of the raw misses (d=0.005 / d=0.0025): {:.3}; ratio of the Richardson misses {:.2}; reference stationarity {:.2e}, CPHF residual {:.2e}",
                        misses[0] / misses[1],
                        misses[2] / misses[3],
                        analytic.reference_stationarity,
                        analytic.cphf_residual
                    );
                    rows.push(df0_row(
                        &name, cell_a, diffuse, &base, n_diffuse, gradient, misses, seconds,
                    ));
                }
                assert_eq!(ctx.memory_used(), 0);
            }
            if rows.len() == 2 {
                df0_box_change(&name, diffuse, &rows);
            }
        }
    }
    println!("elapsed {:.0} s", started.elapsed().as_secs_f64());
}

/// A rigid shift of every atom of `base` by `s` Bohr along each axis, at the same cell.
fn df0_shifted(base: &MolecularIntegrals, s: f64) -> Geometry {
    let positions = base
        .geometry
        .positions()
        .iter()
        .map(|p| std::array::from_fn(|a| p[a] + s))
        .collect();
    Geometry::new(
        base.geometry.numbers().to_vec(),
        positions,
        *base.geometry.cell(),
        base.geometry.pbc(),
        LengthUnit::Bohr,
    )
    .unwrap()
}

/// The egg-box check of the net force: the molecule is moved rigidly (every coordinate by a
/// fraction of a grid step) on the fixed grid of the 9.0 A cell, diffuse shells on. Reports the
/// energy change, the net force and its agreement with the central difference of the energy
/// under the same shift (`sum_k dE/dR_k` is the derivative of E along the shift).
fn df0_egg_box(case: &Df0Case) {
    df0_electrons(case);
    let ctx = df0_context();
    {
        let (base, n_diffuse) = molecule(
            &ctx,
            case.set,
            case.symbols,
            case.numbers,
            case.positions,
            DF0_CELLS_A[0] / BOHR_TO_ANGSTROM,
            DF0_SPACING,
            true,
        );
        println!(
            "{}: grid {:?}, spacing {:.5} Bohr, {}",
            case.name,
            base.grid.index.shape(),
            DF0_SPACING,
            df0_cut(&base, n_diffuse)
        );
        let delta = DF0_STEP_A / BOHR_TO_ANGSTROM;
        let energy_at = |s: f64| {
            let x = base.at_geometry(df0_shifted(&base, s)).unwrap();
            let state = solve(&x, case.method, case.particles);
            (state.free_energy() + x.nuclear, x, state)
        };
        let mut e0 = None;
        for fraction in [0., -0.25, 0.125, 0.25, 0.5] {
            let s = fraction * DF0_SPACING;
            let (energy, x, state) = energy_at(s);
            let e0 = *e0.get_or_insert(energy);
            let gradient = x.gradient(&state).unwrap();
            let g = gradient.total.as_slice();
            let atoms = g.len() / 3;
            let axis: Vec<f64> = (0..3)
                .map(|a| (0..atoms).map(|i| g[3 * i + a]).sum::<f64>() * TO_EV)
                .collect();
            let along = axis.iter().sum::<f64>();
            let slope = if fraction == 0. || fraction == 0.25 {
                let plus = energy_at(s + delta).0;
                let minus = energy_at(s - delta).0;
                format!(
                    "{:.3e} eV/A from the energy",
                    (plus - minus) / (2. * delta) * TO_EV
                )
            } else {
                "-".to_string()
            };
            println!(
                "EGG {} | shift {fraction:+.3} step | E - E(0) = {:.4e} Ha | sum F per axis {:.3e} {:.3e} {:.3e} eV/A | \
                 sum over axes {along:.3e} eV/A | central difference {slope}",
                case.name,
                energy - e0,
                axis[0],
                axis[1],
                axis[2]
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "measurement (DF-0 egg box), slow: about 45 s (measured 2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact df0_egg_box_in_the_cut_box --nocapture"]
fn df0_egg_box_in_the_cut_box() {
    df0_egg_box(&Df0Case {
        name: "H2 RHF",
        set: "lda-sr",
        symbols: &["H", "H"],
        numbers: &[1, 1],
        positions: &H2,
        method: Method::Hf("rhf"),
        particles: [1, 1],
    });
    df0_egg_box(&Df0Case {
        name: "H2O LDA",
        set: "lda-sr",
        symbols: &["O", "H", "H"],
        numbers: &[8, 1, 1],
        positions: &WATER,
        method: Method::Ks("lda"),
        particles: [4, 4],
    });
}

// ---------------------------------------------------------------------------------------------
// DF-2 (RD1.3): the tail of a diffuse shell where a grid node crosses its end.
//
// The energy is a sum over grid nodes of terms in `chi(|x_n - R|)`. A node that crosses the radius
// where a shell stops moves one term through a point where the tabulated `chi` stops, so a step in
// `chi` or `chi'` there would be a step in `E` or in `dE/dz`. The quasi-Gaussian is C^1 at `r_cut`
// (`basis/pao.rs`), and the spline of its table is C^2, so only `d2E/dz2` may move. The scan
// measures it: H2 on a thin box (a few nodes across, so that few nodes lie on the sphere of a
// shell), atom 1 moved along z in 0.2 mA steps on the fixed grid, the geometry chosen by a census
// of every node/sphere crossing so that exactly one diffuse crossing falls in the window and no
// other function ends within a gap of it.
// ---------------------------------------------------------------------------------------------

/// One milli-Angstrom in Bohr.
const MILLI_ANGSTROM: f64 = 1e-3 / BOHR_TO_ANGSTROM;

/// Where a radial function of an atom stops: its last nonzero table node and the table's own end.
struct Support {
    l: usize,
    diffuse: bool,
    r_cut: Option<f64>,
    end: f64,
    last: f64,
    table: (Vec<f64>, Vec<f64>),
}

fn supports(ctx: &Context, set: &str, symbol: &str, recipe: &Recipe) -> (Vec<Support>, Vec<f64>) {
    let data = dataset::read(ctx, set, symbol);
    let (shells, report) = basis_recipe::species(ctx, &data, recipe).unwrap();
    let mut cuts = report
        .diffuse
        .iter()
        .filter(|row| row.accepted)
        .map(|row| row.r_cut);
    let supports = shells
        .into_iter()
        .map(|shell| {
            let nonzero = shell.values.iter().rposition(|&v| v != 0.).unwrap();
            Support {
                l: shell.l,
                diffuse: shell.diffuse,
                r_cut: shell.diffuse.then(|| cuts.next().unwrap()),
                end: shell.r[nonzero],
                last: shell.r[shell.r.len() - 1],
                table: (shell.r, shell.values),
            }
        })
        .collect();
    // The other spheres a node samples about the atom: the projectors, the compensation charge and
    // the short-range local potential.
    let mut radii: Vec<f64> = data.channels.values().map(|c| c.r_cut).collect();
    radii.push(data.compensation_radius);
    radii.push(data.r_cut_local);
    (supports, radii)
}

/// `chi(r)` and `chi'(r)` of a table at `r`, as the integrals evaluate them.
fn spline_at(ctx: &Context, table: &(Vec<f64>, Vec<f64>), l: usize, r: f64) -> (f64, f64) {
    let at = |slope| basis::table::evaluate(ctx, &table.0, &table.1, l, &[r], slope).unwrap()[0];
    (at(false), at(true))
}

/// Node offsets from the grid center along an axis of `cell` Bohr at `spacing`.
fn axis_offsets(cell: f64, spacing: f64) -> Vec<f64> {
    let nodes = (cell / spacing).round_ties_even() as usize + 1;
    (0..nodes)
        .map(|i| spacing * (i as f64 - 0.5 * (nodes - 1) as f64))
        .collect()
}

/// What a sphere about an atom bounds.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// The radius `r_cut` where a diffuse quasi-Gaussian stops (value and slope vanish).
    DiffuseCut,
    /// The knot of a diffuse shell's last nonzero table value, where the table's zeros start.
    DiffuseKnot,
    /// The end of any other function, a projector, the compensation charge or the local potential.
    Other,
}

/// One crossing of a sphere by a node: the z of atom 1 at which node `n` lies on the sphere.
struct Event {
    z: f64,
    /// The radius of the sphere (Bohr).
    radius: f64,
    kind: Kind,
    /// The node is on the axis through both atoms (the others come in symmetric images).
    axial: bool,
}

/// Every z of an atom on the axis at which a node of the box lies on a sphere about it.
fn census(lateral: &[f64], axis: &[f64], spheres: &[(f64, Kind)]) -> Vec<Event> {
    let mut events = Vec::new();
    for &x in lateral {
        for &y in lateral {
            let rho2 = x * x + y * y;
            for &(radius, kind) in spheres {
                if radius * radius <= rho2 {
                    continue;
                }
                let reach = (radius * radius - rho2).sqrt();
                for &node in axis {
                    for z in [node - reach, node + reach] {
                        events.push(Event {
                            z,
                            radius,
                            kind,
                            axial: rho2 == 0.,
                        });
                    }
                }
            }
        }
    }
    events.sort_by(|a, b| a.z.total_cmp(&b.z));
    events
}

/// The distance from `z` to the nearest event that `ignore` does not exclude.
fn gap(events: &[Event], z: f64, ignore: impl Fn(&Event) -> bool) -> f64 {
    events
        .iter()
        .filter(|e| !ignore(e))
        .map(|e| (e.z - z).abs())
        .fold(f64::INFINITY, f64::min)
}

/// A step fit: the jump of the value and of the slope across 0, the rms residual of the fit and the
/// standard error of the value jump.
#[derive(Clone, Copy, Debug)]
struct Step {
    jump: f64,
    slope_jump: f64,
    rms: f64,
    error: f64,
}

/// Least-squares fit of `y(x) = p(x) + J H(x) + K x H(x)` with `p` a polynomial of `degree` and `H`
/// the step at 0. `x` is in milli-Angstrom.
fn step_fit(points: &[(f64, f64)], degree: usize) -> Step {
    let rows = points.len();
    let columns = degree + 3;
    let design = nalgebra::DMatrix::from_fn(rows, columns, |i, j| {
        let x = points[i].0;
        let h = if x > 0. { 1. } else { 0. };
        match j {
            j if j <= degree => x.powi(j as i32),
            j if j == degree + 1 => h,
            _ => x * h,
        }
    });
    let y = nalgebra::DVector::from_iterator(rows, points.iter().map(|p| p.1));
    let normal = design.transpose() * &design;
    let inverse = normal.try_inverse().expect("the step fit is singular");
    let beta = &inverse * design.transpose() * &y;
    let residual = &y - &design * &beta;
    let variance = residual.norm_squared() / (rows - columns) as f64;
    Step {
        jump: beta[degree + 1],
        slope_jump: beta[degree + 2],
        rms: (residual.norm_squared() / rows as f64).sqrt(),
        error: (variance * inverse[(degree + 1, degree + 1)]).sqrt(),
    }
}

/// The jump of `dE/dz` across `t = 0` (eV/A) measured two ways on a scan around it: from the finite
/// difference of the energies and from the analytic force, each with a cubic and a quartic
/// polynomial under the step.
struct Jumps {
    slope: [Step; 2],
    force: [Step; 2],
    consistency: f64,
}

fn tight() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-11,
        max_iterations: 600,
        ..Default::default()
    }
}

/// `E(t)` and `dE/dz(t)` of H2 with atom 1 at `z0 + t` along the axis, `t` in
/// `{-2.1, -1.9, .., 2.1}` mA on the fixed grid of `base`, and the jumps of the slope across 0.
fn scan(label: &str, base: &MolecularIntegrals) -> Jumps {
    let mut energies = Vec::new();
    let mut forces = Vec::new();
    let steps: Vec<f64> = (0..22).map(|k| -2.1 + 0.2 * k as f64).collect();
    for &t in &steps {
        let x = base
            .at_geometry(moved(base, 1, 2, t * MILLI_ANGSTROM))
            .unwrap();
        let state = x.mean_field("rhf", [1, 1], &tight()).unwrap();
        assert!(state.converged, "{label}: SCF at t = {t} mA");
        let energy = state.free_energy() + x.nuclear;
        let force = x.gradient(&state).unwrap().total.as_slice()[5];
        energies.push(energy);
        forces.push(force * TO_EV);
    }
    let delta = 0.2 * MILLI_ANGSTROM;
    let slopes: Vec<f64> = energies
        .windows(2)
        .map(|w| (w[1] - w[0]) / delta * TO_EV)
        .collect();
    for (k, &t) in steps.iter().enumerate() {
        println!(
            "{label} | t {t:+.1} mA | E - E0 {:+.6e} Ha | slope to the next point {} eV/A | analytic dE/dz {:+.9} eV/A",
            energies[k] - energies[0],
            slopes
                .get(k)
                .map_or_else(|| "-".into(), |s| format!("{s:+.9}")),
            forces[k]
        );
    }
    // The interval [-0.1, +0.1] mA holds the crossing at 0 and is left out of the slope fit.
    let slope_points: Vec<(f64, f64)> = slopes
        .iter()
        .enumerate()
        .filter(|&(k, _)| k != 10)
        .map(|(k, &s)| (steps[k] + 0.1, s))
        .collect();
    let force_points: Vec<(f64, f64)> = steps.iter().copied().zip(forces.iter().copied()).collect();
    let consistency = slopes
        .iter()
        .enumerate()
        .map(|(k, &s)| (s - 0.5 * (forces[k] + forces[k + 1])).abs())
        .fold(0f64, f64::max);
    Jumps {
        slope: [3, 4].map(|degree| step_fit(&slope_points, degree)),
        force: [3, 4].map(|degree| step_fit(&force_points, degree)),
        consistency,
    }
}

/// The thin box and the shells of one basis: the census, the crossing window, the scan and the
/// gate. `cutoff` filters the basis (Bohr^-1; `None` unfiltered).
fn crossing_scan(label: &str, cutoff: Option<f64>) {
    const SPACING: f64 = 0.6;
    const LATERAL: f64 = 4. * SPACING;
    const LENGTH: f64 = 30.;
    // The bond: atom 1 at z in [0.66, 1.14] Bohr from the center (the axis nodes at 0.6 and 1.2
    // stay 0.06 away), so the bond is 1.3-2.3 Bohr.
    const Z_RANGE: (f64, f64) = (0.66, 1.14);
    const ISOLATION: f64 = 2.5;
    let ctx = Context::new(Some(4), 2 << 30).unwrap();
    {
        let recipe = recipe_filtered(true, cutoff);
        let (shells, radii) = supports(&ctx, "lda-sr", "H", &recipe);
        println!("{label}: radial functions of H (Bohr; chi and chi' are those of the spline the integrals evaluate)");
        let mut spheres = Vec::new();
        for s in &shells {
            let (end_in, slope_in) = spline_at(&ctx, &s.table, s.l, s.end);
            let (last_in, last_slope) = spline_at(&ctx, &s.table, s.l, s.last - 1e-9);
            let peak = s.table.1.iter().fold(0f64, |a, v| a.max(v.abs()));
            let curvature = Cubic::new(
                &ctx,
                ctx.copy_slice(&s.table.0).unwrap(),
                ctx.copy_slice(&s.table.1).unwrap(),
            )
            .unwrap()
            .curvature()
            .last()
            .copied()
            .unwrap();
            println!(
                "  l={} diffuse={} r_cut={} last nonzero node {:.4}, table end {:.4}: chi/peak {:.2e}, chi' {:.2e} at the last nonzero node; chi/peak {:.2e}, chi' {:.2e}, chi'' {:.2e} at the table end",
                s.l,
                s.diffuse,
                s.r_cut.map_or("-".into(), |r| format!("{r:.4}")),
                s.end,
                s.last,
                end_in / peak,
                slope_in,
                last_in / peak,
                last_slope,
                curvature
            );
            if let Some(r_cut) = s.r_cut {
                let (inside, inside_slope) = spline_at(&ctx, &s.table, s.l, r_cut - 1e-6);
                let (outside, outside_slope) = spline_at(&ctx, &s.table, s.l, r_cut + 1e-6);
                println!(
                    "    across r_cut: chi/peak {:.2e} -> {:.2e}, chi' {:.2e} -> {:.2e}",
                    inside / peak,
                    outside / peak,
                    inside_slope,
                    outside_slope
                );
            }
            // A diffuse shell has two spheres: where the quasi-Gaussian stops (`r_cut`, the crossing
            // under test) and the knot of its last nonzero value, where the table's zeros start.
            spheres.extend(s.r_cut.map(|r_cut| (r_cut, Kind::DiffuseCut)));
            spheres.push((
                s.end,
                if s.diffuse {
                    Kind::DiffuseKnot
                } else {
                    Kind::Other
                },
            ));
        }
        spheres.extend(radii.iter().map(|&r| (r, Kind::Other)));
        let lateral = axis_offsets(LATERAL, SPACING);
        let axis = axis_offsets(LENGTH, SPACING);
        let events = census(&lateral, &axis, &spheres);
        let allowed = |z: f64| z > Z_RANGE.0 && z < Z_RANGE.1;
        // A crossing: an event of the axis column (one node) of that kind, the one farthest from
        // every other crossing (the knots' spheres crowd together: the best leaves a second
        // crossing inside the window, which the printed isolation states). `None` when no node of
        // the box lies on such a sphere.
        let isolated = |kind: Kind| {
            events
                .iter()
                .filter(|e| e.kind == kind && e.axial && allowed(e.z))
                .map(|e| {
                    (
                        gap(&events, e.z, |o| (o.z - e.z).abs() < 1e-12),
                        e.z,
                        e.radius,
                    )
                })
                .max_by(|a, b| a.0.total_cmp(&b.0))
        };
        let cut = isolated(Kind::DiffuseCut).expect("no diffuse crossing in the range");
        let knot = isolated(Kind::DiffuseKnot);
        // The control: the middle of the widest gap between events of any kind.
        let mut z_null = (0., 0.);
        let inside: Vec<f64> = events.iter().map(|e| e.z).filter(|&z| allowed(z)).collect();
        for w in inside.windows(2) {
            if w[1] - w[0] > 2. * z_null.0 {
                z_null = (0.5 * (w[1] - w[0]), 0.5 * (w[0] + w[1]));
            }
        }
        println!(
            "{label}: {} crossings of every sphere in the box, {} of the diffuse r_cut and {} of the last nonzero knots (all z), crossings placed in z in {:?}; r_cut crossing: sphere of radius {:.4} Bohr at z = {:.6} Bohr (isolation {:.3} mA from every other crossing); knot crossing: {}; null window at z = {:.6} Bohr (nearest crossing {:.3} mA)",
            events.len(),
            events.iter().filter(|e| e.kind == Kind::DiffuseCut).count(),
            events.iter().filter(|e| e.kind == Kind::DiffuseKnot).count(),
            Z_RANGE,
            cut.2,
            cut.1,
            cut.0 / MILLI_ANGSTROM,
            knot.map_or("no node of the box lies on the sphere".to_string(), |k| format!(
                "sphere of radius {:.4} Bohr at z = {:.6} Bohr (isolation {:.3} mA)",
                k.2,
                k.1,
                k.0 / MILLI_ANGSTROM
            )),
            z_null.1,
            z_null.0 / MILLI_ANGSTROM
        );
        assert!(
            cut.0 > ISOLATION * MILLI_ANGSTROM && z_null.0 > ISOLATION * MILLI_ANGSTROM,
            "{label}: no window with the crossing alone"
        );
        let mut windows = vec![("crossing", cut.1)];
        windows.extend(knot.map(|k| ("knot", k.1)));
        windows.push(("null", z_null.1));
        for &(name, z) in &windows {
            let window = 2.1 * MILLI_ANGSTROM;
            let others: Vec<String> = events
                .iter()
                .filter(|e| (e.z - z).abs() < window && (e.z - z).abs() > 1e-12)
                .map(|e| {
                    format!(
                        "{} r = {:.4} Bohr, {}, at {:+.3} mA",
                        match e.kind {
                            Kind::DiffuseCut => "diffuse r_cut",
                            Kind::DiffuseKnot => "diffuse last knot",
                            Kind::Other => "other function, projector or potential",
                        },
                        e.radius,
                        if e.axial {
                            "axial node"
                        } else {
                            "lateral node"
                        },
                        (e.z - z) / MILLI_ANGSTROM
                    )
                })
                .collect();
            println!("{label} {name}: other crossings inside the window: {others:?}");
        }
        let mut report = Vec::new();
        for (name, z) in windows {
            let (base, _) = molecule_in(
                &ctx,
                "lda-sr",
                &["H", "H"],
                &[1, 1],
                &[[0., 0., -z], [0., 0., z]],
                [LATERAL, LATERAL, LENGTH],
                SPACING,
                &recipe,
            );
            println!(
                "{label} {name}: m = {}, s_min = {:.3e}",
                base.m(),
                base.overlap_min
            );
            let jumps = scan(&format!("{label} {name}"), &base);
            for (degree, (slope, force)) in
                [3, 4].into_iter().zip(jumps.slope.iter().zip(&jumps.force))
            {
                println!(
                    "{label} {name}, degree {degree} under the step: jump of dE/dz at t = 0 {:+.3e} +- {:.1e} eV/A (E differences), {:+.3e} +- {:.1e} eV/A (analytic force); jump of d2E/dz2 {:+.3e} / {:+.3e} eV/A per mA; fit rms {:.2e} / {:.2e} eV/A; max |slope - mean of the two forces| {:.2e} eV/A",
                    slope.jump, slope.error, force.jump, force.error,
                    slope.slope_jump, force.slope_jump, slope.rms, force.rms, jumps.consistency
                );
            }
            report.push((name, jumps));
        }
        for (name, jumps) in &report {
            for step in jumps.slope.iter().chain(&jumps.force) {
                assert!(
                    step.jump.abs() < 1e-6,
                    "{label} {name}: a jump of dE/dz of {:.3e} eV/A, above 1e-6",
                    step.jump
                );
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 114 s (measured 2026-11-22; DF-2) H2 E(z) crossing scan, unfiltered recipe, 3 windows x 22 SCFs; run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact the_energy_has_no_derivative_jump_where_a_node_crosses_a_diffuse_tail --nocapture"]
fn the_energy_has_no_derivative_jump_where_a_node_crosses_a_diffuse_tail() {
    crossing_scan("H2 unfiltered", None);
}

#[test]
#[ignore = "slow: 91 s (measured 2026-11-22; DF-2) H2 E(z) crossing scan, filtered recipe (k_c = pi / h), 2 windows x 22 SCFs; run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact the_energy_of_the_filtered_basis_has_no_derivative_jump_where_a_node_crosses_a_diffuse_tail --nocapture"]
fn the_energy_of_the_filtered_basis_has_no_derivative_jump_where_a_node_crosses_a_diffuse_tail() {
    crossing_scan("H2 filtered", Some(std::f64::consts::PI / 0.6));
}

// ---------------------------------------------------------------------------------------------
// DF-4 (RD1.5): the force against the conditioning of the overlap.
//
// H2 with diffuse shells at 0.5-0.9 A, where the shells of the two atoms overlap most. For each
// bond: `s_min` (`MolecularIntegrals::overlap_min`, the smallest eigenvalue of the PAW overlap
// that the Lowdin frame inverts), the analytic force of the state at the default SCF tolerance
// (1e-9) and at 1e-12, and the central difference of the reconverged energy (1e-12). The error
// is in Ha/Bohr: D-DF4 refuses forces below the `s_min` at which it exceeds 1e-6 Ha/Bohr.
// ---------------------------------------------------------------------------------------------

/// The analytic force of one component of `state`, Ha/Bohr, and its stationarity.
fn component(base: &MolecularIntegrals, state: &MeanField, atom: usize, axis: usize) -> (f64, f64) {
    let gradient = base.gradient(state).unwrap();
    (
        gradient.total.as_slice()[3 * atom + axis],
        gradient.stationarity.unwrap(),
    )
}

/// The reconverged-energy derivative (Ha/Bohr) of one coordinate: Richardson of steps `h` and
/// `h / 2`, every SCF at 1e-12.
fn reconverged(base: &MolecularIntegrals, atom: usize, axis: usize) -> f64 {
    let options = ScfOptions {
        tolerance: 1e-12,
        max_iterations: 600,
        ..Default::default()
    };
    let energy = |delta: f64| {
        let x = base.at_geometry(moved(base, atom, axis, delta)).unwrap();
        let state = x.mean_field("rhf", [1, 1], &options).unwrap();
        assert!(state.converged);
        state.free_energy() + x.nuclear
    };
    let h = 1e-3;
    let coarse = (energy(h) - energy(-h)) / (2. * h);
    let fine = (energy(0.5 * h) - energy(-0.5 * h)) / h;
    (4. * fine - coarse) / 3.
}

fn conditioning_scan(label: &str, cutoff: Option<f64>) {
    const SPACING: f64 = 0.6;
    let ctx = Context::new(Some(4), 3 << 30).unwrap();
    {
        let recipe = recipe_filtered(true, cutoff);
        println!("DF4 | basis | bond (A) | m | s_min | stationarity at 1e-9 | F default (Ha/Bohr) | F 1e-12 | F reconverged | error default (Ha/Bohr) | error 1e-12 | default - 1e-12 | error default (eV/A)");
        for bond in [0.5, 0.6, 0.7, 0.8, 0.9] {
            let half = 0.5 * bond / BOHR_TO_ANGSTROM;
            let (base, _) = molecule_in(
                &ctx,
                "lda-sr",
                &["H", "H"],
                &[1, 1],
                &[[0.03, -0.02, -half], [0.12, 0.07, half + 0.01]],
                [30.; 3],
                SPACING,
                &recipe,
            );
            let default = base
                .mean_field("rhf", [1, 1], &ScfOptions::default())
                .unwrap();
            assert!(default.converged);
            let strict = base
                .mean_field(
                    "rhf",
                    [1, 1],
                    &ScfOptions {
                        tolerance: 1e-12,
                        max_iterations: 600,
                        ..Default::default()
                    },
                )
                .unwrap();
            assert!(strict.converged);
            // The worst of the two components the other gates use.
            let (mut worst_default, mut worst_strict, mut worst_gap) = (0f64, 0f64, 0f64);
            let mut stationarity = 0f64;
            let mut row = String::new();
            for (atom, axis) in [(1, 2), (0, 0)] {
                let (f_default, stat) = component(&base, &default, atom, axis);
                let (f_strict, _) = component(&base, &strict, atom, axis);
                let reference = reconverged(&base, atom, axis);
                stationarity = stationarity.max(stat);
                worst_default = worst_default.max((f_default - reference).abs());
                worst_strict = worst_strict.max((f_strict - reference).abs());
                worst_gap = worst_gap.max((f_default - f_strict).abs());
                row += &format!("{f_default:+.4e} | {f_strict:+.4e} | {reference:+.4e} | ");
            }
            println!(
                "DF4 | {label} | {bond} | {} | {:.3e} | {stationarity:.2e} | {row}{worst_default:.3e} | {worst_strict:.3e} | {worst_gap:.3e} | {:.3e}",
                base.m(),
                base.overlap_min,
                worst_default * TO_EV
            );
            // D-DF4: the force is refused below an `s_min` only if the error at the default
            // tolerance exceeds 1e-6 Ha/Bohr before `s_min` reaches 1e-10 (the build's own limit).
            assert!(base.overlap_min > 1e-10, "{label}, {bond} A");
            assert!(
                worst_default < 1e-6 && stationarity < 1e-6,
                "{label}, {bond} A: error {worst_default:.3e} Ha/Bohr, stationarity {stationarity:.3e}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 677 s (measured 2026-11-22; DF-4 measurement) H2 + diffuse shells at 0.5-0.9 A, filtered then unfiltered recipe, 5 bonds x 10 SCFs each; run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact the_force_error_of_diffuse_h2_against_the_overlap_minimum --nocapture"]
fn the_force_error_of_diffuse_h2_against_the_overlap_minimum() {
    conditioning_scan("filtered", Some(std::f64::consts::PI / 0.6));
    conditioning_scan("unfiltered", None);
}

// ---------------------------------------------------------------------------------------------
// RD1.6 (DF-5): the analytic force of an H2 ADAPT-VQE state with diffuse shells and an MP2 active
// space, on the DF-0 geometry (tilted bond, grid 0.35 A). The reference is the central difference
// of the RECONVERGED energy (displaced SCF, MP2 selection, ADAPT solved afresh), which is
// invariant under the mixing of near-degenerate orbitals that the finite-difference oracle of
// `variational_forces_support` (RDMs held fixed, orbitals followed by assignment) cannot follow.
// ---------------------------------------------------------------------------------------------

/// The floor of `tests/variational_forces.rs` (`estimate.max(1e-6)`), in eV/A.
const RECONVERGED_TOLERANCE_EV: f64 = 1e-6;

/// The ADAPT-VQE energy of `spec` ("full" is the full space) at the displaced integrals `x`, on
/// the branch of `state`, and whether the displaced SCF stayed on it.
fn reconverged_adapt_energy(
    x: &MolecularIntegrals,
    state: &MeanField,
    spec: &str,
    adapt: &mandacaru_core::quantum::SolveOptions,
) -> (f64, bool) {
    let moved_state = x.continue_mean_field(state, &options()).unwrap();
    if !moved_state.converged {
        return (f64::NAN, false);
    }
    let model = if spec == "full" {
        moved_state.model(x).unwrap()
    } else {
        std::sync::Arc::new(moved_state.active_model(x, spec).unwrap())
    };
    let problem = model
        .problem(&x.context, "jordan_wigner", true, false, true)
        .unwrap();
    (problem.solve(adapt, None).unwrap().energy, true)
}

/// The analytic force (Ha/Bohr) of an earlier run, differenced in place of the one of a selection
/// the force now refuses; none, the refusal is reported.
const CARRIED_GRADIENT_HA_PER_BOHR: Option<&[f64]> = None;

/// The size limits of an RD1.6 case: the `Context` budget (MB, a reservation cap, not the resident
/// set; the full space of the measurement needs more than the default) and the ADAPT growth cap.
#[derive(Clone, Copy)]
struct ForceCaseLimits {
    budget_mb: usize,
    max_growth: Option<usize>,
    /// The coarsest step (A) of the reconverged difference; the finer ones are half and a quarter.
    step_a: f64,
}

const DEFAULT_FORCE_CASE_LIMITS: ForceCaseLimits = ForceCaseLimits {
    budget_mb: 1536,
    max_growth: None,
    step_a: 0.0025,
};

/// What one RD1.6 case reports.
struct ForceCase {
    gradient: Vec<f64>,
    /// The worst miss (eV/A) over the six components of the Richardson combinations of the
    /// reconverged differences at (d, d/2) and (d/2, d/4).
    reconverged: Option<[f64; 2]>,
}

/// The analytic force of the ADAPT-VQE state of `spec` on diffuse H2 in a cell of `cell_a` A, or
/// the refusal by name; against the reconverged difference (`reconverged`) and, for the evidence
/// of the threshold, the finite-difference oracle at each of `oracle_steps_a`.
fn diffuse_h2_force_case(
    spec: &str,
    cell_a: f64,
    reconverged: bool,
    oracle_steps_a: &[f64],
    limits: ForceCaseLimits,
) -> Result<ForceCase, String> {
    use mandacaru_core::{
        molecular::response,
        quantum::{lagrangian::Ansatz, SolveOptions},
    };
    use variational_forces_support::oracle;
    let ctx = Context::new(Some(3), limits.budget_mb << 20).unwrap();
    let result = {
        let (base, _) = molecule(
            &ctx,
            "lda-sr",
            &["H", "H"],
            &[1, 1],
            &H2,
            cell_a / BOHR_TO_ANGSTROM,
            DF0_SPACING,
            true,
        );
        let state = solve(&base, Method::Hf("rhf"), [1, 1]);
        let adapt = SolveOptions {
            adapt: true,
            gradient_tolerance: Some(1e-9),
            max_growth: limits
                .max_growth
                .unwrap_or(SolveOptions::default().max_growth),
            ..Default::default()
        };
        // The model, its problem and the state vector are freed before the reconverged
        // differences, which build the same objects at each displaced geometry.
        let gradient = {
            let model = if spec == "full" {
                state.model(&base).unwrap()
            } else {
                std::sync::Arc::new(
                    state
                        .active_model(&base, spec)
                        .map_err(|error| format!("selection: {error}"))?,
                )
            };
            if let Some(rotation) = &model.orbital_rotation {
                let n = &rotation.occupations;
                let shown: Vec<String> = n
                    .iter()
                    .skip(1)
                    .take(8)
                    .map(|n| format!("{n:.6e}"))
                    .collect();
                let last = *model.orbital_indices.last().unwrap();
                println!(
                    "  occupations 1..9: {}; active {:?}; cut gap {:.3e}",
                    shown.join(" "),
                    model.orbital_indices,
                    n[last] - n[last + 1]
                );
            }
            let problem = model
                .problem(&ctx, "jordan_wigner", true, false, true)
                .unwrap();
            let solved = problem.solve(&adapt, None).unwrap();
            println!(
                "  ADAPT: {} operators, E = {:.10} Ha",
                solved.indices.len(),
                solved.energy
            );
            let prepared = problem
                .prepare_state(&solved.indices, &solved.parameters, true)
                .unwrap();
            let psi = prepared.complex128().unwrap();
            let ansatz = Ansatz {
                indices: &solved.indices,
                parameters: &solved.parameters,
                product_form: true,
            };
            let analytic = response::gradient(
                &base,
                &state,
                &model,
                &problem,
                psi,
                &response::Options {
                    ansatz: Some(ansatz),
                    ..Default::default()
                },
            );
            // `mp2_cut_scan` may carry the vector of an earlier run (Ha/Bohr) past a refusal, to
            // difference the reconverged energy of a selection the force now refuses.
            let gradient = match (analytic, CARRIED_GRADIENT_HA_PER_BOHR) {
                (Ok(analytic), _) => {
                    println!(
                        "  stationarity {:.2e}, CPHF {:.2e}",
                        analytic.reference_stationarity, analytic.cphf_residual
                    );
                    analytic.gradient.as_slice().to_vec()
                }
                (Err(error), Some(carried)) => {
                    println!(
                        "  force refused ({error}); the vector of CARRIED_GRADIENT_HA_PER_BOHR is differenced"
                    );
                    carried.to_vec()
                }
                (Err(error), None) => return Err(format!("force: {error}")),
            };
            println!(
                "  x-y asymmetry of the force {:.3e} eV/A",
                (gradient[0] - gradient[1]).abs() * TO_EV
            );
            // The finite-difference oracle (fixed RDMs, orbitals followed by assignment) at halved
            // steps; a step it cannot follow is reported, not asserted.
            let mut previous: Option<Vec<f64>> = None;
            for &step_a in oracle_steps_a {
                let attempt = oracle::gradient(
                    &base,
                    &state,
                    &model,
                    &problem,
                    psi,
                    &oracle::Options {
                        active_spec: (spec != "full").then_some(spec),
                        ansatz: Some(ansatz),
                        step: step_a / BOHR_TO_ANGSTROM,
                        extrapolate: false,
                        ..Default::default()
                    },
                );
                let central = match attempt {
                    Ok(reference) => reference.gradient.as_slice().to_vec(),
                    Err(error) => {
                        println!("  oracle, d = {step_a} A: refused: {error}");
                        previous = None;
                        continue;
                    }
                };
                let worst = |reference: &dyn Fn(usize) -> f64| {
                    (0..gradient.len()).fold(0f64, |w, k| {
                        w.max((gradient[k] - reference(k)).abs() * TO_EV)
                    })
                };
                let raw = worst(&|k| central[k]);
                let richardson = previous
                    .as_ref()
                    .map(|coarse| worst(&|k| (4. * central[k] - coarse[k]) / 3.));
                println!(
                "  oracle, d = {step_a} A: miss {raw:.3e} eV/A, Richardson with the previous step {}",
                richardson.map_or("n/a".to_string(), |r| format!("{r:.3e}"))
            );
                previous = Some(central);
            }
            gradient
        };
        let reconverged = reconverged.then(|| {
            let h = limits.step_a / BOHR_TO_ANGSTROM;
            let mut worst = [0f64; 2];
            for k in 0..gradient.len() {
                let (atom, axis) = (k / 3, k % 3);
                let at = |delta: f64| {
                    let x = base.at_geometry(moved(&base, atom, axis, delta)).unwrap();
                    let (energy, on_branch) = reconverged_adapt_energy(&x, &state, spec, &adapt);
                    assert!(on_branch, "a displaced SCF left the base branch");
                    energy
                };
                let coarse = (at(h) - at(-h)) / (2. * h);
                let fine = (at(0.5 * h) - at(-0.5 * h)) / h;
                let finer = (at(0.25 * h) - at(-0.25 * h)) / (0.5 * h);
                let miss = [
                    (gradient[k] - (4. * fine - coarse) / 3.).abs() * TO_EV,
                    (gradient[k] - (4. * finer - fine) / 3.).abs() * TO_EV,
                ];
                println!(
                    "  component {k}: analytic {:.10} eV/A, reconverged miss {:.3e} (d, d/2) {:.3e} (d/2, d/4) eV/A",
                    gradient[k] * TO_EV,
                    miss[0],
                    miss[1]
                );
                for (w, m) in worst.iter_mut().zip(miss) {
                    *w = w.max(m);
                }
            }
            println!(
                "  worst Richardson misses against the reconverged energy: {:.3e} (d, d/2), {:.3e} (d/2, d/4) eV/A",
                worst[0], worst[1]
            );
            worst
        });
        Ok(ForceCase {
            gradient,
            reconverged,
        })
    };
    drop(ctx);
    result
}

/// The method of the active-space selection of `mp2_cut_scan`.
const MP2_CUT_SCAN_METHOD: &str = "mp2";

/// The active-space sizes of `mp2_cut_scan` (`"full"` is the full space).
const MP2_CUT_SCAN_COUNTS: [&str; 6] = ["2", "3", "4", "5", "6", "7"];

/// The cell edge (A) of `mp2_cut_scan`.
const MP2_CUT_SCAN_CELL_A: f64 = 9.0;

/// Whether `mp2_cut_scan` differences the reconverged energy (the evidence of the gate test).
const MP2_CUT_SCAN_RECONVERGED: bool = false;

/// The steps (A) of the finite-difference oracle of `mp2_cut_scan`; none skips the oracle. The
/// halved ladder of the recorded oracle runs is `[0.005, 0.0025, 0.00125, 0.000625, 0.0003125]`.
const MP2_CUT_SCAN_ORACLE_STEPS_A: &[f64] = &[];

/// The ADAPT growth cap of `mp2_cut_scan`; none keeps the default of `SolveOptions`.
const MP2_CUT_SCAN_MAX_GROWTH: Option<usize> = None;

#[test]
#[ignore = "measurement (RD1.6, the evidence of `variational_gradient::CUT_GAP`): the analytic force against the oracle at halved steps for each active-space size; the `MP2_CUT_SCAN_*` constants set the method, sizes, cell, growth cap, reconverged difference and oracle ladder (the full space with ADAPT-105 took 1315 s and 979 MB with a growth cap of 200, a budget of 2500 MB and the reconverged difference); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact mp2_cut_scan --nocapture"]
fn mp2_cut_scan() {
    for count in MP2_CUT_SCAN_COUNTS {
        let spec = if count == "full" {
            "full".to_string()
        } else {
            format!(r#"{{"orbitals": {count}, "method": "{MP2_CUT_SCAN_METHOD}"}}"#)
        };
        println!("MP2 cut scan | {spec} | {MP2_CUT_SCAN_CELL_A} A");
        match diffuse_h2_force_case(
            &spec,
            MP2_CUT_SCAN_CELL_A,
            MP2_CUT_SCAN_RECONVERGED,
            MP2_CUT_SCAN_ORACLE_STEPS_A,
            ForceCaseLimits {
                max_growth: MP2_CUT_SCAN_MAX_GROWTH,
                ..DEFAULT_FORCE_CASE_LIMITS
            },
        ) {
            Ok(case) => println!("MP2 cut scan | analytic {:?}", case.gradient),
            Err(error) => println!("MP2 cut scan | REFUSED {error}"),
        }
    }
}

#[test]
#[ignore = "slow: 336 s (measured 2026-11-23, 678 s beside another build; four ladders of 36 reconverged SCF + MP2 selection + ADAPT solves, H2 with diffuse shells at 9 and 15.4 A); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact the_force_of_diffuse_h2_in_an_mp2_active_space_is_the_derivative_of_the_reconverged_energy --nocapture"]
fn the_force_of_diffuse_h2_in_an_mp2_active_space_is_the_derivative_of_the_reconverged_energy() {
    // Two and five MP2-ranked orbitals: the cuts fall between blocks (occupation gaps 6.7e-3 and
    // 2.5e-3), and the natural-orbital frame holds pairs 4e-10 and 9e-11 apart that the selector
    // puts in its deterministic gauge, so its off-diagonal (half the gap) is a gauge, not an error.
    for cell_a in [9.0, 15.4] {
        for count in [2, 5] {
            let spec = format!(r#"{{"orbitals": {count}, "method": "mp2"}}"#);
            println!("MP2 cut | {spec} | {cell_a} A");
            let case = diffuse_h2_force_case(&spec, cell_a, true, &[], DEFAULT_FORCE_CASE_LIMITS)
                .unwrap_or_else(|e| panic!("{e}"));
            let [_, finer] = case.reconverged.unwrap();
            assert!(
                finer < RECONVERGED_TOLERANCE_EV,
                "{count} orbitals, {cell_a} A: {finer:.3e} eV/A"
            );
        }
    }
}

#[test]
fn an_active_space_that_cuts_a_near_degenerate_block_of_diffuse_h2_is_refused_by_name() {
    // Three and four orbitals keep part of the triple of occupations 2.762131e-3, 2.760408e-3 and
    // 2.760312e-3 (gaps 1.7e-6 and 9.5e-8): the energy re-solved at displaced geometries jumps
    // along the bond (it misses the force by 14 to 30 eV/A, doubling as the step halves).
    for count in [3, 4] {
        let spec = format!(r#"{{"orbitals": {count}, "method": "mp2"}}"#);
        let error = match diffuse_h2_force_case(&spec, 9.0, false, &[], DEFAULT_FORCE_CASE_LIMITS) {
            Ok(_) => panic!("{count} orbitals cut a near-degenerate block and must be refused"),
            Err(error) => error,
        };
        println!("{error}");
        assert!(
            error.contains("the active space keeps natural orbital"),
            "{error}"
        );
    }
}

// =============================================================================================
// RD1.6c: the analytic force of a DLPNO-MP2 selection exists only at force-grade settings
// (`variational_gradient::require_force_grade_domains` and `require_force_grade_truncation`).
// =============================================================================================

/// The settings of `local_correlation::Selection::force_shortfalls`' empty list.
const DLPNO_FORCE_GRADE: &str =
    r#", "pno_cutoff": 0, "full_domains": true, "amplitude_tolerance": 1e-12"#;
const H4: [[f64; 3]; 4] = [
    [0.0, 0.0, -2.6],
    [0.3, 0.1, -0.8],
    [0.0, -0.2, 1.0],
    [0.4, 0.0, 2.7],
];

/// One system of the gate: its atoms and the active orbitals that the selection keeps.
struct DlpnoSystem {
    symbols: &'static [&'static str],
    numbers: &'static [u8],
    positions: &'static [[f64; 3]],
    particles: [usize; 2],
    orbitals: usize,
}

fn dlpno_system(name: &str) -> DlpnoSystem {
    match name {
        "water" => DlpnoSystem {
            symbols: &["O", "H", "H"],
            numbers: &[8, 1, 1],
            positions: &WATER,
            particles: [4, 4],
            orbitals: 5,
        },
        "h4" => DlpnoSystem {
            symbols: &["H", "H", "H", "H"],
            numbers: &[1, 1, 1, 1],
            positions: &H4,
            particles: [2, 2],
            orbitals: 4,
        },
        "h2" => DlpnoSystem {
            symbols: &["H", "H"],
            numbers: &[1, 1],
            positions: &H2,
            particles: [1, 1],
            orbitals: 5,
        },
        other => panic!("unknown system {other}"),
    }
}

fn dlpno_base(ctx: &Context, case: &DlpnoSystem, diffuse: bool) -> (MolecularIntegrals, MeanField) {
    let (base, _) = molecule(
        ctx,
        "lda-sr",
        case.symbols,
        case.numbers,
        case.positions,
        9.0 / BOHR_TO_ANGSTROM,
        DF0_SPACING,
        diffuse,
    );
    let state = solve(&base, Method::Hf("rhf"), case.particles);
    (base, state)
}

fn dlpno_adapt() -> mandacaru_core::quantum::SolveOptions {
    mandacaru_core::quantum::SolveOptions {
        adapt: true,
        gradient_tolerance: Some(1e-9),
        max_growth: 300,
        ..Default::default()
    }
}

/// The specification of the DLPNO-MP2 (`dlpno`) or canonical MP2 selection of `case`, with `tail`
/// (further keys, each after a comma) appended.
fn selection_spec(case: &DlpnoSystem, dlpno: bool, tail: &str) -> String {
    format!(
        r#"{{"orbitals": {}, "method": "{}"{tail}}}"#,
        case.orbitals,
        if dlpno { "dlpno-mp2" } else { "mp2" }
    )
}

/// The analytic force (Ha/Bohr) of the state of the selection `spec`: the ADAPT-VQE state of
/// `adapt`, or the reference determinant without one (enough for a refusal, which falls before the
/// state matters); or the refusal.
fn dlpno_force(
    base: &MolecularIntegrals,
    state: &MeanField,
    spec: &str,
    adapt: Option<&mandacaru_core::quantum::SolveOptions>,
) -> Result<Vec<f64>, String> {
    use mandacaru_core::{molecular::response, quantum::lagrangian::Ansatz};
    let model = std::sync::Arc::new(
        state
            .active_model(base, spec)
            .map_err(|error| format!("selection: {error}"))?,
    );
    let problem = model
        .problem(&base.context, "jordan_wigner", true, false, true)
        .unwrap();
    let (indices, parameters) = match adapt {
        Some(adapt) => {
            let solved = problem.solve(adapt, None).unwrap();
            (solved.indices, solved.parameters)
        }
        None => (vec![], vec![]),
    };
    let prepared = problem.prepare_state(&indices, &parameters, true).unwrap();
    let analytic = response::gradient(
        base,
        state,
        &model,
        &problem,
        prepared.complex128().unwrap(),
        &response::Options {
            ansatz: Some(Ansatz {
                indices: &indices,
                parameters: &parameters,
                product_form: true,
            }),
            ..Default::default()
        },
    )
    .map_err(|error| format!("force: {error}"))?;
    Ok(analytic.gradient.as_slice().to_vec())
}

/// The ADAPT-VQE energies of the selections `specs` at the displaced integrals `x`, on the
/// branch of `state` (one SCF for all of them).
fn dlpno_energies(
    x: &MolecularIntegrals,
    state: &MeanField,
    specs: &[&str],
    adapt: &mandacaru_core::quantum::SolveOptions,
) -> Vec<f64> {
    let moved_state = x.continue_mean_field(state, &options()).unwrap();
    assert!(moved_state.converged, "a displaced SCF did not converge");
    specs
        .iter()
        .map(|spec| {
            let model = std::sync::Arc::new(moved_state.active_model(x, spec).unwrap());
            let problem = model
                .problem(&x.context, "jordan_wigner", true, false, true)
                .unwrap();
            problem.solve(adapt, None).unwrap().energy
        })
        .collect()
}

/// The acceptance of one system: at force-grade settings the DLPNO-MP2 selection's analytic force
/// is the canonical-selection one (every component, tolerance 1e-9 eV/A), and the difference of
/// the two forces is the derivative of the difference of the two reconverged ADAPT-VQE energies
/// (Richardson of steps 2.5e-3 and 1.25e-3 A at `components`, tolerance 5e-9 eV/A).
fn dlpno_acceptance(name: &str, components: &[usize]) {
    let case = dlpno_system(name);
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    {
        let (base, state) = dlpno_base(&ctx, &case, true);
        let adapt = dlpno_adapt();
        let canonical_spec = selection_spec(&case, false, "");
        let dlpno_spec = selection_spec(&case, true, DLPNO_FORCE_GRADE);
        let canonical = dlpno_force(&base, &state, &canonical_spec, Some(&adapt)).unwrap();
        let dlpno = dlpno_force(&base, &state, &dlpno_spec, Some(&adapt)).unwrap();
        let worst = canonical
            .iter()
            .zip(&dlpno)
            .fold(0f64, |w, (c, d)| w.max((c - d).abs() * TO_EV));
        println!(
            "DLPNO force grade {name}: max |F_dlpno - F_canonical| = {worst:.3e} eV/A over {} components",
            dlpno.len()
        );
        assert!(worst < 1e-9, "{name}: {worst:.3e} eV/A");
        let h = 0.0025 / BOHR_TO_ANGSTROM;
        for &k in components {
            let (atom, axis) = (k / 3, k % 3);
            let at = |delta: f64| {
                let x = base.at_geometry(moved(&base, atom, axis, delta)).unwrap();
                let e = dlpno_energies(&x, &state, &[&dlpno_spec, &canonical_spec], &adapt);
                e[0] - e[1]
            };
            let coarse = (at(h) - at(-h)) / (2. * h);
            let fine = (at(0.5 * h) - at(-0.5 * h)) / h;
            let differential = (4. * fine - coarse) / 3.;
            let miss = ((dlpno[k] - canonical[k]) - differential).abs() * TO_EV;
            println!(
                "DLPNO force grade {name} component {k}: analytic difference {:.3e}, FD difference {:.3e}, miss {miss:.3e} eV/A",
                (dlpno[k] - canonical[k]) * TO_EV,
                differential * TO_EV
            );
            assert!(miss < 5e-9, "{name} component {k}: {miss:.3e} eV/A");
        }
    }
    drop(ctx);
}

#[test]
#[ignore = "slow: 12 s (measured 2026-11-23; diffuse H2, five orbitals, two components); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact the_force_of_a_force_grade_dlpno_mp2_selection_of_diffuse_h2_is_the_canonical_one --nocapture"]
fn the_force_of_a_force_grade_dlpno_mp2_selection_of_diffuse_h2_is_the_canonical_one() {
    // One pair, 17 virtual domain functions, no PNO dropped: the selector's correlation energy
    // equals the canonical one to 1e-17 Ha. At the default settings it misses by 1.52e-9 Ha (the
    // PNO cutoff drops one function), which is why the default selection has no force.
    dlpno_acceptance("h2", &[2, 0]);
}

#[test]
#[ignore = "slow: 45 s (measured 2026-11-23; diffuse H4, four orbitals, two components); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact the_force_of_a_force_grade_dlpno_mp2_selection_of_diffuse_h4_is_the_canonical_one --nocapture"]
fn the_force_of_a_force_grade_dlpno_mp2_selection_of_diffuse_h4_is_the_canonical_one() {
    dlpno_acceptance("h4", &[2, 5]);
}

#[test]
#[ignore = "slow: 95 s (measured 2026-11-23; diffuse water, five orbitals, two components); run: cargo test --profile release-test -p mandacaru-core --test paw_forces_diffuse -- --ignored --exact the_force_of_a_force_grade_dlpno_mp2_selection_of_diffuse_water_is_the_canonical_one --nocapture"]
fn the_force_of_a_force_grade_dlpno_mp2_selection_of_diffuse_water_is_the_canonical_one() {
    dlpno_acceptance("water", &[3, 0]);
}

/// The refusal of the force of `case`'s selection `spec`, at the reference determinant.
fn dlpno_refusal(name: &str, diffuse: bool, tail: &str) -> String {
    let case = dlpno_system(name);
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    let error = {
        let (base, state) = dlpno_base(&ctx, &case, diffuse);
        match dlpno_force(&base, &state, &selection_spec(&case, true, tail), None) {
            Ok(_) => panic!("the force of this dlpno-mp2 selection must be refused"),
            Err(error) => error,
        }
    };
    drop(ctx);
    println!("{error}");
    error
}

#[test]
fn a_loose_dlpno_mp2_selection_has_no_force_and_the_refusal_says_how_far_it_is() {
    // The PNO cutoff drops one of the 17 functions of the single pair: the correlation energy
    // differs from the canonical one by 1.52e-9 Ha, above the 1e-9 relative bound. The bare
    // specification (partial domains too) is the loose one, with the numbers; full domains alone
    // do not change that.
    for (tail, shortfalls) in [
        (
            "",
            "full_domains is false, pno_cutoff is 1e-8, amplitude_tolerance is 1e-8",
        ),
        (
            r#", "full_domains": true"#,
            "pno_cutoff is 1e-8, amplitude_tolerance is 1e-8",
        ),
    ] {
        let error = dlpno_refusal("h2", true, tail);
        for needed in [
            &format!("is loose ({shortfalls})"),
            "Delta E_corr = 1.52",
            "active-deleted off-diagonal of norm",
            "pno_cutoff 0, full_domains true and amplitude_tolerance at most 1e-12",
        ] {
            assert!(error.contains(needed), "{needed}: {error}");
        }
    }
}

#[test]
fn a_default_dlpno_mp2_selection_of_diffuse_water_is_refused_with_its_energy_error() {
    // Ten pairs and 22 coupled iterations at the default settings: the selector's correlation
    // energy is -1.803808534919e-1 Ha against the canonical -1.803834040823e-1 (RD1.6b,
    // `nb_water_loose.log:15-24`), 2.551e-6 Ha. The amplitude stop is now an option whose default
    // is the former 1e-8: the energy must not have moved.
    let error = dlpno_refusal("water", true, "");
    assert!(error.contains("Delta E_corr = 2.551e-6"), "{error}");
}

#[test]
fn a_dlpno_mp2_selection_with_partial_domains_has_no_force() {
    let error = dlpno_refusal(
        "h2",
        true,
        r#", "pno_cutoff": 0, "amplitude_tolerance": 1e-12"#,
    );
    assert!(
        error.contains("partial domains (full_domains is false)"),
        "{error}"
    );
    assert!(error.contains("full_domains true"), "{error}");
}

#[test]
fn a_frozen_core_dlpno_mp2_selection_has_no_force_whatever_the_settings() {
    // Two occupied orbitals (H2 has one): the local MP2 leaves the frozen one out of its
    // correlation, the canonical MP2 does not.
    let error = dlpno_refusal(
        "h4",
        false,
        &format!(r#", "frozen": [0]{DLPNO_FORCE_GRADE}"#),
    );
    assert!(error.contains("a frozen-core MP2"), "{error}");
    assert!(error.contains("no setting"), "{error}");
}
